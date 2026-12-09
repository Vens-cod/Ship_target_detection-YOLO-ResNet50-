#!/usr/bin/env python3
"""视频级联推理：逐帧 YOLO 定位 → 按框裁剪 → ResNet50 批量分类 → 写回 mp4。

设计目标
--------
- 复用 `src/inference/pipeline.py` 的 `get_pipeline()`，保证图片和视频走同一套模型；
- 视频输出统一 1280×720（或按 `max_width` 等比缩小），默认 15 FPS 目标；
- 逐帧处理，但分类仍由 pipeline 内部批量完成，不为每个框单独跑 ResNet50；
- 返回可播放的 mp4 + 统计信息，供 Gradio 直接展示。

用法
----
    from src.inference.predictor import process_video
    result = process_video("data/videos/demo_01.mp4", progress=None)
    print(result.output_path, result.stats["processing_fps"])

注意
----
- 视频精度不是任务书硬指标；本模块的定位是“功能验证 + 速度测试 + 演示”。
- 统计里的 `total_detections` / `num_by_class` 是**跨帧累计**，同一艘船在多帧出现会被
  重复计数，不能当作“唯一船舶数”。界面摘要里必须写清楚。

Windows 上 OpenCV 可能先尝试 openh264 并打印
“Failed to load OpenH264 library”警告，随后回退到系统 H.264 编码器；
只要 stats["codec"] == "avc1" 就说明 H.264 写成功，可以忽略该警告。
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.inference.pipeline import CascadeResult, UNKNOWN_CONF, get_pipeline  # noqa: E402


DrawFn = Callable[[np.ndarray, CascadeResult], np.ndarray]


@dataclass
class VideoProcessResult:
    """视频处理结果：输出路径 + 汇总统计 + 逐框明细。"""
    output_path: str
    stats: dict[str, Any]
    detections: list[dict[str, Any]] = field(default_factory=list)


def _report_progress(progress: Any | None, value: float, desc: str) -> None:
    """向 Gradio Progress 上报进度；没有 progress 时静默跳过。"""
    if progress is None:
        return
    try:
        progress(max(0.0, min(1.0, float(value))), desc=desc)
    except Exception:
        # 进度上报失败不应影响视频处理本身
        pass


def _target_size(width: int, height: int, max_width: int | None) -> tuple[int, int]:
    """按最大宽度等比缩放，并把宽高修成偶数（视频编码器要求）。"""
    if width <= 0 or height <= 0:
        raise ValueError(f"视频分辨率非法：{width}x{height}")

    if max_width is not None and max_width > 0 and width > max_width:
        scale = max_width / width
        width = int(round(width * scale))
        height = int(round(height * scale))

    width = max(2, width - (width % 2))
    height = max(2, height - (height % 2))
    return width, height


def _open_writer(base_path: Path, fps: float, width: int, height: int):
    """优先 avc1（H.264）；失败时回退 mp4v / MJPG。返回 (writer, path, codec)。"""
    # 优先 H.264（avc1）：浏览器/Gradio 的 <video> 对 H.264 支持最好；
    # mp4v（MPEG-4 Part 2）有些浏览器不能播放，只作为回退。
    candidates = [
        ("avc1", base_path.with_suffix(".mp4")),
        ("mp4v", base_path.with_suffix(".mp4")),
        ("MJPG", base_path.with_suffix(".avi")),
    ]
    for codec, path in candidates:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(str(path), fourcc, float(fps), (width, height))
        if writer.isOpened():
            return writer, path, codec
        writer.release()
    raise RuntimeError(
        "无法创建视频编码器（mp4v / avc1 / MJPG 都失败）。"
        "请检查 OpenCV 是否带视频编码支持，或安装 ffmpeg。"
    )


def _default_draw(image_rgb: np.ndarray, cascade: CascadeResult) -> np.ndarray:
    """不传 draw_fn 时的兜底绘制：OpenCV 矩形 + 英文标签。

    app.py 会传入自己的中文绘制函数，所以正常界面不会用到这个兜底。
    """
    canvas = image_rgb.copy()
    for det in cascade.detections:
        x1, y1, x2, y2 = det.box
        color = (0, 200, 0) if det.fine_class else (150, 150, 150)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, 2)
        label = f"{det.fine_class or 'unknown'} {float(det.fine_conf):.2f}"
        cv2.putText(
            canvas, label, (x1, max(14, y1 - 8)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA,
        )
    return canvas


def process_video(
    video_path: str | Path,
    det_conf: float = 0.25,
    iou_thres: float = 0.45,
    cls_conf: float = 0.50,
    output_dir: str | Path | None = None,
    progress: Any | None = None,
    draw_fn: DrawFn | None = None,
    max_width: int | None = 1280,
    frame_stride: int = 1,
    max_frames: int | None = None,
) -> VideoProcessResult:
    """逐帧处理视频并写回带标注的 mp4。

    参数
    ----
    video_path   : 输入视频路径（Gradio 上传后的临时路径也可以）
    det_conf     : YOLO 检测置信度阈值
    iou_thres    : NMS IoU 阈值
    cls_conf     : ResNet50 分类置信度阈值
    output_dir   : 输出目录，默认 `outputs/videos/`
    progress     : Gradio 的 `gr.Progress()` 对象，可为 None
    draw_fn      : 可选的绘制回调 `(image_rgb, CascadeResult) -> image_rgb`；
                   不传时用 OpenCV 英文标签兜底
    max_width    : 最大输出宽度；输入更宽时等比缩小，默认 1280
    frame_stride : 每 N 帧处理 1 帧；默认 1（全部处理）。输出 FPS 会同步降为
                   `input_fps / stride`，保证视频时长不变
    max_frames   : 只读前 N 帧（调试用）；默认 None 表示全部

    返回
    ----
    VideoProcessResult(output_path, stats, detections)
        detections 为逐框明细，供历史记录 detections.csv 使用。
    """
    video_path = Path(video_path)
    if not video_path.is_file():
        raise FileNotFoundError(f"视频不存在：{video_path}")

    stride = max(1, int(frame_stride))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频：{video_path}")

    writer = None
    output_path: Path | None = None

    try:
        input_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        if input_fps <= 0:
            input_fps = 15.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        src_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        src_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        # 某些容器读不到宽高，先读一帧再回到开头
        if src_w <= 0 or src_h <= 0:
            ok, first = cap.read()
            if not ok:
                raise RuntimeError(f"视频没有可读帧：{video_path}")
            src_h, src_w = first.shape[:2]
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        out_w, out_h = _target_size(src_w, src_h, max_width)
        out_fps = max(1.0, input_fps / stride)

        # 模型加载放在计时之外，避免把首帧加载时间算进处理 FPS
        pipeline = get_pipeline()

        if output_dir is None:
            output_dir = PROJECT_ROOT / "outputs" / "videos"
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        base_path = output_dir / f"video_result_{stamp}"
        writer, output_path, codec = _open_writer(base_path, out_fps, out_w, out_h)

        frames_read = 0
        frames_processed = 0
        frames_with_detections = 0
        total_detections = 0
        max_detections_in_frame = 0
        det_conf_sum = 0.0
        det_conf_n = 0
        fine_conf_sum = 0.0
        fine_conf_n = 0
        num_by_class: dict[str, int] = {}
        num_by_fine: dict[str, int] = {}
        detection_rows: list[dict[str, Any]] = []
        read_ms = infer_ms = draw_ms = write_ms = 0.0

        _report_progress(progress, 0.0, "开始处理视频")
        wall_start = time.perf_counter()

        try:
            while True:
                read_started = time.perf_counter()
                ok, frame_bgr = cap.read()
                read_ms += (time.perf_counter() - read_started) * 1000.0
                if not ok:
                    break
                frames_read += 1

                if max_frames is not None and frames_read > int(max_frames):
                    break

                # 跳帧：只处理第 0, stride, 2*stride ... 帧
                if (frames_read - 1) % stride != 0:
                    continue

                if frame_bgr.shape[1] != out_w or frame_bgr.shape[0] != out_h:
                    frame_bgr = cv2.resize(
                        frame_bgr, (out_w, out_h), interpolation=cv2.INTER_AREA
                    )
                frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

                infer_started = time.perf_counter()
                cascade = pipeline.predict(
                    frame_rgb,
                    det_conf=det_conf,
                    iou_thres=iou_thres,
                    cls_conf=cls_conf,
                )
                infer_ms += (time.perf_counter() - infer_started) * 1000.0

                if draw_fn is not None:
                    draw_started = time.perf_counter()
                    vis_rgb = draw_fn(frame_rgb, cascade)
                    draw_ms += (time.perf_counter() - draw_started) * 1000.0
                else:
                    vis_rgb = _default_draw(frame_rgb, cascade)

                vis_rgb = np.asarray(vis_rgb, dtype=np.uint8)
                if vis_rgb.shape[1] != out_w or vis_rgb.shape[0] != out_h:
                    vis_rgb = cv2.resize(
                        vis_rgb, (out_w, out_h), interpolation=cv2.INTER_LINEAR
                    )

                write_started = time.perf_counter()
                writer.write(cv2.cvtColor(vis_rgb, cv2.COLOR_RGB2BGR))
                write_ms += (time.perf_counter() - write_started) * 1000.0

                frames_processed += 1
                detections = cascade.detections
                if detections:
                    frames_with_detections += 1
                max_detections_in_frame = max(max_detections_in_frame, len(detections))

                for det_index, det in enumerate(detections):
                    total_detections += 1
                    num_by_class[det.coarse_class] = num_by_class.get(det.coarse_class, 0) + 1
                    det_conf_sum += float(det.det_conf)
                    det_conf_n += 1

                    fine_key = det.fine_class or "unknown"
                    num_by_fine[fine_key] = num_by_fine.get(fine_key, 0) + 1
                    if det.fine_class:
                        fine_conf_sum += float(det.fine_conf)
                        fine_conf_n += 1

                    detection_rows.append({
                        "frame_index": frames_read,
                        "det_index": det_index,
                        "video_time_s": round((frames_read - 1) / input_fps, 3),
                        "x1": int(det.box[0]),
                        "y1": int(det.box[1]),
                        "x2": int(det.box[2]),
                        "y2": int(det.box[3]),
                        "det_class": det.coarse_class,
                        "det_conf": round(float(det.det_conf), 4),
                        "fine_class": fine_key,
                        "fine_conf": round(float(det.fine_conf), 4)
                        if det.fine_class else UNKNOWN_CONF,
                    })

                if total_frames > 0:
                    step = max(1, total_frames // 100)
                    if frames_read % step == 0 or frames_processed % 10 == 0:
                        _report_progress(
                            progress,
                            min(0.99, frames_read / total_frames),
                            f"处理中 {frames_read}/{total_frames} 帧",
                        )
        finally:
            cap.release()
            if writer is not None:
                writer.release()
                writer = None

        elapsed_s = time.perf_counter() - wall_start
        if frames_processed <= 0:
            raise RuntimeError(f"没有处理任何帧：{video_path}")
        if not output_path.is_file() or output_path.stat().st_size <= 0:
            raise RuntimeError(f"输出视频为空：{output_path}")

        # 重新打开输出视频，核对真实帧数/帧率/分辨率
        out_cap = cv2.VideoCapture(str(output_path))
        out_frames = int(out_cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        out_actual_fps = float(out_cap.get(cv2.CAP_PROP_FPS) or 0.0)
        out_actual_w = int(out_cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        out_actual_h = int(out_cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        out_cap.release()

        processing_fps = frames_processed / elapsed_s if elapsed_s > 0 else 0.0
        video_duration_s = frames_read / input_fps if input_fps > 0 else None
        output_duration_s = (
            out_frames / out_actual_fps if out_actual_fps > 0 else None
        )

        num_by_class = dict(sorted(num_by_class.items(), key=lambda kv: -kv[1]))
        num_by_fine = dict(sorted(num_by_fine.items(), key=lambda kv: -kv[1]))

        stats: dict[str, Any] = {
            "output_path": str(output_path),
            "codec": codec,
            "input_fps": round(input_fps, 3),
            "output_fps": round(out_actual_fps or out_fps, 3),
            "frame_stride": stride,
            "total_frames_in_video": total_frames,
            "frames_read": frames_read,
            "frames_processed": frames_processed,
            "frames_with_detections": frames_with_detections,
            "total_detections": total_detections,
            "avg_detections_per_frame": (
                round(total_detections / frames_processed, 3) if frames_processed else 0.0
            ),
            "max_detections_in_frame": max_detections_in_frame,
            "num_by_class": num_by_class,
            "num_by_fine": num_by_fine,
            "avg_det_conf": round(det_conf_sum / det_conf_n, 4) if det_conf_n else 0.0,
            "avg_fine_conf": round(fine_conf_sum / fine_conf_n, 4) if fine_conf_n else 0.0,
            "elapsed_s": round(elapsed_s, 3),
            "processing_fps": round(processing_fps, 2),
            "video_duration_s": round(video_duration_s, 2) if video_duration_s else None,
            "output_duration_s": round(output_duration_s, 2) if output_duration_s else None,
            "output_width": out_actual_w or out_w,
            "output_height": out_actual_h or out_h,
            "output_frames": out_frames,
            "output_size_mb": round(output_path.stat().st_size / (1024 * 1024), 2),
            "timings_ms": {
                "read": round(read_ms, 1),
                "infer": round(infer_ms, 1),
                "draw": round(draw_ms, 1),
                "write": round(write_ms, 1),
                "total": round(elapsed_s * 1000.0, 1),
            },
            "backend": pipeline.backend,
        }

        _report_progress(progress, 1.0, "视频处理完成")
        return VideoProcessResult(
            output_path=str(output_path),
            stats=stats,
            detections=detection_rows,
        )

    except Exception:
        # 失败时清理可能写了一半的输出文件，避免 outputs/videos 里留下坏视频
        try:
            cap.release()
        except Exception:
            pass
        if writer is not None:
            try:
                writer.release()
            except Exception:
                pass
        if output_path is not None and output_path.exists():
            try:
                output_path.unlink()
            except Exception:
                pass
        raise
