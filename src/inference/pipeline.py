#!/usr/bin/env python3
"""级联推理引擎：YOLO 定位 → 按框裁剪 → ResNet50 细分。

这是整个系统的枢纽：界面、图片、视频、评估脚本全部走这一个入口，
保证"界面上看到的"和"论文里测的"是同一套代码。

设计约定（与 app/app.py 的数据契约一致）：
- 分类置信度低于阈值时，``fine_conf`` 必须是 ``UNKNOWN_CONF = -1.0``，不能是 0.0。
  因为 0.0 表示"模型判断了，但没把握"，-1.0 表示"没敢判断"，统计时必须区分。
- 裁剪框会向外扩一点（默认 8%），与训练分类器时的裁图方式保持一致。
- 分类是**批量**做的，不是 for 循环一张张喂 —— 否则视频达不到 20 FPS。

用法：
    from src.inference.pipeline import predict
    result = predict(image_rgb, det_conf=0.25, iou_thres=0.45, cls_conf=0.5)
"""

from __future__ import annotations

import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# 保证无论从哪个目录启动（app.py、脚本、notebook）都能 import src.*
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# 与 app.py 保持一致的哨兵值
UNKNOWN_CONF = -1.0

# 检测器只有一类（YOLO 负责"哪里有船"，船型交给 ResNet50）
DETECTOR_CLASSES = ("ship",)

# 细分类别 → 粗类别（仅用于界面聚合显示，不参与模型推理）
FINE_TO_COARSE = {
    "ore_carrier": "cargo",
    "bulk_cargo_carrier": "cargo",
    "general_cargo_ship": "cargo",
    "container_ship": "cargo",
    "fishing_boat": "fishing",
    "passenger_ship": "passenger",
}


@dataclass
class CascadeDetection:
    """一个船舶目标的级联结果。"""
    box: tuple[int, int, int, int]
    det_conf: float
    fine_class: str | None          # 分类被阈值拒绝时为 None
    fine_conf: float                # 被拒绝时为 UNKNOWN_CONF
    fine_probs: dict[str, float] = field(default_factory=dict)

    @property
    def coarse_class(self) -> str:
        """粗类别，供界面配色与"各类船舶数量"统计使用。"""
        if self.fine_class and self.fine_class in FINE_TO_COARSE:
            return FINE_TO_COARSE[self.fine_class]
        return "ship"


@dataclass
class CascadeResult:
    detections: list[CascadeDetection]
    timings_ms: dict[str, float]
    backend: str

    @property
    def elapsed_ms(self) -> float:
        return self.timings_ms.get("total", 0.0)


def _expand_box(box: tuple[int, int, int, int], width: int, height: int, ratio: float) -> tuple[int, int, int, int]:
    """按比例外扩裁剪框并裁到图像边界内，和训练裁图的外扩方式保持一致。"""
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    mx, my = bw * ratio, bh * ratio
    return (
        max(0, int(round(x1 - mx))),
        max(0, int(round(y1 - my))),
        min(width, int(round(x2 + mx))),
        min(height, int(round(y2 + my))),
    )


class CascadePipeline:
    """一次加载、多次调用。模型只在构造时加载一次。"""

    def __init__(
        self,
        yolo_weights: str | Path,
        resnet_weights: str | Path,
        device: str | None = None,
        imgsz: int = 640,
        cls_batch: int = 32,
        crop_margin: float = 0.08,
        class_names: Sequence[str] | None = None,
    ) -> None:
        import torch
        from ultralytics import YOLO

        from src.models.resnet50_classifier import CLASS_NAMES, load_classifier, predict_proba

        self.yolo_weights = Path(yolo_weights)
        self.resnet_weights = Path(resnet_weights)
        for path in (self.yolo_weights, self.resnet_weights):
            if not path.is_file():
                raise FileNotFoundError(f"权重不存在：{path}")

        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self.imgsz = imgsz
        self.cls_batch = cls_batch
        self.crop_margin = crop_margin
        self.class_names = tuple(class_names or CLASS_NAMES)

        self.yolo = YOLO(str(self.yolo_weights))
        self.resnet = load_classifier(self.resnet_weights, device=self.device, num_classes=len(self.class_names))
        self._predict_proba = predict_proba
        self.backend = f"{Path(self.yolo_weights).stem} + ResNet50 ({self.device})"

        # 预热：第一次推理会触发 CUDA kernel 编译，不预热的话首帧耗时几十倍
        self._warmup()

    def _warmup(self) -> None:
        from PIL import Image

        dummy = np.full((480, 640, 3), 128, dtype=np.uint8)
        try:
            self.predict(dummy, det_conf=0.9)
        except Exception:
            # 预热失败不影响正式推理（例如空图没有检测结果）
            pass
        _ = Image  # 保留导入意图：裁剪用 PIL，见 predict

    def predict(
        self,
        image_rgb: np.ndarray,
        det_conf: float = 0.25,
        iou_thres: float = 0.45,
        cls_conf: float = 0.50,
    ) -> CascadeResult:
        """对一张 RGB 图做级联推理。"""
        from PIL import Image

        if image_rgb is None:
            raise ValueError("输入图为空")
        image_rgb = np.asarray(image_rgb, dtype=np.uint8)
        height, width = image_rgb.shape[:2]

        started = time.perf_counter()

        # ── 第一级：YOLO 检测（Ultralytics 习惯 BGR 输入，这里转一下） ──
        bgr = image_rgb[:, :, ::-1]
        det_started = time.perf_counter()
        results = self.yolo.predict(
            source=bgr, imgsz=self.imgsz, conf=det_conf, iou=iou_thres,
            device=self.device, verbose=False,
        )
        det_ms = (time.perf_counter() - det_started) * 1000

        boxes: list[tuple[int, int, int, int]] = []
        confs: list[float] = []
        if results:
            boxes_raw = results[0].boxes
            if boxes_raw is not None and len(boxes_raw) > 0:
                for xyxy, conf in zip(boxes_raw.xyxy.cpu().tolist(), boxes_raw.conf.cpu().tolist()):
                    x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
                    x1, y1 = max(0, x1), max(0, y1)
                    x2, y2 = min(width, x2), min(height, y2)
                    if x2 <= x1 or y2 <= y1:
                        continue
                    boxes.append((x1, y1, x2, y2))
                    confs.append(float(conf))

        # ── 第二级：裁剪 + 批量分类 ──
        cls_started = time.perf_counter()
        fine_labels: list[str | None] = [None] * len(boxes)
        fine_confs: list[float] = [UNKNOWN_CONF] * len(boxes)
        fine_probs_all: list[dict[str, float]] = [{} for _ in boxes]

        if boxes:
            crops = []
            for box in boxes:
                crop_box = _expand_box(box, width, height, self.crop_margin)
                crops.append(Image.fromarray(image_rgb[crop_box[1]:crop_box[3], crop_box[0]:crop_box[2]]))
            for start in range(0, len(crops), self.cls_batch):
                chunk = crops[start:start + self.cls_batch]
                probs = self._predict_proba(self.resnet, chunk, device=self.device)
                for offset, prob in enumerate(probs):
                    index = start + offset
                    values, indices = prob.topk(min(3, len(self.class_names)))
                    top_conf = float(values[0])
                    top_name = self.class_names[int(indices[0])]
                    fine_probs_all[index] = {
                        self.class_names[int(i)]: round(float(v), 4) for v, i in zip(values, indices)
                    }
                    if top_conf >= cls_conf:
                        fine_labels[index] = top_name
                        fine_confs[index] = top_conf
                    else:
                        # 低置信度：标记为"未识别"，置信度用哨兵值
                        fine_labels[index] = None
                        fine_confs[index] = UNKNOWN_CONF
        cls_ms = (time.perf_counter() - cls_started) * 1000

        detections = [
            CascadeDetection(
                box=box,
                det_conf=confs[i],
                fine_class=fine_labels[i],
                fine_conf=fine_confs[i],
                fine_probs=fine_probs_all[i],
            )
            for i, box in enumerate(boxes)
        ]

        total_ms = (time.perf_counter() - started) * 1000
        return CascadeResult(
            detections=detections,
            timings_ms={"detect": round(det_ms, 2), "classify": round(cls_ms, 2), "total": round(total_ms, 2)},
            backend=self.backend,
        )

    def predict_path(self, path: str | Path, **kwargs: Any) -> CascadeResult:
        """从文件路径推理。"""
        from PIL import Image

        with Image.open(path) as handle:
            image = np.array(handle.convert("RGB"))
        return self.predict(image, **kwargs)


# ---------------------------------------------------------------------------
# 单例封装：给 app.py 这类"直接用函数"的地方调用
# ---------------------------------------------------------------------------
_PIPELINE: CascadePipeline | None = None


def get_pipeline() -> CascadePipeline:
    """懒加载全局管线，权重路径与 app.py 的约定保持一致。"""
    global _PIPELINE
    if _PIPELINE is None:
        _PIPELINE = CascadePipeline(
            yolo_weights=PROJECT_ROOT / "weights" / "best.pt",
            resnet_weights=PROJECT_ROOT / "weights" / "resnet50_best.pth",
        )
    return _PIPELINE


def predict(image_rgb: np.ndarray, det_conf: float = 0.25, iou_thres: float = 0.45,
            cls_conf: float = 0.50) -> CascadeResult:
    """模块级入口，供 app.py 直接调用。"""
    return get_pipeline().predict(image_rgb, det_conf=det_conf, iou_thres=iou_thres, cls_conf=cls_conf)
