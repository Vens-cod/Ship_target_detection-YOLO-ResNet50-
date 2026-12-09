# -*- coding: utf-8 -*-
"""用 SeaShips 的抽样帧合成"演示视频"（pseudo video）。

为什么需要它
------------
SeaShips 提供的是从监控视频中抽出的 7000 张图片，不是连续视频。
但 D3 需要 Gradio 能处理视频输入，所以先用同一源组的帧拼出 3–5 段
可播放的 mp4，用于：
  1. 验证视频输入链路（解码 → 推理 → 画框 → 写回）；
  2. 测试视频端到端速度；
  3. 答辩演示。

注意：这是"合成演示视频"，不是真实连续监控视频。
- 帧与帧之间不是真实运动，只是按时间戳排序后逐帧展示；
- 不要把视频上的精度当作论文的视频精度结论；
- 论文里应写明"由 SeaShips 抽样帧合成，仅用于功能与速度验证"。

生成规则
--------
1. 读 `data/detection/split_manifest.csv`，按 `group_id` 分组；
2. 组内按 `timestamp` 排序（不要按 image_id，编号不等于时间顺序）；
3. 每段视频目标 30 秒、15 FPS；每个唯一帧重复 hold 次：
       hold = ceil(duration * fps / n_unique_frames)
   这样 n 个唯一帧会输出 n*hold 帧，时长略大于目标时长；
4. 输出 1280×720（letterbox 保比例），mp4v 编码；失败时回退 avc1/MJPG；
5. 在 `data/videos/videos_manifest.json` / `.csv` 记录每段视频的
   组号、split、机位、帧数、重复次数、时长、源图列表，保证可复现。

用法
----
    # 只看会选哪些组，不写文件
    python src/datasets/make_demo_videos.py --dry-run

    # 默认选 5 段（g00571 / g00201 / g00569 / g00170 / g00354）
    python src/datasets/make_demo_videos.py --force

    # 指定组、时长、分辨率
    python src/datasets/make_demo_videos.py ^
        --groups g00571 g00201 --duration 45 --width 1280 --height 720 --force
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np

# 脚本位于 ship_design/src/datasets/，parents[2] = ship_design
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MANIFEST = PROJECT_ROOT / "data" / "detection" / "split_manifest.csv"
DEFAULT_IMAGES = PROJECT_ROOT / "data" / "detection" / "images"
DEFAULT_OUT = PROJECT_ROOT / "data" / "videos"

# 默认选 5 段：2 段 test、2 段 val、1 段 train，覆盖 3 个机位。
# 这些组帧数多、时间跨度足够，适合做演示视频。
DEFAULT_GROUPS = ("g00571", "g00201", "g00569", "g00170", "g00354")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="用 SeaShips 抽样帧合成 15 FPS 演示视频（pseudo video）。"
    )
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST,
                        help="split_manifest.csv 路径")
    parser.add_argument("--images-root", type=Path, default=DEFAULT_IMAGES,
                        help="data/detection/images 路径（下面有 train/val/test）")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT,
                        help="输出目录，默认 data/videos")
    parser.add_argument("--groups", nargs="+", default=None,
                        help="指定源组 ID；不指定则用默认 5 组")
    parser.add_argument("--fps", type=int, default=15, help="输出视频帧率，默认 15")
    parser.add_argument("--duration", type=float, default=30.0,
                        help="每段目标时长（秒），默认 30")
    parser.add_argument("--width", type=int, default=1280, help="输出宽度，默认 1280")
    parser.add_argument("--height", type=int, default=720, help="输出高度，默认 720")
    parser.add_argument("--max-clips", type=int, default=5, help="最多生成几段")
    parser.add_argument("--force", action="store_true", help="覆盖已存在的输出文件")
    parser.add_argument("--dry-run", action="store_true", help="只打印选择结果，不写文件")
    return parser.parse_args()


def load_groups(manifest_path: Path) -> dict[str, list[dict[str, str]]]:
    """读 manifest，按 group_id 分组，并在组内按 timestamp 排序。"""
    if not manifest_path.is_file():
        raise SystemExit(f"找不到 manifest：{manifest_path}")

    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    with manifest_path.open(encoding="utf-8-sig", newline="") as handle:
        for row in csv.DictReader(handle):
            groups[row["group_id"]].append(row)

    prepared: dict[str, list[dict[str, str]]] = {}
    for group_id, members in groups.items():
        if any(not (row.get("timestamp") or "").strip() for row in members):
            # 没有时间戳就无法排序，跳过；这类图在划分时也是各自成组。
            continue
        try:
            members.sort(key=lambda row: (row["timestamp"], row["image_id"]))
            first = datetime.fromisoformat(members[0]["timestamp"])
            last = datetime.fromisoformat(members[-1]["timestamp"])
        except ValueError:
            continue
        if last < first:
            continue
        prepared[group_id] = members
    return prepared


def camera_code(camera: str) -> str:
    """从机位名里提取 HQ002 / H211 之类的短码，用于 ASCII 文件名。"""
    match = re.search(r"[A-Z]{1,2}\d{2,4}", camera or "")
    return match.group(0) if match else "cam"


def select_groups(
    groups: dict[str, list[dict[str, str]]],
    requested: Iterable[str] | None,
    max_clips: int,
) -> list[str]:
    """按“默认组优先，不够再按帧数补”的规则选组。"""
    if requested:
        missing = [gid for gid in requested if gid not in groups]
        if missing:
            raise SystemExit(f"这些组不存在或缺少时间戳：{', '.join(missing)}")
        return list(requested)[:max_clips]

    selected = [gid for gid in DEFAULT_GROUPS if gid in groups]
    if len(selected) >= max_clips:
        return selected[:max_clips]

    # 默认组不够时，按帧数从多到少补，同时限制每个机位/每个 split 最多 2 段。
    camera_counts = Counter(groups[gid][0]["camera"] for gid in selected)
    split_counts = Counter(groups[gid][0]["split"] for gid in selected)
    candidates = sorted(
        (gid for gid in groups if gid not in selected),
        key=lambda gid: (-len(groups[gid]), gid),
    )
    for gid in candidates:
        if len(selected) >= max_clips:
            break
        camera = groups[gid][0]["camera"]
        split = groups[gid][0]["split"]
        if camera and camera_counts[camera] >= 2:
            continue
        if split_counts[split] >= 2:
            continue
        selected.append(gid)
        if camera:
            camera_counts[camera] += 1
        split_counts[split] += 1
    return selected


def letterbox_bgr(image: np.ndarray, width: int, height: int) -> np.ndarray:
    """保持长宽比缩放到目标画布，空白处填黑。"""
    h, w = image.shape[:2]
    if h <= 0 or w <= 0:
        raise ValueError(f"非法图像尺寸：{w}x{h}")

    scale = min(width / w, height / h)
    new_w = max(2, int(round(w * scale)))
    new_h = max(2, int(round(h * scale)))
    # 编码器通常要求偶数尺寸
    new_w -= new_w % 2
    new_h -= new_h % 2

    resized = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    x = (width - new_w) // 2
    y = (height - new_h) // 2
    canvas[y:y + new_h, x:x + new_w] = resized
    return canvas


def open_writer(base_path: Path, fps: int, width: int, height: int):
    """优先 mp4v；失败时回退 avc1 / MJPG。返回 (writer, path, codec)。"""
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


def verify_video(path: Path, expected_frames: int, fps: int) -> dict[str, object]:
    """打开刚写出的视频，核对帧数、分辨率和帧率。"""
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"视频写完后无法打开：{path}")
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    actual_fps = float(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    if frame_count <= 0:
        raise RuntimeError(f"视频帧数为 0：{path}")
    if abs(frame_count - expected_frames) > 2:
        print(f"  WARN 帧数不一致：期望 {expected_frames}，实际 {frame_count}")
    if abs(actual_fps - fps) > 0.1:
        print(f"  WARN 帧率不一致：期望 {fps}，实际 {actual_fps}")
    return {
        "frame_count": frame_count,
        "actual_fps": round(actual_fps, 3),
        "width": width,
        "height": height,
        "duration_s": round(frame_count / actual_fps, 2) if actual_fps else None,
        "size_mb": round(path.stat().st_size / (1024 * 1024), 2),
    }


def make_clip(
    group_id: str,
    members: list[dict[str, str]],
    images_root: Path,
    out_dir: Path,
    index: int,
    fps: int,
    duration: float,
    width: int,
    height: int,
    force: bool,
) -> dict[str, object]:
    """生成一段视频，返回 metadata。"""
    split = members[0]["split"]
    camera = members[0]["camera"]
    n = len(members)
    hold = max(1, math.ceil(duration * fps / n))
    expected_frames = n * hold

    base_name = f"demo_{index:02d}_{split}_{group_id}_{camera_code(camera)}_{fps}fps"
    base_path = out_dir / base_name
    existing = list(out_dir.glob(base_name + ".*"))
    if existing and not force:
        raise SystemExit(f"输出已存在：{existing[0]}；确认覆盖请加 --force")

    print(
        f"[{index:02d}] {group_id}  split={split}  camera={camera or 'unknown'}  "
        f"frames={n}  hold={hold}  expected={expected_frames} frames / "
        f"{expected_frames / fps:.1f}s"
    )

    writer, path, codec = open_writer(base_path, fps, width, height)
    try:
        for pos, row in enumerate(members, start=1):
            image_path = images_root / split / f"{row['image_id']}.jpg"
            if not image_path.is_file():
                raise FileNotFoundError(f"源图不存在：{image_path}")
            image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if image is None:
                raise RuntimeError(f"OpenCV 读图失败：{image_path}")
            frame = letterbox_bgr(image, width, height)
            for _ in range(hold):
                writer.write(frame)
            if pos % 20 == 0 or pos == n:
                print(f"     {pos}/{n} 张唯一帧已写入", flush=True)
    finally:
        writer.release()

    check = verify_video(path, expected_frames, fps)
    print(
        f"  -> {path.name}  codec={codec}  "
        f"{check['width']}x{check['height']}  {check['frame_count']} frames  "
        f"{check['duration_s']}s  {check['size_mb']} MB"
    )

    return {
        "file": path.name,
        "group_id": group_id,
        "split": split,
        "camera": camera,
        "n_unique_frames": n,
        "hold_frames": hold,
        "fps": fps,
        "width": check["width"],
        "height": check["height"],
        "frame_count": check["frame_count"],
        "duration_s": check["duration_s"],
        "size_mb": check["size_mb"],
        "codec": codec,
        "first_time": members[0]["timestamp"],
        "last_time": members[-1]["timestamp"],
        "source_images": [row["image_id"] for row in members],
    }


def write_manifest(out_dir: Path, clips: list[dict[str, object]], args: argparse.Namespace) -> None:
    """写 JSON + CSV 清单，便于 D3 和论文复现。"""
    payload = {
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "generator": "src/datasets/make_demo_videos.py",
        "source": "SeaShips(7000) sampled frames",
        "note": (
            "合成演示视频：由同一源组的抽样帧按时间戳排序后逐帧重复生成。"
            "不是真实连续视频，仅用于视频输入功能、速度测试和演示，"
            "不能作为视频精度结论的依据。"
        ),
        "fps": args.fps,
        "resolution": [args.width, args.height],
        "duration_target_s": args.duration,
        "clips": clips,
    }
    json_path = out_dir / "videos_manifest.json"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    csv_path = out_dir / "videos_manifest.csv"
    fields = [
        "file", "group_id", "split", "camera", "n_unique_frames", "hold_frames",
        "fps", "width", "height", "frame_count", "duration_s", "size_mb",
        "codec", "first_time", "last_time",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(clips)

    print(f"\n清单已写入：{json_path}")
    print(f"清单已写入：{csv_path}")


def main() -> int:
    args = parse_args()
    groups = load_groups(args.manifest)
    selected = select_groups(groups, args.groups, args.max_clips)

    if not selected:
        raise SystemExit("没有可用的源组。")

    print(f"manifest: {args.manifest}")
    print(f"images  : {args.images_root}")
    print(f"output  : {args.out_dir}")
    print(f"fps={args.fps}  target_duration={args.duration}s  "
          f"resolution={args.width}x{args.height}")
    print(f"选中 {len(selected)} 组：{', '.join(selected)}\n")

    if args.dry_run:
        for index, group_id in enumerate(selected, start=1):
            members = groups[group_id]
            n = len(members)
            hold = max(1, math.ceil(args.duration * args.fps / n))
            print(
                f"[{index:02d}] {group_id} split={members[0]['split']} "
                f"camera={members[0]['camera'] or 'unknown'} n={n} "
                f"hold={hold} -> {n * hold / args.fps:.1f}s"
            )
        print("\n--dry-run：未写任何文件")
        return 0

    args.out_dir.mkdir(parents=True, exist_ok=True)
    clips: list[dict[str, object]] = []
    for index, group_id in enumerate(selected, start=1):
        clips.append(
            make_clip(
                group_id=group_id,
                members=groups[group_id],
                images_root=args.images_root,
                out_dir=args.out_dir,
                index=index,
                fps=args.fps,
                duration=args.duration,
                width=args.width,
                height=args.height,
                force=args.force,
            )
        )

    write_manifest(args.out_dir, clips, args)
    total_mb = sum(float(clip["size_mb"]) for clip in clips)
    print(f"\n完成：{len(clips)} 段视频，合计约 {total_mb:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
