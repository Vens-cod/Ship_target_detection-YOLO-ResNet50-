#!/usr/bin/env python3
"""从 SeaShips 图像烧录信息中提取「拍摄时间」与「相机点位名」。

为什么需要它
------------
SeaShips 的 7000 张图取自约 1 万段监控视频，编号连续的帧往往是同一段视频的连拍。
若按图片随机做 7:2:1，训练集和测试集里会出现"几乎相同"的帧，指标会虚高（泄漏）。
本脚本把画面上烧录的日期时间读出来，作为**恢复视频来源**的硬证据。

画面上的烧录信息（位置固定）：
    顶部  2017-01-04 星期三 12:02:36     ← 时间戳（黑字，压在天空上）
    底部  琴海北路北侧HJ005球机 / P109:T01 ← 点位名 + 相机编号（白字黑边）

用法
----
    # 快速抽样计时与验证（推荐先跑这个）
    python src/datasets/ocr_timestamps.py --limit 30

    # 全量提取时间戳（约 10-20 分钟）
    python src/datasets/ocr_timestamps.py

    # 只为每个视频段的首帧补读相机名（很便宜）
    python src/datasets/ocr_timestamps.py --camera-only

依赖
----
    pip install rapidocr-onnxruntime
（默认装在全局环境即可；本仓库开发时安装在 _tools/ocr_libs，通过 PYTHONPATH 引入。）

产出
----
    data/metadata/ocr_results.csv     image_id, timestamp, ok, raw
    data/metadata/ocr_cameras.csv     image_id, camera_name, camera_code（--camera-only 时）
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_IMAGES = PROJECT_ROOT / "data" / "raw" / "SeaShips" / "JPEGImages"
DEFAULT_OUT = PROJECT_ROOT / "data" / "metadata" / "ocr_results.csv"

# 时间戳 ROI：顶部 2%-10.5% 高度，左侧 70% 宽度
TOP_ROI = (0.00, 0.02, 0.70, 0.105)
# 点位名 ROI：底部 86%-100% 高度，左侧 55% 宽度
BOTTOM_ROI = (0.00, 0.86, 0.55, 1.00)

DATE_RE = re.compile(r"(20\d{2})\D{0,2}(\d{1,2})\D{0,2}(\d{1,2})")
# 时间：容忍全角冒号、缺分隔符、秒位被截断成 1 位（分组对几秒误差不敏感）
TIME_RE = re.compile(r"(\d{1,2})\s*[:;.]?\s*(\d{1,2})\s*[:;.]?\s*(\d{1,2})")
# 相机点位名：形如 琴海北路北侧HJ005球机 / 北山咀东HQ211球机
CAM_RE = re.compile(r"([\u4e00-\u9fa5A-Za-z0-9]{2,20}?H[A-Z]?\d{2,3})")
CODE_RE = re.compile(r"([A-Z]\d{2,4})\s*[:\-]?\s*([A-Z]\d{2})")

# 全角 -> 半角，OCR 很爱把冒号认成全角
FULLWIDTH = str.maketrans({
    "：": ":", "；": ";", "．": ".", "。": ".", "－": "-", "—": "-", "–": "-",
    "／": "/", "　": " ", "０": "0", "１": "1", "２": "2", "３": "3", "４": "4",
    "５": "5", "６": "6", "７": "7", "８": "8", "９": "9",
})


def crop(image: Image.Image, roi: tuple[float, float, float, float], scale: int = 2) -> np.ndarray:
    """按相对坐标裁切并放大，返回 RGB ndarray。放大是为了小字更易识别。"""
    width, height = image.size
    box = (int(width * roi[0]), int(height * roi[1]), int(width * roi[2]), int(height * roi[3]))
    part = image.crop(box)
    part = part.resize((part.width * scale, part.height * scale), Image.LANCZOS)
    return np.array(part)


def parse_timestamp(text: str) -> datetime | None:
    """从 OCR 文本里解析日期与时间，失败返回 None。

    宽容策略：允许全角标点、允许分隔符缺失（20170104）、允许秒只有一位。
    分组对几秒误差不敏感，所以这里宁可解析得松一点，也不要把整张图丢掉。
    """
    cleaned = text.translate(FULLWIDTH).replace(" ", "")
    date_match = DATE_RE.search(cleaned)
    if not date_match:
        return None
    year, month, day = (int(value) for value in date_match.groups())
    time_match = TIME_RE.search(cleaned[date_match.end():])
    if not time_match:
        return None
    hour, minute, second = (int(value) for value in time_match.groups())
    if not (2016 <= year <= 2025 and 1 <= month <= 12 and 1 <= day <= 31):
        return None
    if not (hour < 24 and minute < 60 and second < 60):
        return None
    try:
        return datetime(year, month, day, hour, minute, second)
    except ValueError:
        return None


def joined_text(result) -> str:
    """把 RapidOCR 的返回值拼成一行文本。

    检测模式每项是 [box, text, score]；只识别模式每项是 [text, score]，
    两种结构都要兼容，否则会把置信度当成文本。
    """
    if not result:
        return ""
    parts: list[str] = []
    for item in result:
        text = item[1] if len(item) >= 2 and isinstance(item[1], str) else item[0]
        if isinstance(text, str):
            parts.append(text)
    return " ".join(parts)


def reparse(csv_path: Path) -> None:
    """用当前解析器重解析已有 OCR 原始文本，原地更新 timestamp / ok 两列。

    OCR 只要把字读出来了，解析规则改进就不该再消耗一次 OCR。
    """
    if not csv_path.is_file():
        sys.exit(f"找不到 {csv_path}，先跑一次正常 OCR")
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    if not rows:
        sys.exit(f"{csv_path} 是空的")
    ok = 0
    for row in rows:
        stamp = parse_timestamp(row.get("raw", ""))
        row["timestamp"] = stamp.isoformat(sep=" ") if stamp else ""
        row["ok"] = "1" if stamp else "0"
        ok += bool(stamp)
    fieldnames = ["image_id", "timestamp", "ok", "raw", "ms"]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    print(f"重解析完成：{len(rows)} 张，成功 {ok} 张（{ok/len(rows):.1%}）")
    print(f"输出：{csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(description="OCR 提取 SeaShips 烧录时间与相机名。")
    parser.add_argument("--images", type=Path, default=DEFAULT_IMAGES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--limit", type=int, default=None, help="只处理前 N 张，用于计时与抽检。")
    parser.add_argument("--ids", default=None, help="逗号分隔的 image_id 列表，优先于 --limit。")
    parser.add_argument("--camera-only", action="store_true", help="只读底部相机名，写 ocr_cameras.csv。")
    parser.add_argument("--resume", action="store_true", help="跳过输出 CSV 里已处理的 image_id。")
    parser.add_argument(
        "--reparse", action="store_true",
        help="不跑 OCR，只用改进后的解析器重新解析已有 raw 文本（秒级完成）。",
    )
    args = parser.parse_args()

    if args.reparse:
        reparse(args.out)
        return

    try:
        from rapidocr_onnxruntime import RapidOCR
    except ImportError:
        sys.exit("缺少依赖：pip install rapidocr-onnxruntime")

    engine = RapidOCR()

    image_dir: Path = args.images
    if not image_dir.is_dir():
        sys.exit(f"图片目录不存在：{image_dir}")
    paths = sorted(image_dir.glob("*.jpg"))
    if args.ids:
        wanted = {item.strip() for item in args.ids.split(",") if item.strip()}
        paths = [p for p in paths if p.stem in wanted]
    if args.limit:
        paths = paths[: args.limit]

    done: set[str] = set()
    if args.resume and args.out.is_file():
        with args.out.open(encoding="utf-8") as handle:
            done = {row["image_id"] for row in csv.DictReader(handle)}
        paths = [p for p in paths if p.stem not in done]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if args.resume and args.out.is_file() else "w"
    started = time.time()
    ok_time = ok_cam = 0

    with args.out.open(mode, encoding="utf-8", newline="") as handle:
        if args.camera_only:
            writer = csv.DictWriter(handle, fieldnames=["image_id", "camera_name", "camera_code", "raw"])
        else:
            writer = csv.DictWriter(handle, fieldnames=["image_id", "timestamp", "ok", "raw", "ms"])
        if mode == "w":
            writer.writeheader()

        for index, path in enumerate(paths, start=1):
            image = Image.open(path).convert("RGB")
            if args.camera_only:
                result, _ = engine(crop(image, BOTTOM_ROI, scale=2))
                text = joined_text(result)
                name_match = CAM_RE.search(text.replace(" ", ""))
                code_match = CODE_RE.search(text.replace(" ", ""))
                writer.writerow({
                    "image_id": path.stem,
                    "camera_name": name_match.group(1) if name_match else "",
                    "camera_code": f"{code_match.group(1)}:{code_match.group(2)}" if code_match else "",
                    "raw": text[:200],
                })
                ok_cam += bool(name_match)
            else:
                tick = time.perf_counter()
                # 时间戳只跑识别（不跑检测），速度快很多；crop 已保证只有一行字
                result, _ = engine(crop(image, TOP_ROI, scale=2), use_det=False, use_cls=False, use_rec=True)
                text = joined_text(result)
                stamp = parse_timestamp(text)
                writer.writerow({
                    "image_id": path.stem,
                    "timestamp": stamp.isoformat(sep=" ") if stamp else "",
                    "ok": int(bool(stamp)),
                    "raw": text[:120],
                    "ms": round((time.perf_counter() - tick) * 1000, 1),
                })
                ok_time += bool(stamp)

            if index % 200 == 0 or index == len(paths):
                elapsed = time.time() - started
                rate = index / elapsed
                remain = (len(paths) - index) / rate if rate else 0
                print(f"  {index}/{len(paths)}  {rate:.1f} 张/秒  预计剩余 {remain/60:.1f} 分钟", flush=True)

    total = len(paths)
    hit = ok_cam if args.camera_only else ok_time
    print(f"\n完成：{total} 张，成功 {hit} 张（{hit/max(1,total):.1%}），耗时 {(time.time()-started)/60:.1f} 分钟")
    print(f"输出：{args.out}")


if __name__ == "__main__":
    main()
