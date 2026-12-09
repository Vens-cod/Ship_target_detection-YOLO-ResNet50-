#!/usr/bin/env python3
"""把检测数据集裁剪成 ResNet50 用的六类分类数据集。

为什么要这一步
--------------
SeaShips 是「检测数据集」：整幅 1920x1080 的港口全景 + XML 里的框，类别挂在框上。
ResNet50 要的是「一张图 = 一条船」，所以必须按框把船体裁出来，否则模型学到的是
背景（岸、水面、水印），而不是船本身。

裁剪遵循三条约定，保证级联实验干净：
1. 每张裁剪图跟随它原图所在的集合（原图在 test，裁出来的船也只能进 test），
   这样分类器的测试集和检测器的测试集是同一批来源，不会互相偷看；
2. 框外扩 10%，避免船头船尾被切掉导致形状残缺；
3. 过小的框（任一边 < 16 px）直接跳过，这种图缩放到 224 也认不出船型。

用法
----
    python src/datasets/build_classification_set.py --dry-run   # 只看统计
    python src/datasets/build_classification_set.py            # 正式生成

产出
----
    data/classification/{train,val,test}/{六类目录}/*.jpg
    data/classification/dataset_report.json
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
META = PROJECT_ROOT / "data" / "metadata"
RAW_IMAGES = PROJECT_ROOT / "data" / "raw" / "SeaShips" / "JPEGImages"
DEFAULT_SPLIT_MANIFEST = PROJECT_ROOT / "data" / "detection" / "split_manifest.csv"
DEFAULT_OUT = PROJECT_ROOT / "data" / "classification"

# 类别名 -> 文件夹名（Ultralytics/torchvision 的 ImageFolder 习惯用下划线）
CLASS_SLUG = {
    "ore carrier": "ore_carrier",
    "bulk cargo carrier": "bulk_cargo_carrier",
    "general cargo ship": "general_cargo_ship",
    "container ship": "container_ship",
    "fishing boat": "fishing_boat",
    "passenger ship": "passenger_ship",
}
SLUG_TO_CN = {
    "ore_carrier": "矿砂船",
    "bulk_cargo_carrier": "散货船",
    "general_cargo_ship": "普通货船",
    "container_ship": "集装箱船",
    "fishing_boat": "渔船",
    "passenger_ship": "客船",
}


def die(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(2)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        die(f"缺少文件：{path}")
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser(description="按检测框裁剪六类船体，生成分类数据集。")
    parser.add_argument("--instances", type=Path, default=META / "seaships_instances.csv")
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT_MANIFEST)
    parser.add_argument("--raw-images", type=Path, default=RAW_IMAGES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--margin", type=float, default=0.10, help="框外扩比例。")
    parser.add_argument("--min-side", type=int, default=16, help="裁出的短边小于该值则跳过。")
    parser.add_argument("--quality", type=int, default=95, help="JPEG 保存质量。")
    parser.add_argument("--force", action="store_true", help="覆盖已存在的输出目录。")
    parser.add_argument("--dry-run", action="store_true", help="只统计，不写文件。")
    args = parser.parse_args()

    if not 0.0 <= args.margin <= 0.5:
        die("--margin 应在 0 到 0.5 之间")

    split_of = {row["image_id"]: row["split"]
                for row in read_csv(args.split_manifest)}
    instances = read_csv(args.instances)
    print(f"标注框 {len(instances)} 个；划分清单 {len(split_of)} 张图")

    counts: dict[str, Counter] = {split: Counter() for split in ("train", "val", "test")}
    skipped_small = 0
    skipped_missing = 0
    missing_ids: set[str] = set()

    # 先统计，避免写到一半才发现比例不对
    plan: list[tuple[str, str, str, tuple[int, int, int, int]]] = []
    for row in instances:
        image_id = row["image_id"]
        split = split_of.get(image_id)
        if split is None:
            continue
        slug = CLASS_SLUG.get(row["fine_class"].strip())
        if slug is None:
            die(f"未知类别：{row['fine_class']!r}")
        width, height = int(float(row["width"])), int(float(row["height"]))
        x1, y1, x2, y2 = (float(row[k]) for k in ("xmin", "ymin", "xmax", "ymax"))
        bw, bh = x2 - x1, y2 - y1
        mx, my = bw * args.margin, bh * args.margin
        left = max(0, int(round(x1 - mx)))
        top = max(0, int(round(y1 - my)))
        right = min(width, int(round(x2 + mx)))
        bottom = min(height, int(round(y2 + my)))
        if right - left < args.min_side or bottom - top < args.min_side:
            skipped_small += 1
            continue
        counts[split][slug] += 1
        plan.append((image_id, split, slug, (left, top, right, bottom)))

    total = sum(sum(counter.values()) for counter in counts.values())
    print(f"\n可裁剪 {total} 张；跳过 {skipped_small} 张（任一边 < {args.min_side}px）")
    for split in ("train", "val", "test"):
        detail = ", ".join(f"{SLUG_TO_CN[k]}={v}" for k, v in sorted(counts[split].items()))
        subtotal = sum(counts[split].values())
        print(f"  {split:5s} 共 {subtotal:5d}：{detail}")

    imbalance = {}
    for split in ("train", "val", "test"):
        values = [v for v in counts[split].values() if v > 0]
        if values:
            imbalance[split] = round(max(values) / min(values), 2)
    print(f"\n类别不均衡比（最多/最少）：{imbalance}")
    print("→ 训练分类器时需要类别权重或重采样，否则 Macro-F1 会被客船拉低")

    if args.dry_run:
        print("\n--dry-run：未写任何文件")
        return

    if args.out.exists():
        if not args.force:
            die(f"输出目录已存在：{args.out}；确认重建请加 --force")
        shutil.rmtree(args.out)

    root = args.out
    for split in ("train", "val", "test"):
        for slug in CLASS_SLUG.values():
            (root / split / slug).mkdir(parents=True, exist_ok=True)

    from PIL import Image

    written = 0
    current_image: str | None = None
    image_object = None
    per_image_index: Counter = Counter()
    for image_id, split, slug, box in plan:
        source = args.raw_images / f"{image_id}.jpg"
        if not source.is_file():
            skipped_missing += 1
            missing_ids.add(image_id)
            continue
        if image_id != current_image:
            if image_object is not None:
                image_object.close()
            image_object = Image.open(source)
            current_image = image_id
        per_image_index[image_id] += 1
        target = root / split / slug / f"{image_id}_{per_image_index[image_id]:02d}.jpg"
        image_object.crop(box).convert("RGB").save(target, quality=args.quality)
        written += 1
        if written % 2000 == 0:
            print(f"  已裁剪 {written}/{total}", flush=True)
    if image_object is not None:
        image_object.close()

    report = {
        "task": "ResNet50 六类船型分类",
        "source": "SeaShips 检测框裁剪",
        "split_source": "data/detection/split_manifest.csv（与检测器同一套源分组划分）",
        "margin": args.margin,
        "min_side": args.min_side,
        "split_class_counts": {split: dict(counts[split]) for split in ("train", "val", "test")},
        "split_totals": {split: sum(counts[split].values()) for split in ("train", "val", "test")},
        "total_crops": written,
        "skipped_too_small": skipped_small,
        "skipped_missing_image": skipped_missing,
        "class_imbalance_max_min_ratio": imbalance,
        "class_folders": CLASS_SLUG,
    }
    (args.out / "dataset_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\n完成：写出 {written} 张裁剪图")
    print(f"输出：{args.out}")
    print(f"报告：{args.out / 'dataset_report.json'}")
    if missing_ids:
        print(f"警告：{len(missing_ids)} 张原图缺失，已跳过")


if __name__ == "__main__":
    main()
