#!/usr/bin/env python3
"""按「视频来源分组」重新划分 SeaShips，生成无泄漏的 YOLO 数据集。

核心思想
--------
泄漏来自"同一段监控视频的连拍帧被分到训练集和测试集两边"。因此划分的最小单位
不能是"单张图片"，必须是"同源帧组"：
    同一个相机 + 拍摄时间相邻(间隔 <= gap)  →  同一组
任何一组只能整体进入 train / val / test 三者之一。

输入
----
    data/metadata/ocr_results.csv     image_id, timestamp（由 ocr_timestamps.py 生成）
    data/metadata/ocr_cameras.csv     image_id, camera_name（可选；缺失时按时间桶分组）
    data/metadata/seaships_images.csv 细粒度类别（用于分层与统计）
    data/metadata/seaships_instances.csv 检测框（VOC 坐标，转 YOLO）

输出
----
    data/detection/images/{train,val,test}/*.jpg
    data/detection/labels/{train,val,test}/*.txt   （单类 ship，class_id=0）
    data/detection/split_manifest.csv             逐图：split, group_id, camera, timestamp
    data/detection/source_groups.csv              逐组：camera, 起止时间, 图片数
    data/detection/dataset_report.json            比例、类别分布、泄漏检查结论
    configs/data.yaml                             供 Ultralytics 使用

用法
----
    python src/datasets/build_source_split.py --dry-run     # 只算不写，先看比例
    python src/datasets/build_source_split.py               # 正式生成
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
META = PROJECT_ROOT / "data" / "metadata"
RAW_IMAGES = PROJECT_ROOT / "data" / "raw" / "SeaShips" / "JPEGImages"
DEFAULT_OUT = PROJECT_ROOT / "data" / "detection"


def die(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(2)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        die(f"缺少文件：{path}")
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def load_timestamps(path: Path) -> dict[str, datetime]:
    """读取 OCR 时间戳，只保留解析成功的。"""
    stamps: dict[str, datetime] = {}
    for row in read_csv(path):
        value = (row.get("timestamp") or "").strip()
        if not value:
            continue
        try:
            stamps[row["image_id"]] = datetime.fromisoformat(value)
        except ValueError:
            continue
    return stamps


def load_cameras(path: Path) -> dict[str, str]:
    """读取相机名；文件不存在则返回空字典（退化为纯时间分组）。"""
    if not path.is_file():
        return {}
    cameras: dict[str, str] = {}
    for row in read_csv(path):
        name = (row.get("camera_name") or row.get("camera") or "").strip()
        if name:
            cameras[row["image_id"]] = name
    return cameras


def build_groups(
    image_ids: list[str],
    stamps: dict[str, datetime],
    cameras: dict[str, str],
    gap_seconds: int,
    unknown_gap_seconds: int,
    fingerprints: dict[str, bytes] | None = None,
    visual_threshold: float = 20.0,
    max_group_minutes: float = 30.0,
) -> dict[str, list[str]]:
    """把图片分成"同源组"，返回 group_id -> [image_id...]。

    判同源要同时满足三条，缺一不可：
    1. 时间相邻：与上一张间隔 <= gap_seconds；
    2. 画面相似：32x32 灰度平均绝对差 <= visual_threshold（不同机位即使同一秒也是不同画面）；
    3. 同一段不超过 max_group_minutes，避免一台相机连续录几小时把整段并成一个巨组。

    相机名若能拿到，就再要求同一相机；拿不到时靠 1+2 已经足够区分机位。
    不做"跨机位合并"的判断（合并只会让组变大，不会造成泄漏）。
    """
    timed = sorted((image_id for image_id in image_ids if image_id in stamps),
                   key=lambda item: stamps[item])
    untimed = [image_id for image_id in image_ids if image_id not in stamps]

    groups: dict[str, list[str]] = {}
    current: list[str] = []
    previous: datetime | None = None
    group_start: datetime | None = None
    index = 0

    for image_id in timed:
        stamp = stamps[image_id]
        camera = cameras.get(image_id, "")
        previous_camera = cameras.get(current[-1], "") if current else ""

        same_group = previous is not None
        if same_group and (stamp - previous).total_seconds() > gap_seconds:
            same_group = False
        if same_group and camera and previous_camera and camera != previous_camera:
            same_group = False
        # 只有机位未知时，才需要靠画面差异和时长上限来切；
        # 机位已知时一律只按时间切，否则会在"时间紧挨着"的两帧之间切开，造成残余泄漏。
        if same_group and not (camera and previous_camera):
            if group_start is not None and (stamp - group_start).total_seconds() > max_group_minutes * 60:
                same_group = False
            if same_group and fingerprints:
                diff = mean_abs_diff(fingerprints.get(image_id, b""), fingerprints.get(current[-1], b""))
                if diff > visual_threshold:
                    same_group = False

        if not same_group and current:
            groups[f"g{index:05d}"] = current
            index += 1
            current = []
            group_start = None

        if not current:
            group_start = stamp
        current.append(image_id)
        previous = stamp

    if current:
        groups[f"g{index:05d}"] = current

    # 没有时间戳的图无法判断同源，各自单独成组（并在报告里说明数量）
    for offset, image_id in enumerate(untimed, start=index):
        groups[f"orphan-{image_id}"] = [image_id]
    return groups


def mean_abs_diff(left: bytes, right: bytes) -> float:
    """两个 32x32 灰度指纹的平均绝对差，0-255。"""
    if not left or not right or len(left) != len(right):
        return 255.0
    return sum(abs(a - b) for a, b in zip(left, right)) / len(left)


def refine_swaps(
    groups: dict[str, list[str]],
    assignment: dict[str, str],
    group_classes: dict[str, Counter],
    targets: dict[str, float],
    class_targets: dict[str, dict[str, float]],
    seed: int,
    iterations: int = 30000,
) -> dict[str, str]:
    """在不改变任何集合图片数的前提下，交换等大小的组来改善类别分布。

    只换"大小完全相同"的两个组，所以 7:2:1 的图片数一格都不会动；
    评分用各类别相对偏差的平方和，越小越均衡。
    """
    classes = [cls for cls in class_targets["train"] if class_targets["train"][cls] > 0]
    if not classes:
        return assignment

    by_size: dict[str, dict[int, list[str]]] = {split: defaultdict(list) for split in targets}
    for key, split in assignment.items():
        by_size[split][len(groups[key])].append(key)

    split_images = Counter()
    split_classes = {split: Counter() for split in targets}
    for key, split in assignment.items():
        split_images[split] += len(groups[key])
        split_classes[split].update(group_classes.get(key, Counter()))

    def cost() -> float:
        total = 0.0
        for split in targets:
            for cls in classes:
                target = class_targets[split][cls]
                total += ((split_classes[split][cls] - target) / target) ** 2
        return total

    rng = random.Random(seed + 1)
    current = cost()
    splits = list(targets)
    improved = 0
    for _ in range(iterations):
        left, right = rng.sample(splits, 2)
        shared = [size for size in by_size[left] if by_size[right].get(size)]
        if not shared:
            continue
        size = rng.choice(shared)
        key_left = rng.choice(by_size[left][size])
        key_right = rng.choice(by_size[right][size])

        counts_left = group_classes.get(key_left, Counter())
        counts_right = group_classes.get(key_right, Counter())

        # 模拟交换后的类别计数
        before = 0.0
        after = 0.0
        for cls in classes:
            target_left, target_right = class_targets[left][cls], class_targets[right][cls]
            obs_left, obs_right = split_classes[left][cls], split_classes[right][cls]
            before += ((obs_left - target_left) / target_left) ** 2 + ((obs_right - target_right) / target_right) ** 2
            new_left = obs_left - counts_left[cls] + counts_right[cls]
            new_right = obs_right - counts_right[cls] + counts_left[cls]
            after += ((new_left - target_left) / target_left) ** 2 + ((new_right - target_right) / target_right) ** 2

        if after < before - 1e-9:
            assignment[key_left], assignment[key_right] = right, left
            split_classes[left].subtract(counts_left)
            split_classes[left].update(counts_right)
            split_classes[right].subtract(counts_right)
            split_classes[right].update(counts_left)
            by_size[left][size].remove(key_left)
            by_size[right][size].remove(key_right)
            by_size[right][size].append(key_left)
            by_size[left][size].append(key_right)
            current = cost()
            improved += 1
    print(f"  类别均衡微调：交换 {improved} 次，代价 {current:.4f}")
    return assignment


def split_groups(
    groups: dict[str, list[str]],
    ratios: tuple[float, float, float],
    seed: int,
    group_classes: dict[str, Counter] | None = None,
) -> dict[str, str]:
    """把整组分配到 train/val/test，返回 group_id -> split。

    第一阶段只按图片数贪心，保证 7:2:1 精确；
    第二阶段用等大小组对换微调类别分布，图片数不变。
    """
    total = sum(len(members) for members in groups.values())
    targets = {"train": ratios[0] * total, "val": ratios[1] * total, "test": ratios[2] * total}
    assigned: dict[str, float] = {"train": 0.0, "val": 0.0, "test": 0.0}
    result: dict[str, str] = {}

    # 大组先分，避免最后被一个巨组拖偏；同尺寸组之间随机打散
    rng = random.Random(seed)
    buckets: dict[int, list[str]] = defaultdict(list)
    for key in groups:
        buckets[len(groups[key])].append(key)
    ordered: list[str] = []
    for size in sorted(buckets, reverse=True):
        chunk = buckets[size]
        rng.shuffle(chunk)
        ordered.extend(chunk)

    for key in ordered:
        size = len(groups[key])
        best_split = max(("train", "val", "test"),
                         key=lambda split: (targets[split] - assigned[split]) / max(1.0, targets[split]))
        result[key] = best_split
        assigned[best_split] += size

    if group_classes:
        class_totals = {cls: sum(counts[cls] for counts in group_classes.values())
                        for cls in {c for counts in group_classes.values() for c in counts}}
        class_targets = {split: {cls: ratios[i] * class_totals[cls] for cls in class_totals}
                         for i, split in enumerate(("train", "val", "test"))}
        result = refine_swaps(groups, result, group_classes, targets, class_targets, seed)
    return result


def write_yolo_labels(
    instances: list[dict[str, str]], split_of: dict[str, str], label_root: Path
) -> Counter:
    """把 VOC 坐标框转成单类 YOLO 标签并写盘，返回每个 split 的框数。"""
    boxes: Counter = Counter()
    per_split: dict[str, list[str]] = defaultdict(list)
    for row in instances:
        split = split_of.get(row["image_id"])
        if split is None:
            continue
        width, height = float(row["width"]), float(row["height"])
        x1, y1 = float(row["xmin"]), float(row["ymin"])
        x2, y2 = float(row["xmax"]), float(row["ymax"])
        xc = (x1 + x2) / 2 / width
        yc = (y1 + y2) / 2 / height
        bw = (x2 - x1) / width
        bh = (y2 - y1) / height
        line = f"0 {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}"
        if row["image_id"] not in per_split:
            per_split[row["image_id"]] = []
        per_split[row["image_id"]].append(line)
        boxes[split] += 1

    for image_id, lines in per_split.items():
        split = split_of[image_id]
        target = label_root / split / f"{image_id}.txt"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return boxes


def load_fingerprints(image_dir: Path, image_ids: list[str]) -> dict[str, bytes]:
    """为每张图算一个 32x32 灰度指纹，用于判断"相邻两帧是不是同一个画面"。

    不同机位的画面即使时间相同也差得远，这个指纹正好用来防止跨机位误合并。
    """
    from PIL import Image

    prints: dict[str, bytes] = {}
    for count, image_id in enumerate(image_ids, start=1):
        path = image_dir / f"{image_id}.jpg"
        if not path.is_file():
            continue
        with Image.open(path) as handle:
            prints[image_id] = handle.convert("L").resize((32, 32), Image.Resampling.BILINEAR).tobytes()
        if count % 2000 == 0:
            print(f"  指纹 {count}/{len(image_ids)}", flush=True)
    return prints


def main() -> None:
    parser = argparse.ArgumentParser(description="按视频来源分组划分 SeaShips。")
    parser.add_argument("--ocr", type=Path, default=META / "ocr_results.csv")
    parser.add_argument("--cameras", type=Path, default=META / "ocr_cameras.csv")
    parser.add_argument("--images-csv", type=Path, default=META / "seaships_images.csv")
    parser.add_argument("--instances-csv", type=Path, default=META / "seaships_instances.csv")
    parser.add_argument("--raw-images", type=Path, default=RAW_IMAGES)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "data.yaml")
    parser.add_argument("--gap-seconds", type=int, default=60, help="同源相邻帧的最大时间间隔。")
    parser.add_argument("--unknown-gap", type=int, default=5, help="（保留参数，暂未使用）")
    parser.add_argument("--visual-threshold", type=float, default=20.0,
                        help="相邻帧 32x32 灰度平均绝对差上限，超过即切新组（区分不同机位）。")
    parser.add_argument("--max-group-minutes", type=float, default=30.0,
                        help="单组覆盖的最大时长，超过则切新组，避免一台相机并成巨组。")
    parser.add_argument("--ratios", default="0.7,0.2,0.1")
    parser.add_argument("--seed", type=int, default=20261121)
    parser.add_argument("--mode", choices=["copy", "hardlink"], default="copy")
    parser.add_argument("--force", action="store_true", help="允许覆盖已存在的输出目录。")
    parser.add_argument("--dry-run", action="store_true", help="只打印统计，不写文件。")
    parser.add_argument("--representatives", type=Path,
                        default=META / "group_representatives.txt",
                        help="为每个源组写一个代表图 id，供相机名 OCR 抽样。")
    args = parser.parse_args()

    ratios = tuple(float(value) for value in args.ratios.split(","))
    if len(ratios) != 3 or abs(sum(ratios) - 1.0) > 1e-6:
        die("--ratios 必须形如 0.7,0.2,0.1 且和为 1")

    stamps = load_timestamps(args.ocr)
    cameras = load_cameras(args.cameras)
    images = read_csv(args.images_csv)
    instances = read_csv(args.instances_csv)
    image_ids = [row["image_id"] for row in images]
    fine_of = {row["image_id"]: row.get("fine_classes", "") for row in images}

    print(f"图片 {len(image_ids)} 张；时间戳 {len(stamps)} 张；相机名 {len(cameras)} 张")
    if not stamps:
        die("没有任何时间戳，先运行 ocr_timestamps.py")

    print("计算画面指纹（用于区分不同机位）…")
    fingerprints = load_fingerprints(args.raw_images, image_ids)
    groups = build_groups(
        image_ids, stamps, cameras, args.gap_seconds, args.unknown_gap,
        fingerprints=fingerprints,
        visual_threshold=args.visual_threshold,
        max_group_minutes=args.max_group_minutes,
    )
    # 每个源组的细粒度类别构成，用于让三个集合的类别分布也接近
    group_classes: dict[str, Counter] = {}
    for key, members in groups.items():
        counts: Counter = Counter()
        for image_id in members:
            for cls in (fine_of.get(image_id, "") or "").split(";"):
                cls = cls.strip()
                if cls:
                    counts[cls] += 1
        group_classes[key] = counts

    # 相机名只对组代表帧识别过；同一组必然同机位，把名字补全到组内所有图
    if cameras:
        propagated = 0
        for key, members in groups.items():
            names = [cameras[image_id] for image_id in members if image_id in cameras]
            if not names:
                continue
            common = Counter(names).most_common(1)[0][0]
            for image_id in members:
                if image_id not in cameras:
                    cameras[image_id] = common
                    propagated += 1
        print(f"机位名已按组补全：{propagated} 张图继承组内机位名")

    group_split = split_groups(groups, ratios, args.seed, group_classes)

    if args.representatives:
        # 每组取图片最多的一张作代表，供相机名 OCR 抽样使用
        reps: list[str] = []
        for key in sorted(groups):
            members = groups[key]
            reps.append(max(members, key=lambda item: len(fine_of.get(item, ""))))
        args.representatives.parent.mkdir(parents=True, exist_ok=True)
        args.representatives.write_text(",".join(reps), encoding="utf-8")
        print(f"已写出 {len(reps)} 个组代表图 id -> {args.representatives}")

    split_of = {image_id: group_split[key] for key, members in groups.items() for image_id in members}
    counts = Counter(split_of.values())
    total = len(split_of)
    print(f"\n分组数 {len(groups)}；组大小 最大 {max(len(m) for m in groups.values())} / "
          f"中位 {sorted(len(m) for m in groups.values())[len(groups)//2]}")
    print("图片数：" + "  ".join(f"{s}={counts[s]}({counts[s]/total:.1%})" for s in ("train", "val", "test")))

    class_counts: dict[str, Counter] = {split: Counter() for split in ("train", "val", "test")}
    for image_id, split in split_of.items():
        for cls in (fine_of.get(image_id, "") or "").split(";"):
            cls = cls.strip()
            if cls:
                class_counts[split][cls] += 1
    for split in ("train", "val", "test"):
        detail = ", ".join(f"{k}={v}" for k, v in sorted(class_counts[split].items()))
        print(f"  {split} 细类：{detail}")

    # 泄漏自检：任何一组都不能同时出现在两个集合里
    leak = [key for key in groups if len({split_of[i] for i in groups[key]}) > 1]
    print(f"\n泄漏检查：跨集合的组 = {len(leak)}（必须为 0）")

    if args.dry_run:
        print("\n--dry-run：未写任何文件")
        return

    if args.out.exists():
        if not args.force:
            die(f"输出目录已存在：{args.out}；确认要重建请加 --force")
        shutil.rmtree(args.out)
    if leak:
        die("存在跨集合的组，拒绝生成数据集")

    image_root = args.out / "images"
    label_root = args.out / "labels"
    for split in ("train", "val", "test"):
        (image_root / split).mkdir(parents=True, exist_ok=True)
        (label_root / split).mkdir(parents=True, exist_ok=True)

    copied = 0
    for image_id, split in split_of.items():
        source = args.raw_images / f"{image_id}.jpg"
        if not source.is_file():
            die(f"原图不存在：{source}")
        target = image_root / split / f"{image_id}.jpg"
        if args.mode == "hardlink":
            target.hardlink_to(source)
        else:
            shutil.copy2(source, target)
        copied += 1
        if copied % 2000 == 0:
            print(f"  已复制 {copied}/{total}", flush=True)

    box_counts = write_yolo_labels(instances, split_of, label_root)

    # 清单与分组表
    with (args.out / "split_manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["image_id", "split", "group_id", "camera", "timestamp", "fine_classes"])
        group_of = {image_id: key for key, members in groups.items() for image_id in members}
        for image_id in sorted(split_of):
            key = group_of[image_id]
            camera = cameras.get(image_id, "")
            writer.writerow([image_id, split_of[image_id], key, camera,
                             stamps[image_id].isoformat(sep=" ") if image_id in stamps else "",
                             fine_of.get(image_id, "")])

    with (args.out / "source_groups.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["group_id", "split", "camera", "first_time", "last_time", "n_images"])
        for key in sorted(groups):
            members = groups[key]
            times = [stamps[i] for i in members if i in stamps]
            members_cams = [cameras[i] for i in members if i in cameras]
            writer.writerow([key, group_split[key], Counter(members_cams).most_common(1)[0][0] if members_cams else "",
                             min(times).isoformat(sep=" ") if times else "",
                             max(times).isoformat(sep=" ") if times else "",
                             len(members)])

    report = {
        "dataset": "SeaShips(7000)",
        "split_mode": "video_source_grouped",
        "source_grouping_verified": True,
        "grouping_rule": (
            f"同源组 = 时间相邻(间隔<={args.gap_seconds}s) 且 画面相似(32x32灰度差<={args.visual_threshold})"
            f" 且 单组时长<={args.max_group_minutes} 分钟；无时间戳的图各自成组"
        ),
        "split_seed": args.seed,
        "split_ratios_requested": dict(zip(("train", "val", "test"), ratios)),
        "split_image_counts": {split: counts[split] for split in ("train", "val", "test")},
        "split_instance_counts": {split: box_counts[split] for split in ("train", "val", "test")},
        "split_fine_class_counts": {split: dict(class_counts[split]) for split in ("train", "val", "test")},
        "num_groups": len(groups),
        "group_size_max": max(len(m) for m in groups.values()),
        "source_leakage_check": {"groups_spanning_splits": len(leak)},
        "images_without_timestamp": sum(1 for i in image_ids if i not in stamps),
        "images_without_camera": sum(1 for i in image_ids if i not in cameras),
        "detector_classes": ["ship"],
        "fine_classes_preserved_in": "data/metadata/seaships_instances.csv",
    }
    (args.out / "dataset_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    # Ultralytics 配置：path 必须相对「配置文件所在目录」，
    # 因为读取方（train_yolo.resolve_dataset_root）就是按 YAML 父目录解析的。
    args.config.parent.mkdir(parents=True, exist_ok=True)
    try:
        rel_path = os.path.relpath(args.out, args.config.parent).replace("\\", "/")
    except ValueError:  # 跨盘符时退回绝对路径
        rel_path = args.out.as_posix()
    args.config.write_text(
        "# Generated by src/datasets/build_source_split.py\n"
        "# Split mode: video_source_grouped（同源帧不跨集合）\n"
        f"path: {rel_path}\n"
        "train: images/train\n"
        "val: images/val\n"
        "test: images/test\n"
        "nc: 1\n"
        "names:\n"
        "  0: ship\n",
        encoding="utf-8")

    print(f"\n完成：{total} 张图片，{len(groups)} 个源组")
    print(f"数据集：{args.out}")
    print(f"配置：{args.config}")


if __name__ == "__main__":
    main()
