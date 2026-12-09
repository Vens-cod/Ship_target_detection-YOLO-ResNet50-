#!/usr/bin/env python3
"""独立校验数据集划分：图片/标签配对、YOLO 格式、源组是否跨集合、近重复帧比例。

与生成脚本分开写，故意不复用它的代码——两套实现互相印证，才敢写进论文。

用法：
    python src/datasets/check_split.py --dataset data/detection
    # 与旧的图片级划分对比，量化泄漏改善
    python src/datasets/check_split.py --dataset data/detection
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
LINE_RE = re.compile(r"^0 (0(?:\.\d+)?|1(?:\.0+)?) (0(?:\.\d+)?|1(?:\.0+)?) (0(?:\.\d+)?|1(?:\.0+)?) (0(?:\.\d+)?|1(?:\.0+)?)$")


def temporal_leakage(manifest: Path, gap_seconds: int = 60) -> dict[str, object]:
    """按"同一机位 + 时间接近"判定泄漏——这才是"同源帧跨集合"的正确定义。

    画面相似度(32x32灰度)会把"同一台固定机位在不同时段拍的同类画面"也判成近重复，
    从而高估泄漏；时间才是区分"同一段视频"和"同一台相机的不同时段"的关键。

    返回：每个集合对(训练-测试/训练-验证/验证-测试)中，有多少比例的图能在对方集合里
    找到同机位、时间差 <= gap 的帧。
    """
    from bisect import bisect_left
    from datetime import datetime

    if not manifest.is_file():
        return {}
    rows = list(csv.DictReader(manifest.open(encoding="utf-8")))
    by_split_camera: dict[tuple[str, str], list[datetime]] = defaultdict(list)
    for row in rows:
        stamp = (row.get("timestamp") or "").strip()
        if not stamp:
            continue
        camera = (row.get("camera") or "unknown").strip() or "unknown"
        by_split_camera[(row["split"], camera)].append(datetime.fromisoformat(stamp))
    for values in by_split_camera.values():
        values.sort()

    def nearest_gap(stamp: datetime, candidates: list[datetime]) -> float:
        if not candidates:
            return 1e9
        index = bisect_left(candidates, stamp)
        best = 1e9
        for probe in (index - 1, index):
            if 0 <= probe < len(candidates):
                best = min(best, abs((candidates[probe] - stamp).total_seconds()))
        return best

    result: dict[str, object] = {}
    pairs = (("test", "train"), ("val", "train"), ("test", "val"))
    for left, right in pairs:
        left_rows = [row for row in rows if row["split"] == left and (row.get("timestamp") or "").strip()]
        if not left_rows:
            continue
        gaps: list[float] = []
        for row in left_rows:
            camera = (row.get("camera") or "unknown").strip() or "unknown"
            stamp = datetime.fromisoformat(row["timestamp"])
            gaps.append(nearest_gap(stamp, by_split_camera.get((right, camera), [])))
        gaps.sort()
        total = len(gaps)
        result[f"{left}_vs_{right}"] = {
            "images": total,
            "nearest_seconds_median": gaps[total // 2],
            f"within_{gap_seconds}s_ratio": round(sum(1 for g in gaps if g <= gap_seconds) / total, 4),
            "within_10s_ratio": round(sum(1 for g in gaps if g <= 10) / total, 4),
            "within_300s_ratio": round(sum(1 for g in gaps if g <= 300) / total, 4),
        }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="独立校验 YOLO 数据集划分。")
    parser.add_argument("--dataset", type=Path, default=PROJECT_ROOT / "data" / "detection")
    args = parser.parse_args()

    dataset = args.dataset
    if not dataset.is_dir():
        raise SystemExit(f"数据集不存在：{dataset}")

    problems: list[str] = []
    summary: dict[str, object] = {}

    for split in ("train", "val", "test"):
        images = sorted((dataset / "images" / split).glob("*.jpg"))
        labels = sorted((dataset / "labels" / split).glob("*.txt"))
        image_ids = {p.stem for p in images}
        label_ids = {p.stem for p in labels}
        missing = image_ids - label_ids
        orphan = label_ids - image_ids
        if missing:
            problems.append(f"{split}: {len(missing)} 张图缺标签")
        if orphan:
            problems.append(f"{split}: {len(orphan)} 个标签无对应图")

        bad_lines = 0
        boxes = 0
        for path in labels:
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                boxes += 1
                if not LINE_RE.match(line):
                    bad_lines += 1
        if bad_lines:
            problems.append(f"{split}: {bad_lines} 行标签格式非法")
        summary[split] = {"images": len(images), "labels": len(labels), "boxes": boxes}
        print(f"{split:5s} 图={len(images):5d} 标签={len(labels):5d} 框={boxes:5d} 格式错误={bad_lines}")

    # 源组是否跨集合（用清单独立重算，不看生成脚本的报告）
    manifest = dataset / "split_manifest.csv"
    groups: dict[str, set[str]] = defaultdict(set)
    if manifest.is_file():
        with manifest.open(encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                groups[row["group_id"]].add(row["split"])
        spanning = {key: splits for key, splits in groups.items() if len(splits) > 1}
        print(f"\n源组数={len(groups)}  跨集合的组={len(spanning)}")
        if spanning:
            problems.append(f"{len(spanning)} 个源组跨集合（泄漏）")
            for key in list(spanning)[:5]:
                print("   泄漏组：", key, sorted(spanning[key]))
        summary["groups"] = len(groups)
        summary["groups_spanning_splits"] = len(spanning)

    counts = Counter(summary[split]["images"] for split in ("train", "val", "test"))
    total = sum(summary[split]["images"] for split in ("train", "val", "test"))
    print("比例：" + "  ".join(
        f"{split}={summary[split]['images']/total:.1%}" for split in ("train", "val", "test")))

    print("\n时间泄漏检测（同机位、跨集合的最小时间差）…")
    temporal = temporal_leakage(manifest)
    for pair, value in temporal.items():
        print(f"   {pair}: " + ", ".join(f"{k}={v}" for k, v in value.items()))
    summary["temporal_leakage"] = temporal

    print("\n" + ("校验通过：未发现问题" if not problems else "发现问题：\n  - " + "\n  - ".join(problems)))
    (dataset / "validation_report.json").write_text(
        json.dumps({"summary": summary, "problems": problems}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(f"报告：{dataset / 'validation_report.json'}")


if __name__ == "__main__":
    main()
