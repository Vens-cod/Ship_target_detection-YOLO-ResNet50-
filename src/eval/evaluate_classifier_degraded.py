#!/usr/bin/env python3
"""测量分类器在退化图上的表现（只测不训）。

为什么做这一步
--------------
系统是级联的：退化图上 YOLO 框住之后，裁出来的图也是退化的，再送 ResNet50。
而 ResNet50 只在干净白昼裁剪图上训练过，所以它在夜间/雾/雨下会掉多少，必须先量出来，
才能决定"要不要为分类器也做退化增强"。

口径
----
- 裁剪框用**标注框**（不含外扩），与 `evaluate_cascade.py` 里 0.9156 的口径一致；
- 分类器：`weights/resnet50_best.pth`（18 轮版本），letterbox 224；
- 指标：Accuracy 与 Macro-F1，逐组对比干净测试集。

产出
----
    outputs/eval/classifier_degraded/<时间戳>/
    ├─ classifier_results.csv
    ├─ classifier_summary.json
    └─ classifier_table.md
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.resnet50_classifier import (  # noqa: E402
    CLASS_NAMES,
    CLASS_NAMES_CN,
    load_classifier,
    predict_proba,
)

META = PROJECT_ROOT / "data" / "metadata"
DIFFICULT_ROOT = PROJECT_ROOT / "data" / "difficult"

GT_TO_SLUG = {
    "ore carrier": "ore_carrier",
    "bulk cargo carrier": "bulk_cargo_carrier",
    "general cargo ship": "general_cargo_ship",
    "container ship": "container_ship",
    "fishing boat": "fishing_boat",
    "passenger ship": "passenger_ship",
}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def collect_gt() -> dict[str, list[tuple[tuple[int, int, int, int], str]]]:
    """返回 image_id -> [((x1,y1,x2,y2), 类别 slug)]，只取 test 划分。"""
    split_of = {row["image_id"]: row["split"] for row in read_csv(PROJECT_ROOT / "data" / "detection" / "split_manifest.csv")}
    gt: dict[str, list[tuple[tuple[int, int, int, int], str]]] = defaultdict(list)
    for row in read_csv(META / "seaships_instances.csv"):
        if split_of.get(row["image_id"]) != "test":
            continue
        slug = GT_TO_SLUG.get(row["fine_class"].strip())
        if slug is None:
            continue
        box = (int(float(row["xmin"])), int(float(row["ymin"])),
               int(float(row["xmax"])), int(float(row["ymax"])))
        gt[row["image_id"]].append((box, slug))
    return gt


def evaluate_folder(image_dir: Path, gt, model, device, batch_size: int = 32) -> tuple[float, float, Counter]:
    """对某个目录下的图，按标注框裁剪并分类，返回 (accuracy, macro_f1, 混淆)。"""
    from sklearn.metrics import f1_score

    y_true: list[str] = []
    y_pred: list[str] = []
    buffer: list[Image.Image] = []
    pending: list[str] = []

    def flush() -> None:
        if not buffer:
            return
        probs = predict_proba(model, buffer, device=device)
        for prob, truth in zip(probs, pending):
            y_pred.append(CLASS_NAMES[int(prob.argmax())])
            y_true.append(truth)
        buffer.clear()
        pending.clear()

    for path in sorted(image_dir.glob("*.jpg")):
        boxes = gt.get(path.stem)
        if not boxes:
            continue
        with Image.open(path) as handle:
            image = np.array(handle.convert("RGB"))
        height, width = image.shape[:2]
        for (x1, y1, x2, y2), truth in boxes:
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width, x2), min(height, y2)
            if x2 <= x1 or y2 <= y1:
                continue
            buffer.append(Image.fromarray(image[y1:y2, x1:x2]))
            pending.append(truth)
            if len(buffer) >= batch_size:
                flush()
    flush()

    total = max(1, len(y_true))
    accuracy = sum(1 for t, p in zip(y_true, y_pred) if t == p) / total
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", labels=list(CLASS_NAMES), zero_division=0))
    confusion = Counter(zip(y_true, y_pred))
    return accuracy, macro_f1, confusion


def main() -> None:
    parser = argparse.ArgumentParser(description="分类器在退化图上的表现（只测不训）。")
    parser.add_argument("--weights", type=Path,
                        default=PROJECT_ROOT / "outputs" / "resnet" / "resnet50_v1" / "weights" / "best.pth")
    parser.add_argument("--root", type=Path, default=DIFFICULT_ROOT)
    parser.add_argument("--device", default="0")
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--limit-groups", type=int, default=None)
    args = parser.parse_args()

    import torch

    if not args.weights.is_file():
        sys.exit(f"权重不存在：{args.weights}")
    device = f"cuda:{args.device}" if torch.cuda.is_available() else "cpu"
    model = load_classifier(args.weights, device=device, num_classes=len(CLASS_NAMES))
    gt = collect_gt()
    print(f"测试集标注框：{sum(len(v) for v in gt.values())} 个，来自 {len(gt)} 张图")

    groups = ["clean"] + sorted(p.name for p in args.root.iterdir()
                                if p.is_dir() and (p / "images").is_dir())
    if args.limit_groups:
        groups = groups[: 1 + args.limit_groups]

    rows: list[dict[str, object]] = []
    clean_acc = None
    for group in groups:
        if group == "clean":
            image_dir = PROJECT_ROOT / "data" / "detection" / "images" / "test"
        else:
            image_dir = args.root / group / "images"
        accuracy, macro_f1, _ = evaluate_folder(image_dir, gt, model, device, args.batch)
        if group == "clean":
            clean_acc = accuracy
        rows.append({
            "group": group,
            "accuracy": round(accuracy, 4),
            "macro_f1": round(macro_f1, 4),
            "delta_accuracy": 0.0 if clean_acc is None else round(accuracy - clean_acc, 4),
        })
        print(f"{group:22s} acc={accuracy:.4f}  macroF1={macro_f1:.4f}"
              + ("" if clean_acc is None else f"  (Δacc {accuracy-clean_acc:+.4f})"))

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = PROJECT_ROOT / "outputs" / "eval" / "classifier_degraded" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)

    with (out_dir / "classifier_results.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    (out_dir / "classifier_summary.json").write_text(
        json.dumps({"created_at": stamp, "weights": str(args.weights), "rows": rows},
                   ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    lines = ["| 组 | Accuracy | ΔAcc | Macro-F1 |", "| --- | ---: | ---: | ---: |"]
    for row in rows:
        lines.append(f"| {row['group']} | {row['accuracy']:.4f} | {row['delta_accuracy']:+.4f} | {row['macro_f1']:.4f} |")
    (out_dir / "classifier_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\n结果：{out_dir / 'classifier_results.csv'}")


if __name__ == "__main__":
    main()
