#!/usr/bin/env python3
"""级联系统评估：YOLO 定位 + ResNet50 细分，一次测出三个层次的表现。

为什么不能直接拿分类器的 0.9263
------------------------------
分类器的训练/测试样本是用**标注框**裁出来的，而系统实际用的是 **YOLO 预测框**。
预测框会偏、会大、会小，裁剪图和训练分布有差异（域偏移）。
本脚本把两件事同时测出来，差距一目了然：

1. GT 裁剪：用标注框裁剪后分类 —— 分类器的"天花板"；
2. 预测框裁剪：用 YOLO 的框裁剪后分类 —— 系统真实表现；
3. 端到端：一条船既被框住、又被认对，才算对。

输出
----
    outputs/eval/cascade/<时间戳>/cascade_report.json
    outputs/eval/cascade/<时间戳>/per_class.csv
    outputs/eval/cascade/<时间戳>/confusion.csv

用法
----
    python src/eval/evaluate_cascade.py
    python src/eval/evaluate_cascade.py --limit 100    # 快速抽查
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from PIL import Image  # noqa: E402

from src.inference.pipeline import UNKNOWN_CONF, CascadePipeline  # noqa: E402
from src.models.resnet50_classifier import CLASS_NAMES, CLASS_NAMES_CN, predict_proba  # noqa: E402

META = PROJECT_ROOT / "data" / "metadata"
# 默认评估"部署权重"（weights/ 下的两个文件）——这才是系统真实使用的模型。
# 要复现早期的基线数字，显式传：
#   --yolo   outputs/yolo/yolo11n_baseline/weights/best.pt
#   --resnet outputs/resnet/resnet50_v1/weights/best.pth
# （踩过的坑：默认值曾分别指向基线与旧 run 目录，换权重后重跑却得到一模一样的数字。）
DEFAULT_YOLO = PROJECT_ROOT / "weights" / "best.pt"
DEFAULT_RESNET = PROJECT_ROOT / "weights" / "resnet50_best.pth"

# 标注 CSV 里是 "ore carrier"（带空格），模型类别是 "ore_carrier"（下划线），必须转换，
# 否则任何比较都会判错——这个坑踩过一次，留在这里提醒。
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


def box_iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser(description="级联系统端到端评估。")
    parser.add_argument("--yolo", type=Path, default=DEFAULT_YOLO)
    parser.add_argument("--resnet", type=Path, default=DEFAULT_RESNET)
    parser.add_argument("--split", default="test")
    parser.add_argument("--conf", type=float, default=0.25)
    parser.add_argument("--iou", type=float, default=0.45)
    parser.add_argument("--cls-conf", type=float, default=0.50)
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--images-dir", type=Path, default=None,
                        help="从指定目录读图（如 data/difficult/fog_heavy/images），"
                             "标注仍用同一批 image_id 的 CSV，用于困难集上的端到端评估")
    parser.add_argument("--tag", default=None, help="结果目录标签，例如 fog_heavy")
    args = parser.parse_args()

    instances = read_csv(META / "seaships_instances.csv")
    split_of = {row["image_id"]: row["split"] for row in read_csv(PROJECT_ROOT / "data" / "detection" / "split_manifest.csv")}

    gt_by_image: dict[str, list[dict]] = defaultdict(list)
    for row in instances:
        if split_of.get(row["image_id"]) != args.split:
            continue
        gt_by_image[row["image_id"]].append(row)

    image_ids = sorted(gt_by_image)
    if args.limit:
        image_ids = image_ids[: args.limit]
    print(f"评估 {len(image_ids)} 张图，{sum(len(v) for v in gt_by_image.values())} 个标注框")

    pipeline = CascadePipeline(yolo_weights=args.yolo, resnet_weights=args.resnet)
    print(f"后端：{pipeline.backend}")

    stats = Counter()
    per_class_gt_crop = Counter()      # 用标注框裁剪时，分类正确的数量
    per_class_pred_crop = Counter()    # 用预测框裁剪时，分类正确的数量
    per_class_total = Counter()
    confusion: dict[str, Counter] = defaultdict(Counter)   # 预测框路径下的混淆
    unlocalized: Counter = Counter()                       # 每个类别里"压根没框住"的数量
    inference_ms: list[float] = []
    started = time.perf_counter()

    for count, image_id in enumerate(image_ids, start=1):
        image_path = (args.images_dir / f"{image_id}.jpg") if args.images_dir else (
            PROJECT_ROOT / "data" / "raw" / "SeaShips" / "JPEGImages" / f"{image_id}.jpg")
        with Image.open(image_path) as handle:
            image = np.array(handle.convert("RGB"))
        height, width = image.shape[:2]

        result = pipeline.predict(image, det_conf=args.conf, iou_thres=args.iou, cls_conf=args.cls_conf)
        inference_ms.append(result.elapsed_ms)
        preds = result.detections

        gts = gt_by_image[image_id]
        gt_boxes = [[float(g["xmin"]), float(g["ymin"]), float(g["xmax"]), float(g["ymax"])] for g in gts]
        gt_classes = [GT_TO_SLUG.get(g["fine_class"].strip(), g["fine_class"].strip()) for g in gts]

        # ── 1. 用标注框裁剪分类：分类器天花板 ──
        gt_crops = []
        for box in gt_boxes:
            x1, y1, x2, y2 = (int(round(v)) for v in box)
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(width, x2), min(height, y2)
            if x2 > x1 and y2 > y1:
                gt_crops.append(Image.fromarray(image[y1:y2, x1:x2]))
            else:
                gt_crops.append(None)
        probs = predict_proba(pipeline.resnet, [c for c in gt_crops if c is not None], device=pipeline.device)
        gt_pred_labels: list[str | None] = []
        cursor = 0
        for crop in gt_crops:
            if crop is None:
                gt_pred_labels.append(None)
                continue
            prob = probs[cursor]
            cursor += 1
            gt_pred_labels.append(CLASS_NAMES[int(prob.argmax())])

        # ── 2. 预测框与标注框匹配 ──
        pred_boxes = [[float(v) for v in det.box] for det in preds]
        used_pred = [False] * len(pred_boxes)
        match_of_gt: list[int] = [-1] * len(gts)
        for gi, gt in enumerate(gt_boxes):
            best_idx, best_iou = -1, args.match_iou
            for pi, pred in enumerate(pred_boxes):
                if used_pred[pi]:
                    continue
                value = box_iou(gt, pred)
                if value >= best_iou:
                    best_idx, best_iou = pi, value
            if best_idx >= 0:
                used_pred[best_idx] = True
                match_of_gt[gi] = best_idx

        stats["gt_total"] += len(gts)
        stats["tp"] += sum(1 for idx in match_of_gt if idx >= 0)
        stats["fn"] += sum(1 for idx in match_of_gt if idx < 0)
        stats["fp"] += sum(1 for flag in used_pred if not flag)

        # ── 3. 逐条船统计分类是否正确 ──
        for gi, gt_cls in enumerate(gt_classes):
            per_class_total[gt_cls] += 1
            gt_label = gt_pred_labels[gi]
            if gt_label == gt_cls:
                per_class_gt_crop[gt_cls] += 1

            pred_index = match_of_gt[gi]
            if pred_index < 0:
                stats["localized_fail"] += 1
                unlocalized[gt_cls] += 1
                continue
            pred_fine = preds[pred_index].fine_class
            shown = pred_fine if pred_fine else "未识别"
            confusion[gt_cls][shown] += 1
            if pred_fine == gt_cls:
                per_class_pred_crop[gt_cls] += 1
                stats["end_to_end_correct"] += 1
            else:
                stats["misclassified"] += 1

        if count % 100 == 0:
            print(f"  已处理 {count}/{len(image_ids)}", flush=True)

    elapsed = time.perf_counter() - started

    total = max(1, stats["gt_total"])
    tp, fp, fn = stats["tp"], stats["fp"], stats["fn"]
    precision = tp / max(1, tp + fp)
    recall = tp / max(1, tp + fn)
    localized = tp
    cls_acc_on_pred = stats["end_to_end_correct"] / max(1, localized)
    cls_acc_on_gt = sum(per_class_gt_crop.values()) / total
    end_to_end = stats["end_to_end_correct"] / total

    report = {
        "created_at": datetime.now().isoformat(timespec="seconds"),
        "split": args.split,
        "images": len(image_ids),
        "gt_boxes": stats["gt_total"],
        "thresholds": {"det_conf": args.conf, "nms_iou": args.iou, "cls_conf": args.cls_conf, "match_iou": args.match_iou},
        "detection": {
            "tp": tp, "fp": fp, "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(2 * precision * recall / max(1e-9, precision + recall), 4),
        },
        "classification": {
            "on_gt_crop_accuracy": round(cls_acc_on_gt, 4),
            "on_pred_crop_accuracy": round(cls_acc_on_pred, 4),
            "domain_gap_points": round((cls_acc_on_gt - cls_acc_on_pred) * 100, 1),
            "rejected_as_unknown": sum(
                1 for counter in confusion.values() for key, value in counter.items() if key == "未识别" for _ in range(value)
            ),
        },
        "end_to_end": {
            "correct": stats["end_to_end_correct"],
            "misclassified": stats["misclassified"],
            "localized_fail": stats["localized_fail"],
            "accuracy": round(end_to_end, 4),
        },
        "speed": {
            "avg_total_ms": round(float(np.mean(inference_ms)), 2),
            "p50_ms": round(float(np.percentile(inference_ms, 50)), 2),
            "p95_ms": round(float(np.percentile(inference_ms, 95)), 2),
            "fps_equivalent": round(1000.0 / max(1e-9, float(np.mean(inference_ms))), 1),
            "wall_sec": round(elapsed, 1),
        },
    }

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    folder_name = f"{stamp}_{args.tag}" if args.tag else stamp
    out_dir = PROJECT_ROOT / "outputs" / "eval" / "cascade" / folder_name
    out_dir.mkdir(parents=True, exist_ok=True)
    report["images_dir"] = str(args.images_dir) if args.images_dir else "data/raw/SeaShips/JPEGImages"
    report["dataset_tag"] = args.tag or "clean"
    (out_dir / "cascade_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    with (out_dir / "per_class.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["fine_class", "cn_name", "gt_count", "gt_crop_correct",
                         "pred_crop_correct", "gt_crop_acc", "pred_crop_acc"])
        for name in CLASS_NAMES:
            n = per_class_total[name]
            writer.writerow([name, CLASS_NAMES_CN[name], n, per_class_gt_crop[name], per_class_pred_crop[name],
                             round(per_class_gt_crop[name] / n, 4) if n else 0,
                             round(per_class_pred_crop[name] / n, 4) if n else 0])

    with (out_dir / "confusion.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["true\\pred", *CLASS_NAMES, "未识别", "未定位"])
        for name in CLASS_NAMES:
            writer.writerow([name, *[confusion[name][k] for k in CLASS_NAMES],
                             confusion[name]["未识别"], unlocalized[name]])

    print("\n=== 检测 ===")
    print(f"  P={precision:.4f}  R={recall:.4f}  TP={tp} FP={fp} FN={fn}")
    print("\n=== 分类 ===")
    print(f"  标注框裁剪分类准确率(天花板) = {cls_acc_on_gt:.4f}")
    print(f"  预测框裁剪分类准确率(真实)   = {cls_acc_on_pred:.4f}")
    print(f"  域偏移损失                   = {(cls_acc_on_gt - cls_acc_on_pred)*100:.1f} 个点")
    print("\n=== 端到端 ===")
    print(f"  正确 {stats['end_to_end_correct']} / 漏检 {stats['localized_fail']} / 定位对但认错 {stats['misclassified']}")
    print(f"  端到端准确率 = {end_to_end:.4f}")
    print("\n=== 速度 ===")
    print(f"  平均 {report['speed']['avg_total_ms']} ms/图（{report['speed']['fps_equivalent']} FPS 等效）")
    print(f"\n报告：{out_dir / 'cascade_report.json'}")


if __name__ == "__main__":
    main()
