#!/usr/bin/env python3
"""在测试集上评估一个 YOLO 检测权重，并导出论文可用的指标表与失败案例。

与 train_yolo.py 共用同一套数据校验与绝对路径运行时配置，避免"训练和评估用的其实
不是同一个数据集"这种低级错误。

用法（项目根目录）：
    # 评估单个权重（测试集）
    python src/train/evaluate_yolo.py --weights outputs/yolo/yolov8n_baseline_dev/weights/best.pt

    # 一次评估多个权重并出对比表
    python src/train/evaluate_yolo.py \
        --weights outputs/yolo/yolov8n_baseline_dev/weights/best.pt \
                  outputs/yolo/yolo11n_baseline_dev/weights/best.pt

    # 快速抽查（只看前 100 张）
    python src/train/evaluate_yolo.py --weights ... --limit 100

产出（默认 outputs/eval/<时间戳>/）：
    metrics_summary.csv    每个权重一行的对比表：mAP50、mAP50-95、P、R、FPS、参数量、模型大小
    <run>/summary.json     单个权重的完整指标
    <run>/per_image.csv    逐图统计：GT 数、预测数、TP/FP/FN
    <run>/failures/        漏检与误检最严重的图片（已画框）
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

# 让脚本能直接 import 同目录下的 train_yolo，复用数据校验逻辑
sys.path.insert(0, str(Path(__file__).resolve().parent))

import train_yolo as ty  # noqa: E402


PROJECT_ROOT = ty.PROJECT_ROOT


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate YOLO weights on the test split.")
    parser.add_argument("--weights", nargs="+", required=True, help="一个或多个 .pt 权重路径。")
    parser.add_argument(
        "--data", type=Path, default=PROJECT_ROOT / "configs" / "data_dev.yaml",
        help="数据集 YAML（默认开发集；换成正式集时改这里）。",
    )
    parser.add_argument("--split", default="test", help="评估哪个划分，默认 test。")
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=0, help="多进程不可用时保持 0。")
    parser.add_argument(
        "--conf", type=float, default=0.25,
        help="失败案例统计用的置信度阈值（mAP 本身仍用 Ultralytics 的标准口径）。",
    )
    parser.add_argument("--iou", type=float, default=0.7, help="NMS 的 IoU 阈值。")
    parser.add_argument("--match-iou", type=float, default=0.5, help="判定 TP 的 IoU 阈值。")
    parser.add_argument("--limit", type=int, default=None, help="只评估前 N 张，用于快速抽查。")
    parser.add_argument("--out", type=Path, default=None, help="输出目录，默认 outputs/eval/<时间戳>。")
    parser.add_argument("--max-failure-images", type=int, default=30, help="最多保存多少张失败案例图。")
    return parser.parse_args()


def xywhn_to_xyxy(xc: float, yc: float, w: float, h: float, width: int, height: int) -> list[float]:
    """把 YOLO 的归一化中心宽高转成像素 xyxy。"""
    x1 = (xc - w / 2) * width
    y1 = (yc - h / 2) * height
    x2 = (xc + w / 2) * width
    y2 = (yc + h / 2) * height
    return [x1, y1, x2, y2]


def box_iou(a: list[float], b: list[float]) -> float:
    """两个 xyxy 框的交并比。"""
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


def read_gt_labels(label_path: Path, width: int, height: int) -> list[list[float]]:
    """读取单张图的 YOLO 标签，返回像素 xyxy 列表（本项目只有 ship 一类）。"""
    if not label_path.is_file():
        return []
    boxes: list[list[float]] = []
    for line in label_path.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if len(parts) != 5:
            continue
        _, xc, yc, w, h = parts
        boxes.append(xywhn_to_xyxy(float(xc), float(yc), float(w), float(h), width, height))
    return boxes


def greedy_match(
    gts: list[list[float]], preds: list[list[float]], iou_threshold: float
) -> tuple[int, int, int]:
    """按 IoU 贪心匹配，返回 (TP, FP, FN)。

    贪心匹配对单类检测足够用：每个 GT 最多配一个预测，剩下的预测算误检、剩下的 GT 算漏检。
    """
    used_pred = [False] * len(preds)
    tp = 0
    for gt in gts:
        best_idx, best_iou = -1, iou_threshold
        for idx, pred in enumerate(preds):
            if used_pred[idx]:
                continue
            value = box_iou(gt, pred)
            if value >= best_iou:
                best_idx, best_iou = idx, value
        if best_idx >= 0:
            used_pred[best_idx] = True
            tp += 1
    fp = sum(1 for used in used_pred if not used)
    fn = len(gts) - tp
    return tp, fp, fn


def evaluate_one(
    weights: Path,
    args: argparse.Namespace,
    runtime_yaml: Path,
    dataset_root: Path,
    out_root: Path,
) -> dict[str, Any]:
    """评估单个权重：先跑 Ultralytics 标准 val 拿 mAP，再做逐图匹配统计失败案例。"""
    from ultralytics import YOLO
    import torch

    model = YOLO(str(weights))

    # ── 1. 标准口径的 mAP / P / R / 速度 ────────────────────────────────
    metrics = model.val(
        data=str(runtime_yaml),
        split=args.split,
        imgsz=args.imgsz,
        batch=args.batch,
        device=args.device,
        workers=args.workers,
        plots=True,
        verbose=False,
    )
    speed = {key: float(value) for key, value in metrics.speed.items()}
    total_ms = sum(v for k, v in speed.items() if k != "loss") or 1e-9
    params = sum(p.numel() for p in model.model.parameters())

    summary: dict[str, Any] = {
        "weights": str(weights),
        "weights_size_mb": round(weights.stat().st_size / 1024 / 1024, 2),
        "split": args.split,
        "images": int(getattr(metrics, "seen", 0)) or None,
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
        "params_m": round(params / 1e6, 3),
        "speed_ms": {k: round(v, 3) for k, v in speed.items()},
        "fps": round(1000.0 / total_ms, 1),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu",
    }

    # ── 2. 逐图 TP/FP/FN，定位漏检与误检 ────────────────────────────────
    image_dir = dataset_root / "images" / args.split
    label_dir = dataset_root / "labels" / args.split
    images = sorted(image_dir.glob("*.jpg"))
    if args.limit:
        images = images[: args.limit]

    run_dir = out_root / weights.parent.parent.name  # outputs/yolo/<run_name>/weights/x.pt
    run_dir.mkdir(parents=True, exist_ok=True)
    failure_dir = run_dir / "failures"
    failure_dir.mkdir(parents=True, exist_ok=True)

    per_image: list[dict[str, Any]] = []
    for image_path in images:
        result = model.predict(
            source=str(image_path), imgsz=args.imgsz, conf=args.conf, iou=args.iou,
            device=args.device, verbose=False,
        )[0]
        height, width = result.orig_shape
        preds = result.boxes.xyxy.cpu().tolist() if result.boxes is not None else []
        gts = read_gt_labels(label_dir / f"{image_path.stem}.txt", width, height)
        tp, fp, fn = greedy_match(gts, preds, args.match_iou)
        per_image.append(
            {
                "image_id": image_path.stem,
                "n_gt": len(gts),
                "n_pred": len(preds),
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "error": fp + fn,
            }
        )

    per_image.sort(key=lambda row: row["error"], reverse=True)
    with (run_dir / "per_image.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(per_image[0].keys()))
        writer.writeheader()
        writer.writerows(per_image)

    # 只保存错误最多的一批图，避免输出目录爆炸
    for row in per_image[: args.max_failure_images]:
        if row["error"] == 0:
            break
        image_path = image_dir / f"{row['image_id']}.jpg"
        result = model.predict(
            source=str(image_path), imgsz=args.imgsz, conf=args.conf, iou=args.iou,
            device=args.device, verbose=False,
        )[0]
        result.save(filename=str(failure_dir / f"{row['image_id']}_fp{row['fp']}_fn{row['fn']}.jpg"))

    total_gt = sum(r["n_gt"] for r in per_image)
    total_pred = sum(r["n_pred"] for r in per_image)
    summary.update(
        {
            "eval_images": len(per_image),
            "conf_threshold": args.conf,
            "match_iou": args.match_iou,
            "gt_boxes": total_gt,
            "pred_boxes": total_pred,
            "tp": sum(r["tp"] for r in per_image),
            "fp": sum(r["fp"] for r in per_image),
            "fn": sum(r["fn"] for r in per_image),
            "image_level_fp_count": sum(1 for r in per_image if r["fp"] > 0),
            "image_level_fn_count": sum(1 for r in per_image if r["fn"] > 0),
            "clean_images": sum(1 for r in per_image if r["error"] == 0),
        }
    )
    summary["detection_precision_at_conf"] = round(
        summary["tp"] / max(1, summary["tp"] + summary["fp"]), 4
    )
    summary["detection_recall_at_conf"] = round(
        summary["tp"] / max(1, summary["tp"] + summary["fn"]), 4
    )

    (run_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main() -> None:
    args = parse_args()
    ty.configure_ultralytics(PROJECT_ROOT)

    data_yaml = args.data.resolve()
    dataset_info = ty.validate_dataset(data_yaml)
    dataset_root = Path(dataset_info["dataset_root"])
    runtime_yaml = ty.write_runtime_data_yaml(data_yaml, dataset_info, PROJECT_ROOT / "outputs" / "eval")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_root = (args.out or PROJECT_ROOT / "outputs" / "eval" / stamp).resolve()
    out_root.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for weight in args.weights:
        weight_path = Path(weight)
        if not weight_path.is_file():
            ty.die(f"权重不存在：{weight_path}")
        print(f"\n=== 评估 {weight_path} ===")
        rows.append(evaluate_one(weight_path, args, runtime_yaml, dataset_root, out_root))

    table = out_root / "metrics_summary.csv"
    fieldnames = [
        "weights", "mAP50", "mAP50_95", "precision", "recall", "fps",
        "params_m", "weights_size_mb", "detection_precision_at_conf",
        "detection_recall_at_conf", "gt_boxes", "tp", "fp", "fn",
        "clean_images", "eval_images",
    ]
    with table.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    print("\n=== 对比表 ===")
    for row in rows:
        print(
            f"{Path(row['weights']).parent.parent.name:<28} "
            f"mAP50={row['mAP50']:.4f} mAP50-95={row['mAP50_95']:.4f} "
            f"P={row['precision']:.4f} R={row['recall']:.4f} FPS={row['fps']:.1f} "
            f"FP={row['fp']} FN={row['fn']}"
        )
    print(f"\n结果目录：{out_root}")
    print(f"对比表：{table}")


if __name__ == "__main__":
    main()
