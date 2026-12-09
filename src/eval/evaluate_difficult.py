#!/usr/bin/env python3
"""困难场景评估：把模型在 18 组退化测试集上的表现汇总成一张表。

为什么单独写而不复用 evaluate_yolo.py
------------------------------------
`evaluate_yolo.validate_dataset()` 里硬编码了"必须是 4900/1400/700"，
困难集每组只有 700 张，直接复用会报错。这里只做度量、不做划分校验。

产出：
    outputs/eval/difficult/<时间戳>/
    ├─ difficult_results.csv   每组一行 × 每个权重
    ├─ difficult_summary.json  含相对干净测试集的下降幅度
    └─ difficult_table.md      可直接贴进论文的 markdown 表

用法：
    python src/eval/evaluate_difficult.py --weights outputs/yolo/yolo11n_baseline/weights/best.pt
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

DIFFICULT_ROOT = PROJECT_ROOT / "data" / "difficult"
CLEAN_CONFIG = PROJECT_ROOT / "configs" / "data.yaml"


def write_runtime_yaml(target: Path, dataset_path: Path, split: str = "images") -> Path:
    """生成绝对路径的 Ultralytics 配置。

    Ultralytics 解析相对 `path` 时不按 YAML 所在目录，而是按它的 datasets_dir，
    所以这里一律写绝对路径，避免又踩之前那个坑。
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(
        f"path: {dataset_path.as_posix()}\n"
        f"train: {split}\nval: {split}\ntest: {split}\n"
        "nc: 1\nnames:\n  0: ship\n",
        encoding="utf-8",
    )
    return target


def evaluate(model, data_yaml: Path, split: str, imgsz: int, batch: int, workers: int) -> dict:
    metrics = model.val(data=str(data_yaml), split=split, imgsz=imgsz, batch=batch,
                        workers=workers, plots=False, verbose=False)
    return {
        "mAP50": round(float(metrics.box.map50), 4),
        "mAP50_95": round(float(metrics.box.map), 4),
        "precision": round(float(metrics.box.mp), 4),
        "recall": round(float(metrics.box.mr), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="困难场景（合成退化）评估。")
    parser.add_argument("--weights", nargs="+", required=True)
    parser.add_argument("--root", type=Path, default=DIFFICULT_ROOT)
    parser.add_argument("--clean-config", type=Path, default=CLEAN_CONFIG)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="0")
    parser.add_argument("--limit-groups", type=int, default=None, help="只跑前 N 组（调试用）")
    args = parser.parse_args()

    from ultralytics import YOLO

    groups = sorted(p.name for p in args.root.iterdir()
                    if p.is_dir() and (p / "images").is_dir())
    if args.limit_groups:
        groups = groups[: args.limit_groups]
    if not groups:
        sys.exit(f"在 {args.root} 下没找到困难集分组")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = PROJECT_ROOT / "outputs" / "eval" / "difficult" / stamp
    out_dir.mkdir(parents=True, exist_ok=True)
    runtime_dir = out_dir / "_runtime"

    rows: list[dict[str, object]] = []
    for weight in args.weights:
        weight_path = Path(weight)
        if not weight_path.is_file():
            sys.exit(f"权重不存在：{weight_path}")
        model_name = weight_path.parent.parent.name
        model = YOLO(str(weight_path))

        # 干净测试集作为基准（下降幅度都以它为参照）
        clean_yaml = out_dir / "clean.yaml"
        clean_path = PROJECT_ROOT / "data" / "detection"
        clean_yaml.write_text(
            f"path: {clean_path.as_posix()}\n"
            "train: images/train\nval: images/val\ntest: images/test\n"
            "nc: 1\nnames:\n  0: ship\n",
            encoding="utf-8",
        )
        clean = evaluate(model, clean_yaml, "test", args.imgsz, args.batch, args.workers)
        print(f"[{model_name}] 干净测试集  mAP50={clean['mAP50']}  mAP50-95={clean['mAP50_95']}")

        rows.append({
            "model": model_name, "group": "clean", "operator": "-", "level": "-",
            **clean, "delta_mAP50": 0.0, "delta_mAP50_95": 0.0,
        })

        for group in groups:
            operator, _, level = group.rpartition("_")
            yaml_path = write_runtime_yaml(runtime_dir / f"{group}.yaml", args.root / group)
            result = evaluate(model, yaml_path, "test", args.imgsz, args.batch, args.workers)
            rows.append({
                "model": model_name, "group": group, "operator": operator, "level": level,
                **result,
                "delta_mAP50": round(result["mAP50"] - clean["mAP50"], 4),
                "delta_mAP50_95": round(result["mAP50_95"] - clean["mAP50_95"], 4),
            })
            print(f"[{model_name}] {group:22s} mAP50={result['mAP50']:.4f} "
                  f"({result['mAP50']-clean['mAP50']:+.4f})  "
                  f"mAP50-95={result['mAP50_95']:.4f}")

    csv_path = out_dir / "difficult_results.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    (out_dir / "difficult_summary.json").write_text(
        json.dumps({"created_at": stamp, "imgsz": args.imgsz, "rows": rows}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    # 直接可贴论文的 markdown 表（按模型分组）
    lines = ["| 模型 | 退化 | 档位 | mAP50 | ΔmAP50 | mAP50-95 | ΔmAP50-95 |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: |"]
    for row in rows:
        lines.append(
            f"| {row['model']} | {row['operator']} | {row['level']} | "
            f"{row['mAP50']:.4f} | {row['delta_mAP50']:+.4f} | "
            f"{row['mAP50_95']:.4f} | {row['delta_mAP50_95']:+.4f} |"
        )
    (out_dir / "difficult_table.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\n结果：{csv_path}")
    print(f"表格：{out_dir / 'difficult_table.md'}")


if __name__ == "__main__":
    main()
