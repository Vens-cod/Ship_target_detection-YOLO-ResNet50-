#!/usr/bin/env python3
"""生成困难场景测试集：对 test 集做 6 类退化 × 3 档强度 = 18 组。

重要约定
--------
- **只用 test 集**（700 张），绝不碰 train/val；
- 标注原样复制（退化不改几何，框位置不变）；
- 固定种子，每张图的随机参数写进 `manifest.csv`，可逐张复现；
- 产出的数据集**只用于评测与论文**，不并入训练集；
- 同一套算子后续会被 B4 的"在线增强"复用，所以算子写在 `degrade.py` 里。

用法
----
    python src/datasets/make_difficult_set.py --dry-run      # 只看规模
    python src/datasets/make_difficult_set.py --limit 6      # 每组 6 张，冒烟看效果
    python src/datasets/make_difficult_set.py                # 全量 12,600 张
"""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.datasets.degrade import LEVELS, OPERATORS, PARAMS, all_groups, degrade  # noqa: E402

DATASET = PROJECT_ROOT / "data" / "detection"
OUT_ROOT = PROJECT_ROOT / "data" / "difficult"
CONFIG_ROOT = PROJECT_ROOT / "configs" / "difficult"


def die(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(2)


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        die(f"缺少文件：{path}")
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser(description="生成困难场景测试集（合成退化）。")
    parser.add_argument("--dataset", type=Path, default=DATASET)
    parser.add_argument("--split", default="test")
    parser.add_argument("--out", type=Path, default=OUT_ROOT)
    parser.add_argument("--config-root", type=Path, default=CONFIG_ROOT)
    parser.add_argument("--seed", type=int, default=20261125)
    parser.add_argument("--quality", type=int, default=92, help="输出 JPEG 质量")
    parser.add_argument("--ops", nargs="+", default=list(OPERATORS))
    parser.add_argument("--levels", nargs="+", default=list(LEVELS))
    parser.add_argument("--limit", type=int, default=None, help="每组只处理前 N 张（冒烟）")
    parser.add_argument("--force", action="store_true", help="覆盖已存在的输出目录")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    manifest_path = args.dataset / "split_manifest.csv"
    rows = read_csv(manifest_path)
    image_ids = sorted(row["image_id"] for row in rows if row["split"] == args.split)
    if not image_ids:
        die(f"清单里没有 {args.split} 的图")
    if args.limit:
        image_ids = image_ids[: args.limit]

    groups = [(op, level) for op, level in all_groups() if op in args.ops and level in args.levels]
    total = len(image_ids) * len(groups)
    print(f"源：{args.dataset.name}/{args.split} = {len(image_ids)} 张；退化组 {len(groups)} 个；合计 {total} 张")
    print(f"种子 {args.seed}；输出 {args.out}")

    if args.dry_run:
        for op, level in groups:
            print(f"  {op}_{level}: {len(image_ids)} 张  {PARAMS[op][level]}")
        print("\n--dry-run：未写任何文件")
        return

    if args.out.exists():
        if not args.force:
            die(f"输出目录已存在：{args.out}；确认重建请加 --force")
        shutil.rmtree(args.out)

    image_src = args.dataset / "images" / args.split
    label_src = args.dataset / "labels" / args.split
    manifest_rows: list[dict[str, object]] = []
    report: dict[str, object] = {
        "source_dataset": str(args.dataset.relative_to(PROJECT_ROOT)),
        "source_split": args.split,
        "source_images": len(image_ids),
        "seed": args.seed,
        "jpeg_quality": args.quality,
        "operators": list(args.ops),
        "levels": list(args.levels),
        "groups": len(groups),
        "total_images": total,
        "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "仅用于评测/论文，不并入训练集；标注由源数据集原样复制",
        "params": {f"{op}_{level}": PARAMS[op][level] for op, level in groups},
        "per_group": {},
    }

    started = time.time()
    done = 0
    for op, level in groups:
        group = f"{op}_{level}"
        group_dir = args.out / group
        image_dir = group_dir / "images"
        label_dir = group_dir / "labels"
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)

        for image_id in image_ids:
            source = image_src / f"{image_id}.jpg"
            if not source.is_file():
                continue
            with Image.open(source) as handle:
                image = np.array(handle.convert("RGB"))
            degraded, param = degrade(image, op, level, seed=args.seed, image_id=image_id)
            Image.fromarray(degraded).save(image_dir / f"{image_id}.jpg", quality=args.quality)

            label_file = label_src / f"{image_id}.txt"
            if label_file.is_file():
                shutil.copy2(label_file, label_dir / f"{image_id}.txt")

            manifest_rows.append({
                "group": group, "operator": op, "level": level, "image_id": image_id,
                "seed": args.seed, "params": json.dumps(param, ensure_ascii=False),
            })
            done += 1
            if done % 500 == 0:
                elapsed = time.time() - started
                rate = done / elapsed
                print(f"  {done}/{total}  {rate:.1f} 张/秒  剩余 {(total-done)/max(rate,1e-6)/60:.1f} 分钟", flush=True)

        written = len(list(image_dir.glob("*.jpg")))
        report["per_group"][group] = written          # type: ignore[index]

    # 清单
    with (args.out / "manifest.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["group", "operator", "level", "image_id", "seed", "params"])
        writer.writeheader()
        writer.writerows(manifest_rows)

    # 每组一份 Ultralytics 配置，方便直接 val
    args.config_root.mkdir(parents=True, exist_ok=True)
    for op, level in groups:
        group = f"{op}_{level}"
        rel = Path("../../data/difficult") / group
        (args.config_root / f"{group}.yaml").write_text(
            f"# 困难场景：{op} / {level}（合成退化，仅评测）\n"
            f"path: {rel.as_posix()}\n"
            "train: images\n"
            "val: images\n"
            "test: images\n"
            "nc: 1\n"
            "names:\n"
            "  0: ship\n",
            encoding="utf-8",
        )

    report["elapsed_sec"] = round(time.time() - started, 1)
    (args.out / "dataset_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\n完成：{len(manifest_rows)} 张，用时 {(time.time()-started)/60:.1f} 分钟")
    print(f"数据集：{args.out}")
    print(f"配置：{args.config_root}")


if __name__ == "__main__":
    main()
