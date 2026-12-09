#!/usr/bin/env python3
"""Train a reproducible YOLO baseline on the SeaShips development split.

Examples, run from the project root:

    # Validate data, GPU and configuration only (no model download/training):
    conda run -n ship python src/train/train_yolo.py --preflight

    # Train the first baseline:
    conda run -n ship python src/train/train_yolo.py --model yolov8n.pt

    # Train the second baseline with exactly the same configuration:
    conda run -n ship python src/train/train_yolo.py --model yolo11n.pt

The current dataset is deliberately named ``data_dev.yaml``. It is suitable for
development and baseline work, but its report records that video-source leakage
has not yet been verified. Do not present its final metrics as thesis results
until the source-aware split has been prepared.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[2]
# 让脚本能 import src.*（在线退化增强在 src/datasets/degrade_aug.py）
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def die(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(2)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a SeaShips YOLO development baseline.")
    parser.add_argument("--model", default="yolov8n.pt", help="Ultralytics model name or local .pt path.")
    parser.add_argument(
        "--data", type=Path, default=PROJECT_ROOT / "configs" / "data.yaml",
        help="Ultralytics 数据集 YAML，默认使用按视频来源分组的正式集。",
    )
    parser.add_argument(
        "--config", type=Path, default=PROJECT_ROOT / "configs" / "yolo_train.yaml",
        help="Baseline training configuration YAML.",
    )
    parser.add_argument(
        "--run-name", default=None,
        help="Run directory name. Default: <model>_baseline_dev.",
    )
    parser.add_argument("--epochs", type=int, default=None, help="Override epochs for a smoke test or resumed experiment.")
    parser.add_argument("--batch", type=int, default=None, help="Override batch size for a smoke test or memory diagnosis.")
    parser.add_argument(
        "--workers", type=int, default=None,
        help="Override DataLoader worker count. Use 0 when multiprocessing is unavailable.",
    )
    parser.add_argument("--preflight", action="store_true", help="Validate without downloading a model or training.")
    parser.add_argument("--resume", action="store_true", help="Resume an interrupted run from its last checkpoint.")
    return parser.parse_args()


def configure_ultralytics(project_root: Path) -> None:
    """Keep Ultralytics settings/cache in the project, not in user AppData."""
    os.environ.setdefault("YOLO_CONFIG_DIR", str(project_root / ".ultralytics"))


def load_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        die(f"YAML file does not exist: {path}")
    try:
        import yaml

        with path.open(encoding="utf-8") as handle:
            content = yaml.safe_load(handle)
    except Exception as exc:  # YAML errors should be actionable rather than a long traceback.
        die(f"Cannot read YAML file {path}: {type(exc).__name__}: {exc}")
    if not isinstance(content, dict):
        die(f"YAML file must contain a mapping: {path}")
    return content


def resolve_dataset_root(data_yaml_path: Path, data_config: dict[str, Any]) -> Path:
    raw_path = data_config.get("path")
    if not isinstance(raw_path, str) or not raw_path.strip():
        die(f"'path' is missing from {data_yaml_path}")
    candidate = Path(raw_path)
    return candidate.resolve() if candidate.is_absolute() else (data_yaml_path.parent / candidate).resolve()


def validate_dataset(data_yaml_path: Path) -> dict[str, Any]:
    """Validate the project-owned YOLO directory before expensive training."""
    data_config = load_yaml(data_yaml_path)
    dataset_root = resolve_dataset_root(data_yaml_path, data_config)
    if data_config.get("nc") != 1:
        die(f"Expected one YOLO detector class (ship), got nc={data_config.get('nc')!r}")

    names = data_config.get("names")
    ship_name = names.get(0) if isinstance(names, dict) else None
    if ship_name != "ship":
        die(f"Expected names[0] = 'ship', got {ship_name!r}")

    split_summary: dict[str, dict[str, int]] = {}
    for split in ("train", "val", "test"):
        configured = data_config.get(split)
        if not isinstance(configured, str):
            die(f"'{split}' is missing from {data_yaml_path}")
        image_dir = dataset_root / configured
        label_dir = dataset_root / "labels" / Path(configured).name
        if not image_dir.is_dir() or not label_dir.is_dir():
            die(f"Missing {split} directory: images={image_dir}, labels={label_dir}")
        images = sorted(image_dir.glob("*.jpg"))
        labels = sorted(label_dir.glob("*.txt"))
        image_ids = {item.stem for item in images}
        label_ids = {item.stem for item in labels}
        if image_ids != label_ids:
            die(
                f"{split} image/label mismatch: "
                f"missing labels={len(image_ids - label_ids)}, orphan labels={len(label_ids - image_ids)}"
            )
        if not images:
            die(f"No JPG files in {image_dir}")
        split_summary[split] = {"images": len(images), "labels": len(labels)}

    expected = {"train": 4900, "val": 1400, "test": 700}
    actual = {split: counts["images"] for split, counts in split_summary.items()}
    if actual != expected:
        die(f"Development dataset split should be {expected}, found {actual}")

    return {
        "data_yaml": str(data_yaml_path.resolve()),
        "dataset_root": str(dataset_root),
        "detector_classes": ["ship"],
        "split_summary": split_summary,
    }


def validate_runtime(training_config: dict[str, Any]) -> dict[str, Any]:
    import torch

    requested_device = str(training_config.get("device", "0"))
    cuda_required = requested_device not in {"cpu", "mps"}
    if cuda_required and not torch.cuda.is_available():
        die("CUDA GPU is required by configs/yolo_train.yaml but PyTorch cannot access one.")
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "requested_device": requested_device,
    }


def default_run_name(model: str) -> str:
    stem = Path(model).stem.replace(" ", "_")
    return f"{stem}_baseline_dev"


def write_manifest(run_dir: Path, payload: dict[str, Any]) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "training_manifest.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )


def write_runtime_data_yaml(data_yaml: Path, dataset_info: dict[str, Any], output_root: Path) -> Path:
    """Create an Ultralytics-compatible YAML with an absolute dataset path.

    Recent Ultralytics versions resolve a relative ``path`` against their global
    datasets directory rather than the YAML file directory.  Keeping the source
    YAML portable and generating this small runtime copy prevents the project
    from accidentally looking for ``Desktop/design/data`` instead of this
    project's ``data/detection_dev``.
    """
    import yaml

    runtime_config = load_yaml(data_yaml)
    runtime_config["path"] = Path(dataset_info["dataset_root"]).as_posix()
    runtime_dir = output_root / "_runtime_configs"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    runtime_yaml = runtime_dir / f"{data_yaml.stem}_resolved.yaml"
    with runtime_yaml.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(runtime_config, handle, allow_unicode=True, sort_keys=False)
    return runtime_yaml


def main() -> None:
    args = parse_args()
    configure_ultralytics(PROJECT_ROOT)
    data_yaml = args.data.resolve()
    training_yaml = args.config.resolve()
    training_config = load_yaml(training_yaml)
    # 增强相关配置不能传给 model.train()（Ultralytics 不认这些键），先摘出来。
    # 去掉 `degrade_` 前缀：degrade_enabled -> enabled / degrade_prob -> prob / degrade_ops -> ops
    degrade_cfg: dict[str, Any] = {}
    for key in list(training_config):
        if key.startswith("degrade_"):
            degrade_cfg[key[len("degrade_"):]] = training_config.pop(key)
    # workers 允许为 0（单进程加载，用于多进程不可用的环境），其余参数必须为正
    for key, value, minimum in (("epochs", args.epochs, 1), ("batch", args.batch, 1), ("workers", args.workers, 0)):
        if value is not None:
            if value < minimum:
                die(f"--{key} must be >= {minimum}")
            training_config[key] = value
    dataset_info = validate_dataset(data_yaml)
    runtime_info = validate_runtime(training_config)
    output_root = (PROJECT_ROOT / str(training_config.get("project", "outputs/yolo"))).resolve()
    preflight = {
        "dataset": dataset_info,
        "runtime": runtime_info,
        "training": training_config,
        "degrade_aug": degrade_cfg,
        "runtime_data_yaml_on_train": str(output_root / "_runtime_configs" / f"{data_yaml.stem}_resolved.yaml"),
    }

    if args.preflight:
        print(json.dumps(preflight, ensure_ascii=False, indent=2))
        print("\nPreflight passed. No model was downloaded and no training was started.")
        return

    run_name = args.run_name or default_run_name(args.model)
    training_config.pop("project", None)
    run_dir = output_root / run_name
    if run_dir.exists() and not args.resume:
        die(f"Run directory already exists: {run_dir}. Use a different --run-name; do not overwrite experiments.")

    # Import after setting YOLO_CONFIG_DIR so Ultralytics never requires AppData.
    from ultralytics import YOLO
    import ultralytics

    runtime_data_yaml = write_runtime_data_yaml(data_yaml, dataset_info, output_root)

    # 在线随机退化增强（B4 改进项）：只影响训练集，验证集保持干净
    if degrade_cfg.get("enabled"):
        from src.datasets.degrade_aug import install

        install(
            prob=float(degrade_cfg.get("prob", 0.35)),
            ops=degrade_cfg.get("ops") or {"low_light": 1.0},
            seed=int(degrade_cfg.get("seed", training_config.get("seed", 20261121))),
            level_weights=degrade_cfg.get("level_weights"),
        )

    model = YOLO(args.model)
    results = model.train(
        data=str(runtime_data_yaml),
        project=str(output_root),
        name=run_name,
        exist_ok=args.resume,
        resume=args.resume,
        **training_config,
    )
    actual_run_dir = Path(model.trainer.save_dir)
    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "model": args.model,
        "run_name": actual_run_dir.name,
        "ultralytics": ultralytics.__version__,
        "dataset": dataset_info,
        "runtime_data_yaml": str(runtime_data_yaml),
        "runtime": runtime_info,
        "training": training_config,
        "degrade_aug": degrade_cfg,
        "result_object": str(results),
    }
    write_manifest(actual_run_dir, manifest)
    print(f"\nTraining complete. Run output: {actual_run_dir}")
    print(f"Best detector weights: {actual_run_dir / 'weights' / 'best.pt'}")


if __name__ == "__main__":
    main()
