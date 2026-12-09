#!/usr/bin/env python3
"""训练 ResNet50 做六类船型分类。

数据：data/classification/{train,val,test}/{六类}/
产出：outputs/resnet/<run_name>/ 下的权重、曲线、混淆矩阵、逐类指标

设计要点（都有数据依据，见 data/DATASET_README.md 第 5 节）：
1. **letterbox 预处理**：裁剪图长宽比中位数 4.6:1，直接 resize 会把船压扁；
2. **类别权重**：最多的矿砂船与最少的客船约 4.7:1，不加权 Macro-F1 会被客船拖垮；
3. **两段式训练**：先冻结骨干只训分类头，再整体解冻微调，比一上来全放开更稳；
4. **按 Macro-F1 选模型**：不均衡数据下 Accuracy 会掩盖小类失败。

用法
----
    # 只做数据与环境检查，不训练
    python src/train/train_resnet.py --preflight

    # 正式训练
    python src/train/train_resnet.py --run-name resnet50_v1

    # 冒烟（每类只取少量图，验证链路）
    python src/train/train_resnet.py --limit 40 --epochs 2 --run-name smoke
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import random
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.resnet50_classifier import (  # noqa: E402
    CLASS_NAMES,
    CLASS_NAMES_CN,
    LetterboxTransform,
    build_resnet50,
)


def die(message: str) -> None:
    print(f"ERROR: {message}", file=sys.stderr)
    raise SystemExit(2)


def load_config(path: Path) -> dict:
    import yaml

    if not path.is_file():
        die(f"配置文件不存在：{path}")
    with path.open(encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


class ShipCrops(Dataset):
    """按固定类别顺序读取裁剪图。顺序必须与 CLASS_NAMES 一致，否则推理会错位。

    `degrade_prob > 0` 时，对每张图按概率施加随机退化（低照度/雾等），
    用于让分类器适应夜间与雾天裁剪图。**只应传给训练集**：
    验证/测试保持干净，模型的取舍口径才与干净版可比。
    """

    def __init__(self, root: Path, class_names: tuple[str, ...], transform, limit_per_class: int | None = None,
                 degrade_prob: float = 0.0, degrade_ops: dict[str, float] | None = None,
                 degrade_seed: int = 20261121):
        self.transform = transform
        self.degrade_prob = float(degrade_prob)
        self.degrade_ops = dict(degrade_ops or {})
        self.degrade_seed = int(degrade_seed)
        self.items: list[tuple[Path, int]] = []
        self.counts: Counter = Counter()
        for index, name in enumerate(class_names):
            files = sorted((root / name).glob("*.jpg"))
            if limit_per_class:
                files = files[:limit_per_class]
            for path in files:
                self.items.append((path, index))
                self.counts[name] += 1

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int):
        path, label = self.items[index]
        with Image.open(path) as handle:
            image = handle.convert("RGB")

        if self.degrade_prob > 0 and self.degrade_ops:
            from src.datasets.degrade import LEVELS, degrade, stable_seed

            rng = np.random.default_rng(stable_seed(self.degrade_seed, str(path), "cls_degrade"))
            if rng.random() < self.degrade_prob:
                names = list(self.degrade_ops)
                weights = np.array([float(self.degrade_ops[name]) for name in names], dtype=np.float64)
                weights = weights / max(weights.sum(), 1e-9)
                operator = names[int(rng.choice(len(names), p=weights))]
                level = LEVELS[int(rng.integers(0, len(LEVELS)))]
                degraded, _ = degrade(np.array(image), operator, level,
                                      seed=self.degrade_seed, image_id=str(path))
                image = Image.fromarray(degraded)

        return self.transform(image), label


def make_loader(dataset: Dataset, batch: int, workers: int, shuffle: bool, device: torch.device) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch,
        shuffle=shuffle,
        num_workers=workers,
        pin_memory=device.type == "cuda",
        persistent_workers=workers > 0,
        drop_last=False,
    )


def class_weights_from(dataset: ShipCrops, device: torch.device) -> torch.Tensor:
    """按类别频率的倒数加权：样本少的类，权重放大。"""
    totals = Counter()
    for _, label in dataset.items:
        totals[label] += 1
    total = sum(totals.values())
    weights = []
    for index in range(len(CLASS_NAMES)):
        count = max(1, totals[index])
        weights.append(total / (len(CLASS_NAMES) * count))
    tensor = torch.tensor(weights, dtype=torch.float32, device=device)
    print("类别权重：" + ", ".join(f"{CLASS_NAMES[i]}={weights[i]:.2f}" for i in range(len(CLASS_NAMES))))
    return tensor


def evaluate(model: nn.Module, loader: DataLoader, criterion, device: torch.device) -> dict:
    """返回 loss、accuracy、macro-F1 与逐类 F1。"""
    from sklearn.metrics import confusion_matrix, f1_score

    model.eval()
    losses, preds_all, labels_all = [], [], []
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            with torch.autocast(device_type="cuda", enabled=device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, labels)
            losses.append(loss.item() * labels.size(0))
            preds_all.extend(logits.argmax(1).cpu().tolist())
            labels_all.extend(labels.cpu().tolist())

    total = max(1, len(labels_all))
    accuracy = sum(p == t for p, t in zip(preds_all, labels_all)) / total
    macro_f1 = f1_score(labels_all, preds_all, average="macro", zero_division=0)
    per_class = f1_score(labels_all, preds_all, average=None, labels=list(range(len(CLASS_NAMES))), zero_division=0)
    matrix = confusion_matrix(labels_all, preds_all, labels=list(range(len(CLASS_NAMES))))
    return {
        "loss": sum(losses) / total,
        "accuracy": float(accuracy),
        "macro_f1": float(macro_f1),
        "per_class_f1": {CLASS_NAMES[i]: float(per_class[i]) for i in range(len(CLASS_NAMES))},
        "confusion": matrix.tolist(),
        "labels": labels_all,
        "preds": preds_all,
    }


def _setup_cjk_font() -> bool:
    """让 matplotlib 能显示中文；找不到中文字体就返回 False，调用方退回英文标签。"""
    try:
        from matplotlib import font_manager, rcParams
    except Exception:
        return False
    for name in ("Microsoft YaHei", "SimHei", "Noto Sans CJK SC", "Source Han Sans SC"):
        try:
            font_manager.findfont(name, fallback_to_default=False)
        except Exception:
            continue
        rcParams["font.sans-serif"] = [name]
        rcParams["axes.unicode_minus"] = False
        return True
    return False


def plot_curves(history: list[dict], out_path: Path) -> None:
    """画 loss 与指标曲线；matplotlib 不可用就跳过，不阻断训练。"""
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception as exc:  # pragma: no cover
        print(f"跳过绘图（matplotlib 不可用：{exc}）")
        return

    epochs = [row["epoch"] for row in history]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(epochs, [row["train_loss"] for row in history], label="train")
    axes[0].plot(epochs, [row["val_loss"] for row in history], label="val")
    axes[0].set_title("loss")
    axes[0].set_xlabel("epoch")
    axes[0].legend()

    axes[1].plot(epochs, [row["val_accuracy"] for row in history], label="val accuracy")
    axes[1].plot(epochs, [row["val_macro_f1"] for row in history], label="val macro-F1")
    axes[1].set_title("metrics")
    axes[1].set_xlabel("epoch")
    axes[1].set_ylim(0, 1)
    axes[1].legend()

    figure.tight_layout()
    figure.savefig(out_path, dpi=140)
    plt.close(figure)


def plot_confusion(matrix: list[list[int]], out_path: Path) -> None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return

    data = np.array(matrix, dtype=float)
    row_sum = data.sum(axis=1, keepdims=True)
    normalized = np.divide(data, row_sum, out=np.zeros_like(data), where=row_sum > 0)
    # 有中文字体就用中文，没有就用英文类名，避免出现方块
    has_cjk = _setup_cjk_font()
    labels = [CLASS_NAMES_CN[name] for name in CLASS_NAMES] if has_cjk else [name for name in CLASS_NAMES]

    figure, axis = plt.subplots(figsize=(6.5, 5.5))
    image = axis.imshow(normalized, cmap="Blues", vmin=0, vmax=1)
    axis.set_xticks(range(len(labels)), labels, rotation=45, ha="right")
    axis.set_yticks(range(len(labels)), labels)
    axis.set_xlabel("predicted")
    axis.set_ylabel("true")
    for row in range(len(labels)):
        for col in range(len(labels)):
            axis.text(col, row, f"{normalized[row, col]:.2f}", ha="center", va="center",
                      color="white" if normalized[row, col] > 0.5 else "black", fontsize=9)
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    figure.tight_layout()
    figure.savefig(out_path, dpi=150)
    plt.close(figure)


def main() -> None:
    parser = argparse.ArgumentParser(description="训练 ResNet50 六类船型分类器。")
    parser.add_argument("--data-root", type=Path, default=PROJECT_ROOT / "data" / "classification")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "configs" / "resnet_train.yaml")
    parser.add_argument("--run-name", default="resnet50_v1")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--lr-head", type=float, default=None)
    parser.add_argument("--lr-backbone", type=float, default=None)
    parser.add_argument("--freeze-epochs", type=int, default=None)
    parser.add_argument("--img-size", type=int, default=None)
    parser.add_argument("--limit", type=int, default=None, help="每类只取 N 张，用于冒烟。")
    parser.add_argument("--preflight", action="store_true", help="只检查数据与环境。")
    parser.add_argument("--replot", action="store_true",
                        help="不训练，用已有 best.pth 重算测试指标并重绘混淆矩阵。")
    args = parser.parse_args()

    config = load_config(args.config)
    # 退化增强配置（B4 的"分类器版"）：先摘出来，避免混进其他逻辑
    degrade_cfg: dict[str, object] = {}
    for key in list(config):
        if key.startswith("degrade_"):
            degrade_cfg[key[len("degrade_"):]] = config.pop(key)
    # 命令行覆盖配置文件，方便冒烟与调参
    for key, value in (("epochs", args.epochs), ("batch", args.batch), ("workers", args.workers),
                       ("lr_head", args.lr_head), ("lr_backbone", args.lr_backbone),
                       ("freeze_epochs", args.freeze_epochs), ("img_size", args.img_size)):
        if value is not None:
            config[key] = value

    img_size = int(config.get("img_size", 224))
    batch = int(config.get("batch", 32))
    epochs = int(config.get("epochs", 18))
    workers = int(config.get("workers", 4))

    # ── 环境 ────────────────────────────────────────────────────────────
    if not torch.cuda.is_available():
        die("需要 CUDA，但 PyTorch 看不到 GPU")
    device = torch.device("cuda:0")
    torch.manual_seed(int(config.get("seed", 20261121)))
    np.random.seed(int(config.get("seed", 20261121)))
    random.seed(int(config.get("seed", 20261121)))
    torch.backends.cudnn.benchmark = False

    # ── 数据检查 ────────────────────────────────────────────────────────
    splits: dict[str, ShipCrops] = {}
    for split in ("train", "val", "test"):
        root = args.data_root / split
        if not root.is_dir():
            die(f"缺少目录：{root}")
        missing = [name for name in CLASS_NAMES if not (root / name).is_dir()]
        if missing:
            die(f"{split} 缺少类别目录：{missing}")
        transform = LetterboxTransform(size=img_size, augment=(split == "train"))
        # 只有训练集加退化增强；验证/测试保持干净
        use_degrade = split == "train" and bool(degrade_cfg.get("enabled"))
        splits[split] = ShipCrops(
            root, CLASS_NAMES, transform, limit_per_class=args.limit,
            degrade_prob=float(degrade_cfg.get("prob", 0.0)) if use_degrade else 0.0,
            degrade_ops=degrade_cfg.get("ops") if use_degrade else None,
            degrade_seed=int(degrade_cfg.get("seed", config.get("seed", 20261121))),
        )
    if degrade_cfg.get("enabled"):
        print(f"分类器退化增强：prob={degrade_cfg.get('prob', 0.0)}  ops={degrade_cfg.get('ops')}（仅训练集）")

    print("数据规模：")
    for split, dataset in splits.items():
        detail = ", ".join(f"{CLASS_NAMES_CN[k]}={v}" for k, v in
                           sorted(dataset.counts.items(), key=lambda kv: CLASS_NAMES.index(kv[0])))
        print(f"  {split:5s} {len(dataset):5d} 张：{detail}")

    if args.preflight:
        print(json.dumps({
            "gpu": torch.cuda.get_device_name(0),
            "torch": torch.__version__,
            "img_size": img_size, "batch": batch, "epochs": epochs, "workers": workers,
            "freeze_epochs": int(config.get("freeze_epochs", 3)),
            "class_names": list(CLASS_NAMES),
        }, ensure_ascii=False, indent=2))
        print("\nPreflight passed。未开始训练。")
        return

    # ── 只重绘 / 重评模式：不训练，用已有 best.pth 重算测试指标与混淆矩阵 ──
    if args.replot:
        run_dir_existing = PROJECT_ROOT / "outputs" / "resnet" / args.run_name
        best_path = run_dir_existing / "weights" / "best.pth"
        if not best_path.is_file():
            die(f"找不到权重：{best_path}")
        test_loader = make_loader(splits["test"], batch, workers, False, device)
        weight_tensor = class_weights_from(splits["train"], device) if config.get("class_weights", True) else None
        criterion = nn.CrossEntropyLoss(weight=weight_tensor,
                                        label_smoothing=float(config.get("label_smoothing", 0.1)))
        model = build_resnet50(num_classes=len(CLASS_NAMES), pretrained=False).to(device)
        model.load_state_dict(torch.load(best_path, map_location=device))
        test = evaluate(model, test_loader, criterion, device)
        plot_confusion(test["confusion"], run_dir_existing / "confusion_matrix.png")
        with (run_dir_existing / "per_class_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["class", "cn_name", "f1"])
            for name in CLASS_NAMES:
                writer.writerow([name, CLASS_NAMES_CN[name], round(test["per_class_f1"][name], 4)])
        print(f"测试集 accuracy={test['accuracy']:.4f}  macro-F1={test['macro_f1']:.4f}")
        for name in CLASS_NAMES:
            print(f"  {CLASS_NAMES_CN[name]:5s} F1={test['per_class_f1'][name]:.4f}")
        print(f"已重绘：{run_dir_existing / 'confusion_matrix.png'}")
        return

    run_dir = PROJECT_ROOT / "outputs" / "resnet" / args.run_name
    if run_dir.exists():
        die(f"运行目录已存在：{run_dir}；换一个 --run-name，不要覆盖实验")
    (run_dir / "weights").mkdir(parents=True)

    train_loader = make_loader(splits["train"], batch, workers, True, device)
    val_loader = make_loader(splits["val"], batch, workers, False, device)
    test_loader = make_loader(splits["test"], batch, workers, False, device)

    # ── 模型与损失 ──────────────────────────────────────────────────────
    model = build_resnet50(num_classes=len(CLASS_NAMES), pretrained=True).to(device)
    use_weights = bool(config.get("class_weights", True))
    weight_tensor = class_weights_from(splits["train"], device) if use_weights else None
    criterion = nn.CrossEntropyLoss(weight=weight_tensor,
                                    label_smoothing=float(config.get("label_smoothing", 0.1)))

    freeze_epochs = int(config.get("freeze_epochs", 3))
    lr_head = float(config.get("lr_head", 1e-3))
    lr_backbone = float(config.get("lr_backbone", 1e-4))
    weight_decay = float(config.get("weight_decay", 5e-4))

    # 第一段：冻结骨干，只训分类头
    for name, param in model.named_parameters():
        param.requires_grad = not name.startswith("fc.")
    optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()),
                                  lr=lr_head, weight_decay=weight_decay)
    scheduler = None
    scaler = torch.amp.GradScaler(enabled=True)

    history: list[dict] = []
    best_f1 = -1.0
    unfrozen = freeze_epochs <= 0
    if unfrozen:
        optimizer = torch.optim.AdamW([
            {"params": [p for n, p in model.named_parameters() if not n.startswith("fc.")], "lr": lr_backbone},
            {"params": model.fc.parameters(), "lr": lr_head},
        ], weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)

    started = time.time()
    for epoch in range(1, epochs + 1):
        # 到点解冻：换优化器，骨干用更小的学习率
        if not unfrozen and epoch > freeze_epochs:
            unfrozen = True
            for param in model.parameters():
                param.requires_grad = True
            optimizer = torch.optim.AdamW([
                {"params": [p for n, p in model.named_parameters() if not n.startswith("fc.")], "lr": lr_backbone},
                {"params": model.fc.parameters(), "lr": lr_head},
            ], weight_decay=weight_decay)
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, epochs - freeze_epochs), eta_min=1e-6)
            print(f"[epoch {epoch}] 解冻骨干，开始整体微调（backbone lr={lr_backbone}）")

        model.train()
        running_loss, seen, correct = 0.0, 0, 0
        for images, labels in train_loader:
            images, labels = images.to(device, non_blocking=True), labels.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", enabled=True):
                logits = model(images)
                loss = criterion(logits, labels)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item() * labels.size(0)
            seen += labels.size(0)
            correct += (logits.argmax(1) == labels).sum().item()

        if scheduler is not None:
            scheduler.step()

        train_loss = running_loss / max(1, seen)
        train_acc = correct / max(1, seen)
        val = evaluate(model, val_loader, criterion, device)
        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_accuracy": round(train_acc, 4),
            "val_loss": round(val["loss"], 4),
            "val_accuracy": round(val["accuracy"], 4),
            "val_macro_f1": round(val["macro_f1"], 4),
            "lr": round(optimizer.param_groups[-1]["lr"], 6),
            "elapsed_sec": round(time.time() - started, 1),
        }
        history.append(row)
        print(f"ep{epoch:02d}/{epochs}  train_loss={train_loss:.4f} acc={train_acc:.4f} | "
              f"val_loss={val['loss']:.4f} acc={val['accuracy']:.4f} macroF1={val['macro_f1']:.4f}")

        torch.save(model.state_dict(), run_dir / "weights" / "last.pth")
        if val["macro_f1"] > best_f1:
            best_f1 = val["macro_f1"]
            torch.save(model.state_dict(), run_dir / "weights" / "best.pth")
            print(f"    ↑ 新的最佳（macro-F1={best_f1:.4f}）")

    # ── 收尾：曲线、历史、测试集评估 ────────────────────────────────────
    with (run_dir / "history.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)
    plot_curves(history, run_dir / "curves.png")

    model.load_state_dict(torch.load(run_dir / "weights" / "best.pth", map_location=device))
    test = evaluate(model, test_loader, criterion, device)
    plot_confusion(test["confusion"], run_dir / "confusion_matrix.png")

    with (run_dir / "per_class_metrics.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["class", "cn_name", "f1"])
        for name in CLASS_NAMES:
            writer.writerow([name, CLASS_NAMES_CN[name], round(test["per_class_f1"][name], 4)])

    # 复制一份到 weights/，因为 app.py 里写死读 weights/resnet50_best.pth
    (PROJECT_ROOT / "weights").mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), PROJECT_ROOT / "weights" / "resnet50_best.pth")

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "run_name": args.run_name,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "gpu": torch.cuda.get_device_name(0),
        "data_root": str(args.data_root),
        "split_sizes": {split: len(dataset) for split, dataset in splits.items()},
        "class_names": list(CLASS_NAMES),
        "config": config,
        "degrade_aug": degrade_cfg,
        "best_val_macro_f1": round(best_f1, 4),
        "test": {
            "loss": round(test["loss"], 4),
            "accuracy": round(test["accuracy"], 4),
            "macro_f1": round(test["macro_f1"], 4),
            "per_class_f1": {k: round(v, 4) for k, v in test["per_class_f1"].items()},
            "confusion": test["confusion"],
        },
        "elapsed_sec": round(time.time() - started, 1),
    }
    (run_dir / "training_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(f"\n训练完成，用时 {(time.time()-started)/60:.1f} 分钟")
    print(f"最佳验证 macro-F1 = {best_f1:.4f}")
    print(f"测试集 accuracy={test['accuracy']:.4f}  macro-F1={test['macro_f1']:.4f}")
    for name in CLASS_NAMES:
        print(f"  {CLASS_NAMES_CN[name]:5s} F1={test['per_class_f1'][name]:.4f}")
    print(f"\n产物目录：{run_dir}")
    print(f"已复制推理权重：{PROJECT_ROOT / 'weights' / 'resnet50_best.pth'}")


if __name__ == "__main__":
    main()
