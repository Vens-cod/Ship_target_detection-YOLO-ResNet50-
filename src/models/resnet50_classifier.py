#!/usr/bin/env python3
"""ResNet50 船型分类器：模型定义 + 预处理。

为什么单独一个文件
------------------
训练（train_resnet.py）和推理（inference/pipeline.py）必须用**完全一样**的预处理，
否则训练时看到的图和线上推理看到的不一样，精度会莫名其妙地掉。所以预处理也放在这里，
两边共用同一份实现。

关键设计：letterbox 而不是普通 resize
------------------------------------
SeaShips 的检测框裁出来长宽比中位数约 4.6:1（船通常又长又扁）。
直接 resize 到 224×224 会把船横向压扁 4 倍多，形状特征基本毁掉。
letterbox 的做法是：按比例缩放到 224 以内，剩余区域用灰边补齐，保持长宽比不变。
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import torch
from PIL import Image
from torch import nn

# 类别顺序：**必须固定**。训练、评估、系统推理、论文表格全部以这个顺序为准。
CLASS_NAMES: tuple[str, ...] = (
    "ore_carrier",
    "bulk_cargo_carrier",
    "general_cargo_ship",
    "container_ship",
    "fishing_boat",
    "passenger_ship",
)

CLASS_NAMES_CN: dict[str, str] = {
    "ore_carrier": "矿砂船",
    "bulk_cargo_carrier": "散货船",
    "general_cargo_ship": "普通货船",
    "container_ship": "集装箱船",
    "fishing_boat": "渔船",
    "passenger_ship": "客船",
}

# ImageNet 标准归一化参数（用预训练权重就必须用它）
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# letterbox 的填充色：用 ImageNet 均值对应的灰度，接近"空白"的观感
PAD_COLOR = (114, 114, 114)


def build_resnet50(num_classes: int = 6, pretrained: bool = True) -> nn.Module:
    """构建 ResNet50，把最后的全连接层换成 num_classes 类。"""
    from torchvision.models import ResNet50_Weights, resnet50

    weights = ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
    model = resnet50(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def letterbox(image: Image.Image, size: int = 224, fill: tuple[int, int, int] = PAD_COLOR) -> Image.Image:
    """保持长宽比缩放到 size×size 画布内，空白处填充。"""
    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError(f"图像尺寸非法：{image.size}")
    scale = size / max(width, height)
    new_w = max(1, int(round(width * scale)))
    new_h = max(1, int(round(height * scale)))
    resized = image.resize((new_w, new_h), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (size, size), fill)
    canvas.paste(resized, ((size - new_w) // 2, (size - new_h) // 2))
    return canvas


class LetterboxTransform:
    """给 torchvision Dataset 用的可调用预处理：letterbox + 张量 + 归一化。

    不用 torchvision.transforms.Resize/RandomCrop，是因为它们会把长条船压变形。
    """

    def __init__(self, size: int = 224, augment: bool = False) -> None:
        self.size = size
        self.augment = augment

    def __call__(self, image: Image.Image) -> torch.Tensor:
        import torchvision.transforms.functional as F

        if self.augment:
            # 训练期的轻度增强：只做不改变"船形"的操作
            if torch.rand(1).item() < 0.5:
                image = F.hflip(image)
            image = F.adjust_brightness(image, 1.0 + (torch.rand(1).item() - 0.5) * 0.4)
            image = F.adjust_contrast(image, 1.0 + (torch.rand(1).item() - 0.5) * 0.3)
        image = letterbox(image.convert("RGB"), self.size)
        tensor = F.to_tensor(image)
        return F.normalize(tensor, IMAGENET_MEAN, IMAGENET_STD)


def load_classifier(weights_path: str | Path, device: torch.device | str = "cpu", num_classes: int = 6) -> nn.Module:
    """加载训练好的分类器（推理侧用），返回 eval 模式的模型。"""
    model = build_resnet50(num_classes=num_classes, pretrained=False)
    state = torch.load(str(weights_path), map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    model.load_state_dict(state)
    model.to(device).eval()
    return model


def predict_proba(model: nn.Module, images: Sequence[Image.Image], size: int = 224,
                  device: torch.device | str = "cpu") -> torch.Tensor:
    """批量预测，返回 (N, num_classes) 的概率张量。批量推理是为了满足视频 ≥20FPS 的要求。"""
    if not images:
        return torch.empty((0, len(CLASS_NAMES)))
    batch = torch.stack([LetterboxTransform(size=size)(image) for image in images]).to(device)
    with torch.no_grad():
        logits = model(batch)
        return torch.softmax(logits, dim=1).cpu()
