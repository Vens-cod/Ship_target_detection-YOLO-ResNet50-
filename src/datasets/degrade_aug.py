#!/usr/bin/env python3
"""训练时的在线随机退化增强（B4 改进项）。

两个必须知道的实现约束
----------------------
1. **类必须定义在模块顶层**：DataLoader 的 worker 在 Windows 上是 spawn 启动的新进程，
   数据集实例要被 pickle 过去；函数里定义的局部类无法 pickle，会报
   `Can't pickle local object`。
2. **增强参数挂在"实例"上**：子进程会重新 import 本模块，类属性是默认值；
   只有实例属性随 pickle 一起过去。所以 install() 包装 build_yolo_dataset，
   在数据集构造完成后把参数写到实例上。

只对训练集生效
--------------
Ultralytics 构建验证集时 `augment=False`，因此 load_image 里判断 `self.augment`：
训练集（True）才退化，验证/测试保持干净——保证"选模型"口径与基线一致。

用法（train_yolo.py 里调用）
--------------------------
    from src.datasets.degrade_aug import install
    install(prob=0.35, ops={"low_light": 1.0}, seed=20261121)
"""

from __future__ import annotations

import json
import os
from typing import Any

import numpy as np
from ultralytics.data.dataset import YOLODataset

from src.datasets.degrade import LEVELS, OPERATORS, degrade, stable_seed

_INSTALLED = False
# 参数经环境变量传递：Windows 的 DataLoader 用 spawn 起子进程，环境变量会被继承，
# 而父进程里打的补丁不会。这是踩过坑之后选的方案。
_ENV_KEY = "SHIP_DEGRADE_AUG"


class DegradeYOLODataset(YOLODataset):
    """带随机退化增强的 YOLO 数据集。

    参数从环境变量 `SHIP_DEGRADE_AUG` 读取，存在实例属性上；
    只有 `self.augment` 为 True（训练集）时才生效，验证/测试保持干净。
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        raw = os.environ.get(_ENV_KEY)
        if not raw:
            return
        try:
            cfg = json.loads(raw)
            self._aug_prob = float(cfg["prob"])
            self._aug_ops_name = tuple(cfg["ops_name"])
            self._aug_ops_weight = np.asarray(cfg["ops_weight"], dtype=np.float64)
            self._aug_level_weight = (np.asarray(cfg["level_weight"], dtype=np.float64)
                                      if cfg.get("level_weight") else None)
            self._aug_seed = int(cfg["seed"])
        except Exception as exc:                      # 配置坏了不要拖垮训练
            print(f"[degrade-aug] 解析环境变量失败，增强关闭：{exc}")

    def load_image(self, *args, **kwargs):
        image, hw_original, hw_resized = super().load_image(*args, **kwargs)
        prob = getattr(self, "_aug_prob", None)
        if image is None or prob is None or not getattr(self, "augment", False):
            return image, hw_original, hw_resized

        try:
            index = int(args[0]) if args else 0
            name = str(self.im_files[index])
        except Exception:
            name = "unknown"

        rng = np.random.default_rng(stable_seed(int(self._aug_seed), name, "degrade_aug"))
        if rng.random() >= prob:
            return image, hw_original, hw_resized

        names = self._aug_ops_name
        weights = self._aug_ops_weight
        op = names[int(rng.choice(len(names), p=weights))]

        level_w = getattr(self, "_aug_level_weight", None)
        if level_w is not None:
            level = LEVELS[int(rng.choice(len(LEVELS), p=level_w))]
        else:
            level = LEVELS[int(rng.integers(0, len(LEVELS)))]

        # Ultralytics 传进来的是 BGR，退化算子按 RGB 写
        rgb = image[:, :, ::-1]
        degraded, _ = degrade(rgb, op, level, seed=int(self._aug_seed), image_id=name)

        # 调试计数：设 SHIP_DEGRADE_AUG_DEBUG=1 时，每退退化 200 张打印一次。
        # 用于验证"增强到底有没有真的生效"——A1 第一次就是因为补丁没生效白跑了一轮。
        if os.environ.get("SHIP_DEGRADE_AUG_DEBUG"):
            self._dbg_count = getattr(self, "_dbg_count", 0) + 1
            if self._dbg_count % 200 == 0:
                print(f"[degrade-aug] 本 worker 已退化 {self._dbg_count} 张（最近：{op}/{level}）", flush=True)

        return np.ascontiguousarray(degraded[:, :, ::-1]), hw_original, hw_resized


def install(prob: float = 0.35, ops: dict[str, float] | None = None, seed: int = 20261121,
            level_weights: dict[str, float] | None = None) -> None:
    """把退化增强挂到 Ultralytics 的数据集构建流程上（只影响训练集）。"""
    global _INSTALLED
    import ultralytics.data.build as build_module

    if _INSTALLED:
        return

    ops = ops or {"low_light": 1.0}
    op_names = [name for name in ops if name in OPERATORS]
    if not op_names:
        raise ValueError(f"degrade_ops 里没有合法算子，收到 {list(ops)}")
    weights = np.array([float(ops[name]) for name in op_names], dtype=np.float64)
    weights = weights / weights.sum()

    level_weight = None
    if level_weights:
        arr = np.array([float(level_weights.get(name, 0.0)) for name in LEVELS], dtype=np.float64)
        if arr.sum() > 0:
            level_weight = (arr / arr.sum()).tolist()

    os.environ[_ENV_KEY] = json.dumps({
        "prob": float(prob),
        "ops_name": op_names,
        "ops_weight": weights.tolist(),
        "level_weight": level_weight,
        "seed": int(seed),
    })

    # 只要保证"构建数据集时用的是我们的子类"即可；参数由子类自己从环境变量读，
    # 不需要再包装 build_yolo_dataset（训练器是直接 import 该函数的，包装不到）。
    build_module.YOLODataset = DegradeYOLODataset
    _INSTALLED = True
    print(f"[degrade-aug] 已启用：prob={prob}  ops={ops}  levels={list(LEVELS)}")
