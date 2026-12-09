#!/usr/bin/env python3
"""困难场景合成退化算子库（反光/逆光/夜间/雨雾/低质压缩）。

用途
----
SeaShips 实测几乎没有夜间、逆光、雨雾样本（夜间 0.4%、逆光 0 张、强耀光 0.7%），
所以"针对复杂光照的改进"没法用真实数据验证。这里用可控的物理启发退化，
构造一组**固定种子、可逐张复现**的困难测试集。

设计原则
--------
1. **不改几何**：只动像素，不动框——退化后的标注可以直接复制原始标签。
2. **参数可复现**：每张图的随机参数由 `种子 + image_id + 算子名` 决定，
   换台机器重跑也是同一份结果。
3. **强度分三档**：light / medium / heavy，便于画"强度—精度"曲线。
4. **只用于评测与在线增强**：生成的困难集不并入训练集。

用法
----
    from src.datasets.degrade import degrade, OPERATORS, LEVELS
    out = degrade(image_rgb, "fog", "medium", seed=20261125, image_id="000001")
"""

from __future__ import annotations

import hashlib
from typing import Any

import cv2
import numpy as np

OPERATORS = ("low_light", "backlight", "glare", "fog", "rain", "low_quality")
LEVELS = ("light", "medium", "heavy")

# 每个算子每档的参数。数值经过目测标定：light 肉眼可辨但影响小，
# medium 明显退化，heavy 接近监控画质下限（仍保留可辨识轮廓）。
PARAMS: dict[str, dict[str, dict[str, float]]] = {
    # 夜间/黄昏：gamma 压暗 + 增益下降 + 传感器噪声 + 轻微冷色偏
    "low_light": {
        "light":  {"gamma": 0.85, "gain": 0.85, "noise": 2.0, "blue": 0.02},
        "medium": {"gamma": 0.62, "gain": 0.65, "noise": 6.0, "blue": 0.05},
        "heavy":  {"gamma": 0.42, "gain": 0.45, "noise": 12.0, "blue": 0.09},
    },
    # 逆光：整体欠曝，天空平滑提亮（不能用硬分段，会出现横向断层）
    "backlight": {
        "light":  {"gain": 0.72, "sky": 0.25},
        "medium": {"gain": 0.55, "sky": 0.40},
        "heavy":  {"gain": 0.40, "sky": 0.55},
    },
    # 耀光：水面的太阳反光带（竖向亮带 + 闪烁），不是几个圆斑
    "glare": {
        "light":  {"amp": 0.30, "band": 0.10, "vert_exp": 1.4},
        "medium": {"amp": 0.55, "band": 0.15, "vert_exp": 1.6},
        "heavy":  {"amp": 0.85, "band": 0.22, "vert_exp": 1.8},
    },
    # 雾/霾：大气散射模型 I = J·t + A·(1−t)，t = exp(−β·d)
    "fog": {
        "light":  {"beta": 0.9, "airlight": 0.72},
        "medium": {"beta": 1.8, "airlight": 0.82},
        "heavy":  {"beta": 3.0, "airlight": 0.90},
    },
    # 雨：方向性雨条（密度要低！否则像刮花胶片）+ 轻微压暗
    "rain": {
        "light":  {"density": 0.00006, "length": 0.020, "gain": 0.95, "alpha": 0.22},
        "medium": {"density": 0.00014, "length": 0.030, "gain": 0.90, "alpha": 0.30},
        "heavy":  {"density": 0.00030, "length": 0.045, "gain": 0.82, "alpha": 0.38},
    },
    # 低质监控：噪声 + JPEG 压缩
    "low_quality": {
        "light":  {"noise": 4.0, "quality": 45},
        "medium": {"noise": 9.0, "quality": 25},
        "heavy":  {"noise": 18.0, "quality": 12},
    },
}


def stable_seed(seed: int, image_id: str, operator: str) -> int:
    """跨进程、跨机器稳定的种子（不能用内置 hash，它每个进程都变）。"""
    digest = hashlib.md5(f"{seed}|{image_id}|{operator}".encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


def _to_float(image: np.ndarray) -> np.ndarray:
    return image.astype(np.float32) / 255.0


def _to_uint8(image: np.ndarray) -> np.ndarray:
    return np.clip(image * 255.0, 0, 255).astype(np.uint8)


def _apply_low_light(image: np.ndarray, param: dict[str, float], rng: np.random.Generator) -> np.ndarray:
    """夜间：gamma 压暗 + 增益 + 噪声 + 冷色偏。"""
    out = _to_float(image)
    out = np.power(out, param["gamma"]) * param["gain"]
    noise = rng.normal(0.0, param["noise"] / 255.0, out.shape[:2]).astype(np.float32)
    out = out + noise[..., None]
    out[..., 2] = out[..., 2] * (1.0 + param["blue"])   # B 通道略抬，模拟夜间冷色
    return _to_uint8(out)


def _apply_backlight(image: np.ndarray, param: dict[str, float], rng: np.random.Generator) -> np.ndarray:
    """逆光：整体欠曝，天空平滑提亮。

    注意：不要用「按行硬切再整体加亮」，那样会在切换行出现一条明显的横向断层。
    这里用连续的垂直权重 (1 - y/h)^1.2，从天空到水面平滑过渡。
    """
    out = _to_float(image) * param["gain"]
    height = out.shape[0]
    weight = np.power(np.linspace(1.0, 0.0, height, dtype=np.float32), 1.2)[:, None, None]
    out = out + param["sky"] * weight
    # 轻微泛光：亮区向外扩散，模拟镜头眩光
    blurred = cv2.GaussianBlur(out, (0, 0), 6)
    out = out + 0.25 * np.clip(blurred - out, 0, None)
    return _to_uint8(out)


def _apply_glare(image: np.ndarray, param: dict[str, float], rng: np.random.Generator) -> np.ndarray:
    """耀光：水面上的太阳反光带（竖向亮带 + 闪烁），比圆斑真实得多。"""
    out = _to_float(image)
    height, width = out.shape[:2]

    center_x = rng.uniform(0.2, 0.8) * width
    sigma_x = max(12.0, param["band"] * width)
    xs = np.arange(width, dtype=np.float32)[None, :]
    ys = np.arange(height, dtype=np.float32)[:, None]

    # 水平方向：以太阳位置为中心的窄带
    band = np.exp(-((xs - center_x) ** 2) / (2.0 * sigma_x ** 2))
    # 垂直方向：地平线以下（水面）才开始出现，越靠近底部越强
    vertical = np.clip((ys - height * 0.35) / (height * 0.65), 0.0, 1.0) ** param["vert_exp"]
    field = band * vertical

    # 闪烁：乘性噪声，模拟波峰反射的碎光
    sparkle = rng.normal(1.0, 0.45, (height, width)).astype(np.float32)
    sparkle = cv2.GaussianBlur(np.clip(sparkle, 0.0, 2.5), (0, 0), 1.2)

    add = param["amp"] * field * sparkle
    out = out + add[..., None]
    # 过亮处向亮度灰靠拢（镜面反射偏白、去饱和），保持 (H,W,3) 形状
    luminance = out.mean(axis=2, keepdims=True)
    over_mask = np.clip((out - 0.85) / 0.15, 0.0, 1.0)
    out = out * (1.0 - over_mask * 0.5) + luminance * (over_mask * 0.5)
    return _to_uint8(out)


def _apply_fog(image: np.ndarray, param: dict[str, float], rng: np.random.Generator) -> np.ndarray:
    """雾：大气散射模型，距离按垂直方向近似（越靠上越远）。"""
    out = _to_float(image)
    height = out.shape[0]
    depth = np.linspace(1.0, 0.15, height, dtype=np.float32)[:, None, None]
    transmission = np.exp(-param["beta"] * depth)
    airlight = param["airlight"] + rng.normal(0, 0.01)
    out = out * transmission + np.clip(airlight, 0, 1) * (1.0 - transmission)
    return _to_uint8(out)


def _apply_rain(image: np.ndarray, param: dict[str, float], rng: np.random.Generator) -> np.ndarray:
    """雨：稀疏的方向性雨条 + 压暗。

    密度必须低（每帧百余条即可）。早期版本用 3000+ 条，结果整张图变成"刮花胶片"，
    完全不像雨——这是最容易调错的一个参数。
    """
    out = _to_float(image) * param["gain"]
    height, width = out.shape[:2]

    layer = np.zeros((height, width), dtype=np.float32)
    count = max(20, int(param["density"] * height * width))
    length = max(3, int(param["length"] * height))
    angle = np.deg2rad(rng.uniform(6, 15))
    dx, dy = int(np.sin(angle) * length), int(np.cos(angle) * length)
    for _ in range(count):
        x = rng.integers(0, width)
        y = rng.integers(0, height)
        cv2.line(layer, (int(x), int(y)), (int(x + dx), int(y + dy)), float(rng.uniform(0.5, 1.0)), 1)

    rain_layer = cv2.GaussianBlur(layer, (3, 3), 0)
    out = out + rain_layer[..., None] * param["alpha"]
    return _to_uint8(out)


def _apply_low_quality(image: np.ndarray, param: dict[str, float], rng: np.random.Generator) -> np.ndarray:
    """低质监控：噪声 + JPEG 压缩。"""
    out = _to_float(image)
    noise = rng.normal(0.0, param["noise"] / 255.0, out.shape).astype(np.float32)
    out = _to_uint8(np.clip(out + noise, 0, 1))
    quality = int(param["quality"])
    ok, buffer = cv2.imencode(".jpg", cv2.cvtColor(out, cv2.COLOR_RGB2BGR), [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return out
    decoded = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    return cv2.cvtColor(decoded, cv2.COLOR_BGR2RGB)


_APPLIERS = {
    "low_light": _apply_low_light,
    "backlight": _apply_backlight,
    "glare": _apply_glare,
    "fog": _apply_fog,
    "rain": _apply_rain,
    "low_quality": _apply_low_quality,
}


def degrade(image_rgb: np.ndarray, operator: str, level: str, seed: int, image_id: str) -> tuple[np.ndarray, dict[str, Any]]:
    """对一张 RGB 图施加指定退化，返回 (退化图, 本次参数)。"""
    if operator not in OPERATORS:
        raise ValueError(f"未知退化：{operator}")
    if level not in LEVELS:
        raise ValueError(f"未知强度档：{level}")

    param = dict(PARAMS[operator][level])
    rng = np.random.default_rng(stable_seed(seed, image_id, operator))
    out = _APPLIERS[operator](image_rgb, param, rng)
    return out, param


def all_groups() -> list[tuple[str, str]]:
    """返回 (operator, level) 的 18 种组合，顺序固定便于复现。"""
    return [(op, level) for op in OPERATORS for level in LEVELS]
