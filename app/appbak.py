# -*- coding: utf-8 -*-
"""
================================================================================
 基于 YOLO + ResNet50 的船舶检测与细粒度分类系统  ——  Web 可视化界面（系统版 v1.0）
================================================================================

【这个文件现在是什么】
    一个可以独立运行的 Gradio 系统界面：图片检测、视频检测、参数调节、统计面板、
    图表、历史记录、CSV 导出、状态指示灯。

【图片与视频怎么走模型】
    DEMO_MODE = False（当前）：
        - 图片 → _predict_cascade() → src/inference/pipeline.py
        - 视频 → _process_video()  → src/inference/predictor.py（逐帧级联，H.264 写回）
    DEMO_MODE = True：
        仅用于没有权重时看界面，走 _PLACEHOLDER_predict() 伪数据。
    全文搜索 "★占位★" 可以找到仍保留的演示/占位代码。

【运行方式】
    python app/app.py
    然后浏览器打开  http://127.0.0.1:7860

【依赖】
    界面：gradio、numpy、Pillow、pandas
    真实推理：ultralytics、torch、torchvision、opencv-python
    （以上均已安装在 conda 环境 ship 中）

作者：（你的名字）    指导老师：（老师姓名）
学校：广州软件学院  电子信息与控制工程学院
================================================================================
"""

from __future__ import annotations

# ------------------------------------------------------------------------------
# 【导入区】标准库
# ------------------------------------------------------------------------------
import os                          # 路径拼接、目录创建、文件存在性检查
import csv                         # 读取离线评估产出的 metrics_summary.csv
import json                        # 读取离线评估产出的 cascade_report.json
import random                      # 生成占位伪数据时需要随机数
import sys                         # 把项目根目录加入 sys.path，才能 import src.*
import time                        # 统计推理耗时，对应任务书"单帧推理 ≤50ms"指标
from dataclasses import dataclass, field          # 定义数据契约（Detection / InferenceResult）
from datetime import datetime      # 历史记录的时间戳、导出文件名的时间后缀
from typing import Any, Dict, List, Optional, Tuple

# ------------------------------------------------------------------------------
# 【导入区】第三方库 —— 必需的
# ------------------------------------------------------------------------------
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

try:
    import gradio as gr
    HAS_GRADIO = True
except ImportError:                 # pragma: no cover
    HAS_GRADIO = False

# ------------------------------------------------------------------------------
# 【导入区】第三方库 —— 将来接入真实模型时才需要（现在故意不导入，保持轻量）
#
# ★占位★ 等到要接真模型时，把下面这几行取消注释：
#
#     import torch                              # PyTorch 框架
#     from ultralytics import YOLO              # YOLO 检测模型
#     from torchvision.models import resnet50   # ResNet50 分类模型
#     import cv2                                # OpenCV，视频逐帧读取
#     from src.inference.pipeline import predict as real_predict   # ★真正的级联推理入口
#
# 注意：这些包目前都还没装在环境里，现在导入会直接报错，所以先注释掉。
# ------------------------------------------------------------------------------


# ==============================================================================
# 第一部分：全局配置常量
# ==============================================================================

# ── 服务配置 ──────────────────────────────────────────────────────────────────
SERVER_PORT = 7860            # 已确认本机 7860 端口空闲，且是 Gradio 默认端口，冲突概率最低
SERVER_HOST = "127.0.0.1"     # 只允许本机访问；答辩演示或局域网访问时改成 "0.0.0.0"
SERVER_NAME = "船舶检测与细粒度分类系统"

# ── 演示模式开关 ★核心开关★ ───────────────────────────────────────────────────
#   True  = 使用本文件内的伪数据，界面可以完整演示（现在就是这个状态）
#   False = 走真实模型推理路径，此时必须先把 pipeline.py 和模型权重准备好，
#           并且把 _PLACEHOLDER_predict() 换成真实函数（见文件末尾的说明）
DEMO_MODE = False

# ── 目录路径 ──────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))          # .../船舶毕设/app
PROJECT_ROOT = os.path.dirname(BASE_DIR)                        # .../船舶毕设

# 让 app.py 能 import src.inference.pipeline（项目是普通目录，不是安装包）
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)
OUTPUT_IMG_DIR = os.path.join(PROJECT_ROOT, "outputs", "images")    # 检测结果图保存位置
OUTPUT_REC_DIR = os.path.join(PROJECT_ROOT, "outputs", "records")   # 检测记录 CSV 保存位置
OUTPUT_VIDEO_DIR = os.path.join(PROJECT_ROOT, "outputs", "videos")  # 视频处理结果保存位置
WEIGHTS_DIR = os.path.join(PROJECT_ROOT, "weights")                 # 模型权重目录

from src.utils import recorder  # noqa: E402  # 历史记录 CSV 持久化

# ── 模型权重路径 ★占位★ ───────────────────────────────────────────────────────
# 这两个文件现在还不存在，将来训练完会自动出现在 weights/ 目录下。
# 训练产出位置：
#   YOLO 检测权重  → 由 src/train/train_yolo.py 训练得到（Ultralytics 默认存到 runs/detect/train/weights/best.pt）
#   ResNet50 权重  → 由 src/train/train_resnet.py 训练得到
# 建议训练完手动复制/移动到下面这两个路径，保持全项目路径统一。
YOLO_WEIGHTS = os.path.join(WEIGHTS_DIR, "best.pt")                    # ★占位★ YOLO 检测权重
RESNET_WEIGHTS = os.path.join(WEIGHTS_DIR, "resnet50_best.pth")        # ★占位★ ResNet50 分类权重

# ── 类别定义 ★占位★ 必须和 configs/data.yaml 里的 names 完全一致 ───────────────
# 说明：这里分成"粗类别"和"细分类别"两套，正是本课题级联结构的体现。
#   第一级 YOLO   → 输出粗类别（det_class），任务是"找到船"
#   第二级 ResNet50 → 输出细分类别（fine_class），任务是"分清是什么船"
#
# ★占位★ 将来必须以 configs/data.yaml 和分类数据集的文件夹名为准，
#         这里只是按任务书要求暂定的占位定义，类别合并/调整后要同步修改。
DET_CLASSES: List[str] = ["cargo", "fishing", "passenger", "ship"]

# 粗类别 id → 中文名（界面上显示用）
# 说明：YOLO 实际只输出一个类别 ship（船型由 ResNet50 决定）。
# 这里保留 cargo/fishing/passenger 是因为界面按"粗类别"配色和统计更易读，
# 它们由 pipeline 根据细分类别聚合而来；分类失败的目标归为 ship（"船舶"）。
DET_CLASS_CN: Dict[str, str] = {
    "cargo":     "货船",
    "fishing":   "渔船",
    "passenger": "客船",
    "ship":      "船舶（类型未知）",
}

# 细分类别 → 中文名（ResNet50 的输出空间）
# ★必须与 src/models/resnet50_classifier.py 的 CLASS_NAMES 完全一致★
# 改动前先确认分类数据集目录名和训练好的权重，否则会类别错位。
FINE_CLASS_CN: Dict[str, str] = {
    "ore_carrier":        "矿砂船",
    "bulk_cargo_carrier": "散货船",
    "general_cargo_ship": "普通货船",
    "container_ship":     "集装箱船",
    "fishing_boat":       "渔船",
    "passenger_ship":     "客船",
}

# 细分类别 → 它属于哪个粗类别（用于界面聚合显示与配色）
FINE_TO_DET: Dict[str, str] = {
    "ore_carrier": "cargo",
    "bulk_cargo_carrier": "cargo",
    "general_cargo_ship": "cargo",
    "container_ship": "cargo",
    "fishing_boat": "fishing",
    "passenger_ship": "passenger",
}

# ── 视觉配色 ─────────────────────────────────────────────────────────────────
# 类别 → 检测框颜色。用不同颜色区分船型，答辩演示时一眼就能看出分类结果。
CLASS_COLORS: Dict[str, Tuple[int, int, int]] = {
    "cargo":     (56, 132, 255),    # 蓝色
    "fishing":   (0, 200, 160),     # 青绿
    "passenger": (255, 152, 0),     # 橙色
    "ship":      (150, 150, 160),   # 灰色：检测到船但类型未知
}
DEFAULT_BOX_COLOR = (255, 90, 120)  # 遇到未知类别时的兜底颜色

# ── 分类被阈值拒绝时的哨兵值 ──────────────────────────────────────────────────
# 【为什么需要这个】
#   当 ResNet50 的分类置信度低于 cls_conf 阈值时，我们把这个目标标记为"未识别"。
#   此时它的 fine_conf 不能用 0.0 —— 因为 0.0 在统计时会被当成"模型给出了一个
#   0% 置信度的判断"，画到置信度分布图上就会在 0.0-0.2 区间凭空多出一根柱子，
#   严重误导分析（这两件事含义完全不同：一个是"判断了但没把握"，一个是"没敢判断"）。
#   所以用一个不可能自然出现的负值 -1.0 作为"未识别"的哨兵值，
#   所有统计逻辑（平均值、直方图、明细表）都必须显式排除这个值。
# ★占位★ 将来 pipeline.py 也必须遵守这个约定：未识别的目标 fine_conf = UNKNOWN_CONF
UNKNOWN_CONF = -1.0


# ==============================================================================
# 第二部分：数据契约（Data Contract）★这是整个项目最重要的设计★
# ==============================================================================
#
# 【为什么要有这一部分】
#   Web 界面不直接认识 YOLO，也不直接认识 ResNet50。
#   它只认识下面这几个 dataclass 的结构。
#   只要将来 pipeline.py 返回的东西和下面定义的一模一样，
#   这个 app.py 就一行都不用改。
#
# 【将来对接约定】★占位★
#   src/inference/pipeline.py 里必须定义/返回同样结构的对象：
#
#       def predict(image_rgb, det_conf, iou_thres, cls_conf) -> InferenceResult:
#           ...
#
#   其中 image_rgb 是 numpy.ndarray，形状 (H, W, 3)，RGB，dtype=uint8
#   （也就是 Gradio 的 gr.Image(type="numpy") 直接给你的那种格式）
# ------------------------------------------------------------------------------

@dataclass
class Detection:
    """单个船舶目标的检测 + 分类结果。"""
    box: Tuple[int, int, int, int]   # 检测框 (x1, y1, x2, y2)，左上角 + 右下角，单位像素
    det_class: str                   # YOLO 输出的粗类别，取值见 DET_CLASSES
    det_conf: float                  # YOLO 检测置信度，0~1
    fine_class: str                  # ResNet50 输出的细分类别，取值见 FINE_CLASS_CN
    fine_conf: float                 # ResNet50 分类置信度，0~1

    # ↓ 下面两个是"派生字段"，方便画图时直接用，pipeline 也可以选择自己填
    @property
    def det_class_cn(self) -> str:
        """粗类别中文名，例如 'cargo' → '货船'。"""
        return DET_CLASS_CN.get(self.det_class, self.det_class)

    @property
    def fine_class_cn(self) -> str:
        """细分类别中文名，例如 'container_ship' → '集装箱船'。"""
        return FINE_CLASS_CN.get(self.fine_class, self.fine_class)


@dataclass
class InferenceResult:
    """一次推理（一张图）的完整结果。这是 app 层唯一需要认识的返回类型。"""
    image: np.ndarray                        # 画好检测框的结果图，(H, W, 3) uint8 RGB
    detections: List[Detection] = field(default_factory=list)   # 所有检测到的目标
    elapsed_ms: float = 0.0                  # 端到端耗时（毫秒），对应任务书 ≤50ms 指标
    stats: Dict[str, Any] = field(default_factory=dict)          # 统计信息，见下方说明
    # stats 建议包含的键（★占位★ 将来 pipeline.py 请按这个填）：
    #   "num_total"     : int   检测到的船舶总数
    #   "num_by_class"  : dict  各粗类别数量，例如 {"cargo": 3, "fishing": 1}
    #   "avg_det_conf"  : float 平均检测置信度
    #   "avg_fine_conf" : float 平均分类置信度
    #   "fps"           : float 处理帧率（视频模式下有意义，单图可为 1000/elapsed_ms）
    #   "backend"       : str   实际使用的推理后端，例如 "YOLOv8s + ResNet50"


# ==============================================================================
# 第三部分：【占位实现区】★将来接真模型时，主要就是改这一区★
# ==============================================================================

# ------------------------------------------------------------------------------
# 3.1 模型加载 ★占位★
# ------------------------------------------------------------------------------
# 【将来这里需要什么】
#   需要两个文件真实存在：
#       weights/best.pt                ← YOLO 检测权重
#       weights/resnet50_best.pth      ← ResNet50 分类权重
#   需要的变量：
#       yolo_model   : ultralytics.YOLO 实例
#       resnet_model : torchvision ResNet50 实例（已加载 state_dict，已 .eval()，已 .cuda()）
#       device       : torch.device，例如 torch.device("cuda:0")
#   需要做的事：
#       1. 检查权重文件是否存在，不存在就给出清晰的错误提示（不要让界面崩掉）
#       2. 加载模型，切到推理模式，如有 GPU 就送到 GPU
#       3. 把 device 信息返回给界面，让状态指示灯能显示"运行设备"
#
# 【将来代码长这样（取消注释即可）】
#   from ultralytics import YOLO
#   import torch
#   yolo_model = YOLO(YOLO_WEIGHTS)
#   resnet_model = build_resnet(num_classes=len(FINE_CLASS_CN), pretrained=False)
#   resnet_model.load_state_dict(torch.load(RESNET_WEIGHTS, map_location="cpu"))
#   device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
#   yolo_model.to(device); resnet_model.to(device).eval()
# ------------------------------------------------------------------------------

# 全局模型句柄。现在是 None，表示"没有加载任何真实模型"。
# 将来加载成功后，这里会变成真实的模型对象。
_yolo_model = None        # ★占位★ 将来是 ultralytics.YOLO 实例
_resnet_model = None      # ★占位★ 将来是 torchvision ResNet50 实例
_device = None            # 运行设备（由 pipeline 报告）
_PIPELINE_ERROR: Optional[str] = None   # 管线加载失败时的原因，用于状态灯提示


def _try_load_pipeline():
    """尝试构建级联管线。失败时记录原因并返回 None，绝不让界面崩掉。"""
    global _PIPELINE_ERROR
    try:
        from src.inference.pipeline import get_pipeline
        return get_pipeline()
    except Exception as exc:                      # 权重缺失、显存不足、依赖缺失等
        _PIPELINE_ERROR = f"{type(exc).__name__}: {exc}"
        return None


def check_model_status() -> Dict[str, Any]:
    """
    检查模型/权重是否就绪，供界面顶部的状态指示灯使用。

    现在会真的去加载一次级联管线（结果缓存），所以指示灯反映的是
    "能不能真的推理"，而不只是"文件在不在"。

    返回值结构（界面依赖这个结构，改动要同步改 render_status_lights）：
        {
          "yolo":     {"ok": bool, "text": str},   # YOLO 检测模型状态
          "resnet":   {"ok": bool, "text": str},   # ResNet50 分类模型状态
          "device":   {"ok": bool, "text": str},   # 运行设备状态
        }
    """
    global _device

    yolo_ok = os.path.isfile(YOLO_WEIGHTS)
    resnet_ok = os.path.isfile(RESNET_WEIGHTS)

    pipeline = None
    if yolo_ok and resnet_ok and not DEMO_MODE:
        pipeline = _try_load_pipeline()

    if pipeline is not None:
        _device = pipeline.device

    # ── YOLO 状态 ──
    if not yolo_ok:
        yolo_text = "YOLO 权重未就绪（等待 weights/best.pt）"
    elif pipeline is not None:
        yolo_text = "YOLO 检测模型已加载"
    else:
        yolo_text = f"YOLO 权重存在但加载失败：{_PIPELINE_ERROR or '见启动日志'}"

    # ── ResNet50 状态 ──
    if not resnet_ok:
        resnet_text = "ResNet50 权重未就绪（等待 weights/resnet50_best.pth）"
    elif pipeline is not None:
        resnet_text = "ResNet50 分类器已加载"
    else:
        resnet_text = f"ResNet50 权重存在但加载失败：{_PIPELINE_ERROR or '见启动日志'}"

    # ── 设备状态 ──
    if DEMO_MODE:
        device_ok, device_text = False, "运行设备：演示模式（未加载模型）"
    elif _device is not None:
        device_ok, device_text = True, f"运行设备：{_device}"
    else:
        device_ok, device_text = False, "运行设备：未就绪"

    return {
        "yolo":   {"ok": yolo_ok and pipeline is not None,   "text": yolo_text},
        "resnet": {"ok": resnet_ok and pipeline is not None, "text": resnet_text},
        "device": {"ok": device_ok, "text": device_text},
    }


# ------------------------------------------------------------------------------
# 3.2 核心推理函数 ★占位★ —— 整个文件里将来最需要改的一个函数
# ------------------------------------------------------------------------------
def _PLACEHOLDER_predict(
    image_rgb: np.ndarray,
    det_conf: float = 0.25,
    iou_thres: float = 0.45,
    cls_conf: float = 0.50,
    realistic: bool = True,
) -> InferenceResult:
    """
    【现在是假的】返回一份伪检测结果，让界面能完整演示。
    【将来是真的】这个函数体整体替换为调用 pipeline.py。

    ★★★ 将来接真模型时，把这个函数体替换成下面这三行就行 ★★★

        from src.inference.pipeline import predict as real_predict
        return real_predict(image_rgb,
                            det_conf=det_conf,
                            iou_thres=iou_thres,
                            cls_conf=cls_conf)

    参数说明（和 pipeline.predict 的签名保持一致）：
        image_rgb : np.ndarray  (H, W, 3) uint8 RGB 格式的输入图像
        det_conf  : float       YOLO 检测置信度阈值。调高 → 误检减少、漏检增多
        iou_thres : float       NMS 的 IoU 阈值。调高 → 重叠框保留更多
        cls_conf  : float       ResNet50 分类置信度阈值。低于此值的分类结果被标记为"未识别"
        realistic : bool        仅占位阶段使用的参数。
                                True  = 检测框优先对齐示例图里真实画出来的船（演示截图更可信）
                                False = 完全随机撒框（用来测试极端布局下界面会不会崩）
                                ★接入真实模型时这个参数应删除。★

    返回：
        InferenceResult 对象，结构见本文件第二部分"数据契约"

    伪数据的生成逻辑（顺便模拟了阈值的作用，方便你调滑块时看到变化）：
        1. 决定图上有几个目标（1~6 个）
        2. 每个目标一个位置和大小、一个粗类别
        3. 检测置信度随机生成，并按 det_conf 阈值过滤
        4. 分类置信度随机生成，并按 cls_conf 阈值过滤（低于阈值则标为"未识别"）
        5. 把框画到图上，返回 InferenceResult
    """
    t_start = time.perf_counter()          # 开始计时，对应任务书"单帧检测耗时"指标

    h, w = image_rgb.shape[:2]
    rng = random.Random()                  # 每次调用都用新的随机源，保证每次结果不同

    # ── 第一步：生成候选框位置 ──
    boxes: List[Tuple[int, int, int, int]] = []

    if realistic:
        # 优先使用示例图里"真实画了船"的位置作为锚点，让检测框落在船上而不是空白水面。
        # 每个锚点加一点随机抖动，模拟真实模型框位置不会完全贴合。
        for (ax1, ay1, ax2, ay2) in _ship_anchors_for_placeholder(w, h):
            jx = max(2, int((ax2 - ax1) * 0.16))
            jy = max(2, int((ay2 - ay1) * 0.20))
            boxes.append((
                max(0,     ax1 + rng.randint(-jx, jx)),
                max(0,     ay1 + rng.randint(-jy, jy)),
                min(w - 1, ax2 + rng.randint(-jx, jx)),
                min(h - 1, ay2 + rng.randint(-jy, jy)),
            ))

    # 再补 0~1 个随机框，模拟画面上的其他目标。
    # 注意：这些框被限制在海面区域（画面下方 45%），因为真实水域监控里
    #       船舶不可能出现在天空区域。如果随手撒满全图，演示截图会出现
    #       "框漂在天上"的荒谬结果，反而降低可信度。
    for _ in range(rng.randint(0, 1)):
        bw = rng.randint(int(w * 0.09), int(w * 0.20))       # 框宽
        bh = rng.randint(int(h * 0.06), int(h * 0.14))       # 框高
        # 竖直方向限制在海面区域：从 48% 高度开始，到画面底部为止
        y_min = int(h * 0.48)
        x1 = rng.randint(0, max(1, w - bw - 1))
        y1 = rng.randint(y_min, max(y_min + 1, h - bh - 1))
        boxes.append((x1, y1, min(w - 1, x1 + bw), min(h - 1, y1 + bh)))

    # ── 第二步：为每个候选框生成完整的检测+分类结果 ──
    detections: List[Detection] = []

    for (x1, y1, x2, y2) in boxes:
        # 随机一个粗类别
        det_cls = rng.choice(DET_CLASSES)

        # 随机一个检测置信度，并按阈值过滤（模拟真实模型被阈值筛掉的情况）
        det_c = rng.uniform(0.30, 0.98)
        if det_c < det_conf:
            continue                                          # 低于检测阈值 → 这个目标不显示

        if det_cls == "ship":
            # "ship" 表示"检测到船但类型未知"，对应 fine_class="unknown"。
            # 不能硬塞一个细分类别，否则 FINE_TO_DET 映射会矛盾。
            fine_cls, fine_c = "unknown", UNKNOWN_CONF
        else:
            # 从这个粗类别下辖的细分类别里挑一个
            candidates = [k for k, v in FINE_TO_DET.items() if v == det_cls]
            fine_cls = rng.choice(candidates)

            # 随机一个分类置信度，并按阈值过滤
            fine_c = rng.uniform(0.35, 0.99)
            if fine_c < cls_conf:
                # ★设计说明★ 分类置信度低于阈值时不丢弃这个目标，而是标记为"未识别"。
                # 理由：船已经检测到了，只是分不清类型，这个信息对使用者有价值，不应该消失。
                # fine_conf 用 UNKNOWN_CONF (-1.0) 哨兵值，统计时必须排除（见 UNKNOWN_CONF 定义处说明）。
                fine_cls, fine_c = "unknown", UNKNOWN_CONF

        detections.append(Detection(
            box=(x1, y1, x2, y2),
            det_class=det_cls,
            det_conf=round(det_c, 4),
            fine_class=fine_cls,
            fine_conf=round(fine_c, 4),
        ))

    # ── 把框画到图上（真实的绘制逻辑就在这里，将来可以直接复用） ──
    vis_image = draw_detections(image_rgb, detections)

    # ── 统计信息 ──
    num_by_class: Dict[str, int] = {}
    for d in detections:
        num_by_class[d.det_class] = num_by_class.get(d.det_class, 0) + 1

    # ── 汇总细分类别的有效置信度 ──
    # 注意：这里用 d.fine_class != "unknown" 排除未识别的目标，
    #       而不是用 fine_conf > 0 判断，因为哨兵值 UNKNOWN_CONF 是 -1.0。
    valid_fine = [d.fine_conf for d in detections if d.fine_class != "unknown"]

    elapsed_ms = (time.perf_counter() - t_start) * 1000.0   # 真实的计算耗时

    # ★说明★ 伪数据的真实耗时只有零点几毫秒，不像真实推理（几十毫秒）。
    # 为了让界面上的"耗时/帧率"看起来像真的，这里加一个模拟的基准耗时。
    # 将来接真模型后，把下面这一行删掉，直接用真实的 elapsed_ms 即可。
    elapsed_ms += rng.uniform(22.0, 45.0)

    stats = {
        "num_total":     len(detections),
        "num_by_class":  num_by_class,
        "num_by_fine":   _count_fine(detections),
        "avg_det_conf":  round(float(np.mean([d.det_conf for d in detections])), 4) if detections else 0.0,
        "avg_fine_conf": round(float(np.mean(valid_fine)), 4) if valid_fine else 0.0,
        "fps":           round(1000.0 / elapsed_ms, 1) if elapsed_ms > 0 else 0.0,
        "backend":       "演示数据（未接入真实模型）",
    }

    return InferenceResult(
        image=vis_image,
        detections=detections,
        elapsed_ms=round(elapsed_ms, 2),
        stats=stats,
    )


def _cascade_to_detections(cascade: Any) -> List[Detection]:
    """把 pipeline.CascadeResult 翻译成界面认识的数据契约。

    图片和视频共用这一个转换函数，避免两处逻辑漂移：
    - 分类被阈值拒绝时，fine_class 填 "unknown"，fine_conf 填 UNKNOWN_CONF(-1.0)；
    - 粗类别由 pipeline 的 coarse_class 给出（cargo / fishing / passenger / ship）。
    """
    detections: List[Detection] = []
    for item in cascade.detections:
        if item.fine_class:
            fine_cls, fine_conf = item.fine_class, round(float(item.fine_conf), 4)
        else:
            fine_cls, fine_conf = "unknown", UNKNOWN_CONF
        detections.append(Detection(
            box=item.box,
            det_class=item.coarse_class,
            det_conf=round(float(item.det_conf), 4),
            fine_class=fine_cls,
            fine_conf=fine_conf,
        ))
    return detections


def _draw_cascade_frame(image_rgb: np.ndarray, cascade: Any) -> np.ndarray:
    """视频逐帧绘制：复用图片路径的 draw_detections（中文标签、配色一致）。"""
    return draw_detections(image_rgb, _cascade_to_detections(cascade))


def _predict_cascade(
    image_rgb: np.ndarray,
    det_conf: float = 0.25,
    iou_thres: float = 0.45,
    cls_conf: float = 0.50,
) -> InferenceResult:
    """真实推理：调用 src/inference/pipeline.py 的级联管线。

    这里只做一件事——把 pipeline 的结果翻译成界面认识的数据契约
    （Detection / InferenceResult），界面其余代码一行都不用改。

    与占位实现的约定保持一致：
    - 分类被阈值拒绝时，fine_class 填 "unknown"，fine_conf 填 UNKNOWN_CONF(-1.0)；
    - 返回的 image 是**已经画好框**的图，调用方直接显示即可。
    """
    from src.inference.pipeline import get_pipeline

    pipeline = get_pipeline()
    cascade = pipeline.predict(
        image_rgb, det_conf=det_conf, iou_thres=iou_thres, cls_conf=cls_conf
    )

    detections: List[Detection] = _cascade_to_detections(cascade)

    vis_image = draw_detections(image_rgb, detections)

    num_by_class: Dict[str, int] = {}
    for det in detections:
        num_by_class[det.det_class] = num_by_class.get(det.det_class, 0) + 1

    # 排除"未识别"的哨兵值，否则平均值会被 -1.0 拉低
    valid_fine = [d.fine_conf for d in detections if d.fine_class != "unknown"]

    elapsed_ms = cascade.elapsed_ms
    stats = {
        "num_total":     len(detections),
        "num_by_class":  num_by_class,
        "num_by_fine":   _count_fine(detections),
        "avg_det_conf":  round(float(np.mean([d.det_conf for d in detections])), 4) if detections else 0.0,
        "avg_fine_conf": round(float(np.mean(valid_fine)), 4) if valid_fine else 0.0,
        "fps":           round(1000.0 / elapsed_ms, 1) if elapsed_ms > 0 else 0.0,
        "backend":       cascade.backend,
    }

    return InferenceResult(
        image=vis_image,
        detections=detections,
        elapsed_ms=round(elapsed_ms, 2),
        stats=stats,
    )


def _run_inference(
    image_rgb: np.ndarray,
    det_conf: float = 0.25,
    iou_thres: float = 0.45,
    cls_conf: float = 0.50,
) -> InferenceResult:
    """推理入口：按 DEMO_MODE 选择真实管线或演示伪数据。

    保留演示模式是为了"没有权重时也能看界面"，
    正式运行时 DEMO_MODE=False，走 _predict_cascade。
    """
    if DEMO_MODE:
        return _PLACEHOLDER_predict(image_rgb, det_conf=det_conf,
                                    iou_thres=iou_thres, cls_conf=cls_conf)
    return _predict_cascade(image_rgb, det_conf=det_conf,
                            iou_thres=iou_thres, cls_conf=cls_conf)


def _count_fine(detections: List[Detection]) -> Dict[str, int]:
    """辅助函数：统计各细分类别的数量。"""
    result: Dict[str, int] = {}
    for d in detections:
        result[d.fine_class] = result.get(d.fine_class, 0) + 1
    return result


# ------------------------------------------------------------------------------
# 3.3 视频处理（D3）
# ------------------------------------------------------------------------------
def _process_video(
    video_path: str,
    det_conf: float = 0.25,
    iou_thres: float = 0.45,
    cls_conf: float = 0.50,
    progress: Optional[Any] = None,
) -> Any:
    """视频处理入口：调用 src/inference/predictor.py 的真实实现。

    分工：
    - predictor.process_video 负责解码、逐帧级联推理、写回 mp4、统计；
    - 本函数只负责传入项目输出目录和中文绘制回调，保持 app.py 与推理模块解耦。

    返回 predictor.VideoProcessResult（含 output_path 与 stats）。
    """
    from src.inference.predictor import process_video

    return process_video(
        video_path,
        det_conf=det_conf,
        iou_thres=iou_thres,
        cls_conf=cls_conf,
        output_dir=os.path.join(PROJECT_ROOT, "outputs", "videos"),
        progress=progress,
        draw_fn=_draw_cascade_frame,
    )


# ==============================================================================
# 第四部分：可视化辅助函数（这些是真实逻辑，将来可以直接复用，不属于占位）
# ==============================================================================

def draw_detections(image_rgb: np.ndarray, detections: List[Detection]) -> np.ndarray:
    """
    把检测框和标签画到图上。

    【为什么用 PIL 而不是 OpenCV】
        因为标签里有中文（"货船"、"集装箱船"）。OpenCV 的 putText 不支持中文，
        会显示成一串问号。PIL 配合中文字体可以正常显示。
        ★注意★ 这里依赖系统里的中文字体（下面按优先级尝试几个 Windows 自带字体）。
        如果将来在 Linux 服务器上部署，需要改成 Noto Sans CJK 或自带一个字体文件。

    参数：
        image_rgb  : (H, W, 3) uint8 RGB 原图
        detections : 检测结果列表

    返回：
        画好框的新图（不会修改原图）
    """
    canvas = Image.fromarray(image_rgb.copy()).convert("RGB")
    draw = ImageDraw.Draw(canvas)

    # ── 尝试加载中文字体，按优先级找第一个存在的 ──
    font = _load_cjk_font(size=max(14, canvas.width // 55))
    small_font = _load_cjk_font(size=max(12, canvas.width // 70))

    for det in detections:
        x1, y1, x2, y2 = det.box
        color = CLASS_COLORS.get(det.det_class, DEFAULT_BOX_COLOR)

        # ── 画半透明填充，让目标区域更醒目（先画在透明层上再合成） ──
        overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
        ov_draw = ImageDraw.Draw(overlay)
        ov_draw.rectangle([x1, y1, x2, y2], fill=color + (48,))     # 48 是透明度（0~255）
        canvas = Image.alpha_composite(canvas.convert("RGBA"), overlay).convert("RGB")
        draw = ImageDraw.Draw(canvas)

        # ── 画检测框边框 ──
        draw.rectangle([x1, y1, x2, y2], outline=color, width=max(2, canvas.width // 400))

        # ── 组织标签文字：两行，第一行粗类别+检测置信度，第二行细分类别+分类置信度 ──
        line1 = f"{det.det_class_cn} {det.det_conf:.2f}"
        if det.fine_class == "unknown":
            line2 = "细分类：未识别"
        else:
            line2 = f"{det.fine_class_cn} {det.fine_conf:.2f}"

        # ── 算标签框大小（标签默认画在检测框上方，上方空间不够就画到框内顶部） ──
        box_w = max(_text_width(draw, line1, font), _text_width(draw, line2, small_font)) + 12
        box_h = _text_height(font) + _text_height(small_font) + 10
        ty1 = y1 - box_h
        if ty1 < 0:                        # 上方贴边了，改画在框内
            ty1 = y1
        ty2 = ty1 + box_h
        tx2 = x1 + box_w

        # ── 画标签底色块（用类别色，实心），再写白字 ──
        draw.rectangle([x1, ty1, tx2, ty2], fill=color)
        draw.text((x1 + 6, ty1 + 3), line1, fill=(255, 255, 255), font=font)
        draw.text((x1 + 6, ty1 + 5 + _text_height(font)), line2,
                  fill=(255, 255, 255), font=small_font)

    return np.asarray(canvas)


def _load_cjk_font(size: int):
    """
    按优先级尝试加载系统中文字体，失败则回退到 PIL 默认字体。
    ★占位提示★ 将来如果要保证跨平台一致性，建议把一个 .ttf 字体文件放进 assets/ 目录，
               然后固定加载它，而不是依赖系统字体。
    """
    candidates = [
        r"C:\Windows\Fonts\msyh.ttc",      # 微软雅黑
        r"C:\Windows\Fonts\msyhbd.ttc",    # 微软雅黑 Bold
        r"C:\Windows\Fonts\simhei.ttf",    # 黑体
        r"C:\Windows\Fonts\simsun.ttc",    # 宋体
    ]
    for path in candidates:
        if os.path.isfile(path):
            try:
                from PIL import ImageFont
                return ImageFont.truetype(path, size=size)
            except Exception:
                continue
    from PIL import ImageFont
    return ImageFont.load_default()


def _text_width(draw: ImageDraw.ImageDraw, text: str, font) -> int:
    """安全地测量文字宽度（兼容不同 Pillow 版本）。"""
    try:
        return int(draw.textlength(text, font=font))
    except Exception:
        return len(text) * 8


def _text_height(font) -> int:
    """安全地测量文字高度。"""
    try:
        return int(font.size * 1.35)
    except Exception:
        return 16


def _ship_anchors_for_placeholder(width: int, height: int) -> List[Tuple[int, int, int, int]]:
    """
    返回示例图里那两艘"船"的粗略位置，供占位推理对齐使用。

    【为什么需要这个】
        示例图是由 make_placeholder_ship_image() 画的，船的位置是已知的。
        如果占位推理把检测框随机撒在空白水面上（没有一个框住船），
        演示截图会显得非常假。所以这里把已知位置作为"锚点"提供给占位推理，
        让框落在真正有船的地方，视觉上才可信。

        锚点坐标的推导方式与 make_placeholder_ship_image() 里的 draw_ship() 对应：
            draw_ship(cx=w*0.30, cy=h*0.52, scale=1.5)   → 近处大船
            draw_ship(cx=w*0.72, cy=h*0.47, scale=0.85)  → 远处小船
        船体范围大致是：水平 ±(60*scale)，垂直 -35*scale ~ +26*scale。

    ★占位★ 接入真实模型后本函数应删除 —— 真实 YOLO 会自己给出准确的位置。
    """
    w, h = width, height
    anchors: List[Tuple[int, int, int, int]] = []

    for cx_ratio, cy_ratio, scale in [(0.30, 0.52, 1.5), (0.72, 0.47, 0.85)]:
        cx = int(w * cx_ratio)
        cy = int(h * cy_ratio)
        half_w = int(62 * scale)
        top = int(cy - 36 * scale)
        bottom = int(cy + 26 * scale)
        anchors.append((max(0, cx - half_w), max(0, top),
                        min(w - 1, cx + half_w), min(h - 1, bottom)))
    return anchors


def make_placeholder_ship_image(width: int = 960, height: int = 540) -> np.ndarray:
    """
    生成一张"假的监控画面"作为演示用图片。

    【为什么需要它】
        现在你手上还没有数据集图片，但界面需要一个输入才能演示。
        这个函数用代码画出一张酷似近岸水域监控画面的图：
            上方是天空（带渐变），中间是海平线，下方是海面（带波纹和反光条纹）。
        特意画了水面反光条纹 —— 因为"水面反光干扰"正是本课题要解决的核心难点，
        用这张图演示也和课题背景呼应。

    ★占位★ 将来有了真实数据集图片后，这个函数可以删掉，
           改成从 assets/ 目录加载一张真实样例图。
    """
    img = Image.new("RGB", (width, height), (0, 0, 0))
    draw = ImageDraw.Draw(img)

    horizon = int(height * 0.42)          # 海平线位置

    # ── 天空：从深蓝紫到浅蓝的垂直渐变（模拟黄昏/晨昏光照，正好是困难场景之一） ──
    for y in range(horizon):
        ratio = y / max(1, horizon)
        r = int(28 + ratio * 90)
        g = int(42 + ratio * 110)
        b = int(78 + ratio * 120)
        draw.line([(0, y), (width, y)], fill=(r, g, b))

    # ── 海面：由远及近逐渐变深 ──
    for y in range(horizon, height):
        ratio = (y - horizon) / max(1, height - horizon)
        r = int(16 + ratio * 14)
        g = int(52 + ratio * 34)
        b = int(88 + ratio * 52)
        draw.line([(0, y), (width, y)], fill=(r, g, b))

    # ── 海面上的波纹 + 反光条纹（模拟太阳耀光，这是本课题要对抗的干扰） ──
    rng = random.Random(20261010)         # 固定随机种子，保证每次生成的图一样
    for _ in range(90):
        y = rng.randint(horizon + 4, height - 2)
        depth = (y - horizon) / max(1, height - horizon)
        x = rng.randint(0, width)
        length = rng.randint(int(30 * depth), int(220 * depth) + 30)
        brightness = rng.randint(60, 190)
        # 越靠近海平线的反光越亮（模拟镜面反射），越近处越暗
        alpha = int(brightness * (1.0 - depth * 0.55))
        draw.line(
            [(x, y), (min(width, x + length), y + rng.choice([-1, 0, 0, 1]))],
            fill=(alpha + 60, alpha + 90, alpha + 100),
            width=1,
        )

    # ── 画两艘"船"的剪影，让画面像真的有船 ──
    def draw_ship(cx: int, cy: int, scale: float, color=(38, 44, 58)) -> None:
        """在 (cx, cy) 处画一艘简易船体：梯形船身 + 上层建筑 + 桅杆。"""
        w = int(120 * scale)
        h = int(24 * scale)
        # 船身（下宽上窄的梯形，看起来像船）
        draw.polygon([
            (cx - w // 2, cy),
            (cx + w // 2, cy),
            (cx + int(w * 0.36), cy + h),
            (cx - int(w * 0.36), cy + h),
        ], fill=color)
        # 上层建筑
        draw.rectangle(
            [cx - int(w * 0.16), cy - int(h * 1.1), cx + int(w * 0.22), cy],
            fill=tuple(min(255, c + 22) for c in color),
        )
        # 桅杆
        draw.line([(cx - int(w * 0.34), cy), (cx - int(w * 0.34), cy - int(h * 1.7))],
                  fill=color, width=max(1, int(scale * 2)))

    draw_ship(cx=int(width * 0.30), cy=int(height * 0.52), scale=1.5)   # 近处大船
    draw_ship(cx=int(width * 0.72), cy=int(height * 0.47), scale=0.85)  # 远处小船

    # ── 轻微模糊一下，让它看起来更像监控视频截图，而不是矢量图 ──
    img = img.filter(ImageFilter.GaussianBlur(radius=0.6))

    return np.asarray(img)


# ==============================================================================
# 第五部分：界面 HTML 片段生成函数
# ==============================================================================

# ------------------------------------------------------------------------------
# 5.0 区块标题 + 用途说明
# ------------------------------------------------------------------------------
def panel_head(title: str, note: str) -> str:
    """
    生成"区块标题 + 一句用途说明"的 HTML。

    为什么每个区块都配一句说明：
        1. 答辩演示时，老师扫一眼界面就知道这块在做什么，你讲解也更顺
        2. 论文里描述系统界面时，可以直接引用这些说明文字，省得再想措辞
        3. 将来自己回看代码，能立刻明白这个区块的设计意图

    参数：
        title : 区块标题，例如 "① 图像输入"
        note  : 一句话说明该区块的作用
    """
    return (
        f'<div class="panel-title">{title}</div>'
        f'<div class="panel-note">{note}</div>'
    )


# ------------------------------------------------------------------------------
# 5.6 视频检测区的空状态
# ------------------------------------------------------------------------------
def _video_empty_html() -> str:
    """
    视频检测区"处理结果概览"的空状态 HTML。

    抽成函数是因为它被用在三个地方（初始值、回调失败、将来重置），
    写三遍容易改漏。将来实现视频处理后可在这里渲染真实的统计结果。
    """
    return (
        '<div class="empty-state small">'
        '<div class="empty-desc">'
        '处理完成后，这里将显示视频总帧数、累计检出次数、'
        '各船型累计数量与端到端处理帧率'
        '</div></div>'
    )


def _video_summary_html(stats: Optional[Dict[str, Any]]) -> str:
    """视频处理完成后的统计摘要。

    注意：视频统计是**跨帧累计**，同一艘船在多帧出现会被重复计数，
    因此文案写“累计检出”，不写“船舶总数”。
    """
    if not stats:
        return _video_empty_html()

    frames = int(stats.get("frames_processed", 0))
    total = int(stats.get("total_frames_in_video", 0))
    dets = int(stats.get("total_detections", 0))
    fps = float(stats.get("processing_fps", 0.0))
    elapsed = float(stats.get("elapsed_s", 0.0))
    avg_det = float(stats.get("avg_det_conf", 0.0))
    avg_fine = float(stats.get("avg_fine_conf", 0.0))
    in_fps = float(stats.get("input_fps", 0.0))
    out_fps = float(stats.get("output_fps", 0.0))
    width = int(stats.get("output_width", 0))
    height = int(stats.get("output_height", 0))
    duration = stats.get("video_duration_s")
    backend = str(stats.get("backend", "-"))
    stride = int(stats.get("frame_stride", 1))

    def card(value: str, unit: str, label: str, hint: str, accent: str) -> str:
        return f"""
        <div class="stat-card" style="--accent:{accent}">
            <div class="stat-value">{value}<span class="stat-unit">{unit}</span></div>
            <div class="stat-label">{label}</div>
            <div class="stat-hint">{hint}</div>
        </div>
        """

    frames_hint = f"总帧数 {total}" if total else f"跳帧步长 {stride}"
    cards = (
        card(str(frames), " 帧", "处理帧数", frames_hint, "#2f7bff")
        + card(str(dets), " 次", "累计检出", "跨帧重复计数，不是唯一船舶数", "#00c2a8")
        + card(f"{fps:.1f}", " FPS", "端到端处理帧率", "目标 ≥15 FPS", "#ff9800")
        + card(f"{elapsed:.1f}", " s", "端到端耗时", "解码+推理+画框+写回", "#8b5cf6")
    )

    num_by_fine = stats.get("num_by_fine", {}) or {}
    pill_parts: List[str] = []
    for key, count in sorted(num_by_fine.items(), key=lambda kv: -kv[1]):
        label = FINE_CLASS_CN.get(key, "未识别" if key == "unknown" else key)
        pill_parts.append(f'<span class="pill">{label}<b>{count}</b></span>')
    empty_hint = '<span class="muted">未检出</span>'
    pills = "".join(pill_parts) or empty_hint

    duration_text = "-"
    if duration is not None:
        duration_text = f"{float(duration):.1f} s"
    meta = (
        f"视频时长 {duration_text} · 输入 {in_fps:.1f} FPS · 输出 {out_fps:.1f} FPS · "
        f"{width}×{height} · 平均检测置信度 {avg_det:.1%} · 平均分类置信度 {avg_fine:.1%}"
    )

    return (
        '<div class="stat-grid">' + cards + '</div>'
        '<div class="tip-bar" style="margin-top:10px">'
        '<b>说明</b>：累计检出是跨帧重复计数；同一艘船在多帧出现会被重复统计。'
        '</div>'
        '<div class="panel-title" style="margin-top:12px">细分类别累计统计</div>'
        f'<div class="pill-wrap">{pills}</div>'
        f'<div class="muted" style="margin-top:8px">{meta}</div>'
        f'<div class="muted" style="margin-top:4px">推理后端：{backend}</div>'
    )


# ------------------------------------------------------------------------------
# 5.1 顶部标题栏
# ------------------------------------------------------------------------------
def build_header_html() -> str:
    """构建顶部标题栏：课题名 + 副标题 + "界面先行版"标记。"""
    return """
    <div class="app-header">
        <div class="app-header-left">
            <div class="app-logo">⛴</div>
            <div>
                <div class="app-title">船舶检测与细粒度分类系统</div>
                <div class="app-subtitle">
                    Ship Detection &amp; Fine-grained Classification
                    &nbsp;·&nbsp; YOLO 目标检测 &nbsp;+&nbsp; ResNet50 细粒度分类
                </div>
            </div>
        </div>
        <div class="app-header-right">
            <span class="badge badge-info">v1.0 系统版</span>
            <span class="badge badge-info">真实模型推理</span>
        </div>
    </div>
    """


# ------------------------------------------------------------------------------
# 5.2 模型状态指示灯
# ------------------------------------------------------------------------------
# ------------------------------------------------------------------------------
# 5.x 模型指标条（离线测试集）—— 对应任务书功能 4「展示准确率与耗时」
# ------------------------------------------------------------------------------
# 【为什么只能显示离线指标】
#   准确率 = 预测正确数 / 总数，必须有真值才能算。用户上传的图没有标注，
#   所以界面上能展示的只能是"离线测试集上的固定指标"，绝不能说成"本次检测的准确率"。
#   因此这一条单独放在页头状态灯下方，不放进"本次检测统计"卡片区。
_METRICS_CACHE: Optional[Dict[str, Any]] = None


def load_model_metrics() -> Dict[str, Any]:
    """从离线评估产物里读指标，读不到返回空字典（界面降级提示，不报错）。

    取数规则（有坑，别改）：
    - 级联报告：`outputs/eval/cascade/*/cascade_report.json` 里取 **images 最多**的一份。
      不能简单取"最新目录"——那里还留着 5 张、20 张的冒烟报告，按时间会把抽查当正式结果。
    - 检测 mAP：`outputs/eval/*/metrics_summary.csv` 里 **YOLO11n** 那一行（基准模型）。
    """
    global _METRICS_CACHE
    if _METRICS_CACHE is not None:
        return _METRICS_CACHE

    metrics: Dict[str, Any] = {}
    eval_root = os.path.join(PROJECT_ROOT, "outputs", "eval")

    # ── 1) 级联端到端 + 系统分类 + 速度 ──
    # 选报告规则（有坑，别改）：
    #   ① 优先 dataset_tag=="clean"（困难集报告也有 700 张，不能混进来）；
    #   ② 其次 images 最多（避免拿到 5 张/20 张的冒烟抽查）；
    #   ③ 再按 created_at 取最新（换权重后新报告才会生效）。
    cascade_root = os.path.join(eval_root, "cascade")
    best_report: Optional[Dict[str, Any]] = None
    best_rank: tuple = ()
    if os.path.isdir(cascade_root):
        for name in os.listdir(cascade_root):
            report_path = os.path.join(cascade_root, name, "cascade_report.json")
            if not os.path.isfile(report_path):
                continue
            try:
                with open(report_path, encoding="utf-8") as handle:
                    data = json.load(handle)
            except Exception:                 # 损坏的报告跳过，不影响界面
                continue
            tag = str(data.get("dataset_tag") or "")
            is_clean = (tag == "" or tag.startswith("clean"))   # clean / clean_v2b 都算干净集
            rank = (
                1 if is_clean else 0,
                int(data.get("images") or 0),
                str(data.get("created_at") or ""),
            )
            if best_report is None or rank > best_rank:
                best_report, best_rank = data, rank

    if best_report:
        classification = best_report.get("classification") or {}
        speed = best_report.get("speed") or {}
        metrics.update({
            "images": best_report.get("images"),
            "gt_boxes": best_report.get("gt_boxes"),
            "end_to_end_acc": (best_report.get("end_to_end") or {}).get("accuracy"),
            "system_cls_acc": classification.get("on_pred_crop_accuracy"),
            "gt_cls_acc": classification.get("on_gt_crop_accuracy"),
            "avg_ms": speed.get("avg_total_ms"),
            "fps": speed.get("fps_equivalent"),
        })

    # ── 2) 检测 mAP（基准模型 YOLO11n） ──
    if os.path.isdir(eval_root):
        for name in sorted(os.listdir(eval_root), reverse=True):
            summary_path = os.path.join(eval_root, name, "metrics_summary.csv")
            if not os.path.isfile(summary_path):
                continue
            try:
                with open(summary_path, encoding="utf-8-sig") as handle:
                    rows = list(csv.DictReader(handle))
            except Exception:
                continue
            pick = next((row for row in rows if "yolo11n" in (row.get("weights") or "")), None)
            if pick is None and rows:
                pick = max(rows, key=lambda row: float(row.get("mAP50") or 0))
            if pick:
                metrics["map50"] = float(pick.get("mAP50") or 0)
                metrics["map50_95"] = float(pick.get("mAP50_95") or 0)
                break

    _METRICS_CACHE = metrics
    return metrics


def render_model_metrics(metrics: Dict[str, Any]) -> str:
    """把离线指标渲染成一条 4 卡片；没有数据时给出可操作的提示。"""
    if not metrics:
        return (
            '<div class="tip-bar">'
            '<b>模型指标</b>：未找到离线评估结果。'
            '请先运行 <code>python src/eval/evaluate_cascade.py</code> 生成报告，再重启界面。'
            '</div>'
        )

    def card(value: str, unit: str, label: str, hint: str, accent: str) -> str:
        return f"""
        <div class="stat-card" style="--accent:{accent}">
            <div class="stat-value">{value}<span class="stat-unit">{unit}</span></div>
            <div class="stat-label">{label}</div>
            <div class="stat-hint">{hint}</div>
        </div>
        """

    images = metrics.get("images") or 0
    e2e = metrics.get("end_to_end_acc")
    cls_acc = metrics.get("system_cls_acc")
    gt_cls = metrics.get("gt_cls_acc")
    map50 = metrics.get("map50")
    avg_ms = metrics.get("avg_ms")
    fps = metrics.get("fps")

    cards = []
    if e2e is not None:
        cards.append(card(f"{e2e:.2%}", "", "端到端准确率", f"{images} 张测试图（定位+分类）", "#2f7bff"))
    if cls_acc is not None:
        cards.append(card(f"{cls_acc:.2%}", "", "系统分类准确率", "按 YOLO 预测框裁剪", "#00c2a8"))
    if map50 is not None:
        cards.append(card(f"{map50:.2%}", "", "检测 mAP50", "YOLO11n · 同一测试集", "#ff9800"))
    if avg_ms is not None:
        cards.append(card(f"{avg_ms:.1f}", " ms", "单图推理耗时",
                          f"约 {fps:.1f} FPS" if fps else "端到端", "#8b5cf6"))

    if not cards:
        return (
            '<div class="tip-bar">'
            '<b>模型指标</b>：评估报告存在但字段不完整，请重新运行 evaluate_cascade.py。'
            '</div>'
        )

    footnote = "指标来自离线测试集，<b>不是本次检测的准确率</b>；端到端=定位与分类均正确。"
    if gt_cls is not None:
        footnote += f"分类器单独在标注框上为 {gt_cls:.2%}（上限参考）。"

    return (
        '<div class="stat-grid">' + "".join(cards) + "</div>"
        '<div class="stat-hint" style="margin-top:6px">' + footnote + "</div>"
    )


def render_status_lights(status: Dict[str, Any]) -> str:
    """
    把 check_model_status() 的返回值渲染成三个状态指示灯。

    参数 status 结构见 check_model_status() 的文档字符串。
    将来模型加载成功后，只要重新调用本函数并更新组件，灯就会变绿。
    """
    def light(item: Dict[str, Any], label: str) -> str:
        ok = bool(item.get("ok"))
        css = "dot-ok" if ok else "dot-off"
        return (
            f'<div class="status-item">'
            f'<span class="dot {css}"></span>'
            f'<span class="status-text">{label}</span>'
            f'</div>'
        )

    return (
        '<div class="status-bar">'
        + light(status["yolo"],   status["yolo"]["text"])
        + light(status["resnet"], status["resnet"]["text"])
        + light(status["device"], status["device"]["text"])
        + '</div>'
    )


# ------------------------------------------------------------------------------
# 5.3 统计卡片区（对应任务书 6.③ 的可视化统计要求）
# ------------------------------------------------------------------------------
def render_stats_cards(result: Optional[InferenceResult]) -> str:
    """
    把推理结果渲染成 4 张统计卡片。

    ★占位★ result 为 None 时（还没检测）显示空状态提示。
    将来接真 pipeline 后，这个函数完全不用改 —— 因为它只依赖 InferenceResult 结构。
    """
    if result is None:
        return """
        <div class="empty-state">
            <div class="empty-icon">📊</div>
            <div class="empty-title">暂无检测结果</div>
            <div class="empty-desc">
                上传监控画面后点击「开始检测」，此处将显示目标数量、平均置信度与推理耗时
            </div>
        </div>
        """

    s = result.stats
    # 用 .get 取值，避免将来 pipeline 少填了某个键就报 KeyError 把界面搞崩
    num_total = s.get("num_total", 0)
    avg_det = s.get("avg_det_conf", 0.0)
    avg_fine = s.get("avg_fine_conf", 0.0)
    elapsed = result.elapsed_ms
    fps = s.get("fps", 0.0)

    def card(value: str, unit: str, label: str, hint: str, accent: str) -> str:
        return f"""
        <div class="stat-card" style="--accent:{accent}">
            <div class="stat-value">{value}<span class="stat-unit">{unit}</span></div>
            <div class="stat-label">{label}</div>
            <div class="stat-hint">{hint}</div>
        </div>
        """

    return (
        '<div class="stat-grid">'
        + card(str(num_total), " 艘", "检出船舶总数", "对应任务书：目标计数", "#2f7bff")
        + card(f"{avg_det:.1%}", "", "平均检测置信度", "YOLO 输出", "#00c2a8")
        + card(f"{avg_fine:.1%}", "", "平均分类置信度", "ResNet50 输出", "#ff9800")
        + card(f"{elapsed:.1f}", " ms", "单帧推理耗时", f"约 {fps:.1f} FPS（目标 ≤50ms / ≥15FPS）", "#8b5cf6")
        + '</div>'
    )


# ------------------------------------------------------------------------------
# 5.4 各类船舶数量分布（用纯 HTML/CSS 进度条，比图表更紧凑好看）
# ------------------------------------------------------------------------------
def render_class_distribution(result: Optional[InferenceResult]) -> str:
    """
    渲染各粗类别的数量分布条形图。

    说明：这里用 HTML/CSS 画而不是用图表库，是因为：
        1. 紧凑，能和统计卡片并排放在一屏内
        2. 颜色可以严格对应检测框颜色（CLASS_COLORS），视觉上形成呼应
    正式的"数量统计图表"放在页面下方的「统计图表」区域（用 gr.BarPlot）。
    """
    if result is None or not result.detections:
        return """
        <div class="empty-state small">
            <div class="empty-desc">暂无类别分布数据</div>
        </div>
        """

    num_by_class = result.stats.get("num_by_class", {})
    total = max(1, sum(num_by_class.values()))

    rows = []
    for cls_key, count in sorted(num_by_class.items(), key=lambda kv: -kv[1]):
        rgb = CLASS_COLORS.get(cls_key, DEFAULT_BOX_COLOR)
        color = f"rgb({rgb[0]},{rgb[1]},{rgb[2]})"
        pct = count / total * 100
        rows.append(f"""
        <div class="dist-row">
            <div class="dist-label">
                <span class="dist-dot" style="background:{color}"></span>
                {DET_CLASS_CN.get(cls_key, cls_key)}
            </div>
            <div class="dist-bar-wrap">
                <div class="dist-bar" style="width:{pct:.1f}%;background:{color}"></div>
            </div>
            <div class="dist-count">{count} 艘</div>
            <div class="dist-pct">{pct:.0f}%</div>
        </div>
        """)

    # 细分类别的统计（对应任务书"各细分类别数量"的要求）
    num_by_fine = result.stats.get("num_by_fine", {})

    # 逐个拼出小标签。用普通 for 循环而不是生成器表达式，
    # 因为要在循环体里做两次查表，写成生成器可读性反而差。
    pill_parts: List[str] = []
    for fine_key, fine_count in sorted(num_by_fine.items(), key=lambda kv: -kv[1]):
        # 先算好中文名再拼 f-string。
        # ★Python 3.11 兼容性★ 见本文件顶部说明：3.11 不允许 f-string 的
        # 表达式部分出现反斜杠或同类嵌套引号，所以复杂表达式必须提到外面。
        fine_label = FINE_CLASS_CN.get(fine_key, "未识别")
        pill_parts.append(
            f'<span class="pill">{fine_label}<b>{fine_count}</b></span>'
        )
    fine_pills = "".join(pill_parts)

    # ★Python 3.11 兼容性修复★
    # 原来写成 f'...{fine_pills or "<span class=\'muted\'>暂无</span>"}...'，
    # 其中 \' 是反斜杠转义 —— Python 3.12 以下（含你的 3.11）不允许 f-string
    # 的表达式部分包含反斜杠，会直接抛 SyntaxError 导致程序根本无法启动。
    # （Python 3.12+ 因 PEP 701 放宽了该限制，所以这个错误在 3.12/3.13 上不出现，
    #   这也是我先前用 3.13 做语法检查没能发现它的原因。）
    # 修法：把带引号的那段提前算好放进变量，f-string 里只留变量名。
    empty_hint = '<span class="muted">暂无</span>'

    return (
        '<div class="panel-title">各类船舶数量分布</div>'
        '<div class="dist-list">' + "".join(rows) + '</div>'
        '<div class="panel-title" style="margin-top:14px">细分类别统计（ResNet50）</div>'
        f'<div class="pill-wrap">{fine_pills or empty_hint}</div>'
    )


# ------------------------------------------------------------------------------
# 5.5 检测明细表
# ------------------------------------------------------------------------------
def render_detail_table(result: Optional[InferenceResult]):
    """
    渲染检测明细表，返回 (表头, 数据行) —— Gradio 的 gr.Dataframe 需要这个格式。

    列的含义与任务书 6.② 的要求一一对应：
        检测框、YOLO 检测类别、ResNet50 细分类别、对应置信度
    """
    headers = ["序号", "YOLO 粗类别", "检测置信度", "ResNet50 细分类别", "分类置信度", "检测框 (x1,y1,x2,y2)"]

    if result is None or not result.detections:
        return headers, []

    rows = []
    for i, det in enumerate(result.detections, start=1):
        is_unknown = (det.fine_class == "unknown")
        rows.append([
            i,
            det.det_class_cn,
            round(det.det_conf, 3),
            "未识别" if is_unknown else det.fine_class_cn,
            # 未识别时置信度显示为 None（表格里显示为空），
            # 而不是显示 0.0 —— 0.0 会被误读成"模型判断了但完全没把握"
            None if is_unknown else round(det.fine_conf, 3),
            f"{det.box[0]},{det.box[1]},{det.box[2]},{det.box[3]}",
        ])
    return headers, rows


# ==============================================================================
# 第六部分：统计图表数据构造（gr.BarPlot 需要的是"长表"格式的 DataFrame）
# ==============================================================================
#
# 【什么是长表格式】
#   gr.BarPlot 要求数据是 pandas DataFrame，且每行一个数据点，列包括：
#       x 轴字段、y 轴字段、（可选）分组字段
#   例如船型分布要构造：
#       class_cn | count
#       -------- | -----
#       货船      | 3
#       渔船      | 1
#
# ★占位★ 将来接真 pipeline 后这些函数完全不用改，因为只依赖 stats 里的统计字段。
# ------------------------------------------------------------------------------

def build_bar_chart_data(result: Optional[InferenceResult]):
    """
    构造"船型数量分布"柱状图的数据。

    返回：pandas.DataFrame 或 None
        None 时界面会显示空状态提示（不是报错）。
    """
    try:
        import pandas as pd
    except ImportError:
        return None                                    # 没有 pandas 就交给界面显示提示

    if result is None or not result.stats.get("num_by_class"):
        return None

    rows = [
        {"船型": DET_CLASS_CN.get(k, k), "数量": v}
        for k, v in sorted(result.stats["num_by_class"].items(), key=lambda kv: -kv[1])
    ]
    return pd.DataFrame(rows)


def build_confidence_hist_data(result: Optional[InferenceResult]):
    """
    构造"置信度分布"柱状图的数据。

    为什么要这张图？
        任务书要求分析"平均置信度"。但平均值会掩盖分布 ——
        如果平均 0.85 但实际是"一堆 0.99 + 一堆 0.5"，说明模型对某些场景其实没把握。
        做鲁棒性分析时，这张图比平均值更有说服力。

    分 5 个区间：0.0-0.2 / 0.2-0.4 / 0.4-0.6 / 0.6-0.8 / 0.8-1.0
    每种计数分开统计检测置信度和分类置信度。

    ★重要★ 被阈值拒绝的"未识别"目标（fine_conf == UNKNOWN_CONF）必须排除在分类置信度
    统计之外。否则它们的 -1.0 会被算进第一个区间，让图看起来像"很多目标置信度极低"，
    而事实是"这些目标没有参与分类判断"。

    返回：pandas.DataFrame 或 None
    """
    try:
        import pandas as pd
    except ImportError:
        return None

    if result is None or not result.detections:
        return None

    bins = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.01)]
    labels = ["0.0-0.2", "0.2-0.4", "0.4-0.6", "0.6-0.8", "0.8-1.0"]

    det_counts = [0] * len(bins)
    fine_counts = [0] * len(bins)

    for det in result.detections:
        # YOLO 检测置信度：所有检出的目标都参与统计
        for i, (lo, hi) in enumerate(bins):
            if lo <= det.det_conf < hi:
                det_counts[i] += 1
        # ResNet50 分类置信度：排除"未识别"目标（见上方 ★重要★ 说明）
        if det.fine_class == "unknown":
            continue
        for i, (lo, hi) in enumerate(bins):
            if lo <= det.fine_conf < hi:
                fine_counts[i] += 1

    rows = []
    for label, dc, fc in zip(labels, det_counts, fine_counts):
        rows.append({"置信度区间": label, "数量": dc, "来源": "YOLO 检测置信度"})
        rows.append({"置信度区间": label, "数量": fc, "来源": "ResNet50 分类置信度"})
    return pd.DataFrame(rows)


# ==============================================================================
# 第七部分：历史记录与导出（对应任务书 6.③）
# ==============================================================================
#
# 【数据存放位置】
#   outputs/records/history.csv      一次检测一行（图片/视频汇总）
#   outputs/records/detections.csv   一个检测框一行，用 record_id 关联
#   启动时 load_history_rows() 自动读取；清空时 recorder.archive_history() 归档到
#   outputs/records/history_archive/，不删除原数据。
#   实现：src/utils/recorder.py；字段说明：outputs/records/README.md
# ------------------------------------------------------------------------------

HISTORY_HEADERS = ["记录ID", "时间", "图像来源", "检出数量", "主要船型",
                   "平均置信度", "耗时(ms)", "备注"]


def _history_record_to_row(record: Dict[str, Any]) -> List[Any]:
    """把 recorder 的原始记录转成界面 Dataframe 的一行。"""
    main_class = record.get("main_class", "") or "-"
    try:
        elapsed = float(record.get("elapsed_ms", 0) or 0)
    except (TypeError, ValueError):
        elapsed = 0.0
    try:
        avg_det = float(record.get("avg_det_conf", 0) or 0)
    except (TypeError, ValueError):
        avg_det = 0.0
    try:
        num_total = int(float(record.get("num_total", 0) or 0))
    except (TypeError, ValueError):
        num_total = 0

    source_name = record.get("source_name", "") or record.get("source_type", "")
    notes = record.get("notes", "") or record.get("backend", "")
    return [
        record.get("record_id", ""),
        record.get("timestamp", ""),
        source_name,
        num_total,
        DET_CLASS_CN.get(main_class, main_class),
        f"{avg_det:.2%}",
        f"{elapsed:.1f}",
        notes,
    ]


def load_history_rows() -> List[List[Any]]:
    """启动时从 CSV 读历史，转成界面 Dataframe 的行。"""
    try:
        records = recorder.load_history()
    except Exception as exc:
        print(f"[history] 加载失败：{type(exc).__name__}: {exc}")
        return []
    return [_history_record_to_row(record) for record in records]


def _result_elapsed_ms(result: Any) -> float:
    """兼容图片 InferenceResult（有 elapsed_ms）和视频 VideoProcessResult（用 elapsed_s）。"""
    if hasattr(result, "elapsed_ms"):
        try:
            return float(result.elapsed_ms)
        except (TypeError, ValueError):
            pass
    stats = getattr(result, "stats", {}) or {}
    try:
        return float(stats.get("elapsed_s", 0.0)) * 1000.0
    except (TypeError, ValueError):
        return 0.0


def _result_detection_rows(result: Any, frame_index: int = 0,
                           video_time_s: Any = "") -> List[Dict[str, Any]]:
    """把一次推理的 Detection 列表转成 detections.csv 的行。"""
    rows: List[Dict[str, Any]] = []
    detections = getattr(result, "detections", []) or []
    for index, det in enumerate(detections):
        rows.append({
            "frame_index": frame_index,
            "det_index": index,
            "video_time_s": video_time_s,
            "x1": int(det.box[0]),
            "y1": int(det.box[1]),
            "x2": int(det.box[2]),
            "y2": int(det.box[3]),
            "det_class": det.det_class,
            "det_conf": round(float(det.det_conf), 4),
            "fine_class": det.fine_class or "unknown",
            "fine_conf": round(float(det.fine_conf), 4),
        })
    return rows


def append_history(state: List[List[Any]], result: Optional[Any],
                   source_type: str, source_name: str,
                   output_path: str = "",
                   frames_processed: int = 1,
                   video_duration_s: Any = "",
                   notes: str = "") -> Tuple[List[List[Any]], str]:
    """追加一条历史：写 CSV，并返回新的界面历史列表和 record_id。

    参数：
        source_type : "image" / "video"
        source_name : 显示名称，例如 "上传图片" / "demo_02.mp4"
        output_path : 结果文件相对路径（视频用，图片可空）
        frames_processed : 图片为 1；视频为实际处理帧数
        video_duration_s : 视频源时长；图片留空
    """
    if result is None:
        return state, ""

    record_id = recorder.new_record_id()
    stats = result.stats
    num_by_class = stats.get("num_by_class", {}) or {}
    num_by_fine = stats.get("num_by_fine", {}) or {}
    main_class = max(num_by_class.items(), key=lambda kv: kv[1])[0] if num_by_class else "-"
    num_total = stats.get("num_total", stats.get("total_detections", 0))
    fps = stats.get("fps", stats.get("processing_fps", 0.0))

    record: Dict[str, Any] = {
        "record_id": record_id,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "source_type": source_type,
        "source_name": source_name,
        "num_total": int(num_total or 0),
        "num_by_class_json": num_by_class,
        "num_by_fine_json": num_by_fine,
        "main_class": main_class,
        "avg_det_conf": round(float(stats.get("avg_det_conf", 0.0)), 4),
        "avg_fine_conf": round(float(stats.get("avg_fine_conf", 0.0)), 4),
        "elapsed_ms": round(_result_elapsed_ms(result), 1),
        "fps": round(float(fps or 0.0), 1),
        "frames_processed": frames_processed,
        "video_duration_s": video_duration_s,
        "backend": stats.get("backend", ""),
        "output_path": output_path,
        "notes": notes,
    }
    recorder.append_history(record)
    return state + [_history_record_to_row(record)], record_id


def export_history_csv(state: List[List[Any]]) -> Optional[str]:
    """导出原始 history.csv（包含 CSV 的全部字段，不只是界面 8 列）。"""
    if not state:
        return None
    try:
        return recorder.export_history_csv()
    except Exception as exc:
        print(f"[history] 导出失败：{type(exc).__name__}: {exc}")
        return None


def export_detections_csv(state: List[List[Any]]) -> Optional[str]:
    """导出逐框明细 detections.csv。"""
    if not state:
        return None
    try:
        return recorder.export_detections_csv()
    except Exception as exc:
        print(f"[history] 明细导出失败：{type(exc).__name__}: {exc}")
        return None


def save_result_image(image: Optional[np.ndarray], result: Optional[InferenceResult]) -> Optional[str]:
    """
    保存当前检测结果图到 outputs/images/ 目录，返回保存路径。

    同时提供一个"打包下载"的返回值，界面上用 gr.File 或 gr.DownloadButton 接收。

    ★占位★ 将来建议的增强：保存时把检测明细一起写成同名 .json，
           这样"图片 + 结果"成对留档，做失败案例分析时能直接调出来复现。
    """
    if image is None:
        return None

    os.makedirs(OUTPUT_IMG_DIR, exist_ok=True)
    filename = f"result_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
    path = os.path.join(OUTPUT_IMG_DIR, filename)

    # 如果传进来的是画好框的结果图就存它，否则存原图
    target = result.image if result is not None else image
    Image.fromarray(target).save(path, quality=92)
    return path


# ==============================================================================
# 第八部分：自定义 CSS —— 界面美化
# ==============================================================================
#
# 【设计思路】
#   配色走"海事 + 科技感"：深海蓝底色、青蓝渐变强调色、玻璃拟态卡片。
#   为什么选这个风格：任务是"水上安防监测"，深蓝主色和课题语境一致；
#   同时深色系在答辩投影仪上比纯白背景更清楚，不容易过曝。
#
# 【如果 Gradio 版本更新导致样式失效】
#   Gradio 的 class 名会随版本变化。本文件给所有组件都加了 elem_classes，
#   样式是基于这些自定义类名写的（不依赖 Gradio 内部类名），所以相对稳定。
# ------------------------------------------------------------------------------

CUSTOM_CSS = """
/* ============================================================================
   【配色方案说明 —— 已决定：锁定单套浅色配色】
   ----------------------------------------------------------------------------
   所有颜色收敛成 CSS 变量，统一定义在下面的 :root 里。

   ★为什么最终选择"锁定一套"而不是"跟随系统深浅色"★
       最初的设计是配两套取值、用 @media (prefers-color-scheme: dark) 跟随
       浏览器深色模式切换。但实测发现这条路有三个问题：

       1. 复杂且脆弱：两套配色意味着两倍的验证量，而"跟随系统"这件事本身
          对课题（船舶检测）没有任何专业价值。

       2. 中间色陷阱：若想"一套颜色同时适配深浅两种背景"，数学上做不到 ——
          白底需要文字足够深、深色底需要文字足够浅，两边都 ≥4.5:1 的颜色
          并不存在（最优的中灰 rgb(126,126,126) 也只能做到约 4.19:1）。

       3. 实测踩坑：深色媒体查询没能按预期覆盖变量，导致深色模式下文字仍是
          浅色值（浅色值压在深色卡片上，对比度掉到 2.03:1，几乎看不清）。
          这种"变量定义存在、但实际不生效"的问题极难排查。

       所以最终改为：把背景色全部用 !important 钉死为浅色（卡片白底、
       页面浅蓝渐变），文字也只按"对浅色底"这一个标准选色。
       这样无论浏览器是深色还是浅色模式，渲染结果都完全一致、可控。

   ★关键：为什么背景色必须带 !important★
       Gradio 主题对每个颜色都有浅色/深色两套值，会跟随浏览器深色模式切换
       （例如 body_background_fill 从 #f8fafc 变成 #0a0f1e）。
       我们的背景色若不写 !important，深色模式下就会被 Gradio 覆盖成深色，
       而文字是我们自己的浅色底配色 → 立刻不可读。
       加上 !important 后背景被钉死，整个界面就稳定了。

   ★所有文字色都必须满足：对白色底 ≥ 4.5:1（WCAG AA 小字标准）★
       改配色时请用这个标准复核，别只看"数值好看"。

   ★改配色的正确姿势★
       只改 :root 里的变量值，不要改下面布局部分的具体颜色值。
   ============================================================================ */

:root {
    /* ── 背景层次 ── */
    --page-bg:      linear-gradient(160deg, #eef4fb 0%, #e8eef7 55%, #eaf0f8 100%);
    --card-bg:      #ffffff;   /* 卡片底色 */
    --card-bg-2:    #f7fafd;   /* 次级底色（空状态、内嵌区块） */
    --well-bg:      #eff5fc;   /* 更浅的填充（小标签） */
    --map-bg:       #f2f8ff;   /* 提示条底色 */

    /* ── 描边 ── */
    --border:       #dbe6f2;
    --border-soft:  #e2ebf5;
    --border-dash:  #cddced;
    --border-tag:   #d8e6f5;
    --border-tip:   #d6e8fb;

    /* ── 文字层次 ── */
    /* ★可读性调整记录★
       实测发现：原先 --text-sub:#46617d、--text-muted:#5a7590 虽然对比度约 5.8:1
       （勉强达到 WCAG AA 的 4.5:1），但在"小字号 + 细字重 + 状态栏上下堆叠"的
       实际场景里观感依然吃力，用户反馈"灰蒙蒙看不清"。
       因此整体把文字色加深一到两个档次：
           --text-sub    由 #46617d → #2f4a66（对比度约 8.6:1）
           --text-muted  由 #5a7590 → #3d5875（对比度约 7.0:1）
       原则：数值达标不等于看着清楚，小字必须留更多余量。 */
    --text-strong:  #0b1f33;   /* 数值、标题（加深） */
    --text-main:    #10304d;   /* 正文强调（加深） */
    --text-body:    #23405c;   /* 正文（加深） */
    --text-sub:     #2f4a66;   /* 次要信息（显著加深） */
    --text-muted:   #3d5875;   /* 弱化说明（显著加深） */
    --text-faint:   #59708a;   /* 最弱：单位、提示（原 #93a8bd 仅 2.6:1，严重不足） */

    /* ── 轨道 / 图形 ── */
    --track:        #eef3f9;   /* 进度条底槽 */
    --dot-off:      #b8c4d2;   /* 状态灯熄灭 */
    --dot-ok:       #22c55e;   /* 状态灯点亮 */

    /* ── 强调色 ── */
    --accent-blue:  #2f7bff;
    --accent-cyan:  #0fa8c4;
    --accent-deep:  #0d5f7a;
    --accent-teal:  #00c2a8;

    /* ── 顶部标题栏（品牌色，深浅模式都保持深蓝，故不随模式变化）── */
    --header-from:  #0d2137;
    --header-mid:   #143a5c;
    --header-to:    #0d5f7a;

    /* ── 阴影 ── */
    --shadow-sm:    0 2px 8px rgba(23, 55, 92, .05);
    --shadow-md:    0 3px 12px rgba(23, 55, 92, .06);
    --shadow-lg:    0 10px 30px rgba(13, 33, 55, .22);
    --shadow-btn:   0 6px 16px rgba(47, 123, 255, .28);
    --shadow-btn-h: 0 9px 22px rgba(47, 123, 255, .36);
}



/* ============================ 全局布局 ============================ */
.gradio-container {
    /* ★全宽改造★
       原来写的是 max-width:1560px + margin:0 auto，会把界面限制成居中的一条，
       两侧露出大片背景（深色模式下尤其明显）。
       现在配合 gr.Blocks(fill_width=True) 一起放开：
         - max-width 提到 2400px：常规屏幕（含 2K）完全贴满，
           只在 4K 超宽屏上才收住，避免统计卡片被拉得过分空旷。
         - padding 留 16px：贴边但不顶到屏幕边缘，投影时更好看。
         - !important 是为了覆盖 Gradio 自身的容器样式。 */
    max-width: 2400px !important;
    width: 100% !important;
    margin: 0 auto !important;
    padding: 16px !important;
    font-family: "Microsoft YaHei", "PingFang SC", -apple-system, "Segoe UI", sans-serif !important;
    background: var(--page-bg) !important;
    /* ★把正文基准文字色也接管过来★
       不接管的话，我们自己 HTML 里的裸文字（状态栏、提示条、卡片说明等）
       会去继承 Gradio 主题的 --body-text-color，深色模式下它会变成浅色，
       而我们的卡片仍是深色底 → 文字直接消失。
       在这里设一次基准色，下面各区再用更具体的颜色覆盖，层次就稳定了。 */
    color: var(--text-body) !important;
}
footer { display: none !important; }   /* 隐藏 Gradio 默认页脚，显得更专业 */

/* ============================ 顶部标题栏 ============================ */
.app-header {
    display: flex; align-items: center; justify-content: space-between;
    gap: 18px; flex-wrap: wrap;
    padding: 18px 26px;
    border-radius: 18px;
    background: linear-gradient(120deg, var(--header-from) 0%, var(--header-mid) 52%, var(--header-to) 100%) !important;
    box-shadow: var(--shadow-lg);
    margin-bottom: 12px;
}
.app-header-left { display: flex; align-items: center; gap: 16px; }
.app-logo {
    font-size: 32px; line-height: 1;
    width: 58px; height: 58px; flex: 0 0 58px;
    display: flex; align-items: center; justify-content: center;
    border-radius: 15px;
    background: rgba(255, 255, 255, .12) !important;
    border: 1px solid rgba(255, 255, 255, .2);
}
.app-title {
    font-size: 24px; font-weight: 700; color: #fff !important;
    letter-spacing: .6px; line-height: 1.25;
}
.app-subtitle {
    font-size: 12.5px; color: #9fc6e0 !important; margin-top: 4px; letter-spacing: .3px;
}
.app-header-right { display: flex; gap: 8px; flex-wrap: wrap; }
.badge {
    font-size: 11.5px; padding: 5px 11px; border-radius: 20px;
    border: 1px solid; white-space: nowrap;
}
.badge-warn { color: #ffd98a !important; border-color: rgba(255, 217, 138, .45); background: rgba(255, 217, 138, .1) !important; }
.badge-info { color: #8fd8f0 !important; border-color: rgba(143, 216, 240, .45); background: rgba(143, 216, 240, .1) !important; }

/* ============================ 模型状态指示灯 ============================ */
.status-bar {
    display: flex; gap: 10px; flex-wrap: wrap;
    padding: 10px 16px; border-radius: 12px;
    background: var(--card-bg) !important;
    border: 1px solid var(--border);
    box-shadow: var(--shadow-sm);
}
/* ★为什么这里必须加 !important★
   这是排查出来的真正病根：状态栏文字放在 gr.HTML 里，里面的 <span> 是裸元素，
   它会直接继承 Gradio 主题的 --body-text-color。我们只把颜色写在父容器
   .status-item 上时，Gradio 对 <span> 的规则优先级更高，把颜色"抢"了过去
   —— 实测浏览器里渲染出来的根本不是我们设的颜色。
   解决办法就是把颜色明确下达到文字元素本身，并用 !important 确保生效。
   同样的处理也应用到了下面所有承载文字的裸标签。 */
.status-item { display: flex; align-items: center; gap: 7px; font-size: 12.5px; color: var(--text-sub) !important; }
.status-item span, .status-item div { color: var(--text-sub) !important; }
.status-text { color: var(--text-sub) !important; font-weight: 500; }
.dot { width: 9px; height: 9px; border-radius: 50%; flex: 0 0 9px; }
.dot-ok  { background: var(--dot-ok) !important;  box-shadow: 0 0 0 4px rgba(34, 197, 94, .16); }
.dot-off { background: var(--dot-off) !important; box-shadow: 0 0 0 4px rgba(184, 196, 210, .16); }

/* ============================ 卡片与面板 ============================ */
.side-panel, .result-panel {
    background: var(--card-bg) !important;
    border: 1px solid var(--border);
    border-radius: 16px;
    padding: 14px 16px;
    box-shadow: var(--shadow-md);
}
.panel-title {
    font-size: 14.5px; font-weight: 700; color: var(--text-main) !important;
    padding-left: 10px; margin-bottom: 4px;
    border-left: 4px solid var(--accent-blue);
    line-height: 1.2;
}
/* 每个功能区块标题下的一句用途说明（答辩时可照着讲） */
.panel-note {
    font-size: 11.5px; color: var(--text-faint) !important;
    margin: 0 0 10px 14px; line-height: 1.55;
}

/* ============================ 主按钮 ============================ */
.primary-btn {
    background: linear-gradient(95deg, var(--accent-blue) 0%, var(--accent-cyan) 100%) !important;
    border: none !important;
    color: #fff !important;
    font-weight: 700 !important;
    font-size: 15px !important;
    letter-spacing: 1px;
    box-shadow: var(--shadow-btn) !important;
    transition: transform .16s ease, box-shadow .16s ease;
}
.primary-btn:hover { transform: translateY(-2px); box-shadow: var(--shadow-btn-h) !important; }
.primary-btn:active { transform: translateY(0); }

/* ============================ 统计卡片 ============================ */
.stat-grid {
    display: grid; grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 12px; margin-bottom: 4px;
}
.stat-card {
    position: relative; overflow: hidden;
    background: var(--card-bg) !important; border: 1px solid var(--border-soft); border-radius: 14px;
    padding: 13px 14px 11px;
    box-shadow: var(--shadow-sm);
    transition: transform .16s ease, box-shadow .16s ease;
}
.stat-card:hover { transform: translateY(-3px); box-shadow: var(--shadow-md); }
.stat-card::before {
    content: ""; position: absolute; left: 0; top: 0; bottom: 0; width: 4px;
    background: var(--accent, #2f7bff) !important;
}
.stat-value {
    font-size: 24px; font-weight: 800; color: var(--text-strong) !important;
    line-height: 1.1; font-variant-numeric: tabular-nums;
}
.stat-unit { font-size: 12.5px; font-weight: 600; color: var(--text-faint) !important; margin-left: 3px; }
.stat-label { font-size: 12.5px; color: var(--text-sub) !important; margin-top: 5px; font-weight: 600; }
.stat-hint  { font-size: 10.5px; color: var(--text-faint) !important; margin-top: 3px; }

/* ============================ 空状态 ============================ */
.empty-state {
    text-align: center; padding: 30px 20px;
    background: var(--card-bg-2) !important; border: 1.5px dashed var(--border-dash); border-radius: 14px;
}
.empty-state.small { padding: 18px 14px; }
.empty-icon { font-size: 28px; opacity: .5; }
.empty-title { font-size: 14px; font-weight: 700; color: var(--text-muted) !important; margin-top: 8px; }
.empty-desc { font-size: 12px; color: var(--text-faint) !important; margin-top: 6px; line-height: 1.6; }

/* ============================ 分布条 ============================ */
.dist-list { display: flex; flex-direction: column; gap: 8px; }
.dist-row { display: flex; align-items: center; gap: 10px; font-size: 12.5px; }
.dist-label { flex: 0 0 72px; color: var(--text-body) !important; display: flex; align-items: center; gap: 6px; font-weight: 600; }
.dist-dot { width: 9px; height: 9px; border-radius: 3px; }
.dist-bar-wrap { flex: 1 1 auto; height: 9px; background: var(--track) !important; border-radius: 6px; overflow: hidden; }
.dist-bar { height: 100%; border-radius: 6px; transition: width .45s ease; }
.dist-count { flex: 0 0 44px; text-align: right; color: var(--text-strong) !important; font-weight: 700; font-variant-numeric: tabular-nums; }
.dist-pct { flex: 0 0 38px; text-align: right; color: var(--text-faint) !important; font-variant-numeric: tabular-nums; }

/* ============================ 细分类别小标签 ============================ */
.pill-wrap { display: flex; flex-wrap: wrap; gap: 7px; }
.pill {
    display: inline-flex; align-items: center; gap: 6px;
    font-size: 12px; color: var(--text-body) !important;
    background: var(--well-bg) !important; border: 1px solid var(--border-tag);
    padding: 4px 10px; border-radius: 20px;
}
.pill b { color: var(--accent-deep) !important; font-variant-numeric: tabular-nums; }
.muted { color: var(--text-faint) !important; font-size: 12px; }

/* ============================ 图表容器 ============================ */
.chart-card {
    background: var(--card-bg) !important; border: 1px solid var(--border); border-radius: 16px;
    padding: 14px 16px; box-shadow: var(--shadow-md);
}

/* ============================ 提示条 ============================ */
.tip-bar {
    font-size: 12px; color: var(--text-muted) !important; line-height: 1.7;
    background: var(--map-bg) !important; border: 1px solid var(--border-tip);
    border-left: 4px solid var(--accent-blue);
    border-radius: 10px; padding: 10px 14px;
}
.tip-bar b { color: var(--text-main) !important; }
.tip-bar code {
    background: var(--well-bg) !important; padding: 1px 5px; border-radius: 4px;
    font-size: 11.5px; color: var(--accent-deep) !important;
}

/* ============================ 待开发标记 ============================ */
.todo-badge {
    display: inline-block; font-size: 11px; font-weight: 700;
    color: #ffd98a !important; background: rgba(255, 152, 0, .16) !important;
    border: 1px solid rgba(255, 152, 0, .45);
    padding: 2px 9px; border-radius: 12px; margin-left: 8px;
    vertical-align: middle;
}
"""


# ==============================================================================
# 第九部分：界面构建与事件绑定
# ==============================================================================
#
# 【界面结构总览】
#
#   ┌─────────────────────────────────────────────────────────────┐
#   │  顶部标题栏（HTML）+ 模型状态指示灯（HTML）                   │
#   ├───────────────────────┬─────────────────────────────────────┤
#   │  左栏「操作区」        │  右栏「结果区」                      │
#   │   · 图像上传           │   · 检测结果图                       │
#   │   · 参数阈值滑块       │   · 4 张统计卡片                     │
#   │   · 开始检测按钮       │   · 各类数量分布条                    │
#   │   · 结果图保存         │   ─────────────────                  │
#   │   · 载入演示数据       │   · 检测明细表                        │
#   │   · 清空               │   · 统计图表（船型分布 / 置信度分布）  │
#   ├───────────────────────┴─────────────────────────────────────┤
#   │  底部「历史记录」：表格 + CSV 导出                            │
#   └─────────────────────────────────────────────────────────────┘
# ------------------------------------------------------------------------------

def build_app() -> "gr.Blocks":
    """
    构建并返回 Gradio 应用对象。把构建过程放进函数，便于将来被外部调用。

    ★★ Gradio 6 的重要变更（这个坑很隐蔽，务必了解）★★
        Gradio 6 把应用级参数【theme / css / css_paths / js / head / head_paths】
        从 gr.Blocks() 构造函数 **移到了 launch()**。

        如果不小心写在了 gr.Blocks() 里会怎样？—— 它【不会报错】，而是：
            1. 在控制台打一条 UserWarning 说"这些参数已移到 launch()"
            2. 把值存进 self._deprecated_theme / self._deprecated_css
            3. ……然后这两个属性在整个 Gradio 源码里【只被赋值，从不被读取】

        也就是说：样式会被【静默丢弃】。页面照常能打开，但你精心写的 CSS 全部失效，
        界面退化成 Gradio 默认样式，而你只在终端里看到一行容易忽略的警告。
        这类"不报错但没效果"的问题最难排查，所以这里严格按 Gradio 6 的写法来。

        因此本函数的职责是：只构建组件树。
        样式与主题在 main() 里通过 demo.launch(theme=..., css=...) 传入。
    """

    with gr.Blocks(
        # ↓ 这几个参数在 Gradio 6 里【仍然属于 Blocks 构造函数】，可以放心写在这里
        title=SERVER_NAME,            # 浏览器标签页标题
        analytics_enabled=False,      # 关闭匿名使用统计上报（不联网上报）
        # ★全宽开关★
        #   默认值是 False，会把整个应用限制成居中的一条，两侧露出大片背景色
        #   （深色模式下尤其明显，看起来像"界面没铺满"）。
        #   设为 True 后容器铺满浏览器宽度，再由 CSS 的 max-width:2400px 兜住上限。
        fill_width=True,
        # ↓ theme 和 css 千万不要写在这里！见上面文档字符串的说明，会被静默丢弃
    ) as demo:

        # ── 历史记录：启动时从 outputs/records/history.csv 自动加载 ──
        # gr.State 只保存“当前页面显示的行”；真正的数据在 CSV 里，刷新/重启不丢。
        history_rows = load_history_rows()
        history_state = gr.State(history_rows)   # 历史记录（list of list）

        # ══════════════ 顶部：标题栏 + 状态指示灯 ══════════════
        gr.HTML(build_header_html())

        status_html = gr.HTML(
            render_status_lights(check_model_status()),
            elem_id="model-status",
        )

        # 离线模型指标条（任务书功能 4：展示准确率与耗时）
        gr.HTML(
            render_model_metrics(load_model_metrics()),
            elem_id="model-metrics",
        )

        gr.HTML(
            '<div class="tip-bar">'
            '<b>当前为系统版 v1.0</b>：图片与视频均走真实的 YOLO + ResNet50 级联推理，'
            '页面布局、参数交互、统计图表、历史记录与导出功能均已实现。<br>'
            '视频处理内部目标 <b>≥15 FPS</b>（任务书只要求视频输入与连续运行流畅）；'
            '演示素材在 <code>data/videos/</code>。'
            '</div>'
        )

        # ══════════════ 主体：左栏（操作）+ 右栏（结果） ══════════════
        with gr.Row(equal_height=False):

            # ────────────────────────────────────────────────────────
            # 左栏：操作区
            # ────────────────────────────────────────────────────────
            with gr.Column(scale=4, min_width=340):
                with gr.Group(elem_classes="side-panel"):
                    gr.HTML(panel_head(
                        "① 图像输入",
                        "上传近岸水域监控画面，作为级联检测的输入。支持 JPG / PNG，也可直接从剪贴板粘贴。"
                    ))

                    # 图像输入组件
                    # type="numpy" → Gradio 直接给我们 (H,W,3) uint8 的 RGB 数组，
                    #                这正是 pipeline.predict() 期望的输入格式（不用再转换）
                    input_image = gr.Image(
                        label="上传监控画面（支持 JPG / PNG）",
                        type="numpy",
                        sources=["upload", "clipboard"],   # 允许上传 和 从剪贴板粘贴
                        height=260,
                        elem_id="input-image",
                    )

                    # 示例图片按钮
                    # ★占位★ 现在生成的是代码画的假监控画面（make_placeholder_ship_image）。
                    #         将来有了数据集，改成从 assets/sample.jpg 读取真实样例即可。
                    with gr.Row():
                        btn_demo_img = gr.Button("🖼 载入示例图片", size="sm")
                        btn_clear_img = gr.Button("✕ 清空图片", size="sm")

                with gr.Group(elem_classes="side-panel"):
                    gr.HTML(panel_head(
                        "② 推理参数",
                        "三个阈值分别控制 YOLO 检测、非极大值抑制与 ResNet50 分类的严格程度，"
                        "调整后立即生效，用于观察精度与召回率的权衡。"
                    ))

                    # ── 三个阈值滑块，对应任务书 6.② 的硬性要求 ──
                    # 每个滑块都写了 info 说明，答辩时老师问起能直接指着解释
                    slider_det_conf = gr.Slider(
                        minimum=0.05, maximum=0.95, value=0.25, step=0.05,
                        label="检测置信度阈值 (det_conf)",
                        info="YOLO 判定为船舶的最低置信度。调高 → 误检更少但可能漏检",
                    )
                    slider_iou = gr.Slider(
                        minimum=0.10, maximum=0.90, value=0.45, step=0.05,
                        label="NMS IoU 阈值 (iou_thres)",
                        info="非极大值抑制的重叠容忍度。调高 → 重叠目标保留更多",
                    )
                    slider_cls_conf = gr.Slider(
                        minimum=0.05, maximum=0.95, value=0.50, step=0.05,
                        label="分类置信度阈值 (cls_conf)",
                        info="ResNet50 细分类结果的最低置信度。低于此值标记为「未识别」",
                    )

                    # 主按钮
                    btn_detect = gr.Button(
                        "▶  开始检测",
                        variant="primary",
                        size="lg",
                        elem_classes="primary-btn",
                    )

                with gr.Group(elem_classes="side-panel"):
                    gr.HTML(panel_head(
                        "③ 结果保存与演示",
                        "保存当前检测结果图到 outputs/images/；「载入演示数据」用于一键展示完整界面效果。"
                    ))
                    # 保存按钮：把当前结果图写入 outputs/images/，并给出下载入口
                    with gr.Row():
                        btn_save_img = gr.Button("💾 保存结果图", size="sm")
                        btn_load_demo = gr.Button("⚡ 载入演示数据", size="sm", variant="secondary")

                    save_file = gr.File(
                        label="保存 / 下载",
                        height=90,
                        interactive=False,
                        elem_id="save-file",
                    )

            # ────────────────────────────────────────────────────────
            # 右栏：结果区
            # ────────────────────────────────────────────────────────
            with gr.Column(scale=8, min_width=520):
                with gr.Group(elem_classes="result-panel"):
                    gr.HTML(panel_head(
                        "④ 检测结果",
                        "YOLO 定位船舶位置并给出粗类别，ResNet50 对裁剪区域细分类；"
                        "框内标签第一行为粗类别与检测置信度，第二行为细分类别与分类置信度。"
                    ))

                    # 结果图：type="numpy" 表示接收 numpy 数组显示
                    output_image = gr.Image(
                        label="检测结果（框内为 YOLO 定位，标签为粗类别 + ResNet50 细分类别）",
                        type="numpy",
                        height=380,
                        interactive=False,
                        elem_id="output-image",
                    )

                # ── 统计卡片区 ──
                stats_html = gr.HTML(
                    render_stats_cards(None),
                    elem_id="stats-area",
                )

                # ── 类别分布 + 检测明细 ──
                with gr.Row():
                    with gr.Column(scale=5):
                        with gr.Group(elem_classes="result-panel"):
                            dist_html = gr.HTML(
                                render_class_distribution(None),
                                elem_id="dist-area",
                            )
                    with gr.Column(scale=6):
                        with gr.Group(elem_classes="result-panel"):
                            gr.HTML(panel_head(
                                "⑤ 检测明细",
                                "逐条列出每个目标的检测框坐标、粗类别、细分类别及两级置信度，"
                                "对应任务书 6.② 的可视化要求。"
                            ))
                            detail_table = gr.Dataframe(
                                headers=["序号", "YOLO 粗类别", "检测置信度",
                                         "ResNet50 细分类别", "分类置信度", "检测框 (x1,y1,x2,y2)"],
                                datatype=["number", "str", "number", "str", "number", "str"],
                                value=None,
                                wrap=True,
                                interactive=False,
                                # ★注意★ gr.Dataframe 只有 max_height，没有 height 参数。
                                #   写成 height= 会直接抛 TypeError 导致界面无法启动。
                                max_height=240,
                                show_search=False,     # 检测明细不需要搜索框，省出纵向空间
                            )

                # ── 统计图表区（用 Gradio 原生图表，视觉风格和页面统一） ──
                with gr.Group(elem_classes="chart-card"):
                    gr.HTML(panel_head(
                        "⑥ 统计图表",
                        "左图为各船型数量分布；右图为置信度分布，"
                        "按区间对比 YOLO 检测置信度与 ResNet50 分类置信度，"
                        "用于判断模型在困难场景下是否整体把握度下降。"
                    ))
                    with gr.Row():
                        with gr.Column():
                            # 船型数量分布柱状图（对应任务书"各类船舶数量"的要求）
                            #
                            # ★占位★ 将来接真 pipeline 后这个组件不用改，
                            #         因为 build_bar_chart_data() 只依赖 stats["num_by_class"]
                            try:
                                bar_plot = gr.BarPlot(
                                    x="船型", y="数量",
                                    value=None,
                                    title="各类船舶数量分布",
                                    height=260,
                                    color="船型",
                                    y_lim=None,
                                )
                            except Exception:
                                bar_plot = None
                                gr.Markdown("_当前 Gradio 版本不支持原生图表组件，"
                                            "升级到 gradio>=4.0 即可启用统计图表_")

                        with gr.Column():
                            # 置信度分布柱状图（分组显示 YOLO 检测置信度 vs ResNet50 分类置信度）
                            try:
                                hist_plot = gr.BarPlot(
                                    x="置信度区间", y="数量",
                                    color="来源",
                                    value=None,
                                    title="置信度分布（检测 vs 分类）",
                                    height=260,
                                )
                            except Exception:
                                hist_plot = None

        # ══════════════ 视频检测区（D3 已接入） ══════════════
        #
        # 【实现位置】
        #   src/inference/predictor.py 的 process_video()
        #   逐帧 cv2.VideoCapture 读取 → pipeline.predict（内部批量分类）→
        #   draw_detections 画中文标签 → cv2.VideoWriter 写回 mp4。
        #
        # 【当前状态】
        #   按钮已启用；处理进度用 gr.Progress() 上报；输出写入 outputs/videos/。
        #   内部目标 ≥15 FPS（任务书只要求视频输入与连续运行流畅）。
        with gr.Group(elem_classes="result-panel"):
            gr.HTML(
                panel_head(
                    "⑦ 视频检测",
                    "上传监控视频文件，逐帧执行「YOLO 定位 + ResNet50 细分类」，"
                    "输出带标注的结果视频与整体统计；内部目标 ≥15 FPS。"
                )
            )

            with gr.Row(equal_height=False):
                # ── 左侧：视频输入 ──
                with gr.Column(scale=5):
                    video_input = gr.Video(
                        label="上传监控视频（建议 MP4，1080p 以内）",
                        sources=["upload"],
                        height=280,
                        elem_id="input-video",
                    )
                    btn_process_video = gr.Button(
                        "▶  开始处理视频",
                        variant="primary",
                        size="lg",
                        elem_classes="primary-btn",
                        # 视频链路已接入，按钮启用
                        interactive=True,
                    )
                    gr.HTML(
                        '<div class="tip-bar">'
                        '<b>处理说明</b>：视频会逐帧走真实级联管线，分类在 pipeline 内批量完成；'
                        '结果写入 <code>outputs/videos/</code>。'
                        '可直接用 <code>data/videos/</code> 中的 5 段 15 FPS 演示视频测试。'
                        '</div>'
                    )

                # ── 右侧：处理结果 ──
                with gr.Column(scale=7):
                    video_output = gr.Video(
                        label="处理结果（逐帧标注后合成的视频）",
                        height=280,
                        interactive=False,
                        elem_id="output-video",
                    )
                    with gr.Row():
                        video_progress = gr.Slider(
                            minimum=0, maximum=100, value=0, step=1,
                            label="处理进度 (%)",
                            info="长视频处理耗时较长，进度条用于反馈当前完成比例",
                            interactive=False,
                        )
                        video_fps = gr.Number(
                            value=None,
                            label="处理帧率 (FPS)",
                            info="内部目标 ≥15 FPS（任务书只要求视频输入与连续运行流畅）",
                            interactive=False,
                        )
                    video_summary = gr.HTML(
                        _video_empty_html(),
                        elem_id="video-summary",
                    )

        # ══════════════ 底部：历史记录与导出 ══════════════
        with gr.Group(elem_classes="result-panel"):
            gr.HTML(panel_head(
                "⑧ 历史检测记录",
                "记录每次检测的时间、图像来源、检出数量、平均置信度与耗时；"
                "支持导出为 CSV，对应任务书 6.③ 的历史查询与记录导出要求。"
            ))
            gr.HTML(
                '<div class="tip-bar" style="margin-bottom:10px">'
                '<b>提示</b>：历史记录已持久化到 <code>outputs/records/history.csv</code>，'
                '逐框明细在 <code>detections.csv</code>；刷新/重启后会自动加载。'
                '</div>'
            )
            history_table = gr.Dataframe(
                headers=HISTORY_HEADERS,
                datatype=["str", "str", "str", "number", "str", "str", "str", "str"],
                value=history_rows if history_rows else None,
                wrap=True,
                interactive=False,
                # 同上：Dataframe 用 max_height，不用 height
                max_height=210,
            )
            with gr.Row():
                btn_export_csv = gr.Button("📥 导出历史汇总 (CSV)", variant="secondary")
                btn_export_detections = gr.Button("📥 导出逐框明细 (CSV)", variant="secondary")
                btn_clear_history = gr.Button("🗑 归档并清空历史", variant="secondary")

        # ══════════════════════════════════════════════════════════════
        # 第十部分：事件绑定（回调函数）
        # ══════════════════════════════════════════════════════════════
        #
        # Gradio 的机制：每个组件事件 = 一个输出值 + 一个输入值。
        # 输入列表 inputs=[...]，输出列表 outputs=[...]，顺序必须严格对应。
        # ------------------------------------------------------------------

        # ── 事件 A：核心检测流程 ★最重要的事件★ ──
        def on_detect(image, det_conf, iou_thres, cls_conf, history):
            """
            点击「开始检测」时执行。

            这是整个界面的核心回调，它做了 5 件事：
                1. 校验输入（没图就提示，不报错）
                2. 调用真实级联推理（DEMO_MODE=True 时才走占位数据）
                3. 渲染结果图 + 统计卡片 + 分布图
                4. 刷新明细表
                5. 刷新两个统计图表 + 追加一条历史记录

            参数与输出必须和下面 on_detect 绑定的 outputs 列表顺序一致。
            """
            # ① 输入校验
            if image is None:
                gr.Warning("请先上传一张监控画面，或点击「载入示例图片」")
                return (
                    None,                                   # 结果图
                    render_stats_cards(None),               # 统计卡片
                    render_class_distribution(None),        # 分布图
                    None,                                   # 明细表（None = 空表，不用 []）
                    history,                                # 历史表格（不变）
                    None,                                   # 船型柱状图
                    None,                                   # 置信度直方图
                    history,                                # 历史状态（不变）
                )

            # ② 调用真实级联推理（DEMO_MODE=True 时内部走占位数据）
            try:
                result = _run_inference(
                    image, det_conf=det_conf, iou_thres=iou_thres, cls_conf=cls_conf
                )
            except Exception as exc:                        # 防止推理出错把界面搞崩
                gr.Warning(f"推理失败：{type(exc).__name__}: {exc}")
                return (
                    image,
                    render_stats_cards(None),
                    render_class_distribution(None),
                    [],
                    history,        # 历史表格
                    None,           # 船型柱状图
                    None,           # 置信度直方图
                    history,        # 历史状态
                )

            # ③④⑤ 组装所有输出
            _, rows = render_detail_table(result)
            try:
                new_history, record_id = append_history(
                    history, result,
                    source_type="image",
                    source_name="上传图片",
                    output_path="",
                    frames_processed=1,
                )
                recorder.append_detections(record_id, _result_detection_rows(result))
            except Exception as exc:
                gr.Warning(f"历史记录写入失败：{type(exc).__name__}: {exc}")
                new_history, record_id = history, ""

            if result.stats.get("num_total", 0) == 0:
                gr.Info("未检测到船舶目标。可尝试降低「检测置信度阈值」后重试。")
            else:
                gr.Info(f"检测完成：共发现 {result.stats['num_total']} 艘船舶，"
                        f"耗时 {result.elapsed_ms:.1f} ms")

            return (
                result.image,                                   # 结果图
                render_stats_cards(result),                     # 统计卡片
                render_class_distribution(result),               # 分布图
                rows,                                           # 明细表
                new_history,                                    # 历史表格
                build_bar_chart_data(result),                    # 船型柱状图数据
                build_confidence_hist_data(result),              # 置信度直方图数据
                new_history,                                     # 历史状态
            )

        # 事件 A 的绑定：注意 inputs 和 outputs 的顺序必须与上面 return 的顺序严格对应
        detect_outputs = [
            output_image, stats_html, dist_html, detail_table,
            history_table,
        ]
        # 图表组件可能因版本缺失，动态组装输出列表
        if bar_plot is not None:
            detect_outputs.append(bar_plot)
        if hist_plot is not None:
            detect_outputs.append(hist_plot)
        detect_outputs.append(history_state)

        btn_detect.click(
            fn=on_detect,
            inputs=[input_image, slider_det_conf, slider_iou, slider_cls_conf, history_state],
            outputs=detect_outputs,
        )

        # ── 事件 B：载入示例图片（只填图，不自动检测） ──
        def on_load_demo_image():
            """
            生成一张占位监控画面填入上传框。

            ★占位★ 将来改成读取真实样例图：
                return np.asarray(Image.open(os.path.join(PROJECT_ROOT, "assets", "sample.jpg")))
            """
            img = make_placeholder_ship_image()
            gr.Info("已载入示例监控画面（代码生成的占位图）。点击「开始检测」查看效果。")
            return img

        btn_demo_img.click(fn=on_load_demo_image, inputs=None, outputs=[input_image])

        # ── 事件 C：清空图片 ──
        def on_clear_image():
            """清空上传框和所有结果展示区，回到初始空状态。"""
            return (
                None,                                       # 输入图
                None,                                       # 结果图
                render_stats_cards(None),                   # 统计卡片
                render_class_distribution(None),            # 分布图
                None,                                       # 明细表（None = 空表）
                None,                                       # 船型图
                None,                                       # 置信度图
                None,                                       # 保存/下载区
            )

        clear_outputs = [input_image, output_image, stats_html, dist_html, detail_table]
        if bar_plot is not None:
            clear_outputs.append(bar_plot)
        if hist_plot is not None:
            clear_outputs.append(hist_plot)
        clear_outputs.append(save_file)

        btn_clear_img.click(fn=on_clear_image, inputs=None, outputs=clear_outputs)

        # ── 事件 D：一键载入演示数据（完整演示：图 + 结果 + 图表 + 历史 + 状态灯） ──
        def on_load_demo_data(det_conf, iou_thres, cls_conf, history):
            """
            完整演示流程：自动生成示例图 → 跑一次真实级联推理 → 刷新所有展示区。

            这个按钮的价值：答辩演示或给老师看进度时，一键就能展示完整效果，
            不用现场找图片、不用等模型加载。

            注意：示例图是代码生成的占位画面，但推理走真实 YOLO + ResNet50 模型。
            """
            img = make_placeholder_ship_image()
            try:
                result = _run_inference(
                    img, det_conf=det_conf, iou_thres=iou_thres, cls_conf=cls_conf
                )
            except Exception as exc:
                gr.Warning(f"演示数据生成失败：{exc}")
                return (
                    img,
                    None,
                    render_stats_cards(None),
                    render_class_distribution(None),
                    [],
                    history,        # 历史表格
                    None,           # 船型图
                    None,           # 置信度图
                    history,        # 历史状态
                    render_status_lights(check_model_status()),
                    None,           # 清空下载区
                )

            _, rows = render_detail_table(result)
            try:
                new_history, record_id = append_history(
                    history, result,
                    source_type="image",
                    source_name="演示数据",
                    output_path="",
                    frames_processed=1,
                    notes="示例图",
                )
                recorder.append_detections(record_id, _result_detection_rows(result))
            except Exception as exc:
                gr.Warning(f"历史记录写入失败：{type(exc).__name__}: {exc}")
                new_history, record_id = history, ""

            gr.Info(f"演示数据已载入：共 {result.stats['num_total']} 艘船舶。"
                    f"示例图为代码生成，推理走真实级联模型。")

            return (
                img,                                        # 输入图
                result.image,                               # 结果图
                render_stats_cards(result),                 # 统计卡片
                render_class_distribution(result),           # 分布图
                rows,                                       # 明细表
                new_history,                                # 历史表格
                build_bar_chart_data(result),                # 船型图
                build_confidence_hist_data(result),          # 置信度图
                new_history,                                 # 历史状态
                render_status_lights(check_model_status()),   # 真实状态灯
                None,                                        # 清空下载区
            )

        demo_outputs = [input_image, output_image, stats_html, dist_html,
                        detail_table, history_table]
        if bar_plot is not None:
            demo_outputs.append(bar_plot)
        if hist_plot is not None:
            demo_outputs.append(hist_plot)
        demo_outputs += [history_state, status_html, save_file]

        btn_load_demo.click(
            fn=on_load_demo_data,
            inputs=[slider_det_conf, slider_iou, slider_cls_conf, history_state],
            outputs=demo_outputs,
        )

        # ── 事件 E：保存结果图 ──
        def on_save_image(image, result_image):
            """
            把结果图保存到 outputs/images/ 并返回可下载文件。

            ★占位★ 未来增强：同时写出同名 .json 记录检测明细，实现"图 + 结果"成对留档。
            """
            target = result_image if result_image is not None else image
            if target is None:
                gr.Warning("没有可保存的图片，请先执行检测")
                return None
            try:
                path = save_result_image(target, None)
                gr.Info(f"已保存到：{path}")
                return path
            except Exception as exc:
                gr.Warning(f"保存失败：{exc}")
                return None

        btn_save_img.click(
            fn=on_save_image,
            inputs=[input_image, output_image],
            outputs=[save_file],
        )

        # ── 事件 F：导出历史记录 CSV ──
        def on_export_csv(history):
            """
            把历史记录导出成 CSV。

            导出文件本身也落在 outputs/records/，既下载又留档。
            """
            path = export_history_csv(history)
            if path is None:
                gr.Warning("暂无历史记录可导出，请先执行检测")
                return None
            gr.Info(f"已导出：{path}")
            return path

        btn_export_csv.click(fn=on_export_csv, inputs=[history_state], outputs=[save_file])

        # ── 事件 F2：导出逐框明细 CSV ──
        def on_export_detections(history):
            path = export_detections_csv(history)
            if path is None:
                gr.Warning("暂无逐框明细可导出，请先执行检测")
                return None
            gr.Info(f"已导出逐框明细：{path}")
            return path

        btn_export_detections.click(
            fn=on_export_detections, inputs=[history_state], outputs=[save_file]
        )

        # ── 事件 J：视频处理（D3 已接入，D4 写入历史） ──
        # progress 是 Gradio 的特殊参数：不需要写进 inputs，Gradio 会自动注入。
        def on_process_video(video_path, det_conf, iou_thres, cls_conf, history,
                             progress=gr.Progress()):
            """
            视频处理回调：调用 predictor.process_video，返回
            (结果视频路径, 进度百分比, 处理帧率, 统计HTML, 历史表, 历史状态)。

            返回值必须与下面 outputs 的顺序严格对应。
            """
            if not video_path:
                gr.Warning("请先上传一个视频文件")
                return None, 0, None, _video_empty_html(), history, history

            try:
                result = _process_video(
                    video_path,
                    det_conf=det_conf,
                    iou_thres=iou_thres,
                    cls_conf=cls_conf,
                    progress=progress,
                )
            except Exception as exc:
                gr.Warning(f"视频处理失败：{type(exc).__name__}: {exc}")
                return None, 0, None, _video_empty_html(), history, history

            stats = result.stats
            frames = int(stats.get("frames_processed", 0))
            dets = int(stats.get("total_detections", 0))
            fps = float(stats.get("processing_fps", 0.0))
            summary = _video_summary_html(stats)

            try:
                new_history, record_id = append_history(
                    history, result,
                    source_type="video",
                    source_name=os.path.basename(video_path),
                    output_path=os.path.relpath(result.output_path, PROJECT_ROOT),
                    frames_processed=frames,
                    video_duration_s=stats.get("video_duration_s", ""),
                    notes=f"{frames} 帧 / {fps:.1f} FPS",
                )
                recorder.append_detections(record_id, result.detections)
            except Exception as exc:
                gr.Warning(f"历史记录写入失败：{type(exc).__name__}: {exc}")
                new_history, record_id = history, ""

            info_tail = f"，记录ID {record_id}" if record_id else ""
            gr.Info(
                f"视频处理完成：{frames} 帧，累计检出 {dets} 次，"
                f"{fps:.1f} FPS{info_tail}"
            )
            return result.output_path, 100, round(fps, 1), summary, new_history, new_history

        btn_process_video.click(
            fn=on_process_video,
            inputs=[video_input, slider_det_conf, slider_iou, slider_cls_conf, history_state],
            outputs=[video_output, video_progress, video_fps, video_summary,
                     history_table, history_state],
        )

        # ── 事件 G：归档并清空历史记录 ──
        def on_clear_history(history):
            try:
                archived = recorder.archive_history()
            except Exception as exc:
                gr.Warning(f"归档失败，未清空历史：{type(exc).__name__}: {exc}")
                return history, history
            if archived:
                gr.Info(f"已归档 {len(archived)} 个文件到 outputs/records/history_archive/")
            else:
                gr.Info("没有历史数据需要归档")
            return [], None

        btn_clear_history.click(
            fn=on_clear_history, inputs=[history_state],
            outputs=[history_state, history_table],
        )

        # ── 事件 H：页面载入时刷新一次状态灯 ──
        # 这样将来如果你在启动前就把权重准备好了，一打开页面就能看到绿灯
        demo.load(fn=lambda: render_status_lights(check_model_status()),
                  inputs=None, outputs=[status_html])

        # 事件 I 的旧占位已移除：视频处理见事件 J（on_process_video → _process_video）。

    return demo


# ==============================================================================
# 第十一部分：程序入口
# ==============================================================================

def main() -> None:
    """启动 Web 服务。"""
    if not HAS_GRADIO:
        print("=" * 78)
        print("错误：未检测到 gradio 库，无法启动界面。")
        print("=" * 78)
        print("请先在 conda 环境中安装依赖：")
        print()
        print("    conda create -n ship python=3.11 -y")
        print("    conda activate ship")
        print('    pip install "gradio>=6.16.0,<7.0" "numpy>=1.26,<3.0" "pillow>=10.0,<13.0" "pandas>=2.0,<4.0"')
        print()
        print("进行模型训练与真实推理时还需安装（注意必须带 --index-url，否则装成 CPU 版）：")
        print("    pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121")
        print('    pip install "ultralytics>=8.3.0" opencv-python scikit-learn matplotlib seaborn tensorboard')
        print()
        print("完整说明见项目根目录的 requirements.txt")
        print("=" * 78)
        return

    # 确保输出目录存在（保存结果图、导出 CSV、视频输出时要用）
    os.makedirs(OUTPUT_IMG_DIR, exist_ok=True)
    os.makedirs(OUTPUT_REC_DIR, exist_ok=True)
    os.makedirs(OUTPUT_VIDEO_DIR, exist_ok=True)

    demo = build_app()

    print("=" * 78)
    print(f"  {SERVER_NAME}  ——  系统版 v1.0")
    print("=" * 78)
    print(f"  访问地址 : http://{SERVER_HOST}:{SERVER_PORT}")
    print(f"  运行模式 : {'演示模式（占位伪数据）' if DEMO_MODE else '真实推理模式（图片 + 视频）'}")
    print(f"  项目根目录: {PROJECT_ROOT}")
    print(f"  结果图输出: {OUTPUT_IMG_DIR}")
    print(f"  记录输出  : {OUTPUT_REC_DIR}")
    print("-" * 78)
    print("  提示：图片和视频均已接入真实模型；演示视频在 data/videos/。")
    print("       按 Ctrl + C 停止服务。")
    print("=" * 78)

    demo.launch(
        server_name=SERVER_HOST,
        server_port=SERVER_PORT,
        # ★★★ 下面两个参数在 Gradio 6 里必须传给 launch()，不能传给 gr.Blocks() ★★★
        # 详见 build_app() 的文档字符串：写在 Blocks() 里会被静默丢弃，样式全部失效。
        theme=gr.themes.Soft(
            primary_hue="blue",       # 主色：海蓝，配合"水上安防"的课题语境
            secondary_hue="cyan",     # 辅色：青色，用于图表第二系列
            neutral_hue="slate",      # 中性色：偏冷的灰蓝，比默认灰更协调
        ),
        css=CUSTOM_CSS,               # 本文件第八部分定义的完整自定义样式
        # Gradio 只允许返回「当前工作目录 / 系统临时目录 / allowed_paths」里的文件。
        # 从 PyCharm 运行时工作目录通常是 ship_design/app，而视频写在 ship_design/outputs/videos，
        # 不加 allowed_paths 就会报 InvalidPathError。图片保存、CSV 导出同理。
        allowed_paths=[
            OUTPUT_IMG_DIR,
            OUTPUT_REC_DIR,
            OUTPUT_VIDEO_DIR,
        ],
        share=False,          # 设为 True 可生成公网临时链接（答辩远程演示时可能有用，但有安全风险）
        show_error=True,      # 出错误时在页面上显示详细堆栈，方便调试
        inbrowser=False,      # 设为 True 可自动打开浏览器
    )


if __name__ == "__main__":
    main()
