# 基线实验报告（阶段 3 交付物）

> 对应任务书阶段 3（2026.11.21—12.10）：复现 YOLOv8 / YOLO11 等基线模型并完成性能摸底。
> 日期：2026-11-21　硬件：RTX 3070 8 GB

---

## 1. 实验设置

| 项目 | 设置 |
|---|---|
| 数据集 | `data/detection`（按视频来源分组划分，无同源泄漏） |
| 训练 / 验证 / 测试 | 4900 / 1400 / 700 张（70 / 20 / 10%） |
| 检测框 | 6451 / 1834 / 936（合计 9221） |
| 类别 | 单类 `ship`（船型细分由 ResNet50 承担） |
| 输入尺寸 | 640×640 |
| batch | 8（梯度累积到等效 64） |
| 轮数 / 早停 | 80 / patience 20 |
| 优化器 | auto，lr0=0.01 |
| 随机种子 | 20261121（deterministic=True） |
| 增强 | Ultralytics 默认（mosaic、HSV、翻转等），**未加入任何针对性改进** |
| 预训练 | COCO 预训练权重 |

两个模型使用**完全相同的**数据、参数与种子，唯一变量是模型本身。

---

## 2. 训练过程

| 模型 | 耗时 | 每轮 | 最佳轮次 | 末轮 mAP50 | 末轮 mAP50-95 |
|---|---|---|---|---|---|
| YOLOv8n | 51.3 min | 38.1 s | ep69 | 0.9621 | 0.6786 |
| YOLO11n | 55.3 min | 41.1 s | ep75 | 0.9666 | 0.6836 |

两者都稳定收敛，无 NaN、无 early stopping 触发。

---

## 3. 测试集结果对比

| 指标 | YOLOv8n | YOLO11n | 更优 |
|---|---|---|---|
| **mAP50** | 0.9855 | **0.9866** | YOLO11n |
| **mAP50-95** | 0.7362 | **0.7418** | YOLO11n |
| Precision（val 口径） | 0.9636 | **0.9704** | YOLO11n |
| Recall（val 口径） | **0.9608** | 0.9562 | YOLOv8n |
| 参数量 | 3.138 M | **2.605 M** | YOLO11n（小 17%） |
| 权重大小 | 6.19 MB | **5.23 MB** | YOLO11n |
| 单图推理 | 1.373 ms | **1.319 ms** | YOLO11n |
| 端到端（含前后处理） | 2.123 ms | **1.999 ms** | YOLO11n |
| 吞吐 | 471 FPS | **500 FPS** | YOLO11n |
| TP / FP / FN（conf=0.25） | 919 / 89 / 17 | 916 / **70** / 20 | YOLO11n 误检更少 |
| 完全正确的图 | 617 / 700 | **630 / 700** | YOLO11n |

**结论**：YOLO11n 在精度、速度、体积三项全面略优，误检少 21 个；唯一落后的是召回（−0.5 个点，漏检多 3 个）。
差距幅度在 0.5–1 个百分点量级，属于"同代轻量模型"的正常差异，**足以作为后续改进的统一基线**。

> 后续改进将以 **YOLO11n** 为基准模型，YOLOv8n 保留作为对照。

---

## 4. 泄漏影响的量化（重要）

同一套 YOLOv8n 配置，在旧的"图片级随机划分"（`data/detection_dev`）和新的"按来源分组划分"上各跑一次：

| 指标 | 旧划分（有泄漏） | 新划分（无泄漏） | 差值 |
|---|---|---|---|
| mAP50 | 0.9873 | 0.9855 | −0.2 |
| mAP50-95 | 0.7936 | 0.7362 | **−5.7** |
| 完全正确的图 | 648 / 700 | 617 / 700 | −31 张 |

解读：泄漏主要抬高**定位精度**（mAP50-95），对"能否找到"（mAP50）影响很小。
原因是同源相邻帧的船姿态几乎一致，模型在这些帧上框得特别准。

---

## 5. 失败案例分析

从 700 张测试图中挑出误检/漏检最多的 30 张（见 `outputs/eval/<时间戳>/*/failures/`），
归纳出**一个占主导的模式**：

- **长条低对比度货船被拆成多个框**：船体又长又扁、与堤岸/水面颜色接近，NMS 后两个框 IoU 很低，
  于是船头、船尾被同时判为"两条船"。80 张误检图里绝大多数属于此类。
- **贴岸船舶漏检**：目标与岸边建筑连成一片时容易漏掉（17 张漏检图多为此类）。

这两点是后续"针对性改进"的直接依据：**不是笼统做数据增强，而是针对长条目标被拆分、贴岸低对比度这两个具体失效模式**。

---

## 6. 产物位置

| 内容 | 路径 |
|---|---|
| YOLOv8n 训练产物 | `outputs/yolo/yolov8n_baseline/` |
| YOLO11n 训练产物 | `outputs/yolo/yolo11n_baseline/` |
| 模型权重 | 各自 `weights/best.pt` |
| 训练曲线 | 各自 `results.png`、`BoxPR_curve.png`、`BoxF1_curve.png`、`confusion_matrix.png` |
| 测试集评估 | `outputs/eval/20261121_233709/` |
| 对比表 | `outputs/eval/20261121_233709/metrics_summary.csv` |
| 逐图统计与失败图 | `outputs/eval/20261121_233709/<模型名>/per_image.csv`、`failures/` |

---

## 7. 复现命令

```powershell
# 训练（两行唯一区别是 --model 与 --run-name）
python src/train/train_yolo.py --model weights/pretrained/yolov8n.pt --run-name yolov8n_baseline
python src/train/train_yolo.py --model weights/pretrained/yolo11n.pt --run-name yolo11n_baseline

# 测试集评估 + 对比表
python src/train/evaluate_yolo.py --data configs/data.yaml ^
  --weights outputs/yolo/yolov8n_baseline/weights/best.pt outputs/yolo/yolo11n_baseline/weights/best.pt
```

---

> 论文引用：双基线（YOLOv8n 0.9855/0.7362、YOLO11n 0.9866/0.7418）用于论文第 2.1 节与表 4-2；
> 选定 YOLO11n 的理由见第 4.1 节。数字改动须同步论文（脚本见 docs/paper_notes.md）。

