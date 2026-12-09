# 船舶检测与细粒度分类系统

> 基于 YOLO + ResNet50 级联模型的近岸水域船舶检测与细粒度分类 Web 系统
>
> 广州软件学院 · 电子信息与控制工程学院 · 智能科学与技术专业
> 毕业设计课题（2027 届）

---

## 一、当前进度：系统版 v1.0

**已完成**：数据、YOLO11n/YOLOv8n 双基线、ResNet50 六类分类、级联推理、Gradio 图片/视频真实推理、历史记录持久化、页头模型指标条、困难场景测试集（18 组 / 12,600 张）、**B4 四档消融（A0/A1/A1'/A2）**、**部署切换（检测 A2 + 分类器 v2）**、**论文初稿（34 页 / 8470 字）**；图片走 `src/inference/pipeline.py`，视频走 `src/inference/predictor.py`，记录走 `src/utils/recorder.py`。

**当前指标（部署口径）**：检测 mAP50 **0.9888**；系统端到端 **0.8654**（干净）/ **0.8066**（夜间重）/ **0.7244**（雾重）；单图 21.07 ms。

**当前限制**：B5 超参调优、E 阶段（在 app 上复走测试流程）未做；论文需导师反馈后修改。D6 稳定性测试已按要求**暂缓（排最后）**。

> **当前架构**：`app.py` 只负责界面与数据契约；图片推理走 `pipeline.py`，视频推理走 `predictor.py`，两者共用同一套 YOLO + ResNet50 权重。

---

## 二、快速开始

```bash
# 使用已配置好的 conda 环境（Python 3.11 / torch cu121 / ultralytics / gradio）
conda activate ship

# 启动界面
python app/app.py
```

浏览器打开 **http://127.0.0.1:7860**。可直接上传图片，或上传 `data/videos/` 中的 5 段 15 FPS 演示视频。

### 验证界面逻辑是否正常

```bash
python app/smoke_test.py
```

这个脚本在**不装 Gradio 的情况下**也能运行，用于验证伪数据生成、画框、统计、图表数据构造、历史记录、CSV 导出等纯逻辑。改完代码先跑它，比在浏览器里点半天效率高。

---

## 三、目录结构

```
船舶毕设/
├── app/
│   ├── app.py                    ★ Web 界面主程序（当前唯一可运行的入口）
│   └── smoke_test.py              界面层冒烟测试（不依赖 Gradio）
│
├── configs/                       配置目录（待填）
│   ├── data.yaml                  YOLO 数据集配置：路径 + 类别名
│   └── yolo_train.yaml            检测训练超参与数据增强策略
│
├── data/                          数据目录（不进 git，体积大）
│   ├── raw/                       原始下载的数据集
│   ├── detection/                 转成 YOLO 格式的检测数据集
│   │   ├── images/{train,val,test}/
│   │   └── labels/{train,val,test}/
│   └── classification/            由检测框裁剪生成的分类数据集
│
├── src/                           源代码（待填）
│   ├── datasets/                  数据清洗、格式转换、划分、抽检、裁剪
│   ├── models/                    模型构建（YOLO 变体切换、ResNet50 改造）
│   ├── train/                     训练与评估入口
│   ├── inference/                 ★ pipeline.py：级联推理引擎（核心枢纽）
│   └── utils/                     日志、指标、记录持久化
│
├── weights/                       模型权重（训练产物）
│   ├── best.pt                    ★ YOLO 检测权重（待训练）
│   └── resnet50_best.pth          ★ ResNet50 分类权重（待训练）
│
├── outputs/                       运行输出
│   ├── images/                    保存的检测结果图
│   ├── records/                   导出的 CSV 检测记录
│   └── logs/                      TensorBoard 日志
│
├── assets/                        示例图片、中文字体等静态资源
└── requirements.txt               依赖清单
```

---

## 四、界面功能对照任务书要求

| 任务书要求（第 6 条） | 界面实现位置 | 状态 |
|---|---|---|
| 基于 Gradio 构建 Web 可视化界面 | `app.py` → `build_app()` | 已完成 |
| 支持图片上传 | 左栏「① 图像输入」 | 已完成 |
| 显示检测框 | `draw_detections()` | 已完成 |
| 显示 YOLO 检测类别 + 置信度 | 检测框标签第一行 | 已完成 |
| 显示 ResNet50 细分类别 + 置信度 | 检测框标签第二行 | 已完成 |
| 检测置信度阈值调节 | 滑块 `det_conf` | 已完成 |
| IoU 阈值调节 | 滑块 `iou_thres` | 已完成 |
| 分类阈值调节 | 滑块 `cls_conf` | 已完成 |
| 各类船舶数量统计 | 「各类船舶数量分布」+ 柱状图 | 已完成 |
| 各细分类别数量统计 | 「细分类别统计」标签组 | 已完成 |
| 平均置信度 | 统计卡片第 2、3 张 | 已完成 |
| 单帧检测耗时 | 统计卡片第 4 张 | 已完成 |
| 处理帧率 | 统计卡片第 4 张副标题 | 已完成 |
| 历史结果查询 | 底部「历史检测记录」表格 | 已完成（内存版） |
| 图片保存 | 「💾 保存结果图」按钮 | 已完成 |
| 检测记录导出 | 「📥 导出检测记录 (CSV)」 | 已完成 |
| **视频文件输入** | ⑦ 视频检测 → `_process_video()` | 已完成（H.264 输出，实测 36.25 FPS） |
| 分类准确率显示 | — | **待开发**（需测试集统计） |

---

## 五、推理架构与接口契约

图片与视频均已接入真实模型，不再是占位：

| 输入 | 入口 | 说明 |
|---|---|---|
| 图片 | `_predict_cascade()` | 调用 `src/inference/pipeline.py` 的 `get_pipeline().predict()` |
| 视频 | `_process_video()` | 调用 `src/inference/predictor.py` 的 `process_video()`；逐帧级联、批量分类、H.264 写回 |

### 必须遵守的接口契约

`pipeline.predict()` 必须返回 `InferenceResult` 对象（结构定义见 `app.py` 第二部分），其中：

- `image`：`(H, W, 3)` uint8 RGB 的 numpy 数组
- `detections`：`Detection` 列表，每个含 `box / det_class / det_conf / fine_class / fine_conf`
- `stats`：必须含 `num_total`、`num_by_class`、`num_by_fine`、`avg_det_conf`、`avg_fine_conf`、`fps`、`backend` 七个键

> **⚠ 一个容易踩的坑**：分类置信度低于阈值时，`fine_conf` 必须填 `UNKNOWN_CONF`（即 `-1.0`），**不能填 `0.0`**。因为 `0.0` 会被统计逻辑当成"模型给出了 0% 置信度的判断"，画到置信度分布图上会在最低区间凭空多出一根柱子，结论就完全错了。

### 视频与历史记录

- **视频输入（已完成）**：`src/inference/predictor.py` 的 `process_video()` 逐帧走级联管线，分类由 pipeline 内部批量完成；输出 H.264（`avc1`）mp4 到 `outputs/videos/`。内部目标 **≥15 FPS**（任务书只要求视频输入与连续运行流畅）。演示素材在 `data/videos/`（5 段 15 FPS，见该目录 `README.md`）。
- **历史记录持久化（已完成）**：`src/utils/recorder.py` 写 `outputs/records/history.csv` + `detections.csv`；启动自动加载，支持归档清空、导出汇总/逐框明细。字段说明见 `outputs/records/README.md`。

---

## 六、技术栈

| 环节 | 技术选型 |
|---|---|
| 编程语言 | Python 3.10+ |
| 深度学习框架 | PyTorch 2.x |
| 目标检测 | Ultralytics YOLO（YOLOv8 / YOLO11） |
| 细粒度分类 | torchvision ResNet50 |
| 图像处理 | OpenCV、NumPy、Pillow |
| 数据标注 | LabelImg / X-AnyLabeling |
| 实验记录 | TensorBoard |
| Web 界面 | Gradio |
| 硬件环境 | RTX 3070（8 GB 显存） |

---

## 七、开发路线图

- [x] **阶段 0**：项目骨架 + Web 界面
- [x] **阶段 1**：数据准备 —— 解压、清洗、YOLO 格式转换、按源分组 7:2:1、质量抽检
- [x] **阶段 2**：YOLO 检测模型 —— YOLOv8n / YOLO11n 双基线；**四档消融 A0/A1/A1'/A2 已完成**，B5 调参待做
- [x] **阶段 3**：ResNet50 分类器 —— 检测框裁剪、训练、混淆矩阵；**v2 退化增强版已部署**
- [x] **阶段 4**：接入真实模型 —— 图片/视频真实推理、历史持久化、页头模型指标条均已完成；D6 暂缓
- [x] **阶段 5**：系统测试 —— 精度 / 速度 / 鲁棒性 / 失败案例 已在论文第 7 章完成；E 阶段还需在 app 上复走一遍留截图
- [x] **阶段 6**：论文撰写 —— **初稿完成（2026-11-28）**，待导师反馈；答辩未开始

---

## 八、常见问题

**Q：启动报错 `ModuleNotFoundError: No module named 'gradio'`**
A：确认已 `conda activate ship`；依赖清单见 `requirements.txt`。

**Q：端口 7860 被占用**
A：改 `app.py` 顶部的 `SERVER_PORT`（试 7861、7862）。

**Q：检测框里的中文显示成方框或问号**
A：系统缺少中文字体。`_load_cjk_font()` 里会按顺序尝试微软雅黑、黑体、宋体。若都不存在，把一个 `.ttf` 字体放进 `assets/` 并在该函数里固定加载它。

**Q：想给局域网内其他设备访问（例如手机上看）**
A：把 `SERVER_HOST` 改成 `"0.0.0.0"`，然后用 `http://本机IP:7860` 访问。注意 Windows 防火墙可能会拦，需要放行。

**Q：为什么画框用 Pillow 而不用 OpenCV？**
A：因为 OpenCV 的 `putText` 不支持中文，标签会变成问号。Pillow 配合中文字体可以正常显示。

**Q：视频处理完成，但页面报 `Cannot move ... InvalidPathError`**
A：Gradio 只允许返回「当前工作目录 / 系统临时目录 / `allowed_paths`」里的文件。`app.py` 的 `launch()` 已把 `outputs/images`、`outputs/records`、`outputs/videos` 加入 `allowed_paths`；如果你改了输出目录，也要同步加进去。

**Q：控制台出现 `Failed to load OpenH264 library ...`**
A：这是 OpenCV 先尝试 openh264 的警告，随后会回退到系统 H.264 编码器；只要输出视频的 `codec=avc1`、页面能播放，就可以忽略。
