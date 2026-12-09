# 检测记录说明（D4 持久化）

> 更新时间：2026-11-24
> 实现：`src/utils/recorder.py`
> 写入方：`app/app.py` 的图片检测、视频检测、演示数据三个入口。

---

## 1. 文件

```text
outputs/records/
├─ history.csv          # 一次检测一行（图片/视频都记）
├─ detections.csv       # 一个检测框一行，用 record_id 关联 history.csv
├─ history_archive/     # 「归档并清空历史」时移到这里
└─ README.md
```

- 两个 CSV 都用 `utf-8-sig` 编码，Excel 直接双击打开中文不乱码。
- 不要在 app 运行时用 Excel 打开并保存这两个文件（会占用文件，导致追加失败）。
- 归档不会删除数据：旧文件移到 `history_archive/history_*.csv` 和 `detections_*.csv`。

---

## 2. `history.csv` 字段

| 字段 | 含义 |
|---|---|
| `record_id` | 记录 ID，格式 `YYYYmmdd_HHMMSS_ffffff`，用于关联逐框明细 |
| `timestamp` | 检测时间 |
| `source_type` | `image` / `video` |
| `source_name` | 显示名称：`上传图片` / `演示数据` / 视频文件名 |
| `num_total` | 检出数量。图片为框数；视频为**跨帧累计**检出次数 |
| `num_by_class_json` | 粗类别计数 JSON，例如 `{"cargo": 3}` |
| `num_by_fine_json` | 细分类别计数 JSON，例如 `{"ore_carrier": 2, "unknown": 1}` |
| `main_class` | 数量最多的粗类别（英文 slug） |
| `avg_det_conf` | 平均检测置信度 |
| `avg_fine_conf` | 平均分类置信度（已排除未识别） |
| `elapsed_ms` | 端到端耗时（图片为单图，视频为整个视频） |
| `fps` | 图片为 `1000/elapsed_ms`；视频为端到端处理 FPS |
| `frames_processed` | 图片为 1；视频为实际处理帧数 |
| `video_duration_s` | 视频源时长；图片为空 |
| `backend` | 推理后端，例如 `best + ResNet50 (cuda:0)` |
| `output_path` | 结果视频相对路径；图片为空 |
| `notes` | 备注，例如视频的 `60 帧 / 57.3 FPS` |

> 视频的 `num_total`、`num_by_class_json`、`num_by_fine_json` 都是**跨帧累计**；
> 同一艘船在多帧出现会被重复计数，不是“唯一船舶数”。

---

## 3. `detections.csv` 字段

| 字段 | 含义 |
|---|---|
| `record_id` | 对应 `history.csv` 的记录 ID |
| `frame_index` | 图片为 0；视频为第几帧（从 1 开始） |
| `det_index` | 同一帧内的第几个框（从 0 开始） |
| `video_time_s` | 视频时间（秒）；图片为空 |
| `x1,y1,x2,y2` | 检测框像素坐标 |
| `det_class` | 粗类别（cargo / fishing / passenger / ship） |
| `det_conf` | YOLO 检测置信度 |
| `fine_class` | ResNet50 细分类别；未识别为 `unknown` |
| `fine_conf` | 分类置信度；未识别为 `-1.0` |

---

## 4. 查看方式

### Excel

直接双击 `history.csv` / `detections.csv`。  
如果 Excel 提示编码，选择 UTF-8；文件本身带 BOM，正常不会乱码。

### pandas

```python
import pandas as pd

history = pd.read_csv("outputs/records/history.csv", encoding="utf-8-sig")
detections = pd.read_csv("outputs/records/detections.csv", encoding="utf-8-sig")

# 某一条记录的所有框
one = detections[detections["record_id"] == "20261124_150037_506123"]
```

### 系统页面

app 启动时会自动读取 `history.csv`，刷新/重启后历史表仍在，不需要手动导入。

---

## 5. 导出

页面底部有两个导出按钮：

- 「导出历史汇总 (CSV)」→ 复制 `history.csv` 为 `exports/history_export.csv`
- 「导出逐框明细 (CSV)」→ 复制 `detections.csv` 为 `exports/detections_export.csv`

导出文件统一放在 `outputs/records/exports/`，**固定文件名，每次覆盖**。
覆盖前，上一份会被移进 `exports/archive/`（`history_export_<时间戳>.csv`），不删除。

这样 `records/` 根目录只会保留两个数据表和目录，不会被导出副本越堆越多。

---

## 6. 清空

「归档并清空历史」会把当前两个 CSV 移到：

```text
outputs/records/history_archive/history_YYYYmmdd_HHMMSS_ffffff.csv
outputs/records/history_archive/detections_YYYYmmdd_HHMMSS_ffffff.csv
```

然后重建空表头。数据没有丢，需要时可以手动从 archive 里取回。
