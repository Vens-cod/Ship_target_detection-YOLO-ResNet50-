# -*- coding: utf-8 -*-
"""历史记录持久化：history.csv + detections.csv + 归档。

设计目标
--------
- `outputs/records/history.csv`：一次检测一行，图片/视频都记；
- `outputs/records/detections.csv`：一个检测框一行，带 record_id 关联；
- 启动时由 app.py 调 `load_history()` 自动加载，刷新/重启不丢；
- 「清空历史记录」不删除数据，而是移到 `history_archive/`；
- 「导出」写固定文件名到 `exports/`，覆盖上一次，旧快照移进 `exports/archive/`，
  保证 records 根目录不被导出副本堆满；
- 写入用 CSV + utf-8-sig（Excel 打开中文不乱码），追加时用无 BOM 的 utf-8，
  避免每条记录前面都多一个 BOM。

注意
----
- 这两个文件是“运行记录”，不是训练数据，不要放进 `data/detection/`；
- 并发写入用模块级 `threading.Lock` 保护；Gradio 多事件同时写时不会串行错位；
- 文件被 Excel 打开并占用时，追加可能失败；界面会给出 warning，不影响本次检测结果。
"""

from __future__ import annotations

import csv
import json
import os
import shutil
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RECORD_DIR = PROJECT_ROOT / "outputs" / "records"
HISTORY_CSV = RECORD_DIR / "history.csv"
DETECTIONS_CSV = RECORD_DIR / "detections.csv"
ARCHIVE_DIR = RECORD_DIR / "history_archive"

HISTORY_FIELDS = [
    "record_id", "timestamp", "source_type", "source_name",
    "num_total", "num_by_class_json", "num_by_fine_json", "main_class",
    "avg_det_conf", "avg_fine_conf", "elapsed_ms", "fps",
    "frames_processed", "video_duration_s", "backend", "output_path", "notes",
]

DETECTION_FIELDS = [
    "record_id", "frame_index", "det_index", "video_time_s",
    "x1", "y1", "x2", "y2",
    "det_class", "det_conf", "fine_class", "fine_conf",
]

_LOCK = threading.Lock()


def _stamp() -> str:
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]


def new_record_id() -> str:
    """生成唯一记录 ID，例如 20261124_150037_506123。"""
    return datetime.now().strftime("%Y%m%d_%H%M%S_%f")


def _read_header(path: Path) -> list[str] | None:
    try:
        with path.open(encoding="utf-8-sig", newline="") as handle:
            return next(csv.reader(handle), None)
    except Exception:
        return None


def _ensure_csv(path: Path, fields: list[str]) -> None:
    """文件不存在/为空/表头不匹配时，创建或归档后重建。"""
    RECORD_DIR.mkdir(parents=True, exist_ok=True)
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)

    if path.exists() and path.stat().st_size > 0:
        header = _read_header(path)
        if header == fields:
            return
        # 旧版本/旧表头：先归档，避免追加时列错位
        legacy = ARCHIVE_DIR / f"{path.stem}_legacy_{_stamp()}{path.suffix}"
        shutil.move(str(path), str(legacy))

    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()


def ensure_files() -> None:
    """确保目录和两个 CSV 的表头存在。"""
    RECORD_DIR.mkdir(parents=True, exist_ok=True)
    ARCHIVE_DIR.mkdir(parents=True, exist_ok=True)
    _ensure_csv(HISTORY_CSV, HISTORY_FIELDS)
    _ensure_csv(DETECTIONS_CSV, DETECTION_FIELDS)


def _normalise_row(row: dict[str, Any], fields: list[str]) -> dict[str, Any]:
    """补齐字段；dict/list 自动转 JSON 字符串，便于放进 CSV。"""
    out: dict[str, Any] = {}
    for field in fields:
        value = row.get(field, "")
        if isinstance(value, (dict, list)):
            value = json.dumps(value, ensure_ascii=False)
        out[field] = value
    return out


def append_history(record: dict[str, Any]) -> None:
    """追加一条汇总记录。record 的键见 HISTORY_FIELDS。"""
    ensure_files()
    row = _normalise_row(record, HISTORY_FIELDS)
    with _LOCK:
        with HISTORY_CSV.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=HISTORY_FIELDS)
            writer.writerow(row)
            handle.flush()
            os.fsync(handle.fileno())


def append_detections(record_id: str, rows: Iterable[dict[str, Any]]) -> int:
    """追加逐框明细；rows 为 dict 列表，返回写入条数。"""
    ensure_files()
    rows = list(rows)
    if not rows:
        return 0

    with _LOCK:
        with DETECTIONS_CSV.open("a", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=DETECTION_FIELDS)
            count = 0
            for row in rows:
                item = _normalise_row(row, DETECTION_FIELDS)
                item["record_id"] = record_id
                writer.writerow(item)
                count += 1
            handle.flush()
            os.fsync(handle.fileno())
    return count


def load_history(limit: int | None = None) -> list[dict[str, str]]:
    """读取 history.csv；文件不存在时返回空列表。"""
    if not HISTORY_CSV.exists() or HISTORY_CSV.stat().st_size == 0:
        return []
    ensure_files()
    with HISTORY_CSV.open(encoding="utf-8-sig", newline="") as handle:
        records = [dict(row) for row in csv.DictReader(handle)]
    if limit is not None:
        records = records[-limit:]
    return records


def _has_data_rows(path: Path) -> bool:
    if not path.exists() or path.stat().st_size == 0:
        return False
    with path.open(encoding="utf-8-sig", newline="") as handle:
        # 第一行是表头，第二行开始才是数据
        next(handle, None)
        return bool(handle.readline())


def _export_dir() -> Path:
    """导出目录（每次从 RECORD_DIR 现算）。

    故意不缓存成模块常量：测试脚本会把 RECORD_DIR 重定向到临时目录，
    常量在导入时就把路径定死了，会导致测试数据写进真实的 outputs/records/。
    """
    return RECORD_DIR / "exports"


def _export_archive_dir() -> Path:
    return _export_dir() / "archive"


def _prepare_export(dest: Path) -> None:
    """导出前准备目标：确保目录存在；若上一份快照还在，先移进归档（不删除）。"""
    _export_dir().mkdir(parents=True, exist_ok=True)
    if dest.exists():
        _export_archive_dir().mkdir(parents=True, exist_ok=True)
        shutil.move(str(dest), str(_export_archive_dir() / f"{dest.stem}_{_stamp()}.csv"))


def export_history_csv() -> str | None:
    """把 history.csv 复制成一份最新的下载文件。

    固定文件名（覆盖），避免每点一次导出就多一个副本；旧的那份移进 exports/archive/。
    """
    ensure_files()
    if not _has_data_rows(HISTORY_CSV):
        return None
    dest = _export_dir() / "history_export.csv"
    _prepare_export(dest)
    shutil.copy2(HISTORY_CSV, dest)
    return str(dest)


def export_detections_csv() -> str | None:
    """把 detections.csv 复制成一份最新的下载文件（同上，旧份归档）。"""
    ensure_files()
    if not _has_data_rows(DETECTIONS_CSV):
        return None
    dest = _export_dir() / "detections_export.csv"
    _prepare_export(dest)
    shutil.copy2(DETECTIONS_CSV, dest)
    return str(dest)


def archive_history() -> list[str]:
    """归档当前 history.csv / detections.csv，并重建空表头。"""
    ensure_files()
    stamp = _stamp()
    archived: list[str] = []
    with _LOCK:
        for source, prefix in ((HISTORY_CSV, "history"), (DETECTIONS_CSV, "detections")):
            if source.exists() and _has_data_rows(source):
                dest = ARCHIVE_DIR / f"{prefix}_{stamp}.csv"
                shutil.move(str(source), str(dest))
                archived.append(str(dest))
        # 重建空表头（即使没有数据也保证下一次能追加）
        _ensure_csv(HISTORY_CSV, HISTORY_FIELDS)
        _ensure_csv(DETECTIONS_CSV, DETECTION_FIELDS)
    return archived
