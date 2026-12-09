# -*- coding: utf-8 -*-
"""
界面层冒烟测试 —— 在没装 Gradio 的情况下，验证 app.py 里所有与 Gradio 无关的逻辑。

【为什么需要这个文件】
    app.py 依赖 gradio 才能启动界面，但界面"外壳"下面的那些纯逻辑
    （伪数据生成、画框、统计、图表数据构造、历史记录、CSV 导出）
    完全不依赖 gradio，可以单独验证。

    这个脚本的作用就是：每次改完 app.py，先跑一遍它，
    确认逻辑没写坏，再去启动界面。省得每次都在浏览器里点半天才发现问题。

【运行方式】
    python app/smoke_test.py
"""
import os
import pathlib
import shutil
import sys
import tempfile
import traceback

# 把 app 目录加入模块搜索路径，这样才能 import app
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from PIL import Image

import app as A          # 注意：这里 import 的是 app.py 本身（文件名就叫 app）

PASS, FAIL = [], []


def case(name):
    """装饰器：把一个函数登记为一个测试用例，自动捕获异常。"""
    def wrapper(fn):
        try:
            fn()
            PASS.append(name)
            print(f"  [PASS] {name}")
        except Exception as exc:
            FAIL.append((name, f"{type(exc).__name__}: {exc}"))
            print(f"  [FAIL] {name}")
            print("         " + traceback.format_exc().replace("\n", "\n         ").strip())
        return fn
    return wrapper


print("=" * 78)
print("  界面层冒烟测试")
print("=" * 78)
print(f"  gradio 可用: {A.HAS_GRADIO}")
print(f"  DEMO_MODE  : {A.DEMO_MODE}")
print("-" * 78)


# ── 测试 1：占位图片生成 ──────────────────────────────────────────────────────
@case("make_placeholder_ship_image 生成合法 RGB 图像")
def _t1():
    img = A.make_placeholder_ship_image(640, 360)
    assert isinstance(img, np.ndarray), "返回值不是 numpy 数组"
    assert img.shape == (360, 640, 3), f"形状错误: {img.shape}"
    assert img.dtype == np.uint8, f"dtype 错误: {img.dtype}"
    # 检查画面不是纯色（说明真的画了东西，而不是全黑/全白）
    assert img.std() > 8, f"图像几乎是纯色，std={img.std():.2f}，绘制逻辑可能失效"


# ── 测试 2：核心推理函数（占位）──────────────────────────────────────────────
@case("_PLACEHOLDER_predict 返回符合契约的 InferenceResult")
def _t2():
    img = A.make_placeholder_ship_image(640, 360)
    res = A._PLACEHOLDER_predict(img, det_conf=0.25, iou_thres=0.45, cls_conf=0.50)
    assert isinstance(res, A.InferenceResult), "返回类型不是 InferenceResult"
    assert isinstance(res.detections, list), "detections 不是 list"
    assert isinstance(res.elapsed_ms, float) and res.elapsed_ms > 0, "耗时异常"
    # 统计字段必须齐全（这些键是界面依赖的契约）
    for key in ["num_total", "num_by_class", "num_by_fine",
                "avg_det_conf", "avg_fine_conf", "fps", "backend"]:
        assert key in res.stats, f"stats 缺少契约字段: {key}"
    assert res.stats["num_total"] == len(res.detections), "num_total 与 detections 数量不一致"
    # 结果图尺寸必须和输入一致
    assert res.image.shape == img.shape, "结果图尺寸被改变了"


# ── 测试 3：每个 Detection 的内部一致性 ──────────────────────────────────────
@case("Detection 字段取值合法（置信度范围、类别映射）")
def _t3():
    img = A.make_placeholder_ship_image(640, 360)
    for _ in range(30):                       # 跑 30 次，尽量覆盖随机分支
        res = A._PLACEHOLDER_predict(img)
        for d in res.detections:
            assert 0.0 <= d.det_conf <= 1.0, f"检测置信度越界: {d.det_conf}"
            assert d.det_class in A.DET_CLASSES, f"未知粗类别: {d.det_class}"
            if d.fine_class == "unknown":
                # 未识别必须使用哨兵值，不能是 0.0
                assert d.fine_conf == A.UNKNOWN_CONF, \
                    f"未识别目标的 fine_conf 应为哨兵值 {A.UNKNOWN_CONF}，实际 {d.fine_conf}"
            else:
                assert 0.0 <= d.fine_conf <= 1.0, f"分类置信度越界: {d.fine_conf}"
                assert d.fine_class in A.FINE_CLASS_CN, f"未知细分类别: {d.fine_class}"
                # 细分类别必须归属于 YOLO 给出的粗类别（级联一致性）
                assert A.FINE_TO_DET[d.fine_class] == d.det_class, \
                    f"级联矛盾: YOLO={d.det_class} 但细分类={d.fine_class}"
            x1, y1, x2, y2 = d.box
            assert x1 < x2 and y1 < y2, f"检测框坐标非法: {d.box}"


# ── 测试 4：阈值单调性（调高阈值，检出数不应变多）────────────────────────────
@case("阈值单调性：det_conf 调高后检出数量不增加")
def _t4():
    img = A.make_placeholder_ship_image(640, 360)
    counts = []
    for thr in [0.10, 0.30, 0.50, 0.70, 0.90]:
        # 固定随机种子不可行（函数内部自建 Random），所以用多次平均来抵消随机性
        total = 0
        for _ in range(60):
            res = A._PLACEHOLDER_predict(img, det_conf=thr)
            total += res.stats["num_total"]
        counts.append(total / 60.0)
    # 允许极小的随机波动，但整体必须呈下降趋势
    assert counts[0] > counts[-1], f"阈值升高后检出数没有下降: {counts}"
    assert counts == sorted(counts, reverse=True) or counts[-1] < counts[0], \
        f"阈值单调性不成立: {counts}"


# ── 测试 5：画框逻辑 ─────────────────────────────────────────────────────────
@case("draw_detections 不越界、不改变尺寸、确实修改了图像")
def _t5():
    img = A.make_placeholder_ship_image(400, 300)
    dets = [
        # 故意构造极端框：贴左上角、贴右下角，测试标签位置自适应逻辑
        A.Detection(box=(0, 0, 90, 60), det_class="cargo", det_conf=0.9,
                    fine_class="container_ship", fine_conf=0.85),
        A.Detection(box=(300, 230, 399, 299), det_class="tanker", det_conf=0.8,
                    fine_class="oil_tanker", fine_conf=0.7),
        A.Detection(box=(150, 100, 240, 170), det_class="fishing", det_conf=0.6,
                    fine_class="unknown", fine_conf=A.UNKNOWN_CONF),
    ]
    out = A.draw_detections(img, dets)
    assert out.shape == img.shape, "画框后尺寸改变"
    assert out.dtype == np.uint8, "画框后 dtype 改变"
    assert not np.array_equal(out, img), "图像没有任何变化，说明没画上东西"


# ── 测试 6：统计卡片 HTML ────────────────────────────────────────────────────
@case("render_stats_cards 空状态与有数据状态都正常")
def _t6():
    empty = A.render_stats_cards(None)
    assert "暂无检测结果" in empty, "空状态文案缺失"

    img = A.make_placeholder_ship_image(640, 360)
    res = A._PLACEHOLDER_predict(img)
    html = A.render_stats_cards(res)
    assert "stat-card" in html, "统计卡片未渲染"
    assert "检出船舶总数" in html, "缺少总数卡片"
    # 关键：即使 pipeline 少填了某个 stats 键也不能崩（用 .get 兜底）
    res.stats.pop("avg_det_conf", None)
    A.render_stats_cards(res)


# ── 测试 7：类别分布 HTML ────────────────────────────────────────────────────
@case("render_class_distribution 正常且能处理无目标情况")
def _t7():
    assert "暂无类别分布" in A.render_class_distribution(None)

    img = A.make_placeholder_ship_image(640, 360)
    res = A._PLACEHOLDER_predict(img)
    html = A.render_class_distribution(res)
    assert "各类船舶数量分布" in html
    # 构造一个"零检出"的结果，验证不会崩
    empty_res = A.InferenceResult(image=img, detections=[], elapsed_ms=1.0,
                                 stats={"num_total": 0, "num_by_class": {}, "num_by_fine": {}})
    A.render_class_distribution(empty_res)


# ── 测试 8：明细表 ───────────────────────────────────────────────────────────
@case("render_detail_table 列数正确、未识别置信度不显示 0.0")
def _t8():
    img = A.make_placeholder_ship_image(640, 360)
    headers, rows = A.render_detail_table(None)
    assert len(headers) == 6 and rows == [], "空状态表头/行数错误"

    # 构造一条"未识别"记录，确认它显示为 None 而不是 0.0
    res = A.InferenceResult(
        image=img,
        detections=[A.Detection(box=(10, 10, 90, 60), det_class="cargo", det_conf=0.9,
                                fine_class="unknown", fine_conf=A.UNKNOWN_CONF)],
        elapsed_ms=1.0, stats={"num_total": 1, "num_by_class": {"cargo": 1},
                               "num_by_fine": {"unknown": 1}},
    )
    headers, rows = A.render_detail_table(res)
    assert len(rows) == 1, "应有一行明细"
    assert len(rows[0]) == len(headers), f"行列数不匹配: {len(rows[0])} vs {len(headers)}"
    assert rows[0][3] == "未识别", f"细分类别列应显示「未识别」，实际 {rows[0][3]}"
    assert rows[0][4] is None, f"未识别的分类置信度应为 None，实际 {rows[0][4]}"


# ── 测试 9：图表数据构造 ─────────────────────────────────────────────────────
@case("图表数据构造：列名匹配 gr.BarPlot 的 x/y/color 配置")
def _t9():
    img = A.make_placeholder_ship_image(640, 360)
    res = A._PLACEHOLDER_predict(img)

    bar = A.build_bar_chart_data(res)
    if bar is not None:      # 没装 pandas 时为 None，属正常
        # 必须含 gr.BarPlot(x="船型", y="数量", color="船型") 需要的那几列
        assert set(["船型", "数量"]).issubset(bar.columns), f"柱状图列名不匹配: {list(bar.columns)}"

    hist = A.build_confidence_hist_data(res)
    if hist is not None:
        assert set(["置信度区间", "数量", "来源"]).issubset(hist.columns), \
            f"直方图列名不匹配: {list(hist.columns)}"
        # ★关键回归点★ 未识别的哨兵值 -1.0 绝不能出现在统计里
        assert (hist["数量"] >= 0).all(), "直方图出现负计数"
        fine_rows = hist[hist["来源"] == "ResNet50 分类置信度"]
        # 分类置信度只应落在 5 个合法区间内，总数不应超过有效分类目标数
        valid_fine_cnt = sum(1 for d in res.detections if d.fine_class != "unknown")
        assert fine_rows["数量"].sum() <= valid_fine_cnt, \
            f"分类直方图计数({fine_rows['数量'].sum()}) 超过了有效分类目标数({valid_fine_cnt})"


# ── 测试 10：历史记录与 CSV 导出 ─────────────────────────────────────────────
@case("历史记录追加 + 逐框明细 + CSV 导出（含中文编码）")
def _t10():
    img = A.make_placeholder_ship_image(640, 360)
    res = A._PLACEHOLDER_predict(img)

    # 用临时目录隔离，避免测试数据污染 outputs/records/
    rec = A.recorder
    origin = (rec.RECORD_DIR, rec.HISTORY_CSV, rec.DETECTIONS_CSV, rec.ARCHIVE_DIR)
    tmp_root = tempfile.mkdtemp(prefix="smoke_records_")
    try:
        rec.RECORD_DIR = pathlib.Path(tmp_root)
        rec.HISTORY_CSV = rec.RECORD_DIR / "history.csv"
        rec.DETECTIONS_CSV = rec.RECORD_DIR / "detections.csv"
        rec.ARCHIVE_DIR = rec.RECORD_DIR / "history_archive"
        rec.ensure_files()

        hist = []
        hist, record_id = A.append_history(
            hist, res, source_type="image", source_name="测试")
        assert record_id, "未返回 record_id"
        assert len(hist) == 1, "历史记录未追加"
        assert len(hist[0]) == len(A.HISTORY_HEADERS), \
            f"记录列数({len(hist[0])}) 与表头({len(A.HISTORY_HEADERS)}) 不一致"

        # 无结果时不应产生记录，也不应返回 record_id
        same, empty_id = A.append_history(
            hist, None, source_type="image", source_name="x")
        assert same == hist and empty_id == "", "None 结果不应写入历史"

        # 逐框明细写入
        rows = A._result_detection_rows(res)
        assert rows, "占位结果没有检测框，无法测试明细"
        n = rec.append_detections(record_id, rows)
        assert n == len(rows), f"逐框明细写入数不符: {n} != {len(rows)}"

        # 重启加载：历史表能读回同一条记录
        loaded = A.load_history_rows()
        assert len(loaded) == 1 and loaded[0][0] == record_id, "重启加载历史失败"

        path = A.export_history_csv(hist)
        assert path and os.path.isfile(path), f"CSV 未生成: {path}"
        with open(path, encoding="utf-8-sig") as f:
            content = f.read()
        # 导出的是原始 history.csv（英文字段名），中文来源名必须可读
        assert "record_id" in content and "num_total" in content, "CSV 表头缺失"
        assert "测试" in content, "CSV 中文乱码"

        det_path = A.export_detections_csv(hist)
        assert det_path and os.path.isfile(det_path), f"明细 CSV 未生成: {det_path}"
        with open(det_path, encoding="utf-8-sig") as f:
            det_content = f.read()
        assert "fine_class" in det_content and record_id in det_content, "明细 CSV 内容缺失"

        # 空历史应返回 None
        assert A.export_history_csv([]) is None, "空历史应返回 None"
        assert A.export_detections_csv([]) is None, "空明细应返回 None"

        # 归档清空：数据移到 archive，原表只剩表头
        archived = rec.archive_history()
        assert len(archived) == 2, f"归档文件数不符: {archived}"
        assert rec.load_history() == [], "归档后历史应为空"
    finally:
        rec.RECORD_DIR, rec.HISTORY_CSV, rec.DETECTIONS_CSV, rec.ARCHIVE_DIR = origin
        shutil.rmtree(tmp_root, ignore_errors=True)


# ── 测试 11：结果图保存 ──────────────────────────────────────────────────────
@case("save_result_image 落盘到 outputs/images/")
def _t11():
    img = A.make_placeholder_ship_image(320, 200)
    path = A.save_result_image(img, None)
    assert path and os.path.isfile(path), f"图片未保存: {path}"
    # 确认保存的图能正常读回且尺寸一致
    back = np.asarray(Image.open(path))
    assert back.shape[:2] == (200, 320), f"读回尺寸不符: {back.shape}"
    assert A.save_result_image(None, None) is None, "None 输入应返回 None"
    os.remove(path)


# ── 测试 12：HTML 渲染函数不产出未转义的中文乱码 ─────────────────────────────
@case("状态灯与标题栏 HTML 结构完整")
def _t12():
    html = A.build_header_html()
    assert "app-header" in html and "船舶检测" in html, "标题栏结构异常"

    lights = A.render_status_lights(A.check_model_status())
    assert lights.count("status-item") == 3, "状态灯数量应为 3"
    assert "dot-off" in lights or "dot-ok" in lights, "状态灯样式类缺失"


# ── 测试 13：视频处理入口已接入（D3） ──────────────────────────────────────
@case("视频处理入口 _process_video 与 predictor.process_video 可导入")
def _t13():
    assert hasattr(A, "_process_video"), "app.py 缺少 _process_video 入口"
    assert callable(A._process_video), "_process_video 不可调用"
    from src.inference.predictor import process_video
    assert callable(process_video), "predictor.process_video 不可调用"


# ── 汇总 ─────────────────────────────────────────────────────────────────────
print("-" * 78)
print(f"  通过 {len(PASS)} 项，失败 {len(FAIL)} 项")
if FAIL:
    print("  失败明细：")
    for name, err in FAIL:
        print(f"    - {name}: {err}")
print("=" * 78)
sys.exit(1 if FAIL else 0)
