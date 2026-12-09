# -*- coding: utf-8 -*-
"""
界面构建自检 —— 在不启动服务器、不占用端口的前提下，验证 build_app() 能否成功构建。

【为什么需要这个脚本】
    app.py 有两类问题只有"真正构建一次界面"才会暴露：
        1. Python 语法 / f-string 兼容性（例如 3.11 不允许 f-string 表达式含反斜杠）
        2. Gradio API 用法错误（例如把 theme/css 传给了 gr.Blocks() 而不是 launch()）

    直接跑 app.py 会启动 HTTP 服务并占住 7860 端口，不方便做快速回归检查。
    这个脚本只调用 build_app()，构建完组件树就退出，不启动服务器。

【用法】
    python app/check_ui_build.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

print("=" * 78)
print("  界面构建自检（不启动服务器）")
print("=" * 78)

# ── 检查 1：能否导入 app 模块（语法错误会在这里就暴露） ──
try:
    import app as A
except SyntaxError as exc:
    print(f"  [失败] 语法错误：{exc.filename} 第 {exc.lineno} 行")
    print(f"         {exc.msg}")
    print(f"         出错代码：{(exc.text or '').strip()}")
    sys.exit(1)

print(f"  [通过] 模块导入成功")
print(f"         Python  : {sys.version.split()[0]}")
print(f"         gradio  : {getattr(A.gr, '__version__', '未安装') if A.HAS_GRADIO else '未安装'}")

if not A.HAS_GRADIO:
    print("  [跳过] 未检测到 gradio，无法构建界面")
    sys.exit(1)

# ── 检查 2：能否成功构建组件树 ──
try:
    demo = A.build_app()
except Exception as exc:
    print(f"  [失败] build_app() 抛出异常：{type(exc).__name__}: {exc}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

print("  [通过] build_app() 构建成功")

# ── 检查 3：统计构建出的组件，确认各功能区块都在 ──
blocks = getattr(demo, "blocks", {})
print(f"  [信息] 共构建 {len(blocks)} 个组件")

# 按类型统计，便于确认关键组件确实被创建了
from collections import Counter
counter = Counter(type(b).__name__ for b in blocks.values())
for name, cnt in sorted(counter.items(), key=lambda kv: -kv[1]):
    print(f"         {name:16s} x {cnt}")

# ── 检查 4：确认主题与 CSS 会被正确应用（Gradio 6 要求传给 launch） ──
print()
print("  --- Gradio 6 参数位置检查 ---")
import inspect
blocks_params = inspect.signature(A.gr.Blocks.__init__).parameters
launch_params = inspect.signature(A.gr.Blocks.launch).parameters

theme_ok = ("theme" not in blocks_params) and ("theme" in launch_params)
css_ok = ("css" not in blocks_params) and ("css" in launch_params)
print(f"         theme 正确传给 launch() : {'是' if theme_ok else '否  <-- 样式会静默失效！'}")
print(f"         css   正确传给 launch() : {'是' if css_ok else '否  <-- 样式会静默失效！'}")

# ── 检查 5：确认自定义 CSS 内容非空且包含关键样式类 ──
print()
print("  --- 自定义 CSS 检查 ---")
css = A.CUSTOM_CSS
print(f"         CSS 长度: {len(css)} 字符")
for cls in [".app-header", ".stat-card", ".dist-bar", ".status-bar", ".pill", ".primary-btn"]:
    print(f"         {cls:14s} {'已定义' if cls in css else '缺失'}")

# ── 检查 6：★配色锁定检查（方案 B）★ ──
#
# 【设计决策记录】本界面原本想跟随浏览器深浅色切换，配了两套取值。
#   但实测发现三个问题，最终改为"锁定一套浅色配色"，见 app.py 里 CSS 头部的说明：
#     1. 两套配色 = 两倍验证量，而"跟随系统"对课题没有任何专业价值
#     2. "一套颜色同时适配深浅两种背景"在数学上不存在（两边都 ≥4.5:1 的颜色没有）
#     3. 深色媒体查询实测没能覆盖变量，深色下文字对比度掉到 2.03:1
#
#   锁定配色的关键是【所有背景色必须带 !important】：
#   Gradio 主题会跟随浏览器深色模式把背景换深色，我们的背景不带 !important
#   就会被覆盖，而文字是按浅色底配的 → 立刻不可读。
#   所以这里重点验证：背景是否全部钉死 + 文字对浅色底是否都达标。
import re as _re

print()
print("  --- 配色锁定检查（方案 B）---")

# 去掉注释，只检查真实代码
css_code = _re.sub(r"/\*.*?\*/", "", css, flags=_re.S)

# 6.1 确认深色媒体查询已彻底移除
dark_leftover = "prefers-color-scheme" in css_code
print(f"         代码中残留深色媒体查询: {'是 !!' if dark_leftover else '否 ✓'}")

# 6.2 背景色 !important 覆盖（锁定配色的核心）
bg_total = len(_re.findall(r"(?<![-\w])background(-color)?\s*:[^;}]+[;}]", css_code))
bg_imp = len(_re.findall(r"(?<![-\w])background(-color)?\s*:[^;}]*!important", css_code))
bg_ok = bg_total == bg_imp
print(f"         背景色 !important 覆盖: {bg_imp}/{bg_total} {'✓' if bg_ok else '!! 未全部钉死'}")

# 6.3 文字色对白色底的 WCAG 对比度
def _lum(c):
    v = [x / 255 for x in c]
    v = [x / 12.92 if x <= 0.03928 else ((x + 0.055) / 1.055) ** 2.4 for x in v]
    return 0.2126 * v[0] + 0.7152 * v[1] + 0.0722 * v[2]

text_vars = ["--text-strong", "--text-main", "--text-body",
             "--text-sub", "--text-muted", "--text-faint"]
contrast_ok = True
for var in text_vars:
    m = _re.search(_re.escape(var) + r":\s*(#[0-9a-fA-F]{6})", css)
    if not m:
        print(f"         {var:14s} 未找到 !!")
        contrast_ok = False
        continue
    h = m.group(1).lstrip("#")
    rgb = tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))
    cr = 1.05 / (_lum(rgb) + 0.05)
    good = cr >= 4.5
    if not good:
        contrast_ok = False
    print(f"         {var:14s} {m.group(1)}  {cr:5.2f}:1  {'✓' if good else '!! <4.5 不达标'}")

print(f"         判定标准: WCAG AA 小字需 ≥ 4.5:1")

# ── 检查 7：全宽配置 ──
print()
print("  --- 全宽布局检查 ---")
import inspect as _insp
blocks_sig = _insp.signature(A.gr.Blocks.__init__).parameters
fill_ok = "fill_width" in blocks_sig
print(f"         fill_width 参数存在: {'是' if fill_ok else '否'}")
print(f"         CSS 中 max-width 限制 : "
      f"{'2400px（已放开）' if '2400px' in css else '未设置/仍为窄屏限制'}")
print(f"         CSS 中 width:100%     : {'是' if 'width: 100% !important' in css else '否'}")

print()
all_ok = (theme_ok and css_ok and not dark_leftover
          and bg_ok and contrast_ok and fill_ok)
print("=" * 78)
print("  结果：" + ("全部通过，可以启动 app.py 了" if all_ok else "存在样式失效风险，需修复"))
print("=" * 78)
sys.exit(0 if all_ok else 1)
