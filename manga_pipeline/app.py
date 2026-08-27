# -*- coding: utf-8 -*-
"""漫画翻译 Gradio 可视界面。

功能：
- 左侧：导入图片/文件夹、源语言、翻译当前张、翻译全部、原图/译文切换
- 主区：大图显示 + 缩略图胶片条 + 左右箭头切换 + 页码
- 翻译：后台线程执行，阶段级进度浮窗(阶段徽章+进度条+中止按钮)；翻译中仅中止键可点
- 输出：仅中间产物落盘（不自动保存最终译文图）；译文由内存缓存 / 落盘重建显示

启动：python -m manga_pipeline.app
依赖：gradio（pip install gradio）
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import List, Optional

import gradio as gr

from .config import PipelineConfig
from .data_models import Page, TextBlock
from .pipeline import TranslationPipeline, InterruptedError
from .renderer import build_renderer
from .utils import IMAGE_EXTS, load_image

logger = logging.getLogger(__name__)

SOURCE_LANGS = ['日本語', 'English', '한국어']

# 空状态 HTML（未导入图片时画布中央引导）
EMPTY_HTML = '''<div class="tl-empty">
  <div class="tl-empty-sub">支持 <b>PNG / JPG / WEBP / TIFF</b>，可多选或整文件夹导入<br/>源语言：日本語 · English · 한국어　→　简体中文</div>
</div>'''

# ---- Cal.com 风格全局样式 ----
CAL_CSS = """
/* 单色工具风：ink/paper/white 主导，蓝色仅作信息强调 */
:root {
  --tl-ink: #101010;
  --tl-graphite: #242424;
  --tl-slate: #6b7280;
  --tl-silver: #e5e7eb;
  --tl-paper: #f4f4f4;
  --tl-white: #ffffff;
  --tl-action: #0099ff;
  --tl-radius-card: 12px;
  --tl-radius-input: 8px;
  --tl-radius-pill: 9999px;
  --tl-shadow: 0 1px 2px rgba(16, 16, 16, 0.04), 0 4px 12px rgba(16, 16, 16, 0.05);
}
body {
  background: linear-gradient(160deg, #f8fafc 0%, #eef2f7 45%, #e2eaf3 100%);
  font-family: Inter, -apple-system, "Segoe UI", "PingFang SC", sans-serif;
  min-height: 100vh;
  position: relative;
}
/* ---- 背景装饰美化（明显可见）----
   中性蓝柔和渐变打底 + 四角柔和径向光晕 + 清晰点阵纹理，
   装饰画布空白区域而不喧宾夺主。装饰层放在 body 上以确保可见。 */
body::before {
  content: "";
  position: fixed;
  inset: 0;
  pointer-events: none;
  z-index: 0;
  background:
    radial-gradient(ellipse 620px 420px at 8% -8%, rgba(0, 153, 255, 0.18), transparent 72%),
    radial-gradient(ellipse 720px 520px at 108% 6%, rgba(0, 102, 204, 0.16), transparent 72%),
    radial-gradient(ellipse 680px 480px at 88% 108%, rgba(0, 153, 255, 0.14), transparent 72%),
    radial-gradient(ellipse 520px 400px at -4% 108%, rgba(0, 102, 204, 0.17), transparent 72%),
    radial-gradient(circle 420px at 50% 50%, rgba(0, 153, 255, 0.06), transparent 70%);
}
body::after {
  content: "";
  position: fixed;
  inset: 0;
  pointer-events: none;
  z-index: 0;
  background-image:
    radial-gradient(rgba(0, 80, 160, 0.10) 1.2px, transparent 1.2px);
  background-size: 24px 24px;
  opacity: 0.6;
}
/* 确保 gradio 内容在装饰层之上 */
.gradio-container {
  position: relative;
  z-index: 1;
}

/* ---- 全视口布局：应用铺满浏览器可视高度，无滚动 ----
   主行 flex:1 撑满剩余高度；两栏 height:100%。
   左栏（导入/输出/开始翻译控制模块）高度 = 可视高度；
   右栏 flex 纵向：图片区 flex:1，切换条固定底部。 */
html, body {
  height: 100%;
}
.gradio-container {
  height: 100vh !important;
  max-width: none !important;
  margin: 0 !important;
  padding: 14px 22px !important;
  box-sizing: border-box !important;
  display: flex !important;
  flex-direction: column !important;
  color: var(--tl-ink) !important;
  overflow: auto !important;
}
/* 顶部标题（无图标），固定高度 */
.tl-header {
  flex: 0 0 auto;
}
.tl-header h1 {
  font-size: 22px;
  font-weight: 600;
  color: var(--tl-ink);
  margin-bottom: 2px;
}
.tl-header p {
  font-size: 14px;
  font-weight: 300;
  color: var(--tl-slate);
  margin: 0;
}
.tl-section-title {
  font-size: 16px;
  font-weight: 600;
  color: var(--tl-ink);
  margin-bottom: 8px !important;
}
/* 通用卡片（默认白底），左栏会覆写为浅灰底 */
.gr-column, .gr-panel, .gradio-container .form {
  background: var(--tl-white) !important;
  border: 1px solid var(--tl-silver) !important;
  border-radius: var(--tl-radius-card) !important;
  box-shadow: var(--tl-shadow) !important;
}

#tl-main-row {
  flex: 1 1 auto;
  min-height: 0;
  margin-top: 14px;
}
#tl-main-row > .gr-column {
  height: 100% !important;
  min-height: 0;
}
.tl-sidebar {
  background: rgba(240, 243, 247, 0.92) !important;
  border: 1px solid var(--tl-silver) !important;
  border-radius: var(--tl-radius-card) !important;
  box-shadow: var(--tl-shadow) !important;
  padding: 12px 14px !important;
  display: flex !important;
  flex-direction: column !important;
  height: 100% !important;
  box-sizing: border-box;
  gap: 8px;
  overflow: visible;
}
/* 紧凑侧栏内标签与间距 */
.tl-sidebar > .gr-block,
.tl-sidebar > .gr-form,
.tl-sidebar > .form {
  margin: 0 !important;
}
.tl-sidebar label,
.tl-sidebar .gr-block-label,
.tl-sidebar span.label-text {
  font-size: 12px !important;
  font-weight: 500 !important;
  color: var(--tl-graphite) !important;
  margin-bottom: 4px !important;
}
/* ---- 导入图片模块（gr.File）：紧凑条状，图标与文字完整显示 ---- */
.tl-sidebar .gr-file,
.tl-sidebar .file,
.tl-sidebar .wrap {
  min-height: 0 !important;
  max-height: 96px !important;
}
.tl-sidebar .gr-file {
  height: 88px !important;
}
.tl-sidebar .gr-file button {
  overflow: visible !important;
}
.tl-sidebar .gr-file .wrap {
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  gap: 6px !important;
  flex-wrap: wrap !important;
  text-align: center !important;
  font-size: 12px !important;
  line-height: 1.4 !important;
}
.tl-sidebar .gr-file .icon-wrap {
  width: 18px !important;
  height: 18px !important;
  min-width: 18px !important;
  min-height: 18px !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
  flex: 0 0 auto !important;
  overflow: visible !important;
}
.tl-sidebar .gr-file svg {
  width: 100% !important;
  height: 100% !important;
  min-width: 16px !important;
  min-height: 16px !important;
  display: block !important;
}
.tl-sidebar .gr-file .or {
  margin: 0 2px !important;
}
/* 紧凑输入框与下拉框 */
.tl-sidebar input[type="text"],
.tl-sidebar .wrap-inner input {
  min-height: 32px !important;
  padding: 4px 10px !important;
  font-size: 13px !important;
}
.tl-sidebar .dropdown {
  min-height: 32px !important;
}
.tl-sidebar .gr-button {
  margin: 0 !important;
  min-height: 32px !important;
  padding: 5px 14px !important;
  font-size: 13px !important;
}
/* 右栏画布：无边框、透明，占满剩余宽度与高度 */
.tl-canvas {
  display: flex !important;
  flex-direction: column !important;
  height: 100% !important;
  box-sizing: border-box;
  padding-left: 14px;
  min-height: 0;
}
.tl-canvas .gr-image,
.tl-canvas .gr-image > div {
  border: none !important;
  box-shadow: none !important;
  border-radius: 14px !important;
  background: rgba(255, 255, 255, 0.9) !important;
}
#tl-image-wrap {
  flex: 1 1 auto !important;
  min-height: 0 !important;
  display: flex;
  align-items: center;
  justify-content: center;
  overflow: auto;
}
#tl-image-wrap .image-container,
#tl-image-wrap .image-frame {
  width: 100% !important;
  height: 100% !important;
}
#tl-image-wrap img {
  max-width: 100% !important;
  max-height: 100% !important;
  width: auto !important;
  height: auto !important;
  object-fit: contain;
}
/* ---- 浮动翻页箭头：悬停图片边缘淡入（半透明圆形），替代底部工具条 ---- */
.tl-float-nav {
  position: absolute !important;
  top: 50% !important;
  transform: translateY(-50%);
  z-index: 6;
  width: 42px !important;
  height: 42px !important;
  min-width: 42px !important;
  min-height: 42px !important;
  padding: 0 !important;
  border-radius: 50% !important;
  background: rgba(255, 255, 255, 0.88) !important;
  color: var(--tl-ink) !important;
  border: 1px solid var(--tl-silver) !important;
  box-shadow: 0 2px 10px rgba(16, 16, 16, 0.14);
  font-size: 15px !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  opacity: 0;
  pointer-events: none;
  transition: opacity 0.22s ease, background 0.15s ease, transform 0.15s ease;
}
.tl-float-prev { left: 14px !important; }
.tl-float-next { right: 14px !important; }
#tl-image-wrap:not(:has(img)) .tl-float-nav { display: none !important; }
#tl-image-wrap:has(img):hover .tl-float-nav { opacity: 1; pointer-events: auto; }
.tl-float-nav:hover {
  background: #ffffff !important;
  transform: translateY(-50%) scale(1.06);
}
/* 输入控件 */
input, textarea, .wrap, .dropdown {
  border-radius: var(--tl-radius-input) !important;
  border-color: var(--tl-silver) !important;
  font-weight: 300 !important;
}
/* 按钮：主 = ink 填充 pill；次 = 白底描边 pill；danger = 白底红字 */
button.primary {
  background: var(--tl-ink) !important;
  color: var(--tl-white) !important;
  border-radius: var(--tl-radius-pill) !important;
  font-weight: 500 !important;
  transition: background 0.15s ease;
}
button.primary:hover { background: #2b2b2b !important; }
button.secondary {
  background: var(--tl-white) !important;
  color: var(--tl-graphite) !important;
  border: 1px solid var(--tl-silver) !important;
  border-radius: var(--tl-radius-pill) !important;
  font-weight: 400 !important;
  transition: background 0.15s ease, border-color 0.15s ease;
}
button.secondary:hover { background: var(--tl-paper) !important; border-color: #c9c9c9 !important; }
button.danger {
  background: var(--tl-white) !important;
  color: #d92d20 !important;
  border: 1px solid var(--tl-silver) !important;
  border-radius: var(--tl-radius-pill) !important;
  font-weight: 500 !important;
}
button.danger:hover { background: #fff5f5 !important; border-color: #f0b4ae !important; }

/* ---- 隐藏 Gradio 默认底部按钮（通过API使用/使用Gradio构建/设置）---- */
.gradio-container footer,
footer {
  display: none !important;
}

/* ---- 源语言下拉：仅从列表选择、强制向下展开、交互感 ----
   filterable=False 已去除输入过滤；这里强化为清晰的展开式选择器。
   用 position:relative + 绝对定位 top:100% 强制选项面板向下展开，
   并覆盖 Gradio 根据剩余空间向上翻转的逻辑。 */
.tl-sidebar .dropdown {
  position: relative !important;
  cursor: pointer !important;
  transition: border-color 0.18s ease, box-shadow 0.18s ease, background 0.18s ease;
}
.tl-sidebar .dropdown:hover {
  border-color: #c9d2dc !important;
}
.tl-sidebar .dropdown:focus-within {
  border-color: var(--tl-action) !important;
  box-shadow: 0 0 0 3px rgba(0, 153, 255, 0.14) !important;
}
.tl-sidebar .dropdown .wrap-inner {
  display: flex !important;
  align-items: center !important;
  justify-content: space-between !important;
  cursor: pointer !important;
}
/* 选项面板强制向下展开：覆盖 JS 计算的上/下定位 */
.tl-sidebar .dropdown .options {
  position: absolute !important;
  top: calc(100% + 4px) !important;
  bottom: auto !important;
  left: 0 !important;
  right: 0 !important;
  max-height: 220px !important;
  overflow-y: auto !important;
  z-index: 3000 !important;
  border: 1px solid var(--tl-silver) !important;
  border-radius: 8px !important;
  box-shadow: 0 6px 24px rgba(16, 16, 16, 0.12) !important;
  background: var(--tl-white) !important;
}
.tl-sidebar .dropdown .options > div {
  padding: 8px 12px !important;
  cursor: pointer !important;
  font-size: 13px !important;
  color: var(--tl-graphite) !important;
  transition: background 0.12s ease, color 0.12s ease;
}
.tl-sidebar .dropdown .options > div:hover {
  background: #eef6ff !important;
  color: var(--tl-ink) !important;
}
.tl-sidebar .dropdown .options > div[class*="selected"] {
  background: #e6f2ff !important;
  color: #0067c4 !important;
  font-weight: 500 !important;
}

/* ---- 整体微美化：柔和阴影、平滑动效、聚焦反馈 ----
   不改动按键布局，仅增强视觉协调与体验。 */
.gradio-container button {
  transition: transform 0.08s ease, box-shadow 0.15s ease, background 0.15s ease;
}
.gradio-container button:active {
  transform: scale(0.98);
}
.gradio-container button.primary {
  box-shadow: 0 1px 2px rgba(16, 16, 16, 0.10);
}
.gradio-container button.primary:hover {
  box-shadow: 0 4px 12px rgba(16, 16, 16, 0.18);
}
.tl-sidebar input[type="text"],
.tl-sidebar .dropdown {
  box-shadow: inset 0 1px 2px rgba(16, 16, 16, 0.03);
}
.tl-canvas .gr-image,
.tl-canvas .gr-image > div {
  box-shadow: 0 8px 28px rgba(0, 51, 102, 0.08) !important;
}
#tl-image-wrap img {
  border-radius: 14px;
}
/* 顶部标题渐隐分隔线，更柔和 */
.tl-header {
  border-bottom: 1px solid rgba(229, 231, 235, 0.7);
  padding-bottom: 12px;
  margin-bottom: 2px;
}

/* ---- 模态弹窗 ----
   遮罩覆盖全屏拦截所有点击（其余控件不可点），
   标题+进度条在同一卡片内布局，终止按钮固定于卡片下方（唯一可交互）。 */
#tl-overlay {
  position: fixed;
  inset: 0;
  background: rgba(16, 16, 16, 0.55);
  backdrop-filter: blur(2px);
  z-index: 9998;
}
#tl-progress-bar {
  position: fixed !important;
  left: 50%;
  top: 50%;
  transform: translate(-50%, -50%);
  z-index: 10001;
  width: 340px;
  margin: 0 !important;
}
.tl-modal-box {
  background: var(--tl-white);
  border-radius: var(--tl-radius-card);
  box-shadow: 0 8px 30px rgba(16, 16, 16, 0.18);
  padding: 28px 32px;
  text-align: center;
}
.tl-progress-title {
  font-size: 16px;
  font-weight: 600;
  color: var(--tl-ink);
  margin-bottom: 18px;
}
.tl-progress {
  width: 100%;
  height: 8px;
  border-radius: 999px;
  background: #eef1f5;
  overflow: hidden;
}
.tl-progress-fill {
  height: 100%;
  width: 0;
  border-radius: 999px;
  background: linear-gradient(90deg, #0099ff, #0067c4);
  transition: width 0.3s ease;
}
#tl-abort {
  position: fixed !important;
  left: 50%;
  top: calc(50% + 78px);
  transform: translateX(-50%);
  width: 200px;
  z-index: 10002;
  margin: 0 !important;
}

/* ---- 空状态：未导入图片时画布中央的提示文字 ---- */
#tl-image-wrap {
  position: relative;
}
#tl-empty {
  position: absolute;
  inset: 0;
  z-index: 5;
  display: flex;
  align-items: center;
  justify-content: center;
  pointer-events: none;
}
#tl-empty .tl-empty-sub {
  font-size: 14px;
  font-weight: 300;
  color: var(--tl-slate);
  text-align: center;
  line-height: 1.9;
}
#tl-empty .tl-empty-sub b {
  font-weight: 500;
  color: var(--tl-graphite);
}

/* 有图时隐藏空状态提示（仅画布空白时显示） */
#tl-image-wrap:has(img) #tl-empty {
  display: none !important;
}

/* ---- 底部缩略图胶片条（单一横向滚动容器 grid-wrap）---- */
.tl-filmstrip {
  flex: 0 0 auto;
  padding-top: 10px;
}
.tl-filmstrip .gallery-container {
  display: block !important;
  overflow: visible !important;
}
.tl-filmstrip .grid-wrap {
  overflow-x: auto !important;
  overflow-y: hidden !important;
  scrollbar-width: thin;
}
.tl-filmstrip .grid-wrap::-webkit-scrollbar {
  height: 6px;
}
.tl-filmstrip .grid-wrap::-webkit-scrollbar-thumb {
  background: #c9d2dc;
  border-radius: 3px;
}
.tl-filmstrip .grid-container {
  display: flex !important;
  flex-wrap: nowrap !important;
  gap: 8px !important;
  width: max-content !important;
}
.tl-filmstrip .gallery-item {
  width: 84px !important;
  min-width: 84px !important;
  max-width: 84px !important;
  flex: 0 0 auto !important;
  margin: 0 !important;
}
.tl-filmstrip .thumbnail-item {
  width: 84px !important;
  height: 58px !important;
  border-radius: 8px !important;
  overflow: hidden !important;
  border: 2px solid transparent !important;
  transition: border-color 0.15s ease, transform 0.15s ease;
}
.tl-filmstrip .thumbnail-item:hover {
  transform: translateY(-1px);
  border-color: var(--tl-silver) !important;
}
.tl-filmstrip .thumbnail-item.selected {
  border-color: var(--tl-action) !important;
  box-shadow: 0 0 0 1px var(--tl-action);
}
.tl-filmstrip .thumbnail-item img {
  width: 100% !important;
  height: 100% !important;
  object-fit: cover !important;
  border-radius: 6px !important;
}

/* ---- 原图/译文 分段切换（Gradio 6 渲染：fieldset>.wrap>label[.selected]）---- */
.tl-view-toggle > .wrap:has(label) {
  display: flex !important;
  gap: 6px !important;
  width: 100% !important;
}
.tl-view-toggle > .wrap > label {
  flex: 1 1 0 !important;
  margin: 0 !important;
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  gap: 6px !important;
  padding: 6px 10px !important;
  border: 1px solid var(--tl-silver) !important;
  border-radius: var(--tl-radius-pill) !important;
  background: var(--tl-white) !important;
  cursor: pointer !important;
  transition: background 0.15s ease, color 0.15s ease, border-color 0.15s ease;
}
.tl-view-toggle input[type="radio"] {
  display: none !important;
}
.tl-view-toggle > .wrap > label span {
  color: var(--tl-graphite) !important;
  font-size: 13px !important;
  font-weight: 400 !important;
  transition: color 0.15s ease;
}
.tl-view-toggle > .wrap > label:hover {
  background: var(--tl-paper) !important;
}
.tl-view-toggle > .wrap > label.selected {
  background: var(--tl-ink) !important;
  border-color: var(--tl-ink) !important;
}
.tl-view-toggle > .wrap > label.selected:hover {
  background: #2b2b2b !important;
}
.tl-view-toggle > .wrap > label.selected span {
  color: var(--tl-white) !important;
  font-weight: 500 !important;
}

@media (prefers-reduced-motion: reduce) {
  * { transition: none !important; animation: none !important; }
}
"""

DEFAULT_STATE = {
    'img_list': [],
    'idx': 0,
    'page_cache': {},         # img_path -> Page（翻译后内存缓存，含 out_img）
    'pending': None,          # 当前框选待确认状态（阶段3使用）
    'undo_stack': {},         # img_path -> [补框快照]（阶段4使用）
    'dirty': {},              # img_path -> bool 是否有未保存改动（阶段4使用）
    'manual_blocks': {},      # img_path -> manual 块计数（阶段4使用）
    'out_dir': 'output/',     # 输出目录（落盘重建兜底用）
    'show_original': False,
    'src_lang': '日本語',
    'done': True,
    'error': '',
    'current': 0,
    'stage': None,      # 当前阶段 idx（0-4），None=未开始
    'stage_pct': 0.0,
}


def _fresh_state(state=None) -> dict:
    """复制会话状态，并确保嵌套容器独立（避免污染 DEFAULT_STATE）。"""
    base = DEFAULT_STATE if state is None else state
    st = dict(base)
    st['page_cache'] = dict(st.get('page_cache') or {})
    st['undo_stack'] = dict(st.get('undo_stack') or {})
    st['dirty'] = dict(st.get('dirty') or {})
    st['manual_blocks'] = dict(st.get('manual_blocks') or {})
    return st

_stop_event = threading.Event()


def _collect_from_path(path: str, recursive: bool = True) -> List[str]:
    """从文件或文件夹收集图片。"""
    if os.path.isdir(path):
        files = []
        for root, dirs, names in os.walk(path):
            if not recursive and root != path:
                dirs[:] = []
                continue
            for n in names:
                if n.lower().endswith(IMAGE_EXTS):
                    files.append(os.path.join(root, n))
        return sorted(files)
    if os.path.isfile(path) and path.lower().endswith(IMAGE_EXTS):
        return [path]
    return []


def _make_pipeline(src_lang: str, on_progress=None) -> TranslationPipeline:
    cfg = PipelineConfig.real(source=src_lang, target='简体中文')
    return TranslationPipeline(cfg, on_progress=on_progress)


def _bar_html(pct):
    """生成弹窗卡片 HTML：标题 + 纯填充进度条（无圆圈、无百分比）。"""
    pct = max(0, min(100, int(pct)))
    return (
        '<div class="tl-modal-box">'
        '<div class="tl-progress-title">翻译进行中</div>'
        '<div class="tl-progress">'
        f'<div class="tl-progress-fill" style="width:{pct}%"></div>'
        '</div>'
        '</div>'
    )


def _progress_pct(st, total):
    """把阶段进度折算为整条进度条的百分比。"""
    cur = max(0, st.get('current', 0))
    stage = st.get('stage')
    spct = float(st.get('stage_pct', 0) or 0)
    s = stage if isinstance(stage, int) and 0 <= stage <= 4 else 0
    if total <= 1:
        return int((s + spct / 100.0) / 5 * 100)
    idx = min(cur - 1, max(total - 1, 0))
    return int((idx + (s + spct / 100.0) / 5) / total * 100)


def _overlay_html():
    """构建翻译进度遮罩（深色幕布，内容由进度条/终止按钮承载）。"""
    return '<div id="tl-overlay"></div>\n' 


def _stop_check() -> bool:
    return _stop_event.is_set()


def _translate_one(pipe: TranslationPipeline, img_path: str,
                   out_dir: str, st: Optional[dict] = None) -> Page:
    """翻译单张图片：仅写中间产物（不保存最终译文图），Page 入内存缓存。

    返回翻译后的 Page（含 out_img），供界面实时显示与后续补框使用。
    """
    page = pipe.load_image(img_path)
    pipe.process(page, stop_callback=_stop_check)
    os.makedirs(out_dir, exist_ok=True)
    pipe.save_results(page, out_dir, save_result=False)
    if st is not None:
        st.setdefault('page_cache', {})[img_path] = page
    logger.info('翻译完成（仅中间产物）: %s', img_path)
    return page


def _display_current(st):
    """返回当前应显示的图与页码。"""
    if not st['img_list']:
        return None, '0 / 0'
    img_path = st['img_list'][st['idx']]
    if st.get('show_original'):
        img = load_image(img_path)
    else:
        img = _get_translated_img(st, img_path)
    return img, f'{st["idx"] + 1} / {len(st["img_list"])}'


def _get_translated_img(st, img_path):
    """译文态取图：内存缓存优先，缺失时从磁盘中间产物重建，失败回退原图。"""
    page = st.get('page_cache', {}).get(img_path)
    if page is not None and page.out_img is not None:
        return page.out_img
    rebuilt = _rebuild_page_from_disk(st, img_path)
    if rebuilt is not None and rebuilt.out_img is not None:
        return rebuilt.out_img
    return load_image(img_path)


def _rebuild_page_from_disk(st, img_path):
    """从 _blocks.json + _inpainted.png 重建 Page 并 render；失败返回 None。

    manual 块以 ``det_model == 'manual'`` 保留在 blk_list 中，随全量 render
    一并嵌字。重建成功会写回 ``page_cache`` 供后续直接取用。
    """
    out_dir = st.get('out_dir') or 'output/'
    base = os.path.splitext(os.path.basename(img_path))[0]
    blocks_path = os.path.join(out_dir, base + '_blocks.json')
    inpainted_path = os.path.join(out_dir, base + '_inpainted.png')
    if not (os.path.isfile(blocks_path) and os.path.isfile(inpainted_path)):
        return None
    try:
        import json
        with open(blocks_path, encoding='utf-8') as f:
            dicts = json.load(f)
        blk_list = [TextBlock.from_dict(d) for d in dicts]
        inpainted = load_image(inpainted_path)
        page = Page(img=load_image(img_path), inpainted=inpainted,
                    blk_list=blk_list, file_path=img_path)
        renderer = build_renderer('pil')
        page.out_img = renderer.render(page)
    except Exception as e:  # noqa: BLE001
        logger.warning('从磁盘重建页面失败 %s: %s', img_path, e)
        return None
    st.setdefault('page_cache', {})[img_path] = page
    return page


def build_app():
    import gradio as gr

    with gr.Blocks(title='漫画翻译') as demo:
        # ---- 顶部标题（无图标）----
        with gr.Column(elem_classes=['tl-header']):
            gr.Markdown('## 漫画多语言翻译')
            gr.Markdown('导入图片或文件夹，一键翻译为简体中文')

        with gr.Row(elem_id='tl-main-row', equal_height=True):
            # ---- 左侧控制栏（保持尺寸，贴左，浅灰底）----
            with gr.Column(scale=0, min_width=260, elem_classes=['tl-sidebar']):
                gr.Markdown('## 控制', elem_classes=['tl-section-title'])
                import_btn = gr.File(label='导入图片/文件夹',
                                     file_count='multiple')
                out_dir = gr.Textbox(label='输出目录', value='output/')
                src_lang = gr.Dropdown(choices=SOURCE_LANGS, value='日本語',
                                       label='源语言',
                                       filterable=False,
                                       allow_custom_value=False)
                translate_cur = gr.Button('翻译当前张', variant='primary',
                                          elem_classes=['primary'])
                translate_all = gr.Button('翻译全部', elem_classes=['secondary'])
                view_toggle = gr.Radio(choices=['译文', '原图'], value='译文',
                                       label='显示', interactive=True,
                                       elem_classes=['tl-view-toggle'])

            # ---- 右栏画布：无边框，占满剩余宽度，两栏等高 ----
            with gr.Column(scale=1, elem_classes=['tl-canvas']):
                with gr.Column(elem_id='tl-image-wrap'):
                    image_display = gr.Image(label='', type='numpy',
                                             container=False)
                    empty_state = gr.HTML(value=EMPTY_HTML, visible=True,
                                          elem_id='tl-empty')
                    prev_float = gr.Button('◀', elem_classes=['tl-float-nav',
                                                              'tl-float-prev'])
                    next_float = gr.Button('▶', elem_classes=['tl-float-nav',
                                                              'tl-float-next'])
                filmstrip = gr.Gallery(label='', type='filepath',
                                       interactive=False,
                                       allow_preview=False,
                                       object_fit='cover',
                                       fit_columns=False, height=92,
                                       columns=12, show_label=False,
                                       buttons=[], visible=False,
                                       elem_classes=['tl-filmstrip'])

        # ---- 模态弹窗：遮罩 + 真实组件浮层（初始全部隐藏）----
        overlay = gr.HTML(_overlay_html(), visible=False)
        progress_bar = gr.HTML(_bar_html(0), visible=False,
                               elem_id='tl-progress-bar')
        abort_btn = gr.Button('终止翻译', variant='stop', visible=False,
                              elem_id='tl-abort', elem_classes=['danger'])

        state = gr.State(DEFAULT_STATE.copy())

        # ---- 事件绑定 ----
        import_btn.change(_on_import, [import_btn, state],
                          [image_display, empty_state, filmstrip,
                           view_toggle, state])
        src_lang.change(_on_src_change, [src_lang, state], [state])
        prev_float.click(_on_prev, [state],
                         [filmstrip, image_display, state])
        next_float.click(_on_next, [state],
                         [filmstrip, image_display, state])
        filmstrip.select(_on_gallery_select, [state],
                         [image_display, state])
        view_toggle.change(_on_view_change, [view_toggle, state],
                           [image_display, state])
        translate_cur.click(_on_translate_cur, [src_lang, out_dir, state],
                            [image_display, overlay, progress_bar, state,
                             translate_cur, translate_all, view_toggle,
                             abort_btn])
        translate_all.click(_on_translate_all, [src_lang, out_dir, state],
                            [image_display, overlay, progress_bar, state,
                             translate_cur, translate_all, view_toggle,
                             abort_btn])
        abort_btn.click(_on_abort, [],
                        [overlay, progress_bar,
                         translate_cur, translate_all])

        return demo


def _on_import(import_btn, state):
    """导入图片/文件夹，重置会话。"""
    import gradio as gr
    st = _fresh_state(state)
    paths = []
    if isinstance(import_btn, list):
        for f in import_btn:
            paths.extend(_collect_from_path(getattr(f, 'name', str(f))))
    elif import_btn is not None:
        paths = _collect_from_path(getattr(import_btn, 'name', str(import_btn)))

    if not paths:
        return (None, gr.update(visible=True), gr.update(visible=False),
                gr.update(value='译文'), st)

    st['img_list'] = paths
    st['idx'] = 0
    # 重置翻译结果与补框会话状态
    st['page_cache'] = {}
    st['pending'] = None
    st['undo_stack'] = {}
    st['dirty'] = {}
    st['manual_blocks'] = {}
    st['show_original'] = False
    return (load_image(paths[0]), gr.update(visible=False),
            gr.update(value=list(paths), selected_index=0, visible=True),
            gr.update(value='译文'), st)


def _on_src_change(src_lang, state):
    st = _fresh_state(state)
    st['src_lang'] = src_lang
    return st


def _on_prev(state):
    import gradio as gr
    st = _fresh_state(state)
    if not st['img_list']:
        return gr.update(visible=False), None, st
    st['idx'] = (st['idx'] - 1) % len(st['img_list'])
    img, _ = _display_current(st)
    gal = gr.update(value=list(st['img_list']), selected_index=st['idx'],
                    visible=True)
    return gal, img, st


def _on_next(state):
    import gradio as gr
    st = _fresh_state(state)
    if not st['img_list']:
        return gr.update(visible=False), None, st
    st['idx'] = (st['idx'] + 1) % len(st['img_list'])
    img, _ = _display_current(st)
    gal = gr.update(value=list(st['img_list']), selected_index=st['idx'],
                    visible=True)
    return gal, img, st


def _on_gallery_select(evt: gr.SelectData, state):
    """点击胶片条缩略图跳转到对应页。"""
    st = _fresh_state(state)
    idx = getattr(evt, 'index', None)
    if st['img_list'] and isinstance(idx, int) and 0 <= idx < len(st['img_list']):
        st['idx'] = idx
    img, _ = _display_current(st)
    return img, st


def _on_view_change(view, state):
    """原图/译文 分段切换。"""
    st = _fresh_state(state)
    if not st['img_list']:
        return None, st
    st['show_original'] = (view == '原图')
    img, _ = _display_current(st)
    return img, st


def _on_abort():
    """点击模态弹窗中的终止翻译按钮。"""
    import gradio as gr
    _stop_event.set()
    return (gr.update(visible=False), gr.update(visible=False),
            gr.update(interactive=False), gr.update(interactive=False))


def _run_worker(st, pipe, img_paths, out_dir):
    """后台线程：翻译 img_paths 列表（可为单张或全部）。"""
    try:
        for i, img_path in enumerate(img_paths):
            if _stop_event.is_set():
                st['error'] = 'interrupted'
                return
            st['current'] = i + 1
            st['stage'] = None
            st['stage_pct'] = 0.0
            _translate_one(pipe, img_path, out_dir, st)
            st['error'] = ''
    except InterruptedError:
        st['error'] = 'interrupted'
    except Exception as e:  # noqa: BLE001
        st['error'] = str(e)
    finally:
        st['show_original'] = False
        st['done'] = True


def _on_translate_cur(src_lang, out_dir, state):
    """翻译当前张（生成器）。"""
    import gradio as gr
    st = _fresh_state(state)
    if not st['img_list']:
        yield (None, gr.update(visible=False), gr.update(visible=False), st,
               gr.update(interactive=True), gr.update(interactive=True),
               gr.update(value='译文'), gr.update(visible=False))
        return

    def _progress(stage_idx, percent, message):
        st['stage'] = stage_idx
        st['stage_pct'] = percent

    pipe = _make_pipeline(src_lang, on_progress=_progress)
    _stop_event.clear()
    st['done'] = False
    st['error'] = ''
    st['stage'] = None
    st['stage_pct'] = 0.0
    st['out_dir'] = out_dir
    img_paths = [st['img_list'][st['idx']]]

    thread = threading.Thread(target=_run_worker,
                              args=(st, pipe, img_paths, out_dir), daemon=True)
    thread.start()

    # 禁用操作 + 弹出模态遮罩（进度条 + 终止按钮，其余控件被遮罩挡住不可点）
    yield (gr.update(interactive=False),
           gr.update(visible=True, value=_overlay_html()),
           gr.update(visible=True, value=_bar_html(2)), st,
           gr.update(interactive=False), gr.update(interactive=False),
           gr.update(interactive=False), gr.update(visible=True))

    aborted = False
    while thread.is_alive():
        if _stop_event.is_set():
            if not aborted:
                aborted = True
                # 已请求终止：立即收起弹窗，等待后台线程在阶段边界自行退出
                yield (None, gr.update(visible=False), gr.update(visible=False),
                       st,
                       gr.update(interactive=False), gr.update(interactive=False),
                       gr.update(interactive=False), gr.update(visible=False))
            time.sleep(0.2)
            continue
        yield (gr.update(interactive=False),
               gr.update(visible=True, value=_overlay_html()),
               gr.update(visible=True, value=_bar_html(_progress_pct(st, 1))),
               st,
               gr.update(interactive=False), gr.update(interactive=False),
               gr.update(interactive=False), gr.update(visible=True))
        time.sleep(0.3)
    thread.join()

    img, _ = _display_current(st)
    yield (img,
           gr.update(visible=False),
           gr.update(visible=False, value=_bar_html(100)), st,
           gr.update(interactive=True), gr.update(interactive=True),
           gr.update(value='译文', interactive=True), gr.update(visible=False))


def _on_translate_all(src_lang, out_dir, state):
    """翻译全部（生成器）。"""
    import gradio as gr
    st = _fresh_state(state)
    if not st['img_list']:
        yield (None, gr.update(visible=False), gr.update(visible=False), st,
               gr.update(interactive=True), gr.update(interactive=True),
               gr.update(value='译文'), gr.update(visible=False))
        return

    def _progress(stage_idx, percent, message):
        st['stage'] = stage_idx
        st['stage_pct'] = percent

    pipe = _make_pipeline(src_lang, on_progress=_progress)
    _stop_event.clear()
    st['done'] = False
    st['error'] = ''
    st['out_dir'] = out_dir
    total = len(st['img_list'])
    img_paths = list(st['img_list'])

    thread = threading.Thread(target=_run_worker,
                              args=(st, pipe, img_paths, out_dir), daemon=True)
    thread.start()

    yield (gr.update(interactive=False),
           gr.update(visible=True, value=_overlay_html()),
           gr.update(visible=True, value=_bar_html(1)), st,
           gr.update(interactive=False), gr.update(interactive=False),
           gr.update(interactive=False), gr.update(visible=True))

    aborted = False
    while thread.is_alive():
        if _stop_event.is_set():
            if not aborted:
                aborted = True
                # 已请求终止：立即收起弹窗，等待后台线程在阶段边界自行退出
                yield (None, gr.update(visible=False), gr.update(visible=False),
                       st,
                       gr.update(interactive=False), gr.update(interactive=False),
                       gr.update(interactive=False), gr.update(visible=False))
            time.sleep(0.2)
            continue
        yield (gr.update(interactive=False),
               gr.update(visible=True, value=_overlay_html()),
               gr.update(visible=True, value=_bar_html(_progress_pct(st, total))),
               st,
               gr.update(interactive=False), gr.update(interactive=False),
               gr.update(interactive=False), gr.update(visible=True))
        time.sleep(0.3)
    thread.join()

    img, _ = _display_current(st)
    yield (img,
           gr.update(visible=False),
           gr.update(visible=False, value=_bar_html(100)), st,
           gr.update(interactive=True), gr.update(interactive=True),
           gr.update(value='译文', interactive=True), gr.update(visible=False))


def main():
    logging.basicConfig(level=logging.INFO,
                        format='%(levelname)s %(name)s: %(message)s')
    demo = build_app()
    demo.queue().launch(server_name='127.0.0.1', server_port=7860,
                        share=False, inbrowser=True, css=CAL_CSS)


if __name__ == '__main__':
    main()
