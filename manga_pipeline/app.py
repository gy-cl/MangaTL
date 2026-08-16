# -*- coding: utf-8 -*-
"""漫画翻译 Gradio 可视界面。

功能：
- 左侧：导入图片/文件夹、源语言、翻译当前张、翻译全部、原图/译文切换
- 主区：大图显示 + 缩略图胶片条 + 左右箭头切换 + 页码
- 翻译：后台线程执行，阶段级进度浮窗(阶段徽章+进度条+中止按钮)；翻译中仅中止键可点
- 输出：结果落盘到输出目录，并显示翻译后图片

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
from .pipeline import TranslationPipeline, InterruptedError
from .utils import IMAGE_EXTS, load_image

logger = logging.getLogger(__name__)

SOURCE_LANGS = ['日本語', 'English', '한국어']

# 五阶段（与 pipeline.STAGE_NAMES 对齐：detect/ocr/translate/inpaint/render）
STAGE_LABELS = ['检测', 'OCR', '翻译', '修复', '嵌字']
STAGE_VERBS = ['检测文本位置', '识别文字内容', '机器翻译中', '抹除原文字', '合成译文']

# 空状态 HTML（未导入图片时画布中央引导）
EMPTY_HTML = '''<div class="tl-empty">
  <div class="tl-empty-icon">
    <svg width="40" height="40" viewBox="0 0 24 24" fill="none" stroke="#0099ff" stroke-width="1.4" stroke-linecap="round" stroke-linejoin="round">
      <path d="M21 11.5a8.38 8.38 0 0 1-.9 3.8 8.5 8.5 0 0 1-7.6 4.7 8.38 8.38 0 0 1-3.8-.9L3 21l1.9-5.7a8.38 8.38 0 0 1-.9-3.8 8.5 8.5 0 0 1 4.7-7.6 8.38 8.38 0 0 1 3.8-.9h.5a8.48 8.48 0 0 1 8 8v.5z"/>
      <path d="M9 10h6M9 13.5h4"/>
    </svg>
  </div>
  <div class="tl-empty-title">拖入漫画图片，开始翻译</div>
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
  overflow: hidden;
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
/* ---- 关键：缩小导入图片模块（gr.File）的高度 ----
   Gradio 默认的 File 拖放区很高（~200px），强制压缩为紧凑条状。 */
.tl-sidebar .gr-file,
.tl-sidebar .file,
.tl-sidebar .wrap {
  min-height: 0 !important;
  max-height: 72px !important;
}
.tl-sidebar .gr-file {
  height: 72px !important;
}
.tl-sidebar .gr-file .file-drop-area,
.tl-sidebar .gr-file .dropbox,
.tl-sidebar .file .file-drop-area,
.tl-sidebar .file .dropbox {
  min-height: 64px !important;
  max-height: 72px !important;
  padding: 8px 12px !important;
  border-radius: 8px !important;
}
.tl-sidebar .gr-file .file-drop-text,
.tl-sidebar .file .file-drop-text {
  font-size: 10.5px !important;
  line-height: 1.15 !important;
  white-space: nowrap !important;
  overflow: hidden !important;
  text-overflow: ellipsis !important;
  max-width: 100% !important;
}
.tl-sidebar .gr-file .upload-icon,
.tl-sidebar .file .upload-icon,
.tl-sidebar .gr-file svg,
.tl-sidebar .file svg {
  width: 15px !important;
  height: 15px !important;
  min-width: 15px !important;
  min-height: 15px !important;
  flex: 0 0 auto !important;
}
.tl-sidebar .gr-file .file-drop-area,
.tl-sidebar .gr-file .dropbox,
.tl-sidebar .file .file-drop-area,
.tl-sidebar .file .dropbox {
  display: flex !important;
  align-items: center !important;
  justify-content: center !important;
  gap: 8px !important;
  text-align: center !important;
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
  overflow: hidden;
}
#tl-image-wrap .image-container,
#tl-image-wrap .image-frame {
  width: 100% !important;
  height: 100% !important;
}
#tl-image-wrap img {
  width: auto !important;
  height: 100% !important;
  object-fit: contain;
}
/* 切换页码工具条：按钮宽度适配文字内容面积（以内容为准，非文本框），居中 */
.tl-toolbar {
  display: flex !important;
  justify-content: center !important;
  align-items: center !important;
  gap: 10px !important;
  padding: 12px 0 0 !important;
  flex: 0 0 auto !important;
}
.tl-toolbar .gr-button {
  min-height: 0 !important;
  flex: 0 0 auto !important;
}
.tl-toolbar button {
  width: max-content !important;
  min-width: 0 !important;
  padding: 5px 16px !important;
  font-size: 13px !important;
  border-radius: var(--tl-radius-pill) !important;
  white-space: nowrap !important;
  display: inline-flex !important;
  align-items: center !important;
  justify-content: center !important;
}
.tl-toolbar .tl-page-info {
  width: max-content !important;
  min-width: 0 !important;
  padding: 0 6px !important;
  text-align: center !important;
  font-size: 13px !important;
  color: var(--tl-slate) !important;
  flex: 0 0 auto !important;
}
.tl-toolbar .tl-page-info input {
  padding: 0 !important;
  text-align: center !important;
  font-size: 13px !important;
  color: var(--tl-slate) !important;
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
   进度条/文本/终止按钮以 fixed 定位浮于遮罩上方（唯一可交互）。 */
#tl-overlay {
  position: fixed;
  inset: 0;
  background: rgba(16, 16, 16, 0.55);
  backdrop-filter: blur(2px);
  z-index: 9998;
  display: flex;
  align-items: center;
  justify-content: center;
}
#tl-modal-card {
  background: var(--tl-white);
  border-radius: var(--tl-radius-card);
  box-shadow: 0 8px 30px rgba(16, 16, 16, 0.18);
  padding: 28px 32px;
  min-width: 360px;
  max-width: 480px;
  text-align: center;
}
#tl-modal-title {
  font-size: 16px;
  font-weight: 600;
  color: var(--tl-ink);
  margin-bottom: 18px;
}
/* 进度条/文本/终止按钮真实组件：
   以 fixed 定位居中浮于遮罩卡片内（z-index 高于遮罩，唯一可交互）。
   三者纵向堆叠，共用中心点对齐，使用 transform 微调实现卡片内布局。 */
#tl-progress-bar,
#tl-progress-text,
#tl-abort {
  position: fixed !important;
  left: 50%;
  transform: translateX(-50%);
  z-index: 10001;
  margin: 0 !important;
}
#tl-progress-bar {
  top: 48%;
  width: 320px;
}
#tl-progress-text {
  top: 54%;
}
#tl-progress-text p {
  margin: 0;
  color: var(--tl-graphite);
  font-weight: 300;
  font-size: 15px;
}
#tl-abort {
  top: 60%;
  width: 200px;
  z-index: 10002;
}

/* ---- 空状态：未导入时画布中央引导区 ---- */
#tl-image-wrap {
  position: relative;
}
#tl-empty {
  position: absolute;
  inset: 0;
  z-index: 5;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 12px;
  border: 1.5px dashed #c9d2dc;
  border-radius: 14px;
  background: rgba(255, 255, 255, 0.55);
  pointer-events: none;
}
#tl-empty .tl-empty-icon {
  width: 76px;
  height: 76px;
  border-radius: 20px;
  background: rgba(0, 153, 255, 0.08);
  display: flex;
  align-items: center;
  justify-content: center;
}
#tl-empty .tl-empty-title {
  font-size: 17px;
  font-weight: 600;
  color: var(--tl-ink);
}
#tl-empty .tl-empty-sub {
  font-size: 13px;
  font-weight: 300;
  color: var(--tl-slate);
  text-align: center;
  line-height: 1.8;
}
#tl-empty .tl-empty-sub b {
  font-weight: 500;
  color: var(--tl-graphite);
}

/* ---- 底部缩略图胶片条 ---- */
.tl-filmstrip {
  flex: 0 0 auto;
  padding-top: 10px;
}
.tl-filmstrip .gallery-container,
.tl-filmstrip [data-testid="container_el"],
.tl-filmstrip .thumbnails {
  display: flex !important;
  flex-wrap: nowrap !important;
  overflow-x: auto !important;
  gap: 8px !important;
  scrollbar-width: thin;
}
.tl-filmstrip .gallery-container::-webkit-scrollbar,
.tl-filmstrip .thumbnails::-webkit-scrollbar {
  height: 6px;
}
.tl-filmstrip .gallery-container::-webkit-scrollbar-thumb,
.tl-filmstrip .thumbnails::-webkit-scrollbar-thumb {
  background: #c9d2dc;
  border-radius: 3px;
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

/* ---- 模态弹窗：阶段徽章 ---- */
.tl-modal-chips {
  margin-bottom: 18px;
}
.tl-stage-chips {
  display: flex;
  gap: 6px;
  justify-content: center;
}
.tl-chip {
  padding: 4px 12px;
  border-radius: 999px;
  font-size: 12px;
  font-weight: 500;
  background: #f1f3f5;
  color: var(--tl-slate);
  border: 1px solid var(--tl-silver);
  transition: all 0.2s ease;
}
.tl-chip.done {
  background: #e6f2ff;
  color: #0067c4;
  border-color: #b6d9ff;
}
.tl-chip.active {
  background: var(--tl-ink);
  color: var(--tl-white);
  border-color: var(--tl-ink);
  animation: tl-pulse 1.4s ease-in-out infinite;
}
@keyframes tl-pulse {
  0%, 100% { box-shadow: 0 0 0 0 rgba(16, 16, 16, 0.22); }
  50% { box-shadow: 0 0 0 5px rgba(16, 16, 16, 0); }
}

@media (prefers-reduced-motion: reduce) {
  * { transition: none !important; animation: none !important; }
}
"""

DEFAULT_STATE = {
    'img_list': [],
    'idx': 0,
    'results': {},            # img_path -> translated 路径
    'show_original': False,
    'src_lang': '日本語',
    'done': True,
    'error': '',
    'current': 0,
    'stage': None,      # 当前阶段 idx（0-4），None=未开始
    'stage_msg': '',
    'filename': '',
}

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


def _stage_chips_html(current):
    """根据当前阶段 idx 生成阶段徽章 HTML（None=未开始）。"""
    parts = []
    for i, label in enumerate(STAGE_LABELS):
        cls = 'tl-chip'
        if current is not None and i < current:
            cls += ' done'
        elif current == i:
            cls += ' active'
        parts.append(f'<span class="{cls}">{label}</span>')
    return '<div class="tl-stage-chips">' + ''.join(parts) + '</div>'


def _progress_text(st, total):
    """根据 state 生成进度浮窗文案（阶段动作 + 文件名 + 计数）。"""
    idx = st.get('stage')
    verb = STAGE_VERBS[idx] if idx is not None and 0 <= idx < 5 else '准备中'
    filename = st.get('filename') or ''
    cur = st.get('current', 0)
    lines = [f'**{verb}**']
    if total:
        lines.append(f'`{filename}`　·　{cur}/{total}')
    else:
        lines.append(f'`{filename}`')
    msg = (st.get('stage_msg') or '').strip()
    if idx == 0 and 'done' in msg and ': ' in msg:
        lines.append('<span style="color:var(--tl-slate);font-size:12px">'
                     + msg.split(': ', 1)[-1] + '</span>')
    return '\n\n'.join(lines)


def _overlay_html(chips_html=''):
    """构建翻译进度模态浮窗 HTML（含阶段徽章占位）。"""
    return (
        '<div id="tl-overlay">\n'
        '  <div id="tl-modal-card">\n'
        '    <div id="tl-modal-title">翻译进行中</div>\n'
        '    <div class="tl-modal-chips">' + chips_html + '</div>\n'
        '    <div id="tl-progress-bar-wrap"></div>\n'
        '    <div id="tl-progress-text"></div>\n'
        '    <div id="tl-abort"></div>\n'
        '  </div>\n'
        '</div>\n'
    )


def _stop_check() -> bool:
    return _stop_event.is_set()


def _translate_one(pipe: TranslationPipeline, img_path: str,
                   out_dir: str) -> str:
    """翻译单张图片，返回翻译后图路径。"""
    page = pipe.load_image(img_path)
    pipe.process(page, stop_callback=_stop_check)
    os.makedirs(out_dir, exist_ok=True)
    paths = pipe.save_results(page, out_dir)
    return paths['result']


def _display_current(st):
    """返回当前应显示的图与页码。"""
    if not st['img_list']:
        return None, '0 / 0'
    img_path = st['img_list'][st['idx']]
    if st.get('show_original'):
        img = load_image(img_path)
    else:
        translated = st.get('results', {}).get(img_path)
        img = load_image(translated) if translated and os.path.exists(
            translated) else load_image(img_path)
    return img, f'{st["idx"] + 1} / {len(st["img_list"])}'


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
                filmstrip = gr.Gallery(label='', type='filepath',
                                       interactive=False,
                                       allow_preview=False,
                                       object_fit='cover',
                                       fit_columns=False, height=92,
                                       columns=12, show_label=False,
                                       buttons=[], visible=False,
                                       elem_classes=['tl-filmstrip'])
                with gr.Row(elem_classes=['tl-toolbar']):
                    prev_btn = gr.Button('◀ 上一张', elem_classes=['secondary'])
                    page_info = gr.Textbox(label='', value='0 / 0',
                                           interactive=False, container=False,
                                           elem_id='tl-page-info',
                                           elem_classes=['tl-page-info'])
                    next_btn = gr.Button('下一张 ▶', elem_classes=['secondary'])

        # ---- 模态弹窗：遮罩 + 真实组件浮层（初始全部隐藏）----
        overlay = gr.HTML(_overlay_html(''), visible=False)
        progress_bar = gr.Slider(minimum=0, maximum=100, value=0,
                                 label='进度 %', interactive=False,
                                 visible=False, elem_id='tl-progress-bar')
        progress_text = gr.Markdown('等待开始…', visible=False,
                                    elem_id='tl-progress-text')
        abort_btn = gr.Button('终止翻译', variant='stop', visible=False,
                              elem_id='tl-abort', elem_classes=['danger'])

        state = gr.State(DEFAULT_STATE.copy())

        # ---- 事件绑定 ----
        import_btn.change(_on_import, [import_btn, state],
                          [image_display, empty_state, filmstrip, page_info,
                           view_toggle, state])
        src_lang.change(_on_src_change, [src_lang, state], [state])
        prev_btn.click(_on_prev, [state],
                       [filmstrip, image_display, page_info, state])
        next_btn.click(_on_next, [state],
                       [filmstrip, image_display, page_info, state])
        filmstrip.select(_on_gallery_select, [state],
                         [image_display, page_info, state])
        view_toggle.change(_on_view_change, [view_toggle, state],
                           [image_display, state])
        translate_cur.click(_on_translate_cur, [src_lang, out_dir, state],
                            [image_display, page_info, overlay,
                             progress_bar, progress_text, state,
                             translate_cur, translate_all, view_toggle])
        translate_all.click(_on_translate_all, [src_lang, out_dir, state],
                            [image_display, page_info, overlay,
                             progress_bar, progress_text, state,
                             translate_cur, translate_all, view_toggle])
        abort_btn.click(_on_abort, [],
                        [overlay, progress_bar, progress_text,
                         translate_cur, translate_all])

        return demo


def _on_import(import_btn, state):
    """导入图片/文件夹，重置会话。"""
    import gradio as gr
    st = dict(state or DEFAULT_STATE)
    paths = []
    if isinstance(import_btn, list):
        for f in import_btn:
            paths.extend(_collect_from_path(getattr(f, 'name', str(f))))
    elif import_btn is not None:
        paths = _collect_from_path(getattr(import_btn, 'name', str(import_btn)))

    if not paths:
        return (None, gr.update(visible=True), gr.update(visible=False),
                '0 / 0', gr.update(value='译文'), st)

    st['img_list'] = paths
    st['idx'] = 0
    st['results'] = {}
    st['show_original'] = False
    return (load_image(paths[0]), gr.update(visible=False),
            gr.update(value=list(paths), selected_index=0, visible=True),
            f'1 / {len(paths)}', gr.update(value='译文'), st)


def _on_src_change(src_lang, state):
    st = dict(state or DEFAULT_STATE)
    st['src_lang'] = src_lang
    return st


def _on_prev(state):
    import gradio as gr
    st = dict(state or DEFAULT_STATE)
    if not st['img_list']:
        return gr.update(visible=False), None, '0 / 0', st
    st['idx'] = (st['idx'] - 1) % len(st['img_list'])
    img, page = _display_current(st)
    gal = gr.update(value=list(st['img_list']), selected_index=st['idx'],
                    visible=True)
    return gal, img, page, st


def _on_next(state):
    import gradio as gr
    st = dict(state or DEFAULT_STATE)
    if not st['img_list']:
        return gr.update(visible=False), None, '0 / 0', st
    st['idx'] = (st['idx'] + 1) % len(st['img_list'])
    img, page = _display_current(st)
    gal = gr.update(value=list(st['img_list']), selected_index=st['idx'],
                    visible=True)
    return gal, img, page, st


def _on_gallery_select(evt: gr.SelectData, state):
    """点击胶片条缩略图跳转到对应页。"""
    st = dict(state or DEFAULT_STATE)
    idx = getattr(evt, 'index', None)
    if st['img_list'] and isinstance(idx, int) and 0 <= idx < len(st['img_list']):
        st['idx'] = idx
    img, page = _display_current(st)
    return img, page, st


def _on_view_change(view, state):
    """原图/译文 分段切换。"""
    st = dict(state or DEFAULT_STATE)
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
            gr.update(visible=False),
            gr.update(interactive=False), gr.update(interactive=False))


def _run_worker(st, pipe, img_paths, out_dir):
    """后台线程：翻译 img_paths 列表（可为单张或全部）。"""
    try:
        for i, img_path in enumerate(img_paths):
            if _stop_event.is_set():
                st['error'] = 'interrupted'
                return
            st['current'] = i + 1
            st['filename'] = os.path.basename(img_path)
            st['stage'] = None
            st['stage_msg'] = ''
            translated = _translate_one(pipe, img_path, out_dir)
            st['results'][img_path] = translated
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
    st = dict(state or DEFAULT_STATE)
    if not st['img_list']:
        yield (None, '0 / 0', gr.update(visible=False), gr.update(visible=False),
               '无图片', st,
               gr.update(interactive=True), gr.update(interactive=True),
               gr.update(value='译文'))
        return

    def _progress(stage_idx, percent, message):
        st['stage'] = stage_idx
        st['stage_msg'] = message

    pipe = _make_pipeline(src_lang, on_progress=_progress)
    _stop_event.clear()
    st['done'] = False
    st['error'] = ''
    st['filename'] = os.path.basename(st['img_list'][st['idx']])
    st['stage'] = None
    st['stage_msg'] = ''
    img_paths = [st['img_list'][st['idx']]]

    thread = threading.Thread(target=_run_worker,
                              args=(st, pipe, img_paths, out_dir), daemon=True)
    thread.start()

    # 禁用操作 + 弹出模态遮罩（其余控件被遮罩挡住不可点）
    yield (gr.update(interactive=False), gr.update(interactive=False),
           gr.update(visible=True, value=_overlay_html(_stage_chips_html(None))),
           gr.update(visible=True, value=5), '⏳ 正在准备…', st,
           gr.update(interactive=False), gr.update(interactive=False),
           gr.update(interactive=False))

    while thread.is_alive():
        yield (gr.update(interactive=False), gr.update(interactive=False),
               gr.update(visible=True,
                         value=_overlay_html(_stage_chips_html(st.get('stage')))),
               gr.update(visible=True, value=10), _progress_text(st, 1), st,
               gr.update(interactive=False), gr.update(interactive=False),
               gr.update(interactive=False))
        time.sleep(0.3)
    thread.join()

    img, page = _display_current(st)
    if st['error'] == 'interrupted':
        msg = '⛔ 翻译已中止'
    elif st['error']:
        msg = f'❌ 翻译失败: {st["error"]}'
    else:
        msg = '✅ 翻译完成'
    yield (img, page, gr.update(visible=False),
           gr.update(visible=False, value=100), msg, st,
           gr.update(interactive=True), gr.update(interactive=True),
           gr.update(value='译文', interactive=True))


def _on_translate_all(src_lang, out_dir, state):
    """翻译全部（生成器）。"""
    import gradio as gr
    st = dict(state or DEFAULT_STATE)
    if not st['img_list']:
        yield (None, '0 / 0', gr.update(visible=False), gr.update(visible=False),
               '无图片', st,
               gr.update(interactive=True), gr.update(interactive=True),
               gr.update(value='译文'))
        return

    def _progress(stage_idx, percent, message):
        st['stage'] = stage_idx
        st['stage_msg'] = message

    pipe = _make_pipeline(src_lang, on_progress=_progress)
    _stop_event.clear()
    st['done'] = False
    st['error'] = ''
    total = len(st['img_list'])
    img_paths = list(st['img_list'])

    thread = threading.Thread(target=_run_worker,
                              args=(st, pipe, img_paths, out_dir), daemon=True)
    thread.start()

    yield (gr.update(interactive=False), gr.update(interactive=False),
           gr.update(visible=True, value=_overlay_html(_stage_chips_html(None))),
           gr.update(visible=True, value=1), f'⏳ 正在翻译… 0/{total}', st,
           gr.update(interactive=False), gr.update(interactive=False),
           gr.update(interactive=False))

    while thread.is_alive():
        pct = int(st['current'] / total * 100) if total else 0
        yield (gr.update(interactive=False), gr.update(interactive=False),
               gr.update(visible=True,
                         value=_overlay_html(_stage_chips_html(st.get('stage')))),
               gr.update(visible=True, value=max(pct, 1)),
               _progress_text(st, total), st,
               gr.update(interactive=False), gr.update(interactive=False),
               gr.update(interactive=False))
        time.sleep(0.3)
    thread.join()

    img, page = _display_current(st)
    if st['error'] == 'interrupted':
        msg = f'⛔ 已中止，完成 {len(st["results"])}/{total}'
    elif st['error']:
        msg = f'❌ 翻译出错: {st["error"]}'
    else:
        msg = f'✅ 全部翻译完成（{total} 张）'
    yield (img, page, gr.update(visible=False),
           gr.update(visible=False, value=100), msg, st,
           gr.update(interactive=True), gr.update(interactive=True),
           gr.update(value='译文', interactive=True))


def main():
    logging.basicConfig(level=logging.INFO,
                        format='%(levelname)s %(name)s: %(message)s')
    demo = build_app()
    demo.queue().launch(server_name='127.0.0.1', server_port=7860,
                        share=False, inbrowser=True, css=CAL_CSS)


if __name__ == '__main__':
    main()
