# -*- coding: utf-8 -*-
"""文字合成（嵌字）渲染器。

借鉴 BallonsTranslator 的排版思路（``utils/text_layout.py``），但做了轻量
重写：BallonsTranslator 的渲染基于 Qt（PyQt）无法 headless 复用，这里改用
PIL ``ImageFont`` + ``ImageDraw`` 实现，保证零重型依赖可运行。

职责：
    1. ``layout_text``：按文本块宽高 + 字号对译文自动换行，按 ``FontFormat``
       的对齐/行距/竖排方向计算每行绘制坐标。
    2. ``PILRenderer``：把排好版的译文绘制到修复图上，支持前景色/描边/透明度。

接口约定：
    renderer.render(page) -> np.ndarray   # 返回嵌字后的 RGB 图

接入方式：
    在 ``pipeline.py`` 中通过 ``RENDERERS.build('pil', font_path=...)`` 构建，
    并注入 ``TranslationPipeline(..., renderer=...)``；或调用 ``build_renderer``。
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .data_models import FontFormat, Page, TextBlock, TextAlignment
from .utils import find_default_font, load_font

logger = logging.getLogger(__name__)


class RendererBase(ABC):
    """嵌字渲染器抽象基类。"""

    @abstractmethod
    def render(self, page: Page) -> np.ndarray:
        """在修复图上绘制所有文本块译文。

        Args:
            page: 数据容器，使用 ``page.inpainted``（或 ``page.img``）作为底图。

        Returns:
            嵌字后的 RGB 图 (H, W, 3)。
        """
        raise NotImplementedError


# ---------------------------------------------------------------
# 轻量排版：按文本块宽高自动换行
# ---------------------------------------------------------------

def _text_width(font, text: str) -> int:
    """用 PIL 字体测文本像素宽度。"""
    try:
        bbox = font.getbbox(text)
        return bbox[2] - bbox[0]
    except Exception:  # noqa: BLE001
        return int(font.getlength(text))


def _word_break_index(text: str) -> int:
    """返回文本中最后一个空白符的索引（作为英文断点）；无则返回 -1。

    例如 ``"hello world"`` 返回 5（' ' 的位置）。返回的断点会把空白并入
    本行末尾，下一行从该空白之后开始。
    """
    for i in range(len(text) - 1, -1, -1):
        if text[i] in ' \t':
            return i
    return -1


def wrap_text(text: str, font, max_width: int) -> List[str]:
    """按最大像素宽度对文本换行。

    贪心换行：中文按字符断行；英文/数字回退到最近的空白符断行
    （避免单词被硬性截断）。

    Args:
        text: 待排版文本（可含换行）。
        font: PIL 字体。
        max_width: 最大行宽（像素）。

    Returns:
        换行后的行列表。
    """
    if not text:
        return []
    max_width = max(int(max_width), 1)
    lines: List[str] = []
    for paragraph in text.split('\n'):
        if not paragraph:
            lines.append('')
            continue
        current = ''
        for ch in paragraph:
            trial = current + ch
            if _text_width(font, trial) <= max_width:
                current = trial
                continue
            # 行已满，需要断行
            if not current:
                # 单个字符就超宽：直接整行放下（避免死循环）
                current = ch
                continue
            # 优先回退到最近的空白符断行（英文单词不被截断）
            bi = _word_break_index(current)
            if bi > 0:
                lines.append(current[:bi].rstrip())
                current = current[bi + 1:] + ch
            else:
                # 无空白（纯中文）：按字符硬断
                lines.append(current)
                current = ch
        lines.append(current)
    return lines


def layout_lines(lines: List[str], font, available_w: int, available_h: int,
                 ff: FontFormat, vertical: bool = False) -> List[Tuple[str, int, int]]:
    """计算每行文本的绘制左上角坐标。

    Args:
        lines: 已换行文本。
        font: PIL 字体。
        available_w / available_h: 文本块内可用宽高（像素）。
        ff: 排版格式（对齐/行距）。
        vertical: 是否竖排。

    Returns:
        [(text, x, y), ...] 每行的文本与左上角坐标。
    """
    if not lines:
        return []

    line_h = int(font.size * float(ff.line_spacing))
    if vertical:
        line_w = int(font.size * float(ff.line_spacing))
    else:
        line_w = _text_width(font, max(lines, key=lambda t: _text_width(font, t)))

    # 居中对齐到可用区域
    if vertical:
        total_h = line_w * len(lines)
        x_start = max(0, (available_w - line_h) // 2)
        y_start = max(0, (available_h - total_h) // 2)
        coords = []
        for i, ln in enumerate(lines):
            y = y_start + i * line_w
            x = x_start
            coords.append((ln, x, y))
        return coords

    total_h = line_h * len(lines)
    y_start = max(0, (available_h - total_h) // 2)
    coords = []
    for i, ln in enumerate(lines):
        w = _text_width(font, ln)
        # 对齐：0 左 / 1 中 / 2 右
        align = int(ff.alignment)
        if align == TextAlignment.Left:
            x = 0
        elif align == TextAlignment.Right:
            x = max(0, available_w - w)
        else:
            x = max(0, (available_w - w) // 2)
        coords.append((ln, x, y_start + i * line_h))
    return coords


# ---------------------------------------------------------------
# 字号自适应辅助
# ---------------------------------------------------------------

def _fits(lines: List[str], font, aw: int, ah: int,
          ff: FontFormat, vertical: bool) -> bool:
    """判断换行结果是否放得进文本块可用区域。

    横排：总行高 ≤ ah，且每行宽 ≤ aw。
    竖排：每列高 ≤ ah，且总列宽 ≤ aw。
    """
    if not lines:
        return False
    line_step = int(font.size * float(ff.line_spacing))
    if vertical:
        total_w = line_step * len(lines)
        if total_w > aw:
            return False
        return all(_text_width(font, ln) <= ah for ln in lines)
    total_h = line_step * len(lines)
    if total_h > ah:
        return False
    return all(_text_width(font, ln) <= aw for ln in lines)


def fit_font_and_layout(text: str, blk: TextBlock, ff: FontFormat,
                        font_path: str, padding: int, aw: int, ah: int,
                        min_font_ratio: float = 0.5):
    """自适应字号并排版，返回 (font, lines, laid)。

    从初始字号开始，若换行后放不进文本块，则按比例缩小字号重试，
    直到能放下或字号低于下限。重点解决「译文比原文长」导致的溢出。

    Args:
        text: 译文。
        blk: 文本块（用 width/height 作为可用区域参照）。
        ff: 排版格式。
        font_path: 字体路径。
        padding: 内边距。
        aw / ah: 文本块可用宽/高（已扣内边距）。
        min_font_ratio: 最小字号 = 初始字号 * 该比例。

    Returns:
        (font, lines, laid) 或 (None, [], []) 表示无法排版。
    """
    # 初始字号：优先用 FontFormat 设定的；未设定则按块高/宽估算
    base_size = int(getattr(ff, 'font_size', 0) or 0)
    if base_size <= 0:
        if ff.vertical:
            base_size = max(4, int(aw * 0.9))
        else:
            base_size = max(4, int(ah * 0.6))
    min_size = max(2, int(base_size * min_font_ratio))
    vertical = bool(ff.vertical)

    size = base_size
    while size >= min_size:
        font = load_font(font_path, size)
        lines = wrap_text(text, font, aw)
        if lines and _fits(lines, font, aw, ah, ff, vertical):
            laid = layout_lines(lines, font, aw, ah, ff, vertical=vertical)
            return font, lines, laid
        size = int(size * 0.85)
        if size <= 0:
            break

    # 达到下限仍放不下：用下限字号 + 尽力换行（允许轻微溢出，避免死循环）
    font = load_font(font_path, min_size)
    lines = wrap_text(text, font, aw) or []
    laid = layout_lines(lines, font, aw, ah, ff, vertical=vertical)
    return font, lines, laid


# ---------------------------------------------------------------
# PIL 渲染器
# ---------------------------------------------------------------

class PILRenderer(RendererBase):
    """基于 PIL 的嵌字渲染器（headless 可运行）。

    重点：自动换行 + 自适应字号，确保译文完整落入文本块。
    次要：对齐、横/竖排、字体（按 FontFormat 设置）。

    通过 ``params['font_path']`` 指定字体；缺省时用 ``find_default_font``。
    通过 ``params['padding']`` 调整文本块内边距（像素）。
    通过 ``params['min_font_ratio']`` 控制最小字号比例（默认 0.5）。
    """

    def __init__(self, params: Optional[dict] = None,
                 font_path: Optional[str] = None) -> None:
        self.params = dict(params or {})
        # 字体优先级：params.font_path > 构造参数 font_path > 自动查找
        self.font_path = (self.params.get('font_path')
                          or font_path
                          or find_default_font())
        self.padding = int(self.params.get('padding', 4))
        self.min_font_ratio = float(self.params.get('min_font_ratio', 0.5))
        if self.font_path:
            logger.info('PILRenderer 使用字体: %s', self.font_path)
        else:
            logger.warning('未找到可用字体，嵌字将使用 PIL 默认字体')

    def _render_blk(self, draw: ImageDraw.ImageDraw, blk: TextBlock) -> None:
        text = blk.translation or ''
        if not text.strip():
            return
        ff = blk.fontformat

        # 文本块可用区域（扣内边距）
        aw = max(blk.width - 2 * self.padding, 1)
        ah = max(blk.height - 2 * self.padding, 1)

        # 自适应字号 + 换行 + 排版
        try:
            font, lines, laid = fit_font_and_layout(
                text, blk, ff, self.font_path, self.padding,
                aw, ah, min_font_ratio=self.min_font_ratio)
        except Exception as e:  # noqa: BLE001
            logger.warning('排版失败，跳过块 %s: %s', blk.xyxy, e)
            return
        if not lines or not laid:
            return

        fg = ff.foreground_color()
        stroke = ff.stroke_color()
        stroke_w = max(0, int(round(ff.stroke_width)))

        # 绘制起点 = 文本块左上角 + 内边距
        base_x = blk.x1 + self.padding
        base_y = blk.y1 + self.padding
        for ln, x, y in laid:
            try:
                draw.text(
                    (base_x + x, base_y + y),
                    ln,
                    font=font,
                    fill=tuple(fg),
                    stroke_width=stroke_w,
                    stroke_fill=tuple(stroke) if stroke_w > 0 else None,
                )
            except Exception as e:  # noqa: BLE001
                logger.warning('绘制块失败: %s', e)

    def render(self, page: Page) -> np.ndarray:
        base = page.inpainted if page.inpainted is not None else page.img
        if base is None:
            raise ValueError('render: 无底图（page.inpainted / page.img）')
        img = Image.fromarray(np.ascontiguousarray(base))
        draw = ImageDraw.Draw(img)
        for blk in page.blk_list or []:
            self._render_blk(draw, blk)
        out = np.asarray(img, dtype=np.uint8)
        logger.info('render: 完成 %d 个文本块', len(page.blk_list or []))
        return out


# ---------------------------------------------------------------
# 注册表
# ---------------------------------------------------------------

from .registry import Registry  # noqa: E402

RENDERERS = Registry('renderers')
RENDERERS.register_module(name='pil')(PILRenderer)


def build_renderer(name: str = 'pil', params: Optional[dict] = None,
                   font_path: Optional[str] = None):
    """便捷构建渲染器。"""
    return RENDERERS.build(name, params=params, font_path=font_path)


__all__ = ['RendererBase', 'PILRenderer', 'RENDERERS', 'build_renderer',
           'wrap_text', 'layout_lines']
