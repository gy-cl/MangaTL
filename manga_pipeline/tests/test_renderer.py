# -*- coding: utf-8 -*-
"""renderer 换行、排版与 PIL 嵌字测试。"""
import numpy as np
import pytest

from manga_pipeline import (
    Page,
    TextBlock,
    FontFormat,
    TextAlignment,
    build_renderer,
    wrap_text,
    layout_lines,
)
from manga_pipeline.utils import find_default_font, load_font


@pytest.fixture(scope='module')
def font():
    """返回一个可用的 PIL 字体（系统/包内任意 CJK 字体）。"""
    path = find_default_font()
    return load_font(path, 24)


class TestWrapText:
    def test_empty(self, font):
        assert wrap_text('', font, 100) == []

    def test_chinese_wraps_by_char(self, font):
        text = '这是一个用于测试中文自动换行的较长句子'
        lines = wrap_text(text, font, 120)
        assert len(lines) >= 2
        for ln in lines:
            w = _width(font, ln)
            assert w <= 125, f'行超宽: {ln!r} {w}'

    def test_english_wraps_at_space(self, font):
        text = 'hello world this is a long english sentence'
        lines = wrap_text(text, font, 100)
        assert len(lines) >= 2
        for ln in lines:
            assert not ln.endswith(' '), f'行不应以空格结尾: {ln!r}'


class TestLayoutLines:
    def test_center_alignment(self, font):
        ff = FontFormat(font_size=24, alignment=TextAlignment.Center)
        coords = layout_lines(['你好', '世界'], font, 200, 100, ff)
        assert len(coords) == 2
        # 居中：x > 0，且 y 递增
        assert coords[0][1] > 0
        assert coords[1][2] > coords[0][2]

    def test_vertical(self, font):
        ff = FontFormat(font_size=24, vertical=True)
        coords = layout_lines(['横', '排'], font, 60, 200, ff, vertical=True)
        assert len(coords) == 2
        assert coords[1][2] > coords[0][2]  # 竖排向下 y 递增


class TestPILRenderer:
    def test_draws_translation(self):
        """嵌字应改变输出图像（绘制了译文）。"""
        img = np.full((200, 300, 3), 200, dtype=np.uint8)
        blk = TextBlock(xyxy=[50, 60, 250, 140],
                        translation='翻译后的译文内容')
        blk.fontformat = FontFormat(font_size=24, alignment=TextAlignment.Center)
        page = Page(img=img.copy(), inpainted=img.copy(), blk_list=[blk])

        renderer = build_renderer('pil', font_path=find_default_font() or '')
        out = renderer.render(page)
        assert out.shape == img.shape
        assert not np.array_equal(out, img)

    def test_skips_empty_translation(self):
        """空译文不绘制，输出图不变。"""
        img = np.full((200, 300, 3), 200, dtype=np.uint8)
        blk = TextBlock(xyxy=[50, 60, 250, 140], translation='')
        page = Page(img=img.copy(), inpainted=img.copy(), blk_list=[blk])
        renderer = build_renderer('pil', font_path=find_default_font() or '')
        out = renderer.render(page)
        assert np.array_equal(out, img)


def _width(font, text: str) -> int:
    bbox = font.getbbox(text)
    return bbox[2] - bbox[0]
