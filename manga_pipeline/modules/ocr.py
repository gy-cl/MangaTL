# -*- coding: utf-8 -*-
"""OCR 模块：内置一个轻量占位实现。

占位实现 ``DummyOCR``：
- 不真实识别，仅为每个文本块填充一个占位文本。
- 通过 ``params['placeholder']`` 控制占位文本内容（默认 'SAMPLE'）。
- 通过 ``params['fill_text']``（默认 True）控制是否填充。
  （设为 False 时保持空文本，便于测试「空文本块容错」。）

后续接入真实模型（如 PaddleOCR）时：
    1. 安装 ``requirements-optional.txt`` 中的相关依赖。
    2. 新增一个继承 ``OCRBase`` 的子类，在 ``run_ocr`` 中逐块裁剪
       并调用 PaddleOCR 识别，就地写入 ``blk.text``。
    3. 在 ``__init__.py`` 注册即可。
"""

from __future__ import annotations

import numpy as np

from .base import OCRBase
from ..data_models import Page, TextBlock


class DummyOCR(OCRBase):
    """占位 OCR：为每个文本块填充占位文本。"""

    def run_ocr(self, img: np.ndarray, blk_list: list) -> None:
        if not self.get_param('fill_text', True):
            self.log(20, 'ocr: fill_text=False, 跳过占位填充')
            return

        placeholder = str(self.get_param('placeholder', 'SAMPLE'))
        h, w = img.shape[:2]
        for blk in blk_list:
            if not isinstance(blk, TextBlock):
                continue
            # 忽略越界/空块
            if blk.width <= 0 or blk.height <= 0:
                continue
            if blk.x1 < 0 or blk.y1 < 0 or blk.x2 > w or blk.y2 > h:
                self.log(20, 'ocr: 忽略越界块 %s', blk.xyxy)
                continue
            blk.text = [placeholder]
            blk.ocr_model = 'dummy'

        self.log(20, 'ocr: %d 个文本块填充占位', len(blk_list))


# 注册到注册表
from ..registry import Registry  # noqa: E402

OCR: Registry = Registry('OCR')
OCR.register_module(name='dummy')(DummyOCR)
