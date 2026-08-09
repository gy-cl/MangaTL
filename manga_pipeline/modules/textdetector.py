# -*- coding: utf-8 -*-
"""文本检测模块：内置一个轻量占位实现。

占位实现 ``DummyTextDetector``：
- 不做真实检测，仅演示接口。
- 可选地在图片中心区域生成一个「假文本块」和对应蒙版，
  便于零依赖跑通端到端流水线（供渲染/嵌字阶段看到效果）。
- 通过 ``params['single_blk']``（默认 True）控制是否生成占位块。

后续接入真实模型（如 DBNet / PaddleOCR-Det / CRAFT）时，
新增一个继承 ``TextDetectorBase`` 的子类并实现 ``detect`` 即可。
"""

from __future__ import annotations

import numpy as np

from .base import TextDetectorBase
from ..data_models import Page, TextBlock


class DummyTextDetector(TextDetectorBase):
    """占位文本检测器：返回整页中心区的一个假文本块。"""

    def detect(self, img: np.ndarray, page: Page):
        h, w = img.shape[:2]
        single_blk = bool(self.get_param('single_blk', True))

        mask = np.zeros((h, w), dtype=np.uint8)
        blk_list = []

        if single_blk and h > 40 and w > 40:
            # 在图片中部取一块约 40% x 20% 的区域
            x1 = int(w * 0.30)
            x2 = int(w * 0.70)
            y1 = int(h * 0.40)
            y2 = int(h * 0.60)
            blk = TextBlock(
                xyxy=[x1, y1, x2, y2],
                text=[],
                language=page.config_source_lang
                if hasattr(page, 'config_source_lang') else 'unknown',
                det_model='dummy',
            )
            # 蒙版：把该区域标记为文本（255）
            mask[y1:y2, x1:x2] = 255
            blk_list.append(blk)

        self.log(20, 'detect: %d block(s), img=%s', len(blk_list), (h, w))
        return mask, blk_list


# 注册到注册表
from ..registry import Registry  # noqa: E402

TEXTDETECTORS: Registry = Registry('textdetectors')
TEXTDETECTORS.register_module(name='dummy')(DummyTextDetector)
