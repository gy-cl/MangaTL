# -*- coding: utf-8 -*-
"""文本检测模块：占位实现 + ComicTextDetector(CTD) 真实检测。

- ``DummyTextDetector``：占位，返回中心区假文本块，零依赖跑通流水线。
- ``ComicTextDetector``：真实检测，基于 ComicTextDetector(CTD) 的 ONNX 模型
  （DBNet 文本分割），CPU 可运行。依赖：onnxruntime、opencv、pyclipper。

权重：需先运行 ``scripts/download_models.py --models ctd`` 下载
``comictextdetector.pt.onnx`` 到 ``models/comictextdetector/``（见 README）。
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np

from .base import TextDetectorBase
from .det_utils import ComicTextDetectorONNX
from ..data_models import Page, TextBlock

_DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'models', 'comictextdetector', 'comictextdetector.pt.onnx')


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
                language=page.source_lang,
                det_model='dummy',
            )
            # 蒙版：把该区域标记为文本（255）
            mask[y1:y2, x1:x2] = 255
            blk_list.append(blk)

        self.log(20, 'detect: %d block(s), img=%s', len(blk_list), (h, w))
        return mask, blk_list


class ComicTextDetector(TextDetectorBase):
    """基于 CTD ONNX 的真实文本检测器。

    Args:
        model_path: CTD onnx 路径，默认 ``manga_pipeline/models/comictextdetector/``。
        detect_size: 检测尺寸（默认 1024）。
        box_thresh: 文本框置信度阈值。
    """

    def __init__(self, params: Optional[dict] = None, device: str = 'cpu'):
        super().__init__(params, device)
        self._detector = None

    def _load_detector(self) -> ComicTextDetectorONNX:
        if self._detector is not None:
            return self._detector
        model_path = self.get_param('model_path') or _DEFAULT_MODEL_PATH
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f'未找到 CTD 模型 {model_path}。请先运行 '
                '`python scripts/download_models.py --models ctd` 下载（见 README）。')
        self._detector = ComicTextDetectorONNX(
            model_path=model_path,
            detect_size=int(self.get_param('detect_size', 1024)),
            box_thresh=float(self.get_param('box_thresh', 0.6)),
            mask_margin=int(self.get_param('mask_margin', 8)),
        )
        return self._detector

    def detect(self, img: np.ndarray, page: Page):
        h, w = img.shape[:2]
        try:
            det = self._load_detector()
        except Exception as e:  # noqa: BLE001
            self.log(40, 'CTD 模型加载失败，回退空检测: %s', e)
            return np.zeros((h, w), dtype=np.uint8), []

        # CTD 需要 BGR；detect 传入的是 RGB
        bgr = img[:, :, ::-1].copy()
        mask, blk_dicts = det(bgr)

        blk_list = []
        for item in blk_dicts:
            blk = TextBlock(
                xyxy=item['xyxy'],
                text=[],
                angle=int(item['angle']),
                language=page.source_lang,
                det_model='ctd',
            )
            blk_list.append(blk)

        self.log(20, 'detect: %d block(s), img=%s', len(blk_list), (h, w))
        return mask, blk_list


# 注册到注册表
from ..registry import Registry  # noqa: E402

TEXTDETECTORS: Registry = Registry('textdetectors')
TEXTDETECTORS.register_module(name='dummy')(DummyTextDetector)
TEXTDETECTORS.register_module(name='ctd')(ComicTextDetector)
