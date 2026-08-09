# -*- coding: utf-8 -*-
"""OCR 模块：占位实现 + PaddleOCR v6 ONNX 真实识别。

- ``DummyOCR``：占位，填充占位文本，零依赖跑通流水线。
- ``PaddleOCRV6``：真实识别，基于 PaddleOCR v6 的 ONNX 识别模型
  （SVTR_LCNet），仅识别（recognition-only），需外部文本检测提供坐标。
  依赖：onnxruntime、pyyaml、opencv-python。

权重：需先运行 ``scripts/download_models.py`` 下载 ``inference.onnx`` 与
``inference.yml`` 到 ``models/PP-OCRv6_medium_rec_onnx/``（见 README）。
"""

from __future__ import annotations

import os
from typing import Optional

import numpy as np

from .base import OCRBase
from .ocr_utils import TextRecognizer, write_dict_from_yaml
from ..data_models import Page, TextBlock

# 模型目录（与 scripts/download_models.py 保持一致）
_DEFAULT_MODEL_DIR = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'models', 'PP-OCRv6_medium_rec_onnx')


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


class PaddleOCRV6(OCRBase):
    """PaddleOCR v6 ONNX 识别器（识别专用）。

    Args:
        model_dir: 模型目录（含 inference.onnx 与 inference.yml），
            默认 ``manga_pipeline/models/PP-OCRv6_medium_rec_onnx/``。
        rec_batch_num: 推理批大小。
        device: 'cpu' 或 'cuda'（默认 cpu）。
    """

    def __init__(self, params: Optional[dict] = None, device: str = 'cpu'):
        super().__init__(params, device)
        self._recognizer = None

    def _load_recognizer(self) -> TextRecognizer:
        """加载（或首次构建）识别器。"""
        if self._recognizer is not None:
            return self._recognizer

        model_dir = self.get_param('model_dir') or _DEFAULT_MODEL_DIR
        onnx_path = os.path.join(model_dir, 'inference.onnx')
        yaml_path = os.path.join(model_dir, 'inference.yml')
        dict_path = os.path.join(model_dir, 'ppocrv6_dict_proper.txt')

        if not os.path.exists(onnx_path):
            raise FileNotFoundError(
                f'未找到 PaddleOCR v6 模型 {onnx_path}。请先运行 '
                '`python scripts/download_models.py` 下载（见 README）。')

        # 用 yaml 生成字典（若尚未生成）
        if (not os.path.exists(dict_path) or os.path.getsize(dict_path) == 0) \
                and os.path.exists(yaml_path):
            write_dict_from_yaml(yaml_path, dict_path)

        self._recognizer = TextRecognizer(
            model_path=onnx_path,
            dict_path=dict_path,
            rec_image_shape=self.get_param('rec_image_shape', '3,48,320'),
            rec_batch_num=int(self.get_param('rec_batch_num', 6)),
            drop_score=float(self.get_param('drop_score', 0.5)),
            device=self.device,
        )
        return self._recognizer

    @staticmethod
    def _crop_variants(img: np.ndarray, blk: TextBlock) -> list:
        """裁剪文本块，返回候选 BGR 图列表。

        竖排文本（angle ≈ ±90）生成两个旋转方向候选，PaddleOCR 识别时取
        置信度高者；非竖排只返回原方向。
        """
        h, w = img.shape[:2]
        x1, y1 = max(0, blk.x1), max(0, blk.y1)
        x2, y2 = min(w, blk.x2), min(h, blk.y2)
        if x2 <= x1 or y2 <= y1:
            return []
        crop = img[y1:y2, x1:x2].copy()
        if crop.size == 0:
            return []
        bgr = crop[:, :, ::-1]  # RGB -> BGR
        angle = int(getattr(blk, 'angle', 0) or 0)
        if abs(abs(angle) - 90) <= 20:
            # 两个旋转方向都试，取识别更好者
            return [np.rot90(bgr, k=-1), np.rot90(bgr, k=1)]
        return [bgr]

    def run_ocr(self, img: np.ndarray, blk_list: list) -> None:
        if not blk_list:
            return
        try:
            rec = self._load_recognizer()
        except Exception as e:  # noqa: BLE001
            self.log(40, 'OCR 模型加载失败，跳过识别: %s', e)
            return

        # 收集所有候选裁剪（一个块可能多个候选）
        crops = []
        crop_to_blk = []
        h, w = img.shape[:2]
        for idx, blk in enumerate(blk_list):
            if not isinstance(blk, TextBlock):
                continue
            if blk.width <= 0 or blk.height <= 0:
                continue
            if blk.x1 < 0 or blk.y1 < 0 or blk.x2 > w or blk.y2 > h:
                continue
            variants = self._crop_variants(img, blk)
            for v in variants:
                crops.append(v)
                crop_to_blk.append(idx)

        if not crops:
            return

        results = rec(crops)
        # 按块聚合候选：取最高置信度
        drop = float(self.get_param('drop_score', 0.5))
        best = {}  # blk_idx -> (text, score)
        for blk_idx, (text, score) in zip(crop_to_blk, results):
            if not text:
                continue
            if score < drop:
                continue
            if blk_idx not in best or score > best[blk_idx][1]:
                best[blk_idx] = (text, score)

        for blk_idx, (text, score) in best.items():
            blk_list[blk_idx].text = [text]
            blk_list[blk_idx].ocr_model = 'ppv6_onnx'

        recognized = len(best)
        self.log(20, 'ocr: %d 个文本块识别（ppv6_onnx）', recognized)


# 注册到注册表
from ..registry import Registry  # noqa: E402

OCR: Registry = Registry('OCR')
OCR.register_module(name='dummy')(DummyOCR)
OCR.register_module(name='ppv6_onnx')(PaddleOCRV6)
