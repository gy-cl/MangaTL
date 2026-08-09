# -*- coding: utf-8 -*-
"""PaddleOCR v6 识别模型的 ONNX 自包含推理实现。

独立复刻 BallonsTranslator ``modules/ocr/ocr_ppv6_onnx.py`` 与
``modules/ocr/utils/onnxocr.py`` 中「识别（recognition-only）」部分，
去除对 BallonsTranslator 内部模块的依赖，便于独立运行。

流程：
    文本块裁剪(crop) -> resize + 归一化 -> ONNX 推理 -> CTC 解码 -> 文本
"""

from __future__ import annotations

import math
import os
from typing import List, Optional, Tuple

import cv2
import numpy as np


class _CTCLabelDecode:
    """把模型输出的 CTC 概率序列解码为文本。

    Args:
        character_dict_path: 字典文件路径（每行一个字符）。
        use_space_char: 是否在末尾追加空格字符。
    """

    def __init__(self, character_dict_path: Optional[str] = None,
                 use_space_char: bool = False) -> None:
        character_str: List[str] = []
        if character_dict_path and os.path.exists(character_dict_path):
            with open(character_dict_path, 'rb') as fin:
                for line in fin:
                    line = line.decode('utf-8').strip('\n').strip('\r\n')
                    character_str.append(line)
        else:
            character_str = list('0123456789abcdefghijklmnopqrstuvwxyz')
        if use_space_char:
            character_str.append(' ')
        # CTC 首位为 blank 占位
        dict_character = ['blank'] + character_str
        self.dict = {c: i for i, c in enumerate(dict_character)}
        self.character = dict_character

    def decode(self, preds_idx: np.ndarray,
               preds_prob: np.ndarray) -> List[Tuple[str, float]]:
        """解码一批预测索引。

        Args:
            preds_idx: (B, L) 每步 argmax 的类别索引。
            preds_prob: (B, L) 每步最大概率。

        Returns:
            [(text, avg_confidence), ...]
        """
        batch_size = preds_idx.shape[0]
        results: List[Tuple[str, float]] = []
        for b in range(batch_size):
            indices = preds_idx[b]
            probs = preds_prob[b]
            # 去重相邻相同字符，且去掉 blank(0)
            chars = []
            confs = []
            prev = None
            for idx, conf in zip(indices, probs):
                if idx == 0:  # blank
                    prev = None
                    continue
                if idx == prev:  # 相邻重复合并
                    continue
                prev = idx
                chars.append(self.character[idx])
                confs.append(float(conf))
            text = ''.join(chars)
            avg_conf = float(np.mean(confs)) if confs else 0.0
            results.append((text, avg_conf))
        return results

    def __call__(self, preds: np.ndarray) -> List[Tuple[str, float]]:
        """preds: (B, L, C) 概率输出。"""
        preds_idx = preds.argmax(axis=2)
        preds_prob = preds.max(axis=2)
        return self.decode(preds_idx, preds_prob)


class TextRecognizer:
    """基于 ONNX Runtime 的 PaddleOCR v6 文本识别器。

    Args:
        model_path: ``inference.onnx`` 路径。
        dict_path: 字典文件路径（可由 ``_write_dict_from_yaml`` 生成）。
        rec_image_shape: 输入形状，默认 "3,48,320"（C,H,W）。
        rec_batch_num: 推理批大小。
        max_text_length: 最大文本长度。
        drop_score: 置信度阈值，低于则丢弃。
    """

    def __init__(self, model_path: str, dict_path: str,
                 rec_image_shape: str = '3,48,320',
                 rec_batch_num: int = 6,
                 max_text_length: int = 25,
                 drop_score: float = 0.5,
                 device: str = 'cpu') -> None:
        import onnxruntime
        self.rec_image_shape = [int(v) for v in rec_image_shape.split(',')]
        self.rec_batch_num = rec_batch_num
        self.max_text_length = max_text_length
        self.drop_score = drop_score

        providers = ['CPUExecutionProvider']
        if device == 'cuda' and 'CUDAExecutionProvider' in \
                onnxruntime.get_available_providers():
            providers = ['CUDAExecutionProvider', 'CPUExecutionProvider']

        self.session = onnxruntime.InferenceSession(
            model_path, providers=providers)
        self.input_names = [n.name for n in self.session.get_inputs()]
        self.output_names = [n.name for n in self.session.get_outputs()]

        self.postprocess = _CTCLabelDecode(
            character_dict_path=dict_path, use_space_char=True)

    def _resize_norm_img(self, img: np.ndarray,
                         max_wh_ratio: float) -> np.ndarray:
        """BGR crop -> (C=3, H=48, W) 归一化并右侧 padding。"""
        imgC, imgH, imgW = self.rec_image_shape
        h, w = img.shape[:2]
        ratio = w / float(h)
        if math.ceil(imgH * ratio) > imgW:
            resized_w = imgW
        else:
            resized_w = int(math.ceil(imgH * ratio))
        resized_image = cv2.resize(img, (resized_w, imgH))
        resized_image = resized_image.astype('float32')
        resized_image = resized_image.transpose((2, 0, 1)) / 255
        resized_image -= 0.5
        resized_image /= 0.5
        padding_im = np.zeros((imgC, imgH, imgW), dtype=np.float32)
        padding_im[:, :, 0:resized_w] = resized_image
        return padding_im

    def __call__(self, img_list: List[np.ndarray]) -> List[Tuple[str, float]]:
        """识别一批裁剪图。

        Args:
            img_list: BGR 裁剪图列表（来自文本块裁剪）。

        Returns:
            [(text, conf), ...]，长度与 img_list 相同。
        """
        img_num = len(img_list)
        if img_num == 0:
            return []
        # 按宽高比排序以提升批推理效率
        width_list = [img.shape[1] / float(img.shape[0]) for img in img_list]
        indices = np.argsort(np.array(width_list))
        rec_res: List[Tuple[str, float]] = [('', 0.0)] * img_num

        for beg in range(0, img_num, self.rec_batch_num):
            end = min(img_num, beg + self.rec_batch_num)
            imgC, imgH, imgW = self.rec_image_shape
            max_wh_ratio = imgW / imgH
            for ino in range(beg, end):
                h, w = img_list[indices[ino]].shape[0:2]
                max_wh_ratio = max(max_wh_ratio, w * 1.0 / h)

            norm_batch = []
            for ino in range(beg, end):
                norm = self._resize_norm_img(img_list[indices[ino]], max_wh_ratio)
                norm_batch.append(norm[np.newaxis, :])
            norm_batch = np.concatenate(norm_batch).astype(np.float32)

            feed = {self.input_names[0]: norm_batch}
            outputs = self.session.run(self.output_names, input_feed=feed)
            preds = outputs[0]
            results = self.postprocess(preds)
            for rno, res in enumerate(results):
                rec_res[indices[beg + rno]] = res

        return rec_res


def write_dict_from_yaml(yaml_path: str, dict_path: str) -> bool:
    """从 PaddleOCR 的 inference.yml 提取字典字符写入纯文本文件。

    Args:
        yaml_path: inference.yml 路径。
        dict_path: 输出字典路径。

    Returns:
        是否写入成功。
    """
    try:
        import yaml
        with open(yaml_path, encoding='utf8') as f:
            chars = yaml.safe_load(f)['PostProcess']['character_dict']
        characters = ['' if c is None else str(c) for c in chars]
        with open(dict_path, 'w', encoding='utf8') as f:
            f.write('\n'.join(characters))
        return True
    except Exception:  # noqa: BLE001
        return False
