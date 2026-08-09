# -*- coding: utf-8 -*-
"""图像辅助工具：读写、坐标裁剪、颜色/字体等通用函数。

阶段 3 先提供流水线直接需要的图片读写与裁剪；
阶段 4 将在此基础上补充字体加载与排版辅助。
"""

from __future__ import annotations

import os
import logging
from typing import Optional, Tuple

import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

# 支持的图片扩展名
IMAGE_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.webp', '.tiff')


def load_image(path: str) -> np.ndarray:
    """读入图片为 RGB numpy 数组 (H, W, 3)。

    Args:
        path: 图片路径。

    Returns:
        RGB 图 (H, W, 3)，dtype=uint8。

    Raises:
        FileNotFoundError: 文件不存在。
        ValueError: 文件无法作为图片解析。
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f'image not found: {path}')
    with Image.open(path) as im:
        im = im.convert('RGB')
        arr = np.array(im, dtype=np.uint8)
    logger.debug('load_image: %s -> %s', path, arr.shape)
    return arr


def save_image(arr: np.ndarray, path: str, quality: int = 95) -> None:
    """把 RGB/HWC numpy 数组保存为图片（自动按扩展名选择格式）。

    Args:
        arr: RGB 图 (H, W, 3) 或 (H, W) 灰度。
        path: 输出路径，目录不存在会自动创建。
        quality: JPEG 保存质量（0-100）。
    """
    os.makedirs(os.path.dirname(os.path.abspath(path)) or '.', exist_ok=True)
    im = Image.fromarray(arr)
    if path.lower().endswith('.jpg') or path.lower().endswith('.jpeg'):
        im.save(path, quality=quality)
    else:
        im.save(path)
    logger.debug('save_image: %s', path)


def crop_img(img: np.ndarray, xyxy, margin: int = 0) -> np.ndarray:
    """按 xyxy 裁剪图片子区域。

    Args:
        img: 源图 (H, W, C)。
        xyxy: [x1, y1, x2, y2]。
        margin: 向外扩展的像素边距（会被夹到图内）。

    Returns:
        裁剪后的子图。
    """
    h, w = img.shape[:2]
    x1 = max(0, int(xyxy[0]) - margin)
    y1 = max(0, int(xyxy[1]) - margin)
    x2 = min(w, int(xyxy[2]) + margin)
    y2 = min(h, int(xyxy[3]) + margin)
    if x2 <= x1 or y2 <= y1:
        return np.zeros((0, 0) + img.shape[2:], dtype=img.dtype)
    return img[y1:y2, x1:x2]


def clamp_xyxy(xyxy, w: int, h: int):
    """把 xyxy 夹到图像范围内，返回新列表。"""
    x1, y1, x2, y2 = xyxy
    return [
        max(0, min(int(x1), w)),
        max(0, min(int(y1), h)),
        max(0, min(int(x2), w)),
        max(0, min(int(y2), h)),
    ]


def ensure_rgb(img: np.ndarray) -> np.ndarray:
    """把灰度 (H,W) 或 RGBA (H,W,4) 统一转成 RGB (H,W,3)。"""
    if img.ndim == 2:
        return np.stack([img] * 3, axis=-1)
    if img.shape[-1] == 4:
        return img[..., :3]
    return img
