# -*- coding: utf-8 -*-
"""图像与排版辅助工具：读写、坐标裁剪、颜色/字体加载等通用函数。

- 图片读写：``load_image`` / ``save_image``
- 坐标处理：``crop_img`` / ``clamp_xyxy``
- 色彩转换：``ensure_rgb``
- 字体加载：``find_default_font`` / ``load_font``（嵌字用，支持 CJK）
"""

from __future__ import annotations

import os
import glob
import logging
from typing import Optional, Tuple

import numpy as np
from PIL import Image, ImageFont

logger = logging.getLogger(__name__)

# 支持的图片扩展名
IMAGE_EXTS = ('.png', '.jpg', '.jpeg', '.bmp', '.webp', '.tiff')

# 支持嵌字的字体文件扩展名
FONT_EXTS = ('.ttf', '.ttc', '.otf', '.otc')

# 本项目内置字体目录（用户可放入任意 Unicode/CJK 字体）
DEFAULT_FONT_DIR = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), 'fonts')

# Windows 常见 CJK 系统字体（跨机器回退用）
_WIN_SYSTEM_FONTS = [
    r'C:\Windows\Fonts\msyh.ttc',      # 微软雅黑
    r'C:\Windows\Fonts\msyhbd.ttc',    # 微软雅黑 Bold
    r'C:\Windows\Fonts\simhei.ttf',    # 黑体
    r'C:\Windows\Fonts\simsun.ttc',    # 宋体
    r'C:\Windows\Fonts\Deng.ttf',      # 等线
]

# Linux/macOS 常见 CJK 字体
_UNIX_SYSTEM_FONTS = [
    '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc',
    '/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc',
    '/System/Library/Fonts/PingFang.ttc',
    '/Library/Fonts/Arial Unicode.ttf',
]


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


# ---------------------------------------------------------------
# 字体加载
# ---------------------------------------------------------------

def _fonts_in_dir(directory: str):
    """列出目录下所有字体文件路径。"""
    if not os.path.isdir(directory):
        return []
    out = []
    for ext in FONT_EXTS:
        out.extend(glob.glob(os.path.join(directory, '*' + ext)))
        out.extend(glob.glob(os.path.join(directory, '**', '*' + ext)))
    return out


def find_default_font(preferred: str = '') -> Optional[str]:
    """按优先级查找一个可用的字体文件路径。

    优先级：
        1. ``preferred``（通常是 ``config.font_path``，若存在）。
        2. 包内 ``fonts/`` 目录下的第一个字体。
        3. 系统常见 CJK 字体（Windows / Unix）。

    Args:
        preferred: 用户指定的字体路径（可为空）。

    Returns:
        字体文件绝对路径；找不到返回 ``None``。
    """
    if preferred and os.path.isfile(preferred):
        return preferred

    for fp in _fonts_in_dir(DEFAULT_FONT_DIR):
        return fp

    candidates = _WIN_SYSTEM_FONTS + _UNIX_SYSTEM_FONTS
    for fp in candidates:
        if os.path.isfile(fp):
            return fp

    return None


def load_font(font_path: str, font_size: float) -> ImageFont.FreeTypeFont:
    """加载 PIL 字体。

    Args:
        font_path: 字体文件路径。为空或文件不存在时回退到 PIL 默认位图字体。
        font_size: 字号（像素）。

    Returns:
        PIL 字体对象。
    """
    if font_path and os.path.isfile(font_path):
        try:
            return ImageFont.truetype(font_path, int(font_size))
        except OSError as e:
            logger.warning('无法加载字体 %s: %s，回退默认字体', font_path, e)
    return ImageFont.load_default()
