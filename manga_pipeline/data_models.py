# -*- coding: utf-8 -*-
"""轻量数据模型。

仿写 BallonsTranslator 的 ``utils/textblock.py`` 与
``utils/fontformat.py``，但做了最小化裁剪：

- ``TextBlock`` 只保留流水线所需的核心字段（xyxy / text /
  translation / language / angle / fontformat 等），去掉多边形
  ``lines``、``distance``、``vec``、``region_mask`` 等嵌字/编辑
  GUI 依赖的重型字段。
- ``FontFormat`` 保留排版所需字段（字号/行距/对齐/垂直/颜色等）。
- ``Page`` 是本流水线在五个阶段间传递的统一数据容器。

所有字段均可通过 dict 初始化 / 序列化，便于 JSON 持久化中间产物。
"""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np


# ---------------------------------------------------------------
# 枚举（与 utils/fontformat.py 语义一致）
# ---------------------------------------------------------------

class TextAlignment(enum.IntEnum):
    """对齐方式：0 左 / 1 中 / 2 右。"""
    Left = 0
    Center = 1
    Right = 2


class LineSpacingType(enum.IntEnum):
    """行距类型：0 按比例 / 1 按绝对距离。"""
    Proportional = 0
    Distance = 1


# ---------------------------------------------------------------
# FontFormat
# ---------------------------------------------------------------

@dataclass
class FontFormat:
    """嵌字排版格式（轻量版）。

    与 BallonsTranslator 的 ``FontFormat`` 核心字段对齐，
    去掉 shadow / gradient / text_transform 等复杂效果字段。
    """
    font_family: str = 'default'          # 字体族名（或字体文件路径标识）
    font_size: float = 24.0               # 字号（像素）
    line_spacing: float = 1.2             # 行距系数
    letter_spacing: float = 1.0           # 字距系数
    alignment: int = TextAlignment.Center # 对齐（0/1/2）
    vertical: bool = False                # 是否竖排
    frgb: List[int] = field(default_factory=lambda: [0, 0, 0])    # 前景色 RGB
    srgb: List[int] = field(default_factory=lambda: [255, 255, 255])  # 描边/背景色
    stroke_width: float = 0.0             # 描边宽度
    bold: bool = False
    italic: bool = False
    opacity: float = 1.0                  # 不透明度

    def foreground_color(self) -> List[int]:
        """返回前景色（0-255 整数）。"""
        return [int(round(x)) for x in self.frgb]

    def stroke_color(self) -> List[int]:
        """返回描边色（0-255 整数）。"""
        return [int(round(x)) for x in self.srgb]

    def to_dict(self) -> dict:
        return {
            'font_family': self.font_family,
            'font_size': self.font_size,
            'line_spacing': self.line_spacing,
            'letter_spacing': self.letter_spacing,
            'alignment': int(self.alignment),
            'vertical': self.vertical,
            'frgb': list(self.frgb),
            'srgb': list(self.srgb),
            'stroke_width': self.stroke_width,
            'bold': self.bold,
            'italic': self.italic,
            'opacity': self.opacity,
        }

    @classmethod
    def from_dict(cls, d: dict) -> 'FontFormat':
        return cls(
            font_family=d.get('font_family', 'default'),
            font_size=d.get('font_size', 24.0),
            line_spacing=d.get('line_spacing', 1.2),
            letter_spacing=d.get('letter_spacing', 1.0),
            alignment=d.get('alignment', TextAlignment.Center),
            vertical=d.get('vertical', False),
            frgb=list(d.get('frgb', [0, 0, 0])),
            srgb=list(d.get('srgb', [255, 255, 255])),
            stroke_width=d.get('stroke_width', 0.0),
            bold=d.get('bold', False),
            italic=d.get('italic', False),
            opacity=d.get('opacity', 1.0),
        )


# ---------------------------------------------------------------
# TextBlock
# ---------------------------------------------------------------

@dataclass
class TextBlock:
    """一个文字块（对应一个气泡/区域）。

    Args:
        xyxy: 外接矩形 ``[x1, y1, x2, y2]``。
        text: 原文行列表（OCR 结果，逐行）。
        translation: 译文（翻译阶段填充）。
        language: 源语言中文名（如 '日本語'）。
        angle: 文字旋转角度（度），0 表示水平。
        fontformat: 排版格式。
        det_model / ocr_model: 产生该块的模型名，便于追溯。
    """
    xyxy: List[int] = field(default_factory=lambda: [0, 0, 0, 0])
    text: List[str] = field(default_factory=list)
    translation: str = ''
    language: str = 'unknown'
    angle: int = 0
    fontformat: FontFormat = field(default_factory=FontFormat)
    det_model: Optional[str] = None
    ocr_model: Optional[str] = None

    def __post_init__(self) -> None:
        # 规范化 xyxy 为 int
        if self.xyxy is not None:
            self.xyxy = [int(num) for num in self.xyxy]
        # 兼容 dict 形式的 fontformat
        if isinstance(self.fontformat, dict):
            self.fontformat = FontFormat.from_dict(self.fontformat)

    # ---- 便捷属性（对齐 BallonsTranslator 的 TextBlock） ----
    @property
    def x1(self) -> int:
        return self.xyxy[0]

    @property
    def y1(self) -> int:
        return self.xyxy[1]

    @property
    def x2(self) -> int:
        return self.xyxy[2]

    @property
    def y2(self) -> int:
        return self.xyxy[3]

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def center(self) -> List[float]:
        return [(self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2]

    @property
    def font_size(self) -> float:
        return self.fontformat.font_size

    @font_size.setter
    def font_size(self, value: float) -> None:
        self.fontformat.font_size = value

    @property
    def vertical(self) -> bool:
        return self.fontformat.vertical

    @vertical.setter
    def vertical(self, value: bool) -> None:
        self.fontformat.vertical = value

    def get_text(self) -> str:
        """把逐行文本拼接成单个字符串（供翻译）。"""
        return '\n'.join(t for t in self.text if t)

    def set_translation(self, translation: str) -> None:
        """翻译阶段就地填充译文。"""
        self.translation = translation

    def clip(self, img_w: int, img_h: int) -> None:
        """把坐标夹到图像范围内，避免越界。"""
        self.xyxy[0] = max(0, min(self.x1, img_w))
        self.xyxy[1] = max(0, min(self.y1, img_h))
        self.xyxy[2] = max(0, min(self.x2, img_w))
        self.xyxy[3] = max(0, min(self.y2, img_h))

    def to_dict(self) -> dict:
        return {
            'xyxy': list(self.xyxy),
            'text': list(self.text),
            'translation': self.translation,
            'language': self.language,
            'angle': self.angle,
            'fontformat': self.fontformat.to_dict(),
            'det_model': self.det_model,
            'ocr_model': self.ocr_model,
        }

    @classmethod
    def from_dict(cls, d: dict) -> 'TextBlock':
        ff = d.get('fontformat')
        if isinstance(ff, dict):
            ff = FontFormat.from_dict(ff)
        return cls(
            xyxy=list(d.get('xyxy', [0, 0, 0, 0])),
            text=list(d.get('text', [])),
            translation=d.get('translation', ''),
            language=d.get('language', 'unknown'),
            angle=d.get('angle', 0),
            fontformat=ff if ff is not None else FontFormat(),
            det_model=d.get('det_model'),
            ocr_model=d.get('ocr_model'),
        )


# ---------------------------------------------------------------
# Page
# ---------------------------------------------------------------

@dataclass
class Page:
    """在流水线五个阶段间流转的统一数据容器。

    Attributes:
        img: 源图 (H, W, C) numpy 数组（RGB）。
        mask: 文本检测蒙版，与 img 同尺寸。
        blk_list: 文本块列表。
        inpainted: 修复（抹字）后的图。
        file_path: 源图路径（可选，用于保存中间产物）。
    """
    img: Optional[np.ndarray] = None
    mask: Optional[np.ndarray] = None
    blk_list: List[TextBlock] = field(default_factory=list)
    inpainted: Optional[np.ndarray] = None
    out_img: Optional[np.ndarray] = None      # 最终嵌字结果图
    source_lang: str = '日本語'                # 源语言（流水线运行前由 pipeline 设置）
    target_lang: str = '简体中文'              # 目标语言
    file_path: str = ''

    @property
    def shape(self):
        return self.img.shape if self.img is not None else None

    def blk_list_to_dicts(self) -> List[dict]:
        return [blk.to_dict() for blk in self.blk_list]
