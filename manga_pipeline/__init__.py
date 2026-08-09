# -*- coding: utf-8 -*-
"""manga_pipeline —— 漫画多语言智能翻译核心流水线。

借鉴 BallonsTranslator 的 ``modules/`` 与 ``utils/config.py`` 设计，
提供一个精简、可独立运行的自动化翻译流水线（无 GUI）：

    load_image -> detect -> ocr -> translate -> inpaint -> render -> save

阶段 1 仅导出基础模块（配置、数据模型、注册表）。
模块与流水线编排将在后续阶段补充。
"""

from .config import PipelineConfig, LANGMAP_GLOBAL, lang_code
from .data_models import (
    Page,
    TextBlock,
    FontFormat,
    TextAlignment,
    LineSpacingType,
)
from .registry import Registry

__all__ = [
    'PipelineConfig',
    'LANGMAP_GLOBAL',
    'lang_code',
    'Page',
    'TextBlock',
    'FontFormat',
    'TextAlignment',
    'LineSpacingType',
    'Registry',
]
