# -*- coding: utf-8 -*-
"""manga_pipeline —— 漫画多语言智能翻译核心流水线。

借鉴 BallonsTranslator 的 ``modules/`` 与 ``utils/config.py`` 设计，
提供一个精简、可独立运行的自动化翻译流水线（无 GUI）：

    load_image -> detect -> ocr -> translate -> inpaint -> render -> save

典型用法::

    from manga_pipeline import PipelineConfig, TranslationPipeline

    pipe = TranslationPipeline(PipelineConfig(translate_source='日本語',
                                              translate_target='简体中文'))
    page = pipe.load_image('input.png')
    pipe.process(page)
    pipe.save_results(page, 'output/')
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
from .pipeline import (
    TranslationPipeline,
    StageError,
    InterruptedError,
    STAGE_NAMES,
)
from .renderer import (
    RendererBase,
    PILRenderer,
    build_renderer,
    wrap_text,
    layout_lines,
)
from .batch import BatchTranslator, collect_images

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
    'TranslationPipeline',
    'StageError',
    'InterruptedError',
    'STAGE_NAMES',
    'RendererBase',
    'PILRenderer',
    'build_renderer',
    'wrap_text',
    'layout_lines',
    'BatchTranslator',
    'collect_images',
]
