# -*- coding: utf-8 -*-
"""流水线模块包：基类 + 内置占位实现 + 各阶段注册表。

导入本包会顺带注册所有内置 dummy 模块，因此：
    from manga_pipeline.modules import TEXTDETECTORS, OCR, TRANSLATORS, INPAINTERS
即可按名称构建对应阶段模块实例。
"""

from __future__ import annotations

from .base import (
    BaseModule,
    TextDetectorBase,
    OCRBase,
    TranslatorBase,
    InpainterBase,
)

# 导入子模块以触发注册
from . import textdetector, ocr, translator, inpainter  # noqa: F401,E402

# 各阶段注册表（由子模块填充）
TEXTDETECTORS = textdetector.TEXTDETECTORS
OCR = ocr.OCR
TRANSLATORS = translator.TRANSLATORS
INPAINTERS = inpainter.INPAINTERS


def build_module(registry, name: str, params=None, device: str = 'cpu'):
    """便捷构建：按注册表名创建模块实例。"""
    return registry.build(name, params=params, device=device)


__all__ = [
    'BaseModule',
    'TextDetectorBase',
    'OCRBase',
    'TranslatorBase',
    'InpainterBase',
    'TEXTDETECTORS',
    'OCR',
    'TRANSLATORS',
    'INPAINTERS',
    'build_module',
]
