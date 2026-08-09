# -*- coding: utf-8 -*-
"""翻译模块：内置「复制原文」占位翻译器。

占位实现 ``CopyTranslator``：
- 直接把 ``blk.get_text()`` 作为译文（不真正翻译），
  用于零依赖跑通端到端流水线。
- 实现 ``set_source / set_target / translate_textblk_lst`` 接口。

语言映射：
- 复用 ``config.LANGMAP_GLOBAL``（语言中文名 -> 引擎代码）。
- ``lang_code()`` 便捷函数供翻译/OCR 阶段统一转换。

后续接入真实翻译（如 Google Web API / 离线 m2m100）时：
    1. 新增继承 ``TranslatorBase`` 的子类。
    2. 在 ``set_source/set_target`` 中用 ``lang_code()`` 把中文名
       转为引擎所需代码。
    3. 在 ``translate_textblk_lst`` 中调用翻译引擎并就地写入
       ``blk.translation``。
"""

from __future__ import annotations

import numpy as np

from .base import TranslatorBase
from ..data_models import TextBlock
from ..config import LANGMAP_GLOBAL, lang_code


class CopyTranslator(TranslatorBase):
    """占位翻译器：直接复制原文。"""

    def set_source(self, lang: str) -> None:
        self.source_lang = lang
        self.source_code = lang_code(lang)
        self.log(20, 'set_source: %s (%r)', lang, self.source_code)

    def set_target(self, lang: str) -> None:
        self.target_lang = lang
        self.target_code = lang_code(lang)
        self.log(20, 'set_target: %s (%r)', lang, self.target_code)

    def translate_textblk_lst(self, blk_list: list) -> None:
        for blk in blk_list:
            if not isinstance(blk, TextBlock):
                continue
            text = blk.get_text()
            # 空文本块跳过，保留空译文
            if not text.strip():
                blk.translation = ''
                continue
            # 占位：直接复制原文。真实翻译器在此调用翻译引擎。
            blk.translation = text
        self.log(20, 'translate: 完成 %d 个文本块（copy 占位）', len(blk_list))


# 注册到注册表
from ..registry import Registry  # noqa: E402

TRANSLATORS: Registry = Registry('translators')
TRANSLATORS.register_module(name='copy')(CopyTranslator)
