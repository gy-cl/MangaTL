# -*- coding: utf-8 -*-
"""流水线配置。

仿写 BallonsTranslator 的 ``utils/config.py`` 中 ``ModuleConfig`` 的核心设计：
模块选型 + 语言 + 阶段开关 + 每模块参数字典，支持 JSON 持久化。

与 ``ModuleConfig`` 的区别：
- 剥离了 LLM / glossary / context / finish_code 等 GUI 相关配置。
- 显式加入 ``renderer`` 选型与渲染字体路径。
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from typing import Dict


# 语言代码映射表：中文/语言名 -> 引擎代码（供翻译/OCR 阶段使用）
# 仿 ``modules/translators/base.py`` 的 ``LANGMAP_GLOBAL``。
LANGMAP_GLOBAL: Dict[str, str] = {
    'Auto': '',
    '简体中文': 'zh',
    '繁體中文': 'zh-TW',
    '日本語': 'ja',
    'English': 'en',
    '한국어': 'ko',
    'Tiếng Việt': 'vi',
    'Français': 'fr',
    'Deutsch': 'de',
    'Italiano': 'it',
    'Polski': 'pl',
    'Português': 'pt',
    'русский язык': 'ru',
    'Español': 'es',
    'ไทย': 'th',
    'العربية': 'ar',
    'हिन्दी': 'hi',
}

# 源语言默认支持（按用户需求：日/英/韩）
DEFAULT_SUPPORTED_SRC = ['日本語', 'English', '한국어']
# 目标语言默认支持
DEFAULT_SUPPORTED_TGT = ['简体中文', '繁體中文', 'English']


@dataclass
class PipelineConfig:
    """核心流水线配置。

    Attributes:
        textdetector: 文本检测模块名（注册表 key）。
        ocr: OCR 模块名。
        translator: 翻译模块名。
        inpainter: 修复模块名。
        renderer: 嵌字渲染器名（固定用 pil_renderer）。
        font_path: 嵌字用字体文件路径（Unicode/CJK）。
        translate_source: 源语言中文名。
        translate_target: 目标语言中文名。
        enable_detect / enable_ocr / enable_translate / enable_inpaint:
            各阶段开关（嵌字 render 视为流水线最后一步，恒启用）。
        各 ``*_params``: 对应模块的参数字典。
    """
    # 模块选型
    textdetector: str = 'dummy'
    ocr: str = 'dummy'
    translator: str = 'copy'
    inpainter: str = 'dummy'
    renderer: str = 'pil'

    # 字体
    font_path: str = ''

    # 语言
    translate_source: str = '日本語'
    translate_target: str = '简体中文'

    # 阶段开关
    enable_detect: bool = True
    enable_ocr: bool = True
    enable_translate: bool = True
    enable_inpaint: bool = True

    # 每模块参数字典（空字典表示使用默认）
    textdetector_params: Dict = field(default_factory=dict)
    ocr_params: Dict = field(default_factory=dict)
    translator_params: Dict = field(default_factory=dict)
    inpainter_params: Dict = field(default_factory=dict)
    renderer_params: Dict = field(default_factory=dict)

    # ---- 阶段开关便捷方法 ----

    def stage_enabled(self, idx: int) -> bool:
        """按阶段索引查开关：0=detect, 1=ocr, 2=translate, 3=inpaint。"""
        attrs = (
            'enable_detect',
            'enable_ocr',
            'enable_translate',
            'enable_inpaint',
        )
        if idx < 0 or idx >= len(attrs):
            raise ValueError(f'not supported stage idx: {idx}')
        return bool(getattr(self, attrs[idx]))

    def set_stage_enabled(self, idx: int, enabled: bool) -> None:
        attrs = (
            'enable_detect',
            'enable_ocr',
            'enable_translate',
            'enable_inpaint',
        )
        if idx < 0 or idx >= len(attrs):
            raise ValueError(f'not supported stage idx: {idx}')
        setattr(self, attrs[idx], bool(enabled))

    def all_stages_disabled(self) -> bool:
        return not (
            self.enable_detect or self.enable_ocr
            or self.enable_translate or self.enable_inpaint
        )

    def get_params(self, module_key: str) -> Dict:
        """取某模块参数字典。"""
        return getattr(self, module_key + '_params', {})

    # ---- JSON 存取 ----

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    def save(self, path: str) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, 'w', encoding='utf-8') as f:
            f.write(self.to_json())

    @classmethod
    def from_dict(cls, d: dict) -> 'PipelineConfig':
        known = {fld.name for fld in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in d.items() if k in known})

    @classmethod
    def load(cls, path: str) -> 'PipelineConfig':
        with open(path, 'r', encoding='utf-8') as f:
            d = json.load(f)
        return cls.from_dict(d)

    # ---- 真实模型配置 ----

    @classmethod
    def real(cls, source: str = '日本語', target: str = '简体中文',
             device: str = 'cpu') -> 'PipelineConfig':
        """返回使用真实模型的配置（CTD + PaddleOCR v6 + Google + LaMa）。

        需先下载模型并装依赖（见 README 与 scripts/download_models.py）：
            textdetector='ctd'         # comictextdetector.pt.onnx
            ocr='ppv6_onnx'            # PP-OCRv6 inference.onnx
            translator='google'        # 需要网络
            inpainter='lama'           # lama_large_512px.ckpt

        Args:
            source / target: 源/目标语言中文名。
            device: 计算设备（'cpu' / 'cuda'），传给各模型。

        Returns:
            真实模型 PipelineConfig。
        """
        return cls(
            textdetector='ctd',
            ocr='ppv6_onnx',
            translator='google',
            inpainter='lama',
            renderer='pil',
            translate_source=source,
            translate_target=target,
            textdetector_params={'device': device},
            ocr_params={'device': device},
            translator_params={'device': device},
            inpainter_params={'device': device},
            renderer_params={},
        )

    def models_ready(self) -> bool:
        """检查真实模型权重是否已全部下载就位。"""
        # config.py 位于 manga_pipeline/ 下，模型在 manga_pipeline/models/
        base = os.path.dirname(os.path.abspath(__file__))
        checks = []
        if self.textdetector == 'ctd':
            checks.append(os.path.join(base, 'models', 'comictextdetector',
                                       'comictextdetector.pt.onnx'))
        if self.ocr == 'ppv6_onnx':
            checks.append(os.path.join(base, 'models',
                                       'PP-OCRv6_medium_rec_onnx',
                                       'inference.onnx'))
        if self.inpainter == 'lama':
            checks.append(os.path.join(base, 'models', 'lama',
                                       'lama_large_512px.ckpt'))
        return all(os.path.isfile(p) for p in checks)


def lang_code(lang_name: str) -> str:
    """语言中文名 -> 引擎代码；未知名返回空串。"""
    return LANGMAP_GLOBAL.get(lang_name, '')
