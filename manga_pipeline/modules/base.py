# -*- coding: utf-8 -*-
"""流水线各阶段的抽象基类。

借鉴 BallonsTranslator ``modules/base.py`` 的 ``BaseModule`` 与
各子模块的 ``*Base`` 接口，但做了精简：
- 去掉 GUI 相关的信号槽、设备选择、参数 UI 面板。
- 保留统一 ``params`` 初始化与设备/日志管理（轻量）。
- 每个基类只声明流水线所需的抽象方法。

这样后续接入真实模型（PaddleOCR / lama / m2m100 等）只需
新增一个子类并实现对应抽象方法，无需改动流水线主体。
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, Optional, Tuple

import numpy as np

from ..data_models import Page, TextBlock

logger = logging.getLogger(__name__)


class BaseModule(ABC):
    """所有模块的公共基类。

    Args:
        params: 模块参数字典（通常来自 ``PipelineConfig.xxx_params``）。
        device: 计算设备（'cpu' / 'cuda'）。占位模块忽略之，真实模型使用。
    """

    def __init__(self, params: Optional[Dict[str, Any]] = None,
                 device: str = 'cpu') -> None:
        self.params: Dict[str, Any] = dict(params or {})
        self.device: str = device
        self._logger = logging.getLogger(self.__class__.__module__)

    def log(self, level: int, msg: str, *args) -> None:
        """带类名的日志，避免刷屏。

        先完成 ``msg % args`` 的内部格式化（若提供 args），再交给 logger，
        避免 msg 本身含占位符时与 logging 的惰性格式化冲突。
        """
        if args:
            try:
                msg = msg % args
            except (TypeError, ValueError):
                pass  # 格式化失败时保留原始 msg
        self._logger.log(level, '[%s] %s', self.__class__.__name__, msg)

    # 参数便捷访问
    def get_param(self, key: str, default: Any = None) -> Any:
        return self.params.get(key, default)

    def __repr__(self) -> str:
        return f'{self.__class__.__name__}(params={self.params})'


class TextDetectorBase(BaseModule):
    """文本检测器基类：定位文本/气泡区域，输出蒙版与文本块。"""

    @abstractmethod
    def detect(self, img: np.ndarray, page: Page) -> Tuple[np.ndarray, list]:
        """检测图片中的文本区域。

        Args:
            img: RGB 图 (H, W, C)。
            page: 数据容器（可读可写，供阶段间共享信息）。

        Returns:
            (mask, blk_list): 蒙版 (H, W) 0-255 与 TextBlock 列表。
        """
        raise NotImplementedError


class OCRBase(BaseModule):
    """OCR 基类：从已定位的文本块中提取文字，就地填充 ``blk.text``。"""

    @abstractmethod
    def run_ocr(self, img: np.ndarray, blk_list: list) -> None:
        """对每个文本块执行 OCR。

        Args:
            img: RGB 图 (H, W, C)。
            blk_list: TextBlock 列表，就地填充每块的 ``text`` 字段。
        """
        raise NotImplementedError


class TranslatorBase(BaseModule):
    """翻译器基类：把原文翻译为目标语言，就地填充 ``blk.translation``。"""

    @abstractmethod
    def set_source(self, lang: str) -> None:
        """设置源语言（中文名，如 '日本語'）。"""
        raise NotImplementedError

    @abstractmethod
    def set_target(self, lang: str) -> None:
        """设置目标语言（中文名，如 '简体中文'）。"""
        raise NotImplementedError

    @abstractmethod
    def translate_textblk_lst(self, blk_list: list) -> None:
        """翻译整页文本块。

        Args:
            blk_list: TextBlock 列表，就地填充每块 ``translation``。
        """
        raise NotImplementedError


class InpainterBase(BaseModule):
    """图像修复（抹字）基类：擦除原文区域。"""

    @abstractmethod
    def inpaint(self, img: np.ndarray, mask: np.ndarray,
                blk_list: list) -> np.ndarray:
        """修复（抹除）图片中的文字区域。

        Args:
            img: RGB 图 (H, W, C)。
            mask: 文本蒙版 (H, W)，非零表示需要修复的区域。
            blk_list: TextBlock 列表（供参考，如按块裁剪修复）。

        Returns:
            修复后的 RGB 图。
        """
        raise NotImplementedError
