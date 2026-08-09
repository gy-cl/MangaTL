# -*- coding: utf-8 -*-
"""图像修复（抹字）模块：内置一个轻量占位实现。

占位实现 ``DummyInpainter``：
- 不做真实修复，直接复制原图返回。
- 可选地通过 ``params['fill_color']`` 把蒙版区域填成纯色，
  便于直观看到「抹字区域」的效果。
- ``params['fill_color']`` 为 None 时完全不动图（纯复制）。

后续接入真实模型（如 lama / LaMa-Fourier）时：
    1. 安装可选依赖。
    2. 新增继承 ``InpainterBase`` 的子类，在 ``inpaint`` 中
       用 mask 引导修复模型擦除文字并补全背景。
"""

from __future__ import annotations

import numpy as np

from .base import InpainterBase


class DummyInpainter(InpainterBase):
    """占位修复器：默认复制原图；可选把文本区域填成纯色。"""

    def inpaint(self, img: np.ndarray, mask: np.ndarray,
                blk_list: list) -> np.ndarray:
        out = img.copy()
        fill = self.get_param('fill_color')
        if fill is not None:
            color = tuple(int(c) for c in fill)  # (r, g, b)
            region = mask > 0
            # 对每个通道填充颜色
            for c, val in enumerate(color[:3]):
                channel = out[..., c]
                channel[region] = val
                out[..., c] = channel
        self.log(20, 'inpaint: 返回图 %s（fill=%r）', out.shape, fill)
        return out


# 注册到注册表
from ..registry import Registry  # noqa: E402

INPAINTERS: Registry = Registry('inpainters')
INPAINTERS.register_module(name='dummy')(DummyInpainter)
