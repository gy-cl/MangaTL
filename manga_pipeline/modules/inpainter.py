# -*- coding: utf-8 -*-
"""图像修复（抹字）模块：占位实现 + LaMa 真实修复。

- ``DummyInpainter``：占位，复制原图（可选填纯色），零依赖跑通流水线。
- ``LaMaInpainter``：真实修复，基于 LaMa 生成模型（FFC 架构），
  CPU/GPU 可跑，漫画文字抹除质量高。依赖：torch。
  权重：需下载 ``lama_large_512px.ckpt``（见 README）。
"""

from __future__ import annotations

import os
from typing import Optional

import cv2
import numpy as np

from .base import InpainterBase
from .inpaint_lama_nn.lama_net import LamaFourier

_DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'models', 'lama', 'lama_large_512px.ckpt')


def _resize_keepasp(img: np.ndarray, size: Optional[int] = None,
                    stride: Optional[int] = None) -> np.ndarray:
    """保纵横比 resize；若给定 stride，则让新尺寸为 stride 的倍数。"""
    h, w = img.shape[:2]
    if size is not None:
        scale = size / max(h, w)
        new_h, new_w = int(h * scale), int(w * scale)
    else:
        new_h, new_w = h, w
    if stride is not None:
        new_h = (new_h // stride + 1) * stride
        new_w = (new_w // stride + 1) * stride
    if (new_h, new_w) != (h, w):
        img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    return img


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


class LaMaInpainter(InpainterBase):
    """基于 LaMa（FFC 生成器）的真实图像修复器。

    Args:
        model_path: ``lama_large_512px.ckpt`` 路径。
        inpaint_size: 修复尺寸（超出此尺寸的先缩放，默认 1024）。
        device: 'cpu' 或 'cuda'。
    """

    def __init__(self, params: Optional[dict] = None, device: str = 'cpu'):
        super().__init__(params, device)
        self._model = None
        self.inpaint_size = int(self.get_param('inpaint_size', 1024))

    def _load_model(self) -> LamaFourier:
        import torch
        if self._model is not None:
            return self._model
        model_path = self.get_param('model_path') or _DEFAULT_MODEL_PATH
        if not os.path.exists(model_path):
            raise FileNotFoundError(
                f'未找到 LaMa 模型 {model_path}。请先运行 '
                '`python scripts/download_models.py --models lama` 下载（见 README）。')
        model = LamaFourier(build_discriminator=False, use_mpe=True,
                            large_arch=True)
        sd = torch.load(model_path, map_location='cpu')
        model.generator.load_state_dict(sd['gen_state_dict'])
        model.eval()
        model.to(self.device)
        self._model = model
        self.log(20, 'LaMa 模型加载完成')
        return model

    def inpaint(self, img: np.ndarray, mask: np.ndarray,
                blk_list: list) -> np.ndarray:
        import torch
        try:
            model = self._load_model()
        except Exception as e:  # noqa: BLE001
            self.log(40, 'LaMa 模型加载失败，回退复制原图: %s', e)
            return img.copy()

        img_rgb = img  # img 已是 RGB
        mask_u8 = mask.astype(np.uint8)

        # 预处理
        img_original = np.copy(img_rgb)
        mask_original = np.copy(mask_u8)
        mask_original[mask_original < 127] = 0
        mask_original[mask_original >= 127] = 1
        mask_original = mask_original[:, :, None]

        new_shape = self.inpaint_size if max(
            img_rgb.shape[0:2]) > self.inpaint_size else None
        img_r = _resize_keepasp(img_rgb, new_shape, stride=64)
        mask_r = _resize_keepasp(mask_u8, new_shape, stride=64)

        im_h, im_w = img_r.shape[:2]
        longer = max(im_h, im_w)
        pad_bottom = longer - im_h if im_h < longer else 0
        pad_right = longer - im_w if im_w < longer else 0
        mask_r = cv2.copyMakeBorder(mask_r, 0, pad_bottom, 0, pad_right,
                                    cv2.BORDER_REFLECT)
        img_r = cv2.copyMakeBorder(img_r, 0, pad_bottom, 0, pad_right,
                                   cv2.BORDER_REFLECT)

        img_torch = (torch.from_numpy(img_r).permute(2, 0, 1)
                     .unsqueeze_(0).float() / 255.0)
        mask_torch = (torch.from_numpy(mask_r).unsqueeze_(0).unsqueeze_(0)
                      .float() / 255.0)
        mask_torch[mask_torch < 0.5] = 0
        mask_torch[mask_torch >= 0.5] = 1

        rel_pos, _, direct = model.load_masked_position_encoding(
            mask_torch[0][0].numpy())
        rel_pos = torch.LongTensor(rel_pos).unsqueeze_(0)
        direct = torch.LongTensor(direct).unsqueeze_(0)

        if self.device != 'cpu':
            img_torch = img_torch.to(self.device)
            mask_torch = mask_torch.to(self.device)
            rel_pos = rel_pos.to(self.device)
            direct = direct.to(self.device)
        img_torch *= (1 - mask_torch)

        # 推理
        with torch.no_grad():
            out_torch = model(img_torch, mask_torch, rel_pos, direct)

        out = (out_torch.to(device='cpu', dtype=torch.float32)
               .squeeze_(0).permute(1, 2, 0).numpy() * 255)
        out = np.clip(np.round(out), 0, 255).astype(np.uint8)

        # 去掉 padding
        if pad_bottom > 0:
            out = out[:-pad_bottom]
        if pad_right > 0:
            out = out[:, :-pad_right]

        # 缩回原尺寸
        if out.shape[0] != im_h or out.shape[1] != im_w:
            out = cv2.resize(out, (im_w, im_h), interpolation=cv2.INTER_LINEAR)

        # 只保留 mask 区域的修复结果，其余用原图
        out = out * mask_original + img_original * (1 - mask_original)
        self.log(20, 'inpaint: LaMa 修复完成 %s', out.shape)
        return out


# 注册到注册表
from ..registry import Registry  # noqa: E402

INPAINTERS: Registry = Registry('inpainters')
INPAINTERS.register_module(name='dummy')(DummyInpainter)
INPAINTERS.register_module(name='lama')(LaMaInpainter)
