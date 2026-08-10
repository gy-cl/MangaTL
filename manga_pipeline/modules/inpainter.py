# -*- coding: utf-8 -*-
"""图像修复（抹字）模块：占位实现 + LaMa 真实修复。

- ``DummyInpainter``：占位，复制原图（可选填纯色），零依赖跑通流水线。
- ``LaMaInpainter``：真实修复，基于 LaMa 生成模型（FFC 架构），
  CPU/GPU 可跑，漫画文字抹除质量高。依赖：torch。
  权重：需下载 ``lama_large_512px.ckpt``（见 README）。
"""

from __future__ import annotations

import os
import sys
import types
from typing import Optional

import cv2
import numpy as np

from .base import InpainterBase
from .inpaint_lama_nn.lama_net import LamaFourier

_LITNING_STUB_INSTALLED = False


def _ensure_litning_stub() -> None:
    """注入 pytorch_lightning 桩模块 + 注册 safe globals，
    让 unp 旧版 LaMa ckpt 时能找到全局对象。

    BallonsTranslator 的 LaMa ckpt 由 PyTorch Lightning 保存，unp 时需要
    ``pytorch_lightning.callbacks.model_checkpoint.ModelCheckpoint`` 全局类。
    我们不依赖完整 pytorch_lightning（重型），用桩类 + torch 安全全局绕过。
    """
    global _LITNING_STUB_INSTALLED
    if _LITNING_STUB_INSTALLED:
        return
    # 若已装真实 pytorch_lightning，则无需桩（避免冲突）
    try:
        import pytorch_lightning  # noqa: F401
        _LITNING_STUB_INSTALLED = True
        return
    except ImportError:
        pass

    class _Stub:
        pass

    cb = types.ModuleType('pytorch_lightning.callbacks')
    cb_model_checkpoint = types.ModuleType(
        'pytorch_lightning.callbacks.model_checkpoint')
    cb.ModelCheckpoint = type(  # type: ignore[attr-defined]
        'ModelCheckpoint', (_Stub,), {})
    cb_model_checkpoint.ModelCheckpoint = cb.ModelCheckpoint
    pl = types.ModuleType('pytorch_lightning')
    sys.modules['pytorch_lightning'] = pl
    sys.modules['pytorch_lightning.callbacks'] = cb
    sys.modules['pytorch_lightning.callbacks.model_checkpoint'] = cb_model_checkpoint

    # PyTorch 2.6+ weights_only 校验：注册桩类为安全全局，
    # 并强制 weights_only=False 加载（Lightning ckpt 需 pickle 完整反序列化）。
    import torch
    try:
        torch.serialization.add_safe_globals([
            cb.ModelCheckpoint, type(cb_model_checkpoint),
        ])
    except Exception:  # noqa: BLE001
        pass
    _LITNING_STUB_INSTALLED = True

_DEFAULT_MODEL_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    'models', 'lama', 'lama_large_512px.ckpt')


def _resize_keepasp(img: np.ndarray, size: Optional[int] = None,
                    stride: Optional[int] = None,
                    interpolation: int = cv2.INTER_LINEAR) -> np.ndarray:
    """保纵横比 resize；若给定 stride，则让新尺寸为 stride 的倍数。

    Args:
        img: 输入图。
        size: 目标较长边（None 表示不缩放）。
        stride: 新尺寸向上取整到 stride 的倍数。
        interpolation: OpenCV 插值方法。下采样用 INTER_LINEAR；
            上采样回原图建议 INTER_CUBIC/LANCZOS 减少模糊。
    """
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
        img = cv2.resize(img, (new_w, new_h), interpolation=interpolation)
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
        # LaMa ckpt 可能为两种格式：
        #   1) PyTorch Lightning 原生：权重在 state_dict，键带 generator. 前缀
        #   2) BallonsTranslator 自定义：权重在 gen_state_dict
        _ensure_litning_stub()
        sd = torch.load(model_path, map_location='cpu', weights_only=False)
        gen_sd = sd.get('state_dict', sd.get('gen_state_dict'))
        if gen_sd is None:
            raise KeyError('ckpt 中未找到 state_dict / gen_state_dict 权重')
        # 去掉 Lightning 的 generator. 前缀
        gen_sd = {k: v for k, v in gen_sd.items() if k.startswith('generator.')}
        gen_sd = {k[len('generator.'):]: v for k, v in gen_sd.items()}
        model.generator.load_state_dict(gen_sd)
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
        # CTD 的 seg 输出是 0~255 概率图，文字边缘值较低。
        # 阈值 127 太严，会漏掉边缘文字像素，导致 LaMa 不抹字。
        # 用较低阈值让 mask 更完整覆盖文字（>=50 兼顾覆盖与不污染背景）。
        mask_thresh = int(self.get_param('mask_thresh', 50))
        mask_original[mask_original < mask_thresh] = 0
        mask_original[mask_original >= mask_thresh] = 1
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
        # 用与 mask_original 一致的阈值（mask_thresh/255.0）
        thr = mask_thresh / 255.0
        mask_torch[mask_torch < thr] = 0
        mask_torch[mask_torch >= thr] = 1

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

        # 缩回原图尺寸（img_original.shape = (H, W, C)）
        # 上采样用 INTER_CUBIC，比 INTER_LINEAR 更清晰，减少修复边界模糊残留。
        oh, ow = img_original.shape[:2]
        if out.shape[0] != oh or out.shape[1] != ow:
            out = cv2.resize(out, (ow, oh), interpolation=cv2.INTER_CUBIC)

        # 只保留 mask 区域的修复结果，其余用原图
        out = out * mask_original + img_original * (1 - mask_original)
        self.log(20, 'inpaint: LaMa 修复完成 %s', out.shape)
        return out


# 注册到注册表
from ..registry import Registry  # noqa: E402

INPAINTERS: Registry = Registry('inpainters')
INPAINTERS.register_module(name='dummy')(DummyInpainter)
INPAINTERS.register_module(name='lama')(LaMaInpainter)
