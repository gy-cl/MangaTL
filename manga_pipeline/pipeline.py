# -*- coding: utf-8 -*-
"""核心翻译流水线编排器。

``TranslationPipeline`` 负责把五个阶段串成一条同步、顺序执行的流水线：
    导入图片 -> 文本检测 -> OCR 识别 -> 机器翻译 -> 图像修复(抹字) -> 文字合成(嵌字) -> 保存

设计要点（借鉴 BallonsTranslator 的模块注册 + 基类接口风格）：
- 持有 ``config`` 与四个阶段模块实例，按 ``config.stage_enabled(idx)``
  开关顺序调用；嵌字（render）视为流水线最后一步。
- 各阶段就地在 ``Page`` 上读写，阶段间低耦合、可独立替换。
- 阶段失败时抛出带阶段名的异常，并保留已产出的中间结果便于定位。
- 通过 ``on_progress`` 回调上报每阶段进度（0-100）。

渲染器（render）：
- 默认从 ``renderer.RENDERERS`` 注册表按 ``config.renderer`` 构建。
- 可通过 ``renderer=`` 参数显式注入自定义渲染器。
- 若渲染器不可用（``None``），回退为直接复制修复图。
"""

from __future__ import annotations

import logging
import os
from typing import Callable, Optional

import numpy as np

from .config import PipelineConfig
from .data_models import Page, TextBlock
from .modules import (
    TEXTDETECTORS,
    OCR,
    TRANSLATORS,
    INPAINTERS,
    build_module,
)
from .renderer import build_renderer
from .utils import clamp_xyxy, load_image, save_image

logger = logging.getLogger(__name__)

# 阶段名称（用于日志 / 进度回调 / 异常信息）
STAGE_NAMES = ('detect', 'ocr', 'translate', 'inpaint', 'render')

# 阶段开关属性与索引的映射（detect/ocr/translate/inpaint 受开关控制，render 恒执行）
_SWITCH_ATTR = ('enable_detect', 'enable_ocr', 'enable_translate', 'enable_inpaint')


class StageError(RuntimeError):
    """携带阶段名的流水线异常，便于定位失败发生在哪一步。"""

    def __init__(self, stage: str, message: str, *args):
        self.stage = stage
        super().__init__(f'[stage={stage}] {message}', *args)


class InterruptedError(StageError):
    """用户主动中止翻译时抛出的异常（区分于普通阶段失败）。"""

    def __init__(self, stage: str, message: str = 'translation interrupted'):
        super().__init__(stage, message)


class TranslationPipeline:
    """五阶段漫画翻译流水线。"""

    def __init__(self, config: Optional[PipelineConfig] = None,
                 device: str = 'cpu',
                 renderer: Optional[object] = None,
                 on_progress: Optional[Callable[[int, float, str], None]] = None) -> None:
        self.config = config if config is not None else PipelineConfig()
        self.device = device
        # 阶段进度回调：on_progress(stage_idx, percent, message)
        self.on_progress = on_progress

        # 构建四个阶段模块（从注册表按 config 选型实例化）
        self.detector = build_module(
            TEXTDETECTORS, self.config.textdetector,
            params=self.config.get_params('textdetector'), device=device)
        self.ocr_engine = build_module(
            OCR, self.config.ocr,
            params=self.config.get_params('ocr'), device=device)
        self.translator = build_module(
            TRANSLATORS, self.config.translator,
            params=self.config.get_params('translator'), device=device)
        self.inpainter = build_module(
            INPAINTERS, self.config.inpainter,
            params=self.config.get_params('inpainter'), device=device)

        # 渲染器：优先用外部注入；否则按 config 从注册表构建
        if renderer is not None:
            self.renderer = renderer
        else:
            try:
                self.renderer = build_renderer(
                    self.config.renderer,
                    params=self.config.get_params('renderer'),
                    font_path=self.config.font_path or None,
                )
            except Exception as e:  # noqa: BLE001
                logger.warning('构建渲染器失败(%s)，render 将回退为复制修复图', e)
                self.renderer = None

        # 初始化翻译语言
        self.set_language(self.config.translate_source,
                          self.config.translate_target)

    # ---------------------------------------------------------------
    # 语言控制
    # ---------------------------------------------------------------

    def set_language(self, source: str, target: str) -> None:
        """切换源语言与目标语言（驱动翻译阶段）。"""
        self.config.translate_source = source
        self.config.translate_target = target
        self.translator.set_source(source)
        self.translator.set_target(target)
        logger.info('set_language: %s -> %s', source, target)

    # ---------------------------------------------------------------
    # 输入输出
    # ---------------------------------------------------------------

    def load_image(self, path: str) -> Page:
        """导入单张图片，返回携带图片与语言信息的 Page。"""
        img = load_image(path)
        page = Page(img=img, file_path=path,
                    source_lang=self.config.translate_source,
                    target_lang=self.config.translate_target)
        return page

    # ---------------------------------------------------------------
    # 主流程：五阶段编排
    # ---------------------------------------------------------------

    def process(self, page: Page,
                stop_callback: Optional[Callable[[], bool]] = None) -> Page:
        """按阶段开关顺序执行五阶段流水线，返回处理后的 Page。

        Args:
            page: 数据容器。
            stop_callback: 可选的可调用对象，每阶段前调用；返回 True 时
                抛 ``StageError`` 中断流水线（用于界面「中止翻译」）。
        """
        # 把语言同步到 Page（供各阶段读取，如 detector 给块打语言）
        page.source_lang = self.config.translate_source
        page.target_lang = self.config.translate_target

        for stage_idx in range(len(STAGE_NAMES)):
            if stop_callback and stop_callback():
                raise InterruptedError(STAGE_NAMES[stage_idx])
            if not self.config.all_stages_disabled() and stage_idx == 0:
                self.detect(page)
            elif stage_idx == 1:
                self.ocr(page)
            elif stage_idx == 2:
                self.translate(page)
            elif stage_idx == 3:
                self.inpaint(page)
            elif stage_idx == 4:
                self.render(page)
        return page

    # ---------------------------------------------------------------
    # 各阶段（供外部按需单独调用；内部编排调用）
    # ---------------------------------------------------------------

    def detect(self, page: Page) -> None:
        if not self.config.stage_enabled(0):
            page.mask = np.zeros(page.img.shape[:2], dtype=np.uint8)
            page.blk_list = []
            self._report(0, 100, 'skip detect')
            return
        try:
            self._report(0, 0, 'detect start')
            mask, blk_list = self.detector.detect(page.img, page)
            page.mask = mask
            page.blk_list = blk_list or []
            self._report(0, 100, f'detect done: {len(page.blk_list)} blocks')
        except Exception as e:  # noqa: BLE001
            raise StageError('detect', 'text detection failed') from e

    def ocr(self, page: Page) -> None:
        if not self.config.stage_enabled(1) or page.blk_list is None or not page.blk_list:
            self._report(1, 100, 'skip ocr')
            return
        try:
            self._report(1, 0, 'ocr start')
            self.ocr_engine.run_ocr(page.img, page.blk_list)
            self._report(1, 100, 'ocr done')
        except Exception as e:  # noqa: BLE001
            raise StageError('ocr', 'OCR failed') from e

    def translate(self, page: Page) -> None:
        if not self.config.stage_enabled(2) or page.blk_list is None or not page.blk_list:
            self._report(2, 100, 'skip translate')
            return
        try:
            self._report(2, 0, 'translate start')
            self.translator.translate_textblk_lst(page.blk_list)
            self._report(2, 100, 'translate done')
        except Exception as e:  # noqa: BLE001
            raise StageError('translate', 'translation failed') from e

    def inpaint(self, page: Page) -> None:
        if not self.config.stage_enabled(3):
            page.inpainted = page.img.copy()
            self._report(3, 100, 'skip inpaint')
            return
        try:
            self._report(3, 0, 'inpaint start')
            page.inpainted = self.inpainter.inpaint(
                page.img, page.mask if page.mask is not None
                else np.zeros(page.img.shape[:2], dtype=np.uint8),
                page.blk_list or [])
            self._report(3, 100, 'inpaint done')
        except Exception as e:  # noqa: BLE001
            raise StageError('inpaint', 'inpainting failed') from e

    def render(self, page: Page) -> None:
        """文字合成（嵌字）：在修复图上绘制译文。"""
        try:
            self._report(4, 0, 'render start')
            if self.renderer is not None:
                page.out_img = self.renderer.render(page)
            else:
                # 渲染器不可用（构建失败或未注入）：回退为复制修复图
                page.out_img = (
                    page.inpainted.copy()
                    if page.inpainted is not None else page.img.copy())
                logger.warning('renderer 不可用，回退为复制修复图')
            self._report(4, 100, 'render done')
        except Exception as e:  # noqa: BLE001
            raise StageError('render', 'text compositing failed') from e

    # ---------------------------------------------------------------
    # 保存中间产物与结果
    # ---------------------------------------------------------------

    def save_results(self, page: Page, out_dir: str,
                     save_result: bool = True, save_mask: bool = True,
                     save_inpainted: bool = True, save_blocks: bool = True) -> dict:
        """保存中间产物与最终结果，返回保存路径字典。

        Args:
            page: 处理后的 Page。
            out_dir: 输出目录。
            save_result: 是否写出最终译文图（_translated.png）。False 时仅
                保存中间产物（蒙版/修复图/文本块 JSON），用于「手动保存」策略。
            save_mask / save_inpainted / save_blocks: 是否保存蒙版/修复图/文本块 JSON。

        Returns:
            dict: {'result', 'mask', 'inpainted', 'blocks'} 各路径。
        """
        os.makedirs(out_dir, exist_ok=True)
        base = os.path.splitext(os.path.basename(page.file_path or 'page'))[0]
        paths = {'result': '', 'mask': '', 'inpainted': '', 'blocks': ''}

        if save_result:
            result_path = os.path.join(out_dir, base + '_translated.png')
            save_image(page.out_img, result_path)
            paths['result'] = result_path

        if save_mask and page.mask is not None:
            mask_path = os.path.join(out_dir, base + '_mask.png')
            save_image(page.mask, mask_path)
            paths['mask'] = mask_path

        if save_inpainted and page.inpainted is not None:
            ip_path = os.path.join(out_dir, base + '_inpainted.png')
            save_image(page.inpainted, ip_path)
            paths['inpainted'] = ip_path

        if save_blocks:
            import json
            blocks_path = os.path.join(out_dir, base + '_blocks.json')
            with open(blocks_path, 'w', encoding='utf-8') as f:
                json.dump(page.blk_list_to_dicts(), f,
                          ensure_ascii=False, indent=2)
            paths['blocks'] = blocks_path

        logger.info('save_results: %s', paths)
        return paths

    # ---------------------------------------------------------------
    # 手动补框（半自动：单块 OCR -> 翻译 -> 局部抹字 -> 全量嵌字）
    # ---------------------------------------------------------------

    def add_block(self, page: Page, xyxy: list,
                  source_lang: Optional[str] = None,
                  blk: Optional[TextBlock] = None) -> TextBlock:
        """手动补框：单块 OCR→翻译→append→局部 inpaint→全量重 render。

        Args:
            page: 数据容器，就地更新 ``blk_list`` / ``inpainted`` / ``out_img``。
            xyxy: 用户框选区域 ``[x1, y1, x2, y2]``，自动裁剪到图像边界。
            source_lang: 该块源语言（默认取 ``page.source_lang``）。
            blk: 已准备好的 ``TextBlock``（如 UI 已完成 OCR/翻译并允许用户
                修正原文/译文）。提供时跳过 OCR/翻译，仅执行 append + 局部
                抹字 + 全量嵌字（对应 UI「应用补框」的剩余步骤）。

        Returns:
            新补的 ``TextBlock``（供 UI 层记录撤销快照）。

        Raises:
            ValueError: ``page.img`` 为空、框选区域裁剪后为空、或
                ``blk`` 已存在于 ``page.blk_list``。
        """
        if page.img is None:
            raise ValueError('add_block: page.img 为空，无法补框')
        h, w = page.img.shape[:2]

        if blk is None:
            # 从框选坐标新建块
            x1, y1, x2, y2 = clamp_xyxy(xyxy, w, h)
            if x2 <= x1 or y2 <= y1:
                raise ValueError(
                    f'add_block: 框选区域为空（裁剪后 [{x1}, {y1}, {x2}, {y2}]）')
            blk = TextBlock(
                xyxy=[x1, y1, x2, y2],
                text=[],
                language=(source_lang or page.source_lang
                          or self.config.translate_source),
                det_model='manual',
            )
            # 单块 OCR（竖排候选逻辑由 OCR 模块自动兼容）
            if self.config.stage_enabled(1):
                try:
                    self.ocr_engine.run_ocr(page.img, [blk])
                except Exception as e:  # noqa: BLE001
                    raise StageError('ocr', 'manual OCR failed') from e
            # 单块翻译
            if self.config.stage_enabled(2):
                try:
                    self.translator.translate_textblk_lst([blk])
                except Exception as e:  # noqa: BLE001
                    raise StageError('translate', 'manual translation failed') from e
        else:
            # 使用 UI 已准备好的块（已含用户修正的 text/translation）
            if any(b is blk for b in page.blk_list):
                raise ValueError('add_block: 该 blk 已在 page.blk_list 中')
            blk.clip(w, h)
            if blk.width <= 0 or blk.height <= 0:
                raise ValueError(f'add_block: 块区域为空 {blk.xyxy}')
            if blk.det_model != 'manual':
                blk.det_model = 'manual'

        # 局部抹字：仅框选区域置 255，以当前抹字底图（无则原图）为基础
        x1, y1, x2, y2 = blk.xyxy
        local_mask = np.zeros(page.img.shape[:2], dtype=np.uint8)
        local_mask[y1:y2, x1:x2] = 255
        base = page.inpainted if page.inpainted is not None else page.img
        if self.config.stage_enabled(3):
            try:
                page.inpainted = self.inpainter.inpaint(base, local_mask, [blk])
            except Exception as e:  # noqa: BLE001
                raise StageError('inpaint', 'manual inpainting failed') from e
        else:
            page.inpainted = base.copy()

        # append 后全量重绘（嵌字自动合并新块）
        page.blk_list.append(blk)
        self.render(page)

        logger.info('add_block: 完成 %s det_model=%s', blk.xyxy, blk.det_model)
        return blk

    # ---------------------------------------------------------------
    # 辅助
    # ---------------------------------------------------------------

    def _report(self, stage_idx: int, percent: float, message: str) -> None:
        if self.on_progress is not None:
            try:
                self.on_progress(stage_idx, percent, message)
            except Exception:  # noqa: BLE001
                logger.warning('on_progress callback raised', exc_info=True)
