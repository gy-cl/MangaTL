# -*- coding: utf-8 -*-
"""add_block 手动补框 + save_result 参数单元测试。

覆盖方案要求的四类用例：
    1. add_block 局部抹字（框外像素不变）
    2. 撤销恢复（快照语义：恢复 inpainted 副本 + 移除块 + 重 render）
    3. save_result=False 仅存中间产物（不写 _translated.png）
    4. 落盘重建（_blocks.json + _inpainted.png 重建 Page 并 render）
另附：裁剪越界、空区域校验、已准备块（跳过 OCR/翻译）、阶段开关、img 为空。
"""
import json
import os

import numpy as np
import pytest

from manga_pipeline import (
    Page,
    PipelineConfig,
    TranslationPipeline,
    TextBlock,
)
from manga_pipeline.utils import load_image


def _make_img(h=200, w=300):
    """构造一张纯色测试图。"""
    return np.full((h, w, 3), 230, dtype=np.uint8)


def _make_page(**kwargs):
    """构造带测试图的 Page。"""
    kwargs.setdefault('img', _make_img())
    return Page(**kwargs)


def _make_pipe(**cfg_kwargs):
    """构造使用 dummy 模块的流水线（默认全部阶段开启）。"""
    return TranslationPipeline(PipelineConfig(**cfg_kwargs))


class TestAddBlock:
    def test_local_inpaint_outside_unchanged(self):
        """局部抹字：框外像素不变，框内按局部 mask 填充。"""
        # 用带 fill_color 的 dummy 修复器，使 mask 区域肉眼可见地改变
        pipe = TranslationPipeline(PipelineConfig(
            inpainter_params={'fill_color': [0, 0, 255]}))
        page = _make_page()
        pipe.process(page)  # 先产生 inpainted 底图（dummy 默认无填充 -> 复制原图）
        before = page.inpainted.copy()

        x1, y1, x2, y2 = 40, 50, 160, 120
        blk = pipe.add_block(page, [x1, y1, x2, y2])

        # 返回块字段符合「manual」补框语义
        assert blk.det_model == 'manual'
        assert blk.text == ['SAMPLE']        # dummy OCR 占位
        assert blk.translation == 'SAMPLE'   # copy 翻译器复制原文
        assert blk.xyxy == [x1, y1, x2, y2]
        assert page.blk_list[-1] is blk

        # 框内被局部 mask 填充为蓝色
        assert np.all(page.inpainted[y1:y2, x1:x2] == [0, 0, 255])
        # 框外像素与补框前完全一致（局部抹字不触碰框外）
        outside = np.ones(page.img.shape[:2], dtype=bool)
        outside[y1:y2, x1:x2] = False
        assert np.array_equal(page.inpainted[outside], before[outside])
        # 嵌字结果已生成且与修复图不同（绘制了译文）
        assert page.out_img is not None
        assert not np.array_equal(page.out_img, page.inpainted)

    def test_snapshot_undo_restore(self):
        """撤销恢复：恢复 inpainted 快照 + 移除块 + 重 render 回到补框前状态。"""
        pipe = _make_pipe()
        page = _make_page()
        pipe.process(page)
        out_before = page.out_img.copy()
        inpainted_before = page.inpainted.copy()
        n_before = len(page.blk_list)

        blk = pipe.add_block(page, [40, 50, 160, 120])
        assert len(page.blk_list) == n_before + 1
        assert not np.array_equal(page.out_img, out_before)

        # 模拟 UI「撤销」：恢复补框前快照 + 移除该块 + 重 render
        page.inpainted = inpainted_before
        page.blk_list.remove(blk)
        pipe.render(page)

        assert len(page.blk_list) == n_before
        assert np.array_equal(page.inpainted, inpainted_before)
        assert np.array_equal(page.out_img, out_before)

    def test_prepared_blk_skips_ocr_translate(self):
        """传入已准备块：跳过 OCR/翻译，保留用户修正的 text/translation。"""
        pipe = _make_pipe()
        page = _make_page()
        pipe.process(page)
        prepared = TextBlock(
            xyxy=[40, 50, 160, 120],
            text=['用户修正后的原文'],
            translation='用户确认的译文',
            language='日本語',
            det_model='manual',
        )
        blk = pipe.add_block(page, [40, 50, 160, 120], blk=prepared)

        assert blk is prepared
        # 未被 dummy OCR 覆盖、未被 copy 翻译覆盖
        assert blk.text == ['用户修正后的原文']
        assert blk.translation == '用户确认的译文'
        assert page.blk_list[-1] is prepared
        # 译文被绘制进 out_img
        assert page.out_img is not None
        assert not np.array_equal(page.out_img, page.inpainted)

    def test_prepared_blk_duplicate_raises(self):
        """同一 blk 重复 append 应报错，避免重复补框。"""
        pipe = _make_pipe()
        page = _make_page()
        pipe.process(page)
        prepared = TextBlock(xyxy=[40, 50, 160, 120], det_model='manual')
        pipe.add_block(page, [40, 50, 160, 120], blk=prepared)
        with pytest.raises(ValueError):
            pipe.add_block(page, [40, 50, 160, 120], blk=prepared)
        assert len(page.blk_list) == 2

    def test_xyxy_clipped_to_image_bounds(self):
        """越界框选自动裁剪到图像边界。"""
        pipe = _make_pipe()
        page = _make_page()
        pipe.process(page)
        blk = pipe.add_block(page, [-50, -20, 400, 500])
        assert blk.xyxy == [0, 0, 300, 200]
        assert len(page.blk_list) == 2

    def test_empty_region_raises(self):
        """空区域（裁剪后）应报错，且不污染 blk_list。"""
        pipe = _make_pipe()
        page = _make_page()
        pipe.process(page)
        with pytest.raises(ValueError):
            pipe.add_block(page, [100, 100, 100, 100])
        with pytest.raises(ValueError):
            pipe.add_block(page, [-100, -100, -10, -10])
        assert len(page.blk_list) == 1  # 失败不 append

    def test_missing_img_raises(self):
        """page.img 为空时报错。"""
        pipe = _make_pipe()
        page = Page(img=None)
        with pytest.raises(ValueError):
            pipe.add_block(page, [0, 0, 10, 10])

    def test_stage_switches(self):
        """关闭 ocr/translate：text/translation 为空，但块仍 append 并嵌字。"""
        pipe = TranslationPipeline(PipelineConfig(
            enable_ocr=False, enable_translate=False))
        page = _make_page()
        pipe.process(page)
        n = len(page.blk_list)
        blk = pipe.add_block(page, [40, 50, 160, 120])
        assert blk.text == []
        assert blk.translation == ''
        assert blk.det_model == 'manual'
        assert len(page.blk_list) == n + 1
        assert page.out_img is not None


class TestSaveResult:
    def test_save_result_false_skips_translated(self, tmp_path):
        """save_result=False 仅存中间产物，不写 _translated.png。"""
        pipe = _make_pipe()
        page = _make_page(file_path=str(tmp_path / 'src.png'))
        pipe.process(page)
        pipe.add_block(page, [40, 50, 160, 120])

        out_dir = tmp_path / 'out'
        paths = pipe.save_results(page, str(out_dir), save_result=False)
        assert paths['result'] == ''
        assert not os.path.exists(str(out_dir / 'src_translated.png'))
        for key in ('mask', 'inpainted', 'blocks'):
            assert paths[key], f'{key} 路径为空'
            assert os.path.exists(paths[key]), f'文件未生成: {paths[key]}'

    def test_intermediate_then_manual_save(self, tmp_path):
        """先存中间产物，再手动保存补写最终译文图。"""
        pipe = _make_pipe()
        page = _make_page(file_path=str(tmp_path / 'src.png'))
        pipe.process(page)
        pipe.add_block(page, [40, 50, 160, 120])

        out_dir = str(tmp_path / 'out')
        paths1 = pipe.save_results(page, out_dir, save_result=False)
        assert paths1['result'] == ''
        assert not os.path.exists(os.path.join(out_dir, 'src_translated.png'))

        paths2 = pipe.save_results(page, out_dir, save_result=True)
        assert paths2['result']
        assert os.path.exists(paths2['result'])

    def test_default_still_saves_result(self, tmp_path):
        """默认 save_result=True：既有调用行为不回归。"""
        pipe = _make_pipe()
        page = _make_page(file_path=str(tmp_path / 'src.png'))
        pipe.process(page)
        paths = pipe.save_results(page, str(tmp_path / 'out'))
        assert paths['result']
        assert os.path.exists(paths['result'])


class TestDiskRebuild:
    def test_rebuild_from_disk(self, tmp_path):
        """落盘重建：_blocks.json + _inpainted.png 重建 Page 并 render。"""
        pipe = _make_pipe()
        page = _make_page(file_path=str(tmp_path / 'src.png'))
        pipe.process(page)
        pipe.add_block(page, [40, 50, 160, 120])
        out_dir = str(tmp_path / 'out')
        paths = pipe.save_results(page, out_dir, save_result=False)

        # 从磁盘重建
        with open(paths['blocks'], encoding='utf-8') as f:
            dicts = json.load(f)
        blk_list = [TextBlock.from_dict(d) for d in dicts]
        inpainted = load_image(paths['inpainted'])
        rebuilt = Page(
            img=page.img,
            inpainted=inpainted,
            blk_list=blk_list,
            source_lang=page.source_lang,
            target_lang=page.target_lang,
            file_path=page.file_path,
        )

        # manual 块以 det_model == 'manual' 识别
        manual = [b for b in rebuilt.blk_list if b.det_model == 'manual']
        assert len(manual) == 1
        assert manual[0].xyxy == [40, 50, 160, 120]
        assert manual[0].translation == 'SAMPLE'

        # 重建后 render 与内存态 out_img 一致
        pipe.render(rebuilt)
        assert np.array_equal(rebuilt.out_img, page.out_img)
