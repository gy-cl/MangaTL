# -*- coding: utf-8 -*-
"""TranslationPipeline 端到端冒烟测试（使用 dummy 模块）。"""
import numpy as np
import pytest

from manga_pipeline import (
    PipelineConfig,
    TranslationPipeline,
    Page,
    StageError,
    STAGE_NAMES,
)


def _make_img(h=200, w=300):
    """构造一张纯色测试图。"""
    img = np.full((h, w, 3), 230, dtype=np.uint8)
    return img


def _make_page(**kwargs):
    """构造带测试图的 Page。"""
    kwargs.setdefault('img', _make_img())
    return Page(**kwargs)


class TestEndToEnd:
    def test_full_pipeline(self):
        """默认全部开关：端到端五阶段跑通。"""
        cfg = PipelineConfig(translate_source='English',
                             translate_target='简体中文')
        progress = []
        pipe = TranslationPipeline(cfg,
                                   on_progress=lambda s, p, m: progress.append(s))
        page = _make_page(source_lang='English', target_lang='简体中文')
        pipe.process(page)

        assert page.mask is not None and page.mask.shape == page.img.shape[:2]
        assert len(page.blk_list) == 1
        blk = page.blk_list[0]
        assert blk.language == 'English'
        assert blk.text == ['SAMPLE']       # dummy OCR 占位
        assert blk.translation == 'SAMPLE'  # copy 翻译器复制原文
        assert page.inpainted is not None
        assert page.out_img is not None
        # 嵌字后 out_img 应不同于修复图（绘制了文字）
        assert not np.array_equal(page.out_img, page.inpainted)
        # 进度回调覆盖全部 5 个阶段
        assert set(progress) == set(range(5))

    def test_stage_switches(self):
        """关闭 ocr/translate 后 text/translation 保持为空。"""
        cfg = PipelineConfig(enable_ocr=False, enable_translate=False)
        pipe = TranslationPipeline(cfg)
        page = _make_page()
        pipe.process(page)
        assert page.blk_list[0].text == []
        assert page.blk_list[0].translation == ''

    def test_all_stages_disabled(self):
        """全部阶段关闭：detect 跳过、render 复制修复图。"""
        cfg = PipelineConfig(enable_detect=False, enable_ocr=False,
                             enable_translate=False, enable_inpaint=False)
        pipe = TranslationPipeline(cfg)
        page = _make_page()
        pipe.process(page)
        assert page.blk_list == []
        assert page.out_img is not None

    def test_language_switch(self):
        """set_language 切换源/目标语言并驱动翻译。"""
        pipe = TranslationPipeline()
        pipe.set_language('日本語', 'English')
        assert pipe.config.translate_source == '日本語'
        assert pipe.config.translate_target == 'English'
        page = _make_page()
        pipe.process(page)
        assert page.blk_list[0].language == '日本語'


class TestSaveResults:
    def test_save_all(self, tmp_path):
        """保存最终图 + 蒙版 + 修复图 + 文本块 JSON。"""
        pipe = TranslationPipeline()
        page = _make_page(file_path=str(tmp_path / 'src.png'))
        pipe.process(page)
        paths = pipe.save_results(page, str(tmp_path / 'out'))
        assert paths['result'] and paths['result'].endswith('src_translated.png')
        for v in paths.values():
            assert v, '所有产物路径非空'
        import os
        for v in paths.values():
            assert os.path.exists(v), f'文件未生成: {v}'
        import json
        with open(paths['blocks'], encoding='utf-8') as f:
            blocks = json.load(f)
        assert len(blocks) == 1


class TestErrors:
    def test_invalid_detector_name(self):
        """未注册的模块名应抛出 KeyError。"""
        cfg = PipelineConfig(textdetector='not_exists')
        with pytest.raises(KeyError):
            TranslationPipeline(cfg)

    def test_render_without_base(self):
        """render 需要底图，无 img/inpainted 时报带阶段名的错误。"""
        pipe = TranslationPipeline()
        page = Page(img=None, inpainted=None)
        with pytest.raises(StageError) as exc_info:
            pipe.render(page)
        assert exc_info.value.stage == 'render'
