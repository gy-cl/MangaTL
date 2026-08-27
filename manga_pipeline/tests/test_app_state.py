# -*- coding: utf-8 -*-
"""阶段2：app 翻译流程「不自动保存 + page_cache + 落盘重建」单元测试。

覆盖：
    1. _translate_one 仅写中间产物（无 _translated.png），Page 入 page_cache
    2. _display_current 译文态：缓存命中 / 磁盘重建 / 回退原图 / 原图视图
    3. _rebuild_page_from_disk：manual 块保留并随全量 render 嵌字；缺文件返回 None
    4. _fresh_state 隔离 DEFAULT_STATE（嵌套容器不被污染）
"""
import os

import numpy as np
import pytest

from manga_pipeline import (
    Page,
    PipelineConfig,
    TranslationPipeline,
)
from manga_pipeline.app import (
    DEFAULT_STATE,
    _display_current,
    _fresh_state,
    _rebuild_page_from_disk,
    _translate_one,
)
from manga_pipeline.utils import load_image, save_image


def _make_img(h=200, w=300):
    """构造一张纯色测试图。"""
    return np.full((h, w, 3), 230, dtype=np.uint8)


def _make_pipe(**cfg_kwargs):
    """dummy 流水线（默认全部阶段开启）。"""
    return TranslationPipeline(PipelineConfig(**cfg_kwargs))


def _save_src(tmp_path, name='src.png'):
    src = tmp_path / name
    save_image(_make_img(), str(src))
    return str(src)


class TestTranslateOne:
    def test_intermediate_only_no_translated(self, tmp_path):
        """仅写中间产物：不生成 _translated.png，Page 入缓存。"""
        src = _save_src(tmp_path)
        out_dir = str(tmp_path / 'out')
        st = _fresh_state(None)
        page = _translate_one(_make_pipe(), src, out_dir, st)

        assert isinstance(page, Page)
        assert page.out_img is not None
        assert not os.path.exists(os.path.join(out_dir, 'src_translated.png'))
        for name in ('src_mask.png', 'src_inpainted.png', 'src_blocks.json'):
            assert os.path.exists(os.path.join(out_dir, name)), name
        assert st['page_cache'][src] is page

    def test_without_state_does_not_crash(self, tmp_path):
        """st 可省略（None），仅返回 Page。"""
        src = _save_src(tmp_path)
        page = _translate_one(_make_pipe(), src, str(tmp_path / 'out'))
        assert page.out_img is not None


class TestDisplayCurrent:
    def test_cache_hit_uses_out_img(self, tmp_path):
        """译文态缓存命中：返回 page.out_img。"""
        src = _save_src(tmp_path)
        st = _fresh_state(None)
        st['img_list'] = [src]
        st['idx'] = 0
        _translate_one(_make_pipe(), src, str(tmp_path / 'out'), st)

        img, label = _display_current(st)
        assert np.array_equal(img, st['page_cache'][src].out_img)
        assert label == '1 / 1'

    def test_rebuild_fallback_from_disk(self, tmp_path):
        """清空缓存后（模拟重启）：从磁盘中间产物重建并显示译文。"""
        src = _save_src(tmp_path)
        out_dir = str(tmp_path / 'out')
        st1 = _fresh_state(None)
        _translate_one(_make_pipe(), src, out_dir, st1)

        st = _fresh_state(None)
        st['img_list'] = [src]
        st['idx'] = 0
        st['out_dir'] = out_dir
        img, _ = _display_current(st)

        assert src in st['page_cache'], '重建后应回写缓存'
        assert np.array_equal(img, st['page_cache'][src].out_img)
        # 已嵌字：结果不同于纯色原图
        assert not np.array_equal(img, _make_img())

    def test_no_cache_no_disk_falls_back_original(self, tmp_path):
        """既无缓存也无中间产物：回退显示原图。"""
        src = _save_src(tmp_path)
        st = _fresh_state(None)
        st['img_list'] = [src]
        st['idx'] = 0
        st['out_dir'] = str(tmp_path / 'no_such_out')
        img, _ = _display_current(st)
        assert np.array_equal(img, load_image(src))

    def test_show_original_view(self, tmp_path):
        """原图视图：始终显示原图。"""
        src = _save_src(tmp_path)
        st = _fresh_state(None)
        st['img_list'] = [src]
        st['idx'] = 0
        _translate_one(_make_pipe(), src, str(tmp_path / 'out'), st)
        st['show_original'] = True
        img, _ = _display_current(st)
        assert np.array_equal(img, load_image(src))


class TestRebuildFromDisk:
    def test_manual_block_preserved(self, tmp_path):
        """落盘重建保留 manual 块（det_model == 'manual'）并一并嵌字。"""
        src = _save_src(tmp_path)
        out_dir = str(tmp_path / 'out')
        st = _fresh_state(None)
        _translate_one(_make_pipe(), src, out_dir, st)

        # 补一个 manual 块并重新落盘中间产物
        page = st['page_cache'][src]
        pipe = _make_pipe()
        pipe.add_block(page, [40, 50, 160, 120])
        pipe.save_results(page, out_dir, save_result=False)

        rebuilt = _rebuild_page_from_disk({'out_dir': out_dir}, src)
        assert rebuilt is not None
        manual = [b for b in rebuilt.blk_list if b.det_model == 'manual']
        assert len(manual) == 1
        assert manual[0].xyxy == [40, 50, 160, 120]
        assert rebuilt.out_img is not None

    def test_missing_files_returns_none(self, tmp_path):
        """中间产物缺失时返回 None。"""
        src = _save_src(tmp_path)
        assert _rebuild_page_from_disk(
            {'out_dir': str(tmp_path / 'empty_out')}, src) is None


class TestFreshState:
    def test_nested_containers_isolated(self):
        """_fresh_state 的嵌套容器独立，不污染 DEFAULT_STATE。"""
        st = _fresh_state(None)
        st['page_cache']['x'] = 'y'
        st['undo_stack']['x'] = []
        st['dirty']['x'] = True
        st['manual_blocks']['x'] = 1
        assert DEFAULT_STATE['page_cache'] == {}
        assert DEFAULT_STATE['undo_stack'] == {}
        assert DEFAULT_STATE['dirty'] == {}
        assert DEFAULT_STATE['manual_blocks'] == {}
