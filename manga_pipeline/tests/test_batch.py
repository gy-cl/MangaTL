# -*- coding: utf-8 -*-
"""批量翻译测试。"""
import os

import numpy as np
import pytest
from PIL import Image

from manga_pipeline import PipelineConfig, TranslationPipeline
from manga_pipeline.batch import (
    collect_images,
    BatchTranslator,
    _output_dir_for,
)


def _make_img(path, color=(200, 200, 200), size=(60, 40)):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    arr = np.full((size[1], size[0], 3), color, dtype=np.uint8)
    Image.fromarray(arr).save(path)


@pytest.fixture
def batch_pipe():
    """用 dummy 模块的 pipeline（不依赖真实模型/网络）。"""
    cfg = PipelineConfig(
        textdetector='dummy', ocr='dummy', translator='copy',
        inpainter='dummy',
    )
    return TranslationPipeline(cfg)


class TestCollectImages:
    def test_collect_recursive_sorted(self, tmp_path):
        _make_img(tmp_path / 'b.png')
        _make_img(tmp_path / 'a.png')
        _make_img(tmp_path / 'sub' / 'c.png')
        (tmp_path / 'ignore.txt').write_text('not an image')
        files = collect_images(str(tmp_path), recursive=True)
        assert all(f.endswith('.png') for f in files)
        assert len(files) == 3
        assert os.path.basename(files[0]) == 'a.png'
        assert os.path.basename(files[1]) == 'b.png'

    def test_collect_nonrecursive(self, tmp_path):
        _make_img(tmp_path / 'a.png')
        _make_img(tmp_path / 'sub' / 'b.png')
        files = collect_images(str(tmp_path), recursive=False)
        assert len(files) == 1
        assert os.path.basename(files[0]) == 'a.png'


class TestOutputDir:
    def test_mirror_subdir(self, tmp_path):
        src = tmp_path / 'src' / 'vol1' / 'p1.png'
        _make_img(str(src))
        out_dir = str(tmp_path / 'out')
        got = _output_dir_for(str(src), str(tmp_path / 'src'), out_dir)
        assert got == os.path.join(out_dir, 'vol1')


class TestBatchRun:
    def test_batch_success(self, tmp_path, batch_pipe):
        src = tmp_path / 'src'
        _make_img(src / 'p1.png')
        _make_img(src / 'p2.png')
        out = str(tmp_path / 'out')
        bt = BatchTranslator(batch_pipe, out, skip_existing=True)
        files = collect_images(str(src))
        results = bt.run(files, str(src))
        assert len(results['success']) == 2
        assert results['failed'] == []
        assert os.path.exists(os.path.join(out, 'p1_translated.png'))
        assert os.path.exists(os.path.join(out, 'p2_translated.png'))

    def test_skip_existing(self, tmp_path, batch_pipe):
        src = tmp_path / 'src'
        _make_img(src / 'p1.png')
        out = str(tmp_path / 'out')
        bt = BatchTranslator(batch_pipe, out, skip_existing=True)
        files = collect_images(str(src))
        bt.run(files, str(src))
        assert os.path.exists(os.path.join(out, 'p1_translated.png'))
        # 第二次应跳过
        results = bt.run(files, str(src))
        assert results['success'] == []
        assert len(results['skipped']) == 1

    def test_error_isolation(self, tmp_path, batch_pipe):
        """一张损坏图失败，不影响其他正常图。"""
        src = tmp_path / 'src'
        _make_img(src / 'good.png')
        bad = src / 'bad.png'
        bad.write_bytes(b'not an image content')
        out = str(tmp_path / 'out')
        bt = BatchTranslator(batch_pipe, out, skip_existing=True)
        files = collect_images(str(src))
        assert len(files) == 2
        results = bt.run(files, str(src))
        assert len(results['success']) == 1
        assert len(results['failed']) == 1
        assert 'good' in results['success'][0]
        assert 'bad' in results['failed'][0]
        assert any(os.path.basename(k) == 'bad.png' for k in results['errors'])
        assert os.path.exists(os.path.join(out, 'good_translated.png'))

    def test_on_progress_called(self, tmp_path, batch_pipe):
        src = tmp_path / 'src'
        _make_img(src / 'p1.png')
        _make_img(src / 'p2.png')
        out = str(tmp_path / 'out')
        bt = BatchTranslator(batch_pipe, out, skip_existing=True)
        calls = []
        files = collect_images(str(src))
        bt.run(files, str(src),
               on_progress=lambda c, t, p: calls.append((c, t, p)))
        assert len(calls) == 2
        assert calls[-1][0] == 2
        assert calls[-1][1] == 2
