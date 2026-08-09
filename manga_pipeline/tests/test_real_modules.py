# -*- coding: utf-8 -*-
"""真实模块（Google 翻译 / PaddleOCR / CTD / LaMa）的注册与接口测试。

不依赖真实网络或模型权重：只验证模块注册、实例化与语言映射逻辑，
避免测试受外部服务可用性影响。
"""
import pytest

from manga_pipeline.modules.translator import TRANSLATORS, GoogleTranslator
from manga_pipeline.modules.ocr import OCR, PaddleOCRV6
from manga_pipeline.modules.textdetector import TEXTDETECTORS, ComicTextDetector
from manga_pipeline.modules.inpainter import INPAINTERS, LaMaInpainter
from manga_pipeline.data_models import TextBlock, Page
import numpy as np


class TestRegistration:
    def test_ctd_registered(self):
        assert 'ctd' in TEXTDETECTORS
        assert TEXTDETECTORS.get('ctd') is ComicTextDetector

    def test_lama_registered(self):
        assert 'lama' in INPAINTERS
        assert INPAINTERS.get('lama') is LaMaInpainter

    def test_google_registered(self):
        assert 'google' in TRANSLATORS
        cls = TRANSLATORS.get('google')
        assert cls is GoogleTranslator

    def test_ppocr_registered(self):
        assert 'ppv6_onnx' in OCR
        assert OCR.get('ppv6_onnx') is PaddleOCRV6


class TestGoogleLanguageMap:
    def test_set_language_codes(self):
        tr = GoogleTranslator()
        tr.set_source('日本語')
        tr.set_target('简体中文')
        assert tr.source_code == 'ja'
        assert tr.target_code == 'zh-CN'

    def test_english_pair(self):
        tr = GoogleTranslator()
        tr.set_source('English')
        tr.set_target('简体中文')
        assert tr.source_code == 'en'
        assert tr.target_code == 'zh-CN'

    def test_korean(self):
        tr = GoogleTranslator()
        tr.set_source('한국어')
        assert tr.source_code == 'ko'


class TestGoogleTranslate:
    """用 monkeypatch mock 掉 requests 来验证翻译逻辑（不依赖真实网络）。"""

    @staticmethod
    def _fake_response(text):
        class FakeResp:
            def raise_for_status(self):
                pass

            def json(self):
                return [[text]]
        return FakeResp()

    def test_translate_text(self, monkeypatch):
        monkeypatch.setattr(
            'requests.Session.post',
            lambda *a, **k: self._fake_response('你好世界'))
        tr = GoogleTranslator()
        tr.set_source('English')
        tr.set_target('简体中文')
        blk = TextBlock(text=['hello world'])
        tr.translate_textblk_lst([blk])
        assert blk.translation == '你好世界'

    def test_empty_text_skipped(self, monkeypatch):
        tr = GoogleTranslator()
        blk = TextBlock(text=['   '])
        tr.translate_textblk_lst([blk])
        assert blk.translation == ''

    def test_network_error_returns_empty(self, monkeypatch):
        def _raise(*a, **k):
            raise ConnectionError('network down')
        monkeypatch.setattr('requests.Session.post', _raise)
        tr = GoogleTranslator()
        tr.set_source('English')
        tr.set_target('简体中文')
        blk = TextBlock(text=['hello'])
        tr.translate_textblk_lst([blk])
        assert blk.translation == ''  # 网络失败时保留空译文，不崩溃


class TestPaddleOCRInterface:
    def test_instantiate(self):
        ocr = PaddleOCRV6(device='cpu')
        assert isinstance(ocr, PaddleOCRV6)
        assert ocr.device == 'cpu'

    def test_missing_model_is_tolerant(self):
        """模型未下载时 run_ocr 记录错误并返回，不抛异常（容错设计）。"""
        ocr = PaddleOCRV6(params={'model_dir': '/nonexistent/path'})
        img = __import__('numpy').zeros((20, 20, 3), dtype='uint8')
        blk = TextBlock(xyxy=[0, 0, 10, 10])
        ocr.run_ocr(img, [blk])  # 不应抛异常
        assert blk.text == []


class TestCTDInterface:
    def test_instantiate(self):
        det = ComicTextDetector(device='cpu')
        assert isinstance(det, ComicTextDetector)

    def test_missing_model_is_tolerant(self):
        """模型未下载时 detect 回退空，不抛异常。"""
        det = ComicTextDetector(params={'model_path': '/nonexistent/path'})
        img = np.zeros((100, 100, 3), dtype='uint8')
        page = Page(img=img, source_lang='日本語')
        mask, blk_list = det.detect(img, page)
        assert mask.shape == (100, 100)
        assert blk_list == []


class TestLaMaInterface:
    def test_instantiate(self):
        lama = LaMaInpainter(device='cpu')
        assert isinstance(lama, LaMaInpainter)

    def test_missing_model_is_tolerant(self):
        """模型未下载时 inpaint 回退复制原图，不抛异常。"""
        lama = LaMaInpainter(params={'model_path': '/nonexistent/path'})
        img = np.full((50, 50, 3), 200, dtype='uint8')
        mask = np.zeros((50, 50), dtype='uint8')
        mask[20:30, 20:30] = 255
        out = lama.inpaint(img, mask, [])
        assert out.shape == img.shape
        # 回退应等于原图
        assert np.array_equal(out, img)
