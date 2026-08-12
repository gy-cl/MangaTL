# -*- coding: utf-8 -*-
"""翻译模块：内置「复制原文」占位翻译器与 Google 网页翻译器。

- ``CopyTranslator``：占位，直接把原文作为译文，零依赖跑通流水线。
- ``GoogleTranslator``：真实翻译，走 Google 免费网页接口 ``translateHtml``，
  仅依赖 ``requests``，语言覆盖广、免配置。

语言映射：复用 ``config.LANGMAP_GLOBAL``（语言中文名 -> 引擎代码），
通过 ``lang_code()`` 统一转换；Google 需要覆盖部分代码（如 zh->zh-CN）。

后续接入离线 m2m100 / Sakura 时，新增继承 ``TranslatorBase`` 的子类并注册即可。
"""

from __future__ import annotations

import html
import time
from typing import List

from .base import TranslatorBase
from ..data_models import TextBlock
from ..config import LANGMAP_GLOBAL, lang_code

# Google 语言代码表：中文显示名 -> Google 语言码（覆盖 lang_code 的差异）
_GOOGLE_LANGMAP = {
    'Auto': 'auto',
    '简体中文': 'zh-CN',
    '繁體中文': 'zh-TW',
    '日本語': 'ja',
    'English': 'en',
    '한국어': 'ko',
    'Tiếng Việt': 'vi',
    'Français': 'fr',
    'Deutsch': 'de',
    'Italiano': 'it',
    'Polski': 'pl',
    'Português': 'pt',
    'русский язык': 'ru',
    'Español': 'es',
    'ไทย': 'th',
    'العربية': 'ar',
    'हिन्दी': 'hi',
}


class CopyTranslator(TranslatorBase):
    """占位翻译器：直接复制原文。"""

    def set_source(self, lang: str) -> None:
        self.source_lang = lang
        self.source_code = lang_code(lang)
        self.log(20, 'set_source: %s (%r)', lang, self.source_code)

    def set_target(self, lang: str) -> None:
        self.target_lang = lang
        self.target_code = lang_code(lang)
        self.log(20, 'set_target: %s (%r)', lang, self.target_code)

    def translate_textblk_lst(self, blk_list: list) -> None:
        for blk in blk_list:
            if not isinstance(blk, TextBlock):
                continue
            text = blk.get_text()
            # 空文本块跳过，保留空译文
            if not text.strip():
                blk.translation = ''
                continue
            # 占位：直接复制原文。真实翻译器在此调用翻译引擎。
            blk.translation = text
        self.log(20, 'translate: 完成 %d 个文本块（copy 占位）', len(blk_list))


class GoogleTranslator(TranslatorBase):
    """Google 网页翻译器（免费、免 API key）。

    依赖：``requests``（未安装时翻译阶段会抛 ImportError，日志给出提示）。

    通过非官方 ``translateHtml`` 接口翻译，语言覆盖广、速度快；
    属非官方接口，偶有失效/限流风险，不适用于离线环境。
    """

    # 端点与公共 key（借鉴 BallonsTranslator 的 Google 翻译实现）
    _ENDPOINT = 'https://translate-pa.googleapis.com/v1/translateHtml'
    _API_KEY = 'AIzaSyATBXajvzQLTDHEQbcpq0Ihe0vWDHmO520'

    def __init__(self, params=None, device: str = 'cpu'):
        super().__init__(params, device)
        self._session = None
        self.source_lang = ''
        self.source_code = ''
        self.target_lang = ''
        self.target_code = ''
        # 重试次数（SSL 偶发失败时重试）
        self.retry = int(self.get_param('retry', 3))
        # 是否校验证书（Google 接口 SSL 偶发证书/连接问题，必要时关闭）
        self.verify = bool(self.get_param('verify', True))

    def _ensure_session(self):
        if self._session is None:
            try:
                import requests
            except ImportError as e:
                raise RuntimeError(
                    'GoogleTranslator 需要 requests 库，请先 `pip install requests`'
                ) from e
            self._session = requests.Session()
            self._session.headers.update({
                'X-Goog-API-Key': self._API_KEY,
                'Content-Type': 'application/json+protobuf',
                'User-Agent': (
                    'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                    'AppleWebKit/537.36 (KHTML, like Gecko) '
                    'Chrome/96.0.4664.110 Safari/537.36'
                ),
            })
        return self._session

    def set_source(self, lang: str) -> None:
        self.source_lang = lang
        self.source_code = _GOOGLE_LANGMAP.get(lang, lang_code(lang) or 'auto')
        self.log(20, 'set_source: %s (%s)', lang, self.source_code)

    def set_target(self, lang: str) -> None:
        self.target_lang = lang
        self.target_code = _GOOGLE_LANGMAP.get(lang, lang_code(lang) or 'en')
        self.log(20, 'set_target: %s (%s)', lang, self.target_code)

    def _translate_text(self, text: str) -> str:
        """翻译单个文本串（带重试与 SSL 容错）。

        重试 ``self.retry`` 次；首次失败可换 verify=False 重试
        （部分网络/代理环境下 Google 接口 SSL 证书校验会失败）。
        """
        if not text or not text.strip():
            return ''
        session = self._ensure_session()
        payload = [[[text], self.source_code, self.target_code], 'wt_lib']
        last_err = None
        for attempt in range(max(self.retry, 1)):
            try:
                resp = session.post(self._ENDPOINT, json=payload, timeout=20,
                                    verify=self.verify)
                resp.raise_for_status()
                data = resp.json()
                if not data or not data[0]:
                    return ''
                inner = data[0][0]
                if isinstance(inner, str):
                    return html.unescape(inner)
                if isinstance(inner, list) and inner and isinstance(inner[0], str):
                    return html.unescape(inner[0])
                return ''
            except Exception as e:  # noqa: BLE001
                last_err = e
                # 证书/SSL 问题：若首次且允许，关闭证书校验重试一次
                if attempt == 0 and self.verify:
                    self.verify = False
                    continue
                time.sleep(0.5 * (attempt + 1))
        self.log(30, 'Google 翻译失败(重试%d次): %s', self.retry, last_err)
        return ''

    def translate_textblk_lst(self, blk_list: list) -> None:
        # 批量：一次性收集所有非空文本，逐条请求（Google 接口一次一文本）
        success = 0
        total = 0
        for blk in blk_list:
            if not isinstance(blk, TextBlock):
                continue
            text = blk.get_text()
            if not text.strip():
                blk.translation = ''
                continue
            total += 1
            blk.translation = self._translate_text(text)
            if blk.translation:
                success += 1
        # 明确报告成功/失败数，避免「完成 N 个」误导
        if success == total:
            self.log(20, 'translate: %d/%d 个文本块翻译成功（google）',
                     success, total)
        else:
            self.log(30, 'translate: 仅 %d/%d 个文本块翻译成功（google），'
                     '其余为空；请检查网络或 Google 接口可用性',
                     success, total)


# 注册到注册表
from ..registry import Registry  # noqa: E402

TRANSLATORS: Registry = Registry('translators')
TRANSLATORS.register_module(name='copy')(CopyTranslator)
TRANSLATORS.register_module(name='google')(GoogleTranslator)
