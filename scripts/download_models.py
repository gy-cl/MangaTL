# -*- coding: utf-8 -*-
"""模型权重下载脚本。

从 HuggingFace 下载真实模型权重到项目 ``manga_pipeline/models/`` 目录。

用法::

    # 下载全部模型（PaddleOCR + CTD + LaMa）
    python scripts/download_models.py

    # 只下载指定模型
    python scripts/download_models.py --models ppocr ctd lama

下载后的目录结构::

    manga_pipeline/models/
    ├── PP-OCRv6_medium_rec_onnx/    # OCR 识别（本期已接入）
    │   ├── inference.onnx
    │   └── inference.yml
    ├── comictextdetector/           # 文本检测（后续接入）
    │   └── comictextdetector.pt.onnx
    └── lama/                        # 图像修复（后续接入）
        └── lama_large_512px.ckpt
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys

try:
    import requests
except ImportError:
    print('需要 requests 库，请先：pip install requests')
    sys.exit(1)

# 项目根（脚本位于 scripts/ 下）
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_MODELS_DIR = os.path.join(_PROJECT_ROOT, 'manga_pipeline', 'models')

# 各模型定义：url + 相对 models/ 的目标文件 + 可选 sha256
MODELS = {
    'ppocr': [
        {
            'url': 'https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_onnx/'
                   'resolve/main/inference.onnx',
            'file': 'PP-OCRv6_medium_rec_onnx/inference.onnx',
            'sha256': '9c09abf0957f7968c7586464b7397b84ad2387a0497a351af40e9acc71b673ba',
        },
        {
            'url': 'https://huggingface.co/PaddlePaddle/PP-OCRv6_medium_rec_onnx/'
                   'resolve/main/inference.yml',
            'file': 'PP-OCRv6_medium_rec_onnx/inference.yml',
        },
    ],
    'ctd': [
        {
            'url': 'https://huggingface.co/dreMaz/mit_models/'
                   'resolve/main/comictextdetector.pt.onnx',
            'file': 'comictextdetector/comictextdetector.pt.onnx',
            'sha256': '1a86ace74961413cbd650002e7bb4dcec4980ffa21b2f19b86933372071d718f',
        },
    ],
    'lama': [
        {
            'url': 'https://huggingface.co/dreMaz/mit_models/'
                   'resolve/main/lama_large_512px.ckpt',
            'file': 'lama/lama_large_512px.ckpt',
        },
    ],
}

_MB = 1024 * 1024


def _sha256_of(path: str) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: str, expected_sha256: str = '') -> bool:
    """下载单文件，失败返回 False。"""
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    if os.path.exists(dest) and os.path.getsize(dest) > 0:
        if expected_sha256:
            actual = _sha256_of(dest)
            if actual == expected_sha256:
                print(f'  [跳过] 已存在且校验通过: {os.path.relpath(dest, _PROJECT_ROOT)}')
                return True
        else:
            print(f'  [跳过] 已存在: {os.path.relpath(dest, _PROJECT_ROOT)}')
            return True

    print(f'  [下载] {url}')
    try:
        with requests.get(url, stream=True, timeout=60) as r:
            r.raise_for_status()
            total = int(r.headers.get('content-length', 0))
            downloaded = 0
            with open(dest, 'wb') as f:
                for chunk in r.iter_content(chunk_size=1 << 20):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)
                        if total:
                            pct = downloaded / total * 100
                            print(f'\r  {pct:5.1f}%  {downloaded // _MB}/{total // _MB} MB',
                                  end='', flush=True)
        print()
    except Exception as e:  # noqa: BLE001
        print(f'  下载失败: {e}')
        # 删除不完整文件
        if os.path.exists(dest):
            os.remove(dest)
        return False

    if expected_sha256:
        actual = _sha256_of(dest)
        if actual != expected_sha256:
            print(f'  [警告] sha256 不匹配: 期望 {expected_sha256}, 实际 {actual}')
    return True


def main(argv: list = None) -> int:
    parser = argparse.ArgumentParser(description='下载漫画翻译流水线模型权重')
    parser.add_argument('--models', nargs='+',
                        default=['ppocr'],
                        choices=list(MODELS),
                        help='要下载的模型（默认仅 ppocr）。全部：ppocr ctd lama')
    parser.add_argument('--dir', default=_MODELS_DIR,
                        help=f'模型根目录（默认 {_MODELS_DIR}）')
    args = parser.parse_args(argv)

    print(f'模型目录: {args.dir}\n')
    success = True
    for name in args.models:
        print(f'== {name} ==')
        for item in MODELS[name]:
            dest = os.path.join(args.dir, item['file'])
            ok = _download(item['url'], dest, item.get('sha256', ''))
            success = success and ok
        print()

    if success:
        print('全部下载完成。')
    else:
        print('部分下载失败，请检查网络后重试。')
    return 0 if success else 1


if __name__ == '__main__':
    sys.exit(main())
