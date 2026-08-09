# -*- coding: utf-8 -*-
"""命令行入口：演示 manga_pipeline 端到端翻译一张漫画图片。

用法示例::

    # 日文 -> 简体中文（默认）
    python -m manga_pipeline.main --input page.png --out output/

    # 指定源/目标语言
    python -m manga_pipeline.main -i page.png --src 日本語 --tgt 简体中文 -o output/

    # 只跑前四阶段、跳过嵌字（嵌字由 render 阶段负责）
    python -m manga_pipeline.main -i page.png --no-render  # (预留，未实现则忽略)

    # 从 JSON 配置文件加载（覆盖默认）
    python -m manga_pipeline.main -i page.png --config my.json

退出码：0 成功；1 输入/配置错误；2 流水线执行失败。
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys

from .config import PipelineConfig, DEFAULT_SUPPORTED_SRC, DEFAULT_SUPPORTED_TGT
from .pipeline import TranslationPipeline, StageError

logger = logging.getLogger('manga_pipeline')


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog='manga-pipeline',
        description='漫画多语言智能翻译流水线（检测->OCR->翻译->抹字->嵌字）',
    )
    p.add_argument('-i', '--input', required=True,
                   help='输入漫画图片路径（支持 png/jpg/bmp/webp 等）')
    p.add_argument('-o', '--out', default='output/',
                   help='输出目录（默认 output/）')
    p.add_argument('--src', default='日本語',
                   choices=DEFAULT_SUPPORTED_SRC,
                   help='源语言（默认 日本語）')
    p.add_argument('--tgt', default='简体中文',
                   choices=DEFAULT_SUPPORTED_TGT,
                   help='目标语言（默认 简体中文）')
    p.add_argument('--font', default='',
                   help='嵌字字体文件路径（缺省自动查找系统/包内字体）')
    p.add_argument('--config', default='',
                   help='PipelineConfig JSON 配置文件（覆盖默认配置）')
    p.add_argument('--no-detect', action='store_true', help='关闭文本检测')
    p.add_argument('--no-ocr', action='store_true', help='关闭 OCR')
    p.add_argument('--no-translate', action='store_true', help='关闭翻译')
    p.add_argument('--no-inpaint', action='store_true', help='关闭图像修复')
    p.add_argument('-v', '--verbose', action='store_true', help='打印调试日志')
    return p


def _load_config(args) -> PipelineConfig:
    """根据命令行参数构建 PipelineConfig。"""
    cfg = PipelineConfig()

    if args.config:
        cfg = PipelineConfig.load(args.config)

    # 命令行覆盖（仅在显式提供时覆盖 config 文件）
    cfg.translate_source = args.src
    cfg.translate_target = args.tgt
    if args.font:
        cfg.font_path = args.font

    if args.no_detect:
        cfg.enable_detect = False
    if args.no_ocr:
        cfg.enable_ocr = False
    if args.no_translate:
        cfg.enable_translate = False
    if args.no_inpaint:
        cfg.enable_inpaint = False

    return cfg


def _make_progress_callback():
    """返回一个把进度打到 stderr 的回调。"""
    last_stage = [None]
    stage_names = ('检测', 'OCR', '翻译', '抹字', '嵌字')

    def cb(stage_idx: int, percent: float, message: str) -> None:
        if last_stage[0] != stage_idx:
            last_stage[0] = stage_idx
            print(f'\n== 阶段 {stage_idx + 1}/{len(stage_names)}: '
                  f'{stage_names[stage_idx]} ==', file=sys.stderr)
        if percent == 100:
            print(f'   {message}', file=sys.stderr)
    return cb


def main(argv: list = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format='%(levelname)s %(name)s: %(message)s',
    )

    if not os.path.exists(args.input):
        logger.error('输入文件不存在: %s', args.input)
        return 1

    try:
        cfg = _load_config(args)
    except (OSError, ValueError, json.JSONDecodeError) as e:
        logger.error('加载配置失败: %s', e)
        return 1

    pipe = TranslationPipeline(cfg, on_progress=_make_progress_callback())

    try:
        page = pipe.load_image(args.input)
        logger.info('导入图片: %s (%s)', args.input, page.shape)
        pipe.process(page)
    except StageError as e:
        logger.error('流水线在阶段 %r 失败: %s', e.stage, e)
        return 2
    except Exception as e:  # noqa: BLE001
        logger.error('流水线执行异常: %s', e)
        return 2

    paths = pipe.save_results(page, args.out)
    logger.info('处理完成。输出:')
    for key, path in paths.items():
        if path:
            logger.info('  %-9s -> %s', key, path)
    return 0


if __name__ == '__main__':
    sys.exit(main())
