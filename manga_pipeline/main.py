# -*- coding: utf-8 -*-
"""命令行入口：翻译单张漫画图片或批量翻译文件夹。

用法示例::

    # 单图：日文 -> 简体中文（默认）
    python -m manga_pipeline.main --input page.png --out output/

    # 批量：导入整个文件夹，翻译其中所有图片
    python -m manga_pipeline.main -i ./comic/ -o output/

    # 批量 + 递归子目录 + 断点续传（跳过已存在的输出）
    python -m manga_pipeline.main -i ./comic/ -o output/ --recursive --skip-existing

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
from .batch import BatchTranslator, collect_images

logger = logging.getLogger('manga_pipeline')


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog='manga-pipeline',
        description='漫画多语言智能翻译流水线（检测->OCR->翻译->抹字->嵌字）',
    )
    p.add_argument('-i', '--input', required=True,
                   help='输入：单张图片路径 或 文件夹（文件夹时自动批量翻译）')
    p.add_argument('-o', '--out', default='output/',
                   help='输出目录（默认 output/）')
    p.add_argument('--recursive', action='store_true',
                   help='批量时递归扫描子目录')
    p.add_argument('--skip-existing', action='store_true',
                   help='批量时跳过输出已存在的图片（断点续传）')
    p.add_argument('--workers', type=int, default=1,
                   help='批量并行进程数（默认1串行；多进程内存开销大，慎用）')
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
    p.add_argument('--real', action='store_true',
                   help='使用真实模型配置（CTD+PaddleOCR+Google+LaMa）；需先下载模型')
    p.add_argument('--no-detect', action='store_true', help='关闭文本检测')
    p.add_argument('--no-ocr', action='store_true', help='关闭 OCR')
    p.add_argument('--no-translate', action='store_true', help='关闭翻译')
    p.add_argument('--no-inpaint', action='store_true', help='关闭图像修复')
    p.add_argument('-v', '--verbose', action='store_true', help='打印调试日志')
    return p


def _load_config(args) -> PipelineConfig:
    """根据命令行参数构建 PipelineConfig。

    优先级：--config > --real > 默认(占位)。
    """
    cfg = PipelineConfig()

    if args.config:
        cfg = PipelineConfig.load(args.config)
    elif args.real:
        cfg = PipelineConfig.real(
            source=args.src, target=args.tgt)
        if not cfg.models_ready():
            logger.error(
                '真实模型权重未全部就位。请先运行 `python scripts/'
                'download_models.py --models ppocr ctd lama` 下载。')
            raise FileNotFoundError('真实模型权重缺失')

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
        logger.error('输入文件/目录不存在: %s', args.input)
        return 1

    try:
        cfg = _load_config(args)
    except (OSError, ValueError, json.JSONDecodeError) as e:
        logger.error('加载配置失败: %s', e)
        return 1

    pipe = TranslationPipeline(cfg, on_progress=_make_progress_callback())

    # 批量模式：input 是文件夹
    if os.path.isdir(args.input):
        return _run_batch(pipe, args)

    # 单图模式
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


def _run_batch(pipe: TranslationPipeline, args) -> int:
    """批量翻译文件夹内所有图片。"""
    img_list = collect_images(args.input, recursive=args.recursive)
    if not img_list:
        logger.warning('目录下未找到图片: %s', args.input)
        return 1
    logger.info('批量处理 %d 张图片: %s', len(img_list), args.input)

    # 进度回调：逐图打印进度
    def on_progress(cur, total, path):
        logger.info('  进度 %d/%d: %s', cur, total,
                    os.path.relpath(path, args.input))

    bt = BatchTranslator(pipe, args.out, skip_existing=args.skip_existing)
    results = bt.run(img_list, args.input, on_progress=on_progress)

    n_succ, n_fail = len(results['success']), len(results['failed'])
    n_skip = len(results['skipped'])
    logger.info('批量完成: 成功 %d, 失败 %d, 跳过 %d (共 %d)',
                n_succ, n_fail, n_skip, len(img_list))
    if results['errors']:
        logger.info('失败详情:')
        for img, err in results['errors'].items():
            logger.info('  %s -> %s', os.path.basename(img), err)
    return 0 if n_fail == 0 else 2


if __name__ == '__main__':
    sys.exit(main())
