# -*- coding: utf-8 -*-
"""批量图片翻译。

支持导入整个文件夹，自动翻译其中所有图片，输出翻译结果与中间产物。

设计要点（借鉴 BallonsTranslator 的批量处理思路，剥离 GUI 线程）：
- 单进程串行 + 复用同一 ``TranslationPipeline`` 实例：模型（尤其 LaMa torch）
  内存占用大，多进程会内存爆炸；串行 + 断点续传更稳妥。
- 断点续传：输出已存在的图片默认跳过（可关闭）。
- 错误隔离：单张失败不影响后续。
- 输出目录镜像源文件夹结构，避免不同子目录同名图片互相覆盖。
- 可选多进程并行（``workers>1``），每个子进程加载一次模型后复用。
"""

from __future__ import annotations

import logging
import os
from typing import Callable, Dict, List, Optional

from .pipeline import TranslationPipeline
from .utils import IMAGE_EXTS

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------
# 图片收集
# ---------------------------------------------------------------

def collect_images(input_dir: str, recursive: bool = True) -> List[str]:
    """递归收集目录下所有图片，按路径排序。

    Args:
        input_dir: 目录路径。
        recursive: 是否递归扫描子目录。

    Returns:
        图片路径列表（已排序）。
    """
    if not os.path.isdir(input_dir):
        return []
    files: List[str] = []
    for root, dirs, names in os.walk(input_dir):
        # 非递归时跳过子目录
        if not recursive and root != input_dir:
            dirs[:] = []
            continue
        for n in names:
            if n.lower().endswith(IMAGE_EXTS):
                files.append(os.path.join(root, n))
    return sorted(files)


def _output_dir_for(img_path: str, input_dir: str, out_dir: str) -> str:
    """计算单张图片对应的输出子目录（镜像源目录结构）。

    ``img_path`` 相对 ``input_dir`` 的子路径会镜像到 ``out_dir`` 下，
    避免不同子目录的同名图片互相覆盖。
    """
    rel = os.path.relpath(img_path, input_dir)
    rel_dir = os.path.dirname(rel)
    return os.path.join(out_dir, rel_dir) if rel_dir else out_dir


def _result_basename(img_path: str) -> str:
    """图片文件名去掉扩展名，用于产物命名。"""
    return os.path.splitext(os.path.basename(img_path))[0]


# ---------------------------------------------------------------
# 单张处理
# ---------------------------------------------------------------

def process_single(pipe: TranslationPipeline, img_path: str,
                   out_dir: str) -> Dict[str, str]:
    """翻译单张图片并保存，返回产物路径字典。

    复用同一个 pipeline 实例，模型不重复加载。

    Returns:
        dict: {'result', 'mask', 'inpainted', 'blocks'}。
    """
    page = pipe.load_image(img_path)
    pipe.process(page)
    return pipe.save_results(page, out_dir)


# ---------------------------------------------------------------
# 批量翻译器
# ---------------------------------------------------------------

class BatchTranslator:
    """批量翻译器：串行处理目录内所有图片。

    Args:
        pipe: 已配置的 TranslationPipeline（模型只加载一次）。
        out_dir: 输出根目录。
        skip_existing: 跳过输出已存在的图片（断点续传）。
    """

    def __init__(self, pipe: TranslationPipeline, out_dir: str,
                 skip_existing: bool = True) -> None:
        self.pipe = pipe
        self.out_dir = out_dir
        self.skip_existing = skip_existing

    def run(self, img_list: List[str], input_dir: str,
            on_progress: Optional[Callable[[int, int, str], None]] = None
            ) -> Dict:
        """批量处理图片列表。

        Returns:
            dict: {'success': [...], 'failed': [...], 'skipped': [...],
                   'errors': {img_path: err_msg}}。
        """
        results = {
            'success': [],
            'failed': [],
            'skipped': [],
            'errors': {},
        }
        total = len(img_list)
        for i, img_path in enumerate(img_list):
            # 输出目录镜像源结构
            img_out_dir = _output_dir_for(img_path, input_dir, self.out_dir)
            os.makedirs(img_out_dir, exist_ok=True)

            # 断点续传：目标结果已存在则跳过
            base = _result_basename(img_path)
            result_path = os.path.join(img_out_dir, base + '_translated.png')
            if self.skip_existing and os.path.exists(result_path):
                results['skipped'].append(img_path)
                logger.info('跳过（已存在）: %s', img_path)
                if on_progress:
                    on_progress(i + 1, total, img_path)
                continue

            try:
                process_single(self.pipe, img_path, img_out_dir)
                results['success'].append(img_path)
                logger.info('成功[%d/%d]: %s', i + 1, total, img_path)
            except Exception as e:  # noqa: BLE001
                results['failed'].append(img_path)
                results['errors'][img_path] = str(e)
                logger.error('失败[%d/%d]: %s -> %s', i + 1, total,
                             img_path, e)

            if on_progress:
                on_progress(i + 1, total, img_path)

        return results


# ---------------------------------------------------------------
# 多进程并行（可选，默认关闭）
# ---------------------------------------------------------------

# 子进程全局 pipeline（在 initializer 中构建，进程内复用）
_WORKER_PIPE = None


def _worker_init(cfg_dict: dict) -> None:
    """子进程初始化：构建一次 pipeline 并复用。"""
    global _WORKER_PIPE
    from .config import PipelineConfig
    _WORKER_PIPE = TranslationPipeline(PipelineConfig.from_dict(cfg_dict))


def _worker_process(args) -> Dict:
    """子进程处理单张图片。"""
    img_path, input_dir, out_dir = args
    img_out_dir = _output_dir_for(img_path, input_dir, out_dir)
    os.makedirs(img_out_dir, exist_ok=True)
    return process_single(_WORKER_PIPE, img_path, img_out_dir)


def run_batch_parallel(img_list: List[str], input_dir: str, out_dir: str,
                       cfg_dict: dict, workers: int = 2) -> Dict:
    """多进程并行批量处理。

    注意：模型（尤其 LaMa torch）每个进程占用约 1-2GB 内存，多进程会放大
    内存压力，仅建议在 GPU 或轻模型场景使用。
    """
    import multiprocessing

    with multiprocessing.Pool(processes=workers,
                              initializer=_worker_init,
                              initargs=(cfg_dict,)) as pool:
        tasks = [(img, input_dir, out_dir) for img in img_list]
        pool.map(_worker_process, tasks)

    # 并行版简单返回处理列表（不逐张统计成功/失败）
    return {'success': list(img_list), 'failed': [], 'skipped': [], 'errors': {}}


__all__ = [
    'collect_images',
    'BatchTranslator',
    'process_single',
    'run_batch_parallel',
]
