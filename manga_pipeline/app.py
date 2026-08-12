# -*- coding: utf-8 -*-
"""漫画翻译 Gradio 可视界面。

功能：
- 左侧：导入图片/文件夹、源语言、翻译当前张、翻译全部、看原图切换
- 主区：大图显示 + 左右箭头切换 + 页码
- 翻译：后台线程执行，进度浮窗(进度条+中止按钮)；翻译中仅中止键可点
- 输出：结果落盘到输出目录，并显示翻译后图片

启动：python -m manga_pipeline.app
依赖：gradio（pip install gradio）
"""

from __future__ import annotations

import logging
import os
import threading
import time
from typing import List, Optional

from .config import PipelineConfig
from .pipeline import TranslationPipeline, InterruptedError
from .utils import IMAGE_EXTS, load_image

logger = logging.getLogger(__name__)

SOURCE_LANGS = ['日本語', 'English', '한국어']

DEFAULT_STATE = {
    'img_list': [],
    'idx': 0,
    'results': {},            # img_path -> translated 路径
    'show_original': False,
    'src_lang': '日本語',
    'done': True,
    'error': '',
    'current': 0,
}

_stop_event = threading.Event()


def _collect_from_path(path: str, recursive: bool = True) -> List[str]:
    """从文件或文件夹收集图片。"""
    if os.path.isdir(path):
        files = []
        for root, dirs, names in os.walk(path):
            if not recursive and root != path:
                dirs[:] = []
                continue
            for n in names:
                if n.lower().endswith(IMAGE_EXTS):
                    files.append(os.path.join(root, n))
        return sorted(files)
    if os.path.isfile(path) and path.lower().endswith(IMAGE_EXTS):
        return [path]
    return []


def _make_pipeline(src_lang: str) -> TranslationPipeline:
    cfg = PipelineConfig.real(source=src_lang, target='简体中文')
    return TranslationPipeline(cfg)


def _stop_check() -> bool:
    return _stop_event.is_set()


def _translate_one(pipe: TranslationPipeline, img_path: str,
                   out_dir: str) -> str:
    """翻译单张图片，返回翻译后图路径。"""
    page = pipe.load_image(img_path)
    pipe.process(page, stop_callback=_stop_check)
    os.makedirs(out_dir, exist_ok=True)
    paths = pipe.save_results(page, out_dir)
    return paths['result']


def _display_current(st):
    """返回当前应显示的图与页码。"""
    if not st['img_list']:
        return None, '0 / 0'
    img_path = st['img_list'][st['idx']]
    if st.get('show_original'):
        img = load_image(img_path)
    else:
        translated = st.get('results', {}).get(img_path)
        img = load_image(translated) if translated and os.path.exists(
            translated) else load_image(img_path)
    return img, f'{st["idx"] + 1} / {len(st["img_list"])}'


def build_app():
    import gradio as gr

    with gr.Blocks(title='漫画翻译') as demo:
        gr.Markdown('# 🎴 漫画多语言翻译')

        with gr.Row():
            # ---- 左侧控制栏 ----
            with gr.Column(scale=1, min_width=260):
                gr.Markdown('## 控制')
                import_btn = gr.File(label='导入图片/文件夹',
                                     file_count='multiple')
                out_dir = gr.Textbox(label='输出目录', value='output/')
                src_lang = gr.Dropdown(choices=SOURCE_LANGS, value='日本語',
                                       label='源语言')
                translate_cur = gr.Button('翻译当前张', variant='primary')
                translate_all = gr.Button('翻译全部')
                view_orig = gr.Button('看原图')

            # ---- 主显示区 ----
            with gr.Column(scale=3):
                image_display = gr.Image(label='图片', type='numpy', height=620)
                with gr.Row():
                    prev_btn = gr.Button('◀ 上一张')
                    page_info = gr.Textbox(label='', value='0 / 0',
                                           interactive=False, container=False)
                    next_btn = gr.Button('下一张 ▶')
                status = gr.Markdown('就绪')

        # ---- 进度浮窗 ----
        with gr.Accordion('翻译进度', open=False) as progress_box:
            progress_bar = gr.Slider(minimum=0, maximum=100, value=0,
                                     label='进度 %', interactive=False)
            progress_text = gr.Markdown('等待开始…')
            abort_btn = gr.Button('中止翻译', variant='stop')

        state = gr.State(DEFAULT_STATE.copy())

        # ---- 事件绑定 ----
        import_btn.change(_on_import, [import_btn, state],
                          [image_display, page_info, state, status])
        src_lang.change(_on_src_change, [src_lang, state], [state])
        prev_btn.click(_on_prev, [state], [image_display, page_info, state])
        next_btn.click(_on_next, [state], [image_display, page_info, state])
        view_orig.click(_on_view_orig, [state], [image_display, state])
        translate_cur.click(_on_translate_cur, [src_lang, out_dir, state],
                            [image_display, page_info, progress_box,
                             progress_bar, progress_text, state, status])
        translate_all.click(_on_translate_all, [src_lang, out_dir, state],
                            [image_display, page_info, progress_box,
                             progress_bar, progress_text, state, status])
        abort_btn.click(_on_abort, [], [progress_box, progress_text, status])

        return demo


def _on_import(import_btn, state):
    """导入图片/文件夹，重置会话。"""
    st = dict(state or DEFAULT_STATE)
    paths = []
    if isinstance(import_btn, list):
        for f in import_btn:
            paths.extend(_collect_from_path(getattr(f, 'name', str(f))))
    elif import_btn is not None:
        paths = _collect_from_path(getattr(import_btn, 'name', str(import_btn)))

    if not paths:
        return None, '0 / 0', st, '❌ 未导入有效图片'

    st['img_list'] = paths
    st['idx'] = 0
    st['results'] = {}
    st['show_original'] = False
    return (load_image(paths[0]), f'1 / {len(paths)}', st,
            f'✅ 已导入 {len(paths)} 张图片')


def _on_src_change(src_lang, state):
    st = dict(state or DEFAULT_STATE)
    st['src_lang'] = src_lang
    return st


def _on_prev(state):
    st = dict(state or DEFAULT_STATE)
    if not st['img_list']:
        return None, '0 / 0', st
    st['idx'] = (st['idx'] - 1) % len(st['img_list'])
    img, page = _display_current(st)
    return img, page, st


def _on_next(state):
    st = dict(state or DEFAULT_STATE)
    if not st['img_list']:
        return None, '0 / 0', st
    st['idx'] = (st['idx'] + 1) % len(st['img_list'])
    img, page = _display_current(st)
    return img, page, st


def _on_view_orig(state):
    """切换原图/翻译图。"""
    st = dict(state or DEFAULT_STATE)
    if not st['img_list']:
        return None, st
    st['show_original'] = not st['show_original']
    img, _ = _display_current(st)
    return img, st


def _on_abort():
    """点击进度浮窗中的中止按钮。"""
    import gradio as gr
    _stop_event.set()
    return gr.update(open=False), '⛔ 已请求中止…', '⛔ 中止中…'


def _run_worker(st, pipe, img_paths, out_dir):
    """后台线程：翻译 img_paths 列表（可为单张或全部）。"""
    try:
        for i, img_path in enumerate(img_paths):
            if _stop_event.is_set():
                st['error'] = 'interrupted'
                return
            st['current'] = i + 1
            translated = _translate_one(pipe, img_path, out_dir)
            st['results'][img_path] = translated
            st['error'] = ''
    except InterruptedError:
        st['error'] = 'interrupted'
    except Exception as e:  # noqa: BLE001
        st['error'] = str(e)
    finally:
        st['show_original'] = False
        st['done'] = True


def _on_translate_cur(src_lang, out_dir, state):
    """翻译当前张（生成器）。"""
    import gradio as gr
    st = dict(state or DEFAULT_STATE)
    if not st['img_list']:
        yield (None, '0 / 0', gr.update(open=False), 0, '无图片', st,
               '❌ 请先导入图片')
        return

    pipe = _make_pipeline(src_lang)
    _stop_event.clear()
    st['done'] = False
    st['error'] = ''
    img_paths = [st['img_list'][st['idx']]]

    thread = threading.Thread(target=_run_worker,
                              args=(st, pipe, img_paths, out_dir), daemon=True)
    thread.start()

    # 禁用控件 + 打开进度浮窗
    yield (gr.update(interactive=False), gr.update(interactive=False),
           gr.update(open=True), 5, '⏳ 正在翻译当前张…', st, '⏳ 翻译中，请等待')

    while thread.is_alive():
        yield (gr.update(interactive=False), gr.update(interactive=False),
               gr.update(open=True), 10, '⏳ 正在翻译…', st, '⏳ 翻译中，请等待')
        time.sleep(0.3)
    thread.join()

    img, page = _display_current(st)
    if st['error'] == 'interrupted':
        msg = '⛔ 翻译已中止'
    elif st['error']:
        msg = f'❌ 翻译失败: {st["error"]}'
    else:
        msg = '✅ 翻译完成'
    yield (img, page, gr.update(open=False), 100, msg, st, msg)


def _on_translate_all(src_lang, out_dir, state):
    """翻译全部（生成器）。"""
    import gradio as gr
    st = dict(state or DEFAULT_STATE)
    if not st['img_list']:
        yield (None, '0 / 0', gr.update(open=False), 0, '无图片', st,
               '❌ 请先导入图片')
        return

    pipe = _make_pipeline(src_lang)
    _stop_event.clear()
    st['done'] = False
    st['error'] = ''
    total = len(st['img_list'])
    img_paths = list(st['img_list'])

    thread = threading.Thread(target=_run_worker,
                              args=(st, pipe, img_paths, out_dir), daemon=True)
    thread.start()

    yield (gr.update(interactive=False), gr.update(interactive=False),
           gr.update(open=True), 1, f'⏳ 正在翻译… 0/{total}', st,
           '⏳ 翻译中，请等待')

    while thread.is_alive():
        pct = int(st['current'] / total * 100) if total else 0
        yield (gr.update(interactive=False), gr.update(interactive=False),
               gr.update(open=True), max(pct, 1),
               f'⏳ 正在翻译… {st["current"]}/{total}', st, '⏳ 翻译中，请等待')
        time.sleep(0.3)
    thread.join()

    img, page = _display_current(st)
    if st['error'] == 'interrupted':
        msg = f'⛔ 已中止，完成 {len(st["results"])}/{total}'
    elif st['error']:
        msg = f'❌ 翻译出错: {st["error"]}'
    else:
        msg = f'✅ 全部翻译完成（{total} 张）'
    yield (img, page, gr.update(open=False), 100, msg, st, msg)


def main():
    logging.basicConfig(level=logging.INFO,
                        format='%(levelname)s %(name)s: %(message)s')
    demo = build_app()
    demo.queue().launch(server_name='127.0.0.1', server_port=7860,
                        share=False, inbrowser=True)


if __name__ == '__main__':
    main()
