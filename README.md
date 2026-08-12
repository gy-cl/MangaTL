# manga_pipeline —— 漫画多语言智能翻译核心流水线

一个精简、可独立运行（无 GUI）的漫画翻译流水线，借鉴 [BallonsTranslator](https://github.com/dmMaze/BallonsTranslator)
的模块注册 + 基类接口设计，剥离了 GUI、手动编辑、模型切换与训练。

流水线依次执行五步：

```
导入图片 -> 文本检测 -> OCR 识别 -> 机器翻译 -> 图像修复(抹字) -> 文字合成(嵌字) -> 保存
```

内置轻量占位实现，**零重型模型即可端到端运行**；各阶段接口可插拔，
后续接入真实模型（PaddleOCR / LaMa / m2m100 等）无需改动流水线主体。

## 快速开始

### 1. 安装依赖

```bash
# 核心依赖（numpy / Pillow）
pip install -r requirements.txt

# 跑测试需要（可选）
pip install -r requirements-dev.txt
```

### 2. 命令行运行

```bash
# 日文 -> 简体中文（默认），输出到 output/
python -m manga_pipeline.main -i 某页漫画.png

# 指定源/目标语言与输出目录
python -m manga_pipeline.main -i page.png --src English --tgt 简体中文 -o result/

# 跳过某些阶段
python -m manga_pipeline.main -i page.png --no-translate --no-inpaint
```

### 2.2 批量翻译整个文件夹

`-i` 传入文件夹即可自动翻译其中所有图片：

```bash
# 翻译目录下所有图片（非递归）
python -m manga_pipeline.main -i ./comic/ -o output/

# 递归扫描子目录 + 断点续传（跳过已存在的输出，中途失败可续跑）
python -m manga_pipeline.main -i ./comic/ -o output/ --recursive --skip-existing
```

输出会在 `output/` 下**镜像源文件夹结构**，避免不同子目录同名图片覆盖：
```
output/
├── 图片1_translated.png
├── 图片2_translated.png
└── vol1/子目录图片_translated.png
```

批量处理**串行复用同一 pipeline 实例**（模型只加载一次），单张失败不影响后续，
结束时打印成功/失败/跳过统计。可选 `--workers N` 多进程并行（内存开销大，慎用）。

### 2.3 可视化界面（Gradio）

启动图形界面（浏览器操作，支持导入文件夹、左右切换、进度弹窗、中止翻译）：

```bash
pip install gradio          # 界面依赖（首次）
python -m manga_pipeline.app
```

浏览器打开 `http://127.0.0.1:7860`：

- **左侧**：导入图片/文件夹、源语言、翻译当前张/翻译全部、看原图切换
- **主区**：大图 + 左右箭头切换 + 页码
- **翻译**：后台线程执行，进度浮窗显示进度条 + 中止按钮（翻译中仅中止键可点）
- **输出**：翻译结果落盘到 `output/`，界面显示翻译后图片；"看原图"可切回原图

界面默认使用真实模型（`PipelineConfig.real()`）。

### 2.5 真实模型演示（一键 `--real`）

默认占位模块即可跑通链路（译文为复制原文）。已下载全部模型后，**一行命令启用真实模型**：

```bash
# 下载全部真实模型权重
python scripts/download_models.py --models ppocr ctd lama

# 装依赖（torch/onnxruntime/pytorch-lightning/omegaconf 等）
pip install -r requirements-optional.txt
pip install torch --index-url https://download.pytorch.org/whl/cpu

# 真实模型跑单张漫画（CTD检测 + PaddleOCR + Google翻译 + LaMa修复 + 嵌字）
python -m manga_pipeline.main --real -i page.png -o real_out/

# 真实模型批量翻译整个文件夹
python -m manga_pipeline.main --real -i ./comic/ -o real_batch/ --recursive --skip-existing
```

`--real` 会自动检查模型是否就位（`models_ready()`），缺失时给出下载提示。
也可用 `--config manga_pipeline/config.real.json` 指定（同一配置）。

代码方式（等价于 `--real`）：

```python
from manga_pipeline import PipelineConfig, TranslationPipeline

cfg = PipelineConfig.real()   # 真实模型配置（ctd+ppv6_onnx+google+lama）
pipe = TranslationPipeline(cfg)
page = pipe.load_image('page.png')
pipe.process(page)
for blk in page.blk_list:
    print(blk.xyxy, 'OCR:', blk.text, '译文:', blk.translation)
```

### 3. 代码方式调用

```python
from manga_pipeline import PipelineConfig, TranslationPipeline

pipe = TranslationPipeline(
    PipelineConfig(translate_source='日本語', translate_target='简体中文'))
page = pipe.load_image('page.png')
pipe.process(page)                 # 五阶段
pipe.save_results(page, 'output/') # 保存结果 + 蒙版 + 修复图 + 文本块 JSON
```

切换语言：

```python
pipe.set_language('한국어', '简体中文')  # 韩文 -> 简体中文
```

## 关键文件与依赖关系

| 文件 | 职责 | 说明 |
|------|------|------|
| `config.py` | `PipelineConfig`：模块选型 + 语言 + 阶段开关 + 参数字典 | 仿 BallonsTranslator `ModuleConfig`，支持 JSON 存取 |
| `data_models.py` | `TextBlock` / `FontFormat` / `Page` | 轻量数据模型，各阶段间流转 |
| `registry.py` | `Registry`：按名称注册/获取模块类 | 仿 mmcv 精简版 |
| `modules/base.py` | 四个抽象基类 | `TextDetectorBase` / `OCRBase` / `TranslatorBase` / `InpainterBase` |
| `modules/*.py` | 内置 dummy 实现 | `dummy` 检测/OCR/修复、`copy` 翻译，注册进各阶段注册表 |
| `pipeline.py` | `TranslationPipeline` 五阶段编排 | 阶段开关 / 进度回调 / 异常定位 / 中间产物保存 |
| `renderer.py` | PIL 嵌字 | `wrap_text` 换行 + `layout_lines` 对齐 + 绘制译文 |
| `utils.py` | 图片读写 / 裁剪 / 字体加载 | |
| `main.py` | 命令行入口 | 演示端到端运行 |
| `tests/` | pytest 冒烟测试 | 覆盖五阶段、开关、渲染、异常 |

依赖关系：

```
main.py ─► pipeline.py ─► modules/{textdetector,ocr,translator,inpainter}
                  │                ▲
                  └► renderer.py ──┴─► utils.py ─► (numpy/Pillow)
                              data_models.py / config.py / registry.py
```

## 各阶段模块与如何接入真实模型

所有阶段通过「注册表 + 基类」组织。新建一个继承对应基类的子类并注册，
即可替换占位实现，流水线主体无需改动。

### 文本检测（`modules/textdetector.py`）✅ 已接入 `ctd`
内置 **ComicTextDetector(CTD)** ONNX 检测器（DBNet 文本分割），
CPU 可跑、漫画文本/竖排成熟稳定，BallonsTranslator 默认。
```python
cfg = PipelineConfig(textdetector='ctd')  # 真实检测
```
下载模型：
```bash
python scripts/download_models.py --models ctd
```

### OCR（`modules/ocr.py`）✅ 已接入 `ppv6_onnx`
内置 **PaddleOCR v6 ONNX** 识别器（`PaddleOCRV6`），识别专用、多语言强、轻量。
```python
# 1. 装依赖（见 requirements-optional.txt）
pip install onnxruntime pyyaml opencv-python

# 2. 下载模型权重
python scripts/download_models.py --models ppocr

# 3. 切换 config 选型
cfg = PipelineConfig(ocr='ppv6_onnx')
```
模型文件下载到 `manga_pipeline/models/PP-OCRv6_medium_rec_onnx/`。

### 翻译（`modules/translator.py`）✅ 已接入 `google`
内置 **Google 网页翻译器**（`GoogleTranslator`），免费、免 API key、语言覆盖广。
```python
cfg = PipelineConfig(translator='google')
pipe = TranslationPipeline(cfg)   # 自动使用 Google 翻译
```
> 注意：走非官方 translateHtml 接口，偶有失效/限流风险；离线环境不可用。
> 也可自写接入离线 `m2m100` / Sakura（新增 `TranslatorBase` 子类注册即可）。

### 图像修复（`modules/inpainter.py`）✅ 已接入 `lama`
内置 **LaMa** 真实修复器（FFC 生成器），漫画文字抹除质量高，CPU 可跑。
```python
cfg = PipelineConfig(inpainter='lama')  # 真实修复
```
下载模型并装 torch：
```bash
python scripts/download_models.py --models lama
pip install torch --index-url https://download.pytorch.org/whl/cpu  # CPU 版
```

### 嵌字（`renderer.py`）
已内置 `pil` 渲染器，通过 `RENDERERS` 注册表构建。可自定义字体：
```python
cfg = PipelineConfig(font_path='fonts/MyFont.ttf')  # 或放入 manga_pipeline/fonts/
```
将任意 Unicode/CJK 字体放入 `manga_pipeline/fonts/`，会自动使用（避免依赖系统字体差异）。

## 配置

`PipelineConfig` 关键字段：

```python
PipelineConfig(
    textdetector='dummy',   ocr='dummy',
    translator='copy',      inpainter='dummy',  renderer='pil',
    font_path='',                              # 嵌字字体路径
    translate_source='日本語', translate_target='简体中文',
    enable_detect=True, enable_ocr=True,
    enable_translate=True, enable_inpaint=True,
    # 每模块参数字典：textdetector_params / ocr_params / ...
)
```

保存 / 加载配置：

```python
cfg.save('my.json')
cfg2 = PipelineConfig.load('my.json')
```

## 运行测试

```bash
python -m pytest manga_pipeline/tests/ -v
```

## 目录结构

```
manga_pipeline/
├── __init__.py            # 导出公开 API
├── config.py              # PipelineConfig + 语言映射表
├── data_models.py         # TextBlock / FontFormat / Page
├── registry.py            # 模块注册表
├── pipeline.py            # TranslationPipeline 五阶段编排
├── renderer.py            # PIL 嵌字渲染器
├── utils.py               # 图片读写 / 裁剪 / 字体加载
├── main.py                # 命令行入口
├── fonts/                 # 放 CJK 字体（可选）
└── tests/                 # pytest 测试
```

## 后续可扩展方向

- 把占位模块逐个替换为真实模型（见上文「接入真实模型」）
- 支持批量处理多页图片（循环调用 `process` + `save_results`）
- 按气泡 mask 精确嵌字（当前用矩形文本块）
