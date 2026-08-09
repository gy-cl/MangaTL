# 新建一个 verify.py（注意用 UTF-8 保存）
from manga_pipeline import PipelineConfig, TranslationPipeline

pipe = TranslationPipeline(PipelineConfig(translate_source='日本語', translate_target='简体中文'))
page = pipe.load_image('BallonsTranslator/app/manga_test/t0.png')
pipe.process(page)
for blk in page.blk_list:
    print('坐标', blk.xyxy, '语言', blk.language, '原文', blk.text, '译文', blk.translation)
