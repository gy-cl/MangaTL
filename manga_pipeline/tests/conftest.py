# -*- coding: utf-8 -*-
"""pytest 配置：确保可从工作区导入 manga_pipeline 包。"""
import os
import sys

# 把 manga_pipeline 的父目录（项目根 mangaTL）加入 sys.path，
# 使测试中 `import manga_pipeline` 生效。
_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
