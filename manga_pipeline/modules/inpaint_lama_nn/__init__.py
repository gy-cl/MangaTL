# -*- coding: utf-8 -*-
"""LaMa 修复网络定义（自包含）。

本目录文件复用了 BallonsTranslator ``modules/inpaint/{ffc.py, lama.py}``
中的 LaMa 网络定义（基于开源 LaMa 模型），仅依赖 torch，与 BallonsTranslator
其他模块无耦合。

- ``ffc.py``: FFC 模块（FFC_BN_ACT 等）
- ``lama_net.py``: FFCResNetGenerator / LamaFourier / MPE 等
"""
