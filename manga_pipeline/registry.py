# -*- coding: utf-8 -*-
"""简易模块注册表。

借鉴 BallonsTranslator 的 ``utils/registry.py``（源自 mmcv），
但只保留最核心的「名称 -> 类」注册与查询能力，去掉了懒加载、
``ModuleSpec``、父子注册表等 GUI 相关的复杂机制。

用法::

    MODELS = Registry('models')

    @MODELS.register_module()
    class DummyModel:
        pass

    @MODELS.register_module(name='my-name')
    class NamedModel:
        pass

    MODELS.get('DummyModel')   # -> DummyModel 类
    MODELS.get('my-name')      # -> NamedModel 类
    MODELS.build('DummyModel') # -> DummyModel() 实例
"""

from __future__ import annotations

import inspect
from functools import partial
from typing import Dict, Optional, Type


class Registry:
    """把字符串映射到类的注册表。

    Args:
        name (str): 注册表名称，仅用于描述/调试。
    """

    def __init__(self, name: str) -> None:
        self._name = name
        self._module_dict: Dict[str, type] = dict()

    @property
    def name(self) -> str:
        return self._name

    @property
    def module_dict(self) -> Dict[str, type]:
        return self._module_dict

    def __contains__(self, key: str) -> bool:
        return key in self._module_dict

    def __len__(self) -> int:
        return len(self._module_dict)

    def __repr__(self) -> str:
        return f'Registry(name={self._name}, items={list(self._module_dict)})'

    def get(self, key: str) -> Optional[type]:
        """按名称取回已注册的类；未注册返回 ``None``。"""
        return self._module_dict.get(key)

    def register_module(self, name: Optional[str] = None,
                        force: bool = False, module: Optional[type] = None):
        """注册一个类。

        可作为装饰器使用::

            @REG.register_module()
            class Foo:
                pass

        也可作为普通方法使用::

            REG.register_module(module=Foo, name='bar')
        """
        if not isinstance(name, (str, type(None))):
            raise TypeError(f'name must be str or None, got {type(name)}')

        if module is not None:
            self._register_module(module_class=module, name=name, force=force)
            return module

        # 作为装饰器使用
        def _register(cls):
            self._register_module(module_class=cls, name=name, force=force)
            return cls

        return _register

    def _register_module(self, module_class: type, name: Optional[str],
                         force: bool) -> None:
        if not inspect.isclass(module_class):
            raise TypeError('module must be a class, '
                            f'but got {type(module_class)}')
        reg_name = name if name is not None else module_class.__name__
        if reg_name in self._module_dict and not force:
            raise KeyError(f'{reg_name} is already registered in {self._name}')
        self._module_dict[reg_name] = module_class

    def build(self, key: str, *args, **kwargs):
        """按名称构建类实例，把 ``*args/**kwargs`` 传给构造器。"""
        cls = self.get(key)
        if cls is None:
            raise KeyError(f'Module "{key}" is not registered in {self._name}. '
                           f'Available: {list(self._module_dict)}')
        return cls(*args, **kwargs)
