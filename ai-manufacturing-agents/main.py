"""
ASGI 入口（推荐用此模块启动 Uvicorn）。

将项目根目录固定加入 sys.path，避免在部分环境/工作目录下出现
「Could not import module api.app」。
在导入业务代码前设置 TF/oneDNN 相关环境变量，减少无关日志与兼容问题。
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

# 须在首次 import tensorflow / 部分 ML 库之前设置
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

_ROOT = Path(__file__).resolve().parent
_root_str = str(_ROOT)
if _root_str not in sys.path:
    sys.path.insert(0, _root_str)

from api.app import app  # noqa: E402

__all__ = ["app"]
