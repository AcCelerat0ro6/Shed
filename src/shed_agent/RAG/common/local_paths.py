"""文献原件托管、图片持久化与检索图片读取共用的本地路径规范化工具。

在 Windows 宿主机上，``Path.resolve()`` 对同一目录或文件可能返回带有 ``\\\\?\\`` 或
``\\\\?\\UNC\\`` 扩展长度前缀的路径，直接调用 ``Path.is_relative_to()`` 执行托管目录
越界防护时会发生误判。本模块提供统一的跨平台路径前缀剥离函数以保障边界校验稳定一致。
"""

import os
from pathlib import Path


def normalized_path(path: Path) -> Path:
    """规范化本地路径表示，在 Windows 平台上剥离 ``\\\\?\\`` 与 ``\\\\?\\UNC\\`` 扩展前缀。"""
    if os.name == "nt":
        raw = str(path)
        if raw.startswith("\\\\?\\UNC\\"):
            return Path("\\\\" + raw[8:])
        if raw.startswith("\\\\?\\"):
            return Path(raw[4:])
    return path
