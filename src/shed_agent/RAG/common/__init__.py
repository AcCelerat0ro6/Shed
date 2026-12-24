"""文献入库与检索模块共用的跨子包底层工具集合。

收口同时服务于文献入库（``ingest``）与多模态检索（``retrieval``）的轻量无状态公共原语：
- ``HTML_IMAGE_SRC``：统一的 HTML ``<img>`` 标签 ``src`` 属性提取正则；
- ``normalized_path``：跨平台（含 Windows 扩展长度前缀）本地存储路径规范化工具。
"""

from .image_markup import HTML_IMAGE_SRC
from .local_paths import normalized_path

__all__ = [
    "HTML_IMAGE_SRC",
    "normalized_path",
]
