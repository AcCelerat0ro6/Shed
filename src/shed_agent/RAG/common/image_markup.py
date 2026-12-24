"""文献入库与多模态检索共用的 HTML 图片引用正则定义。

在文献解析（内联/相对 HTML 图片重写）与检索证据组装（图表证据提取）两端复用同一条
``<img>`` 标签 ``src`` 属性匹配规则，采用 ASCII 空白与词边界语义以保持跨平台一致性。
"""

import re

# 匹配 HTML <img> 标签中的 src 属性值（捕获命名分组 src，兼容单双引号与大小写）。
HTML_IMAGE_SRC = re.compile(r"""<img\b[^>]*?\ssrc\s*=\s*['"](?P<src>[^'"]+)['"][^>]*>""", re.I | re.ASCII)
