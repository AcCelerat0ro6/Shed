"""VLM OCR 输出规范化、无字识别与幻觉循环质检模块。

用于把关学术图表与扫描页的视觉转录质量，在子块落库与写入 ES 之前精准区分“合法的纯图无字
声明”与“不可入库的空白、纯噪声符号或 VLM 重复生成循环”：
1. **格式清洗**（``normalize_ocr_text``）：剥离外层代码围栏，在保护 Markdown 代码示例的前提下
   清理模型多余的 HTML 文档包装，将规整 HTML 表格转为 GFM（合并单元格等复杂表去样式分行保留）；
2. **严格质检**（``validate_ocr_text`` / ``sanitize_ocr_text``）：识别中英文常见无字回复并归一
   为空串，对空输出、无字母数字/数学符号输出及高占比周期重复输出抛出 ``OCRValidationError``；
3. **周期循环检测**（``has_ocr_repetition``）：扫描周期 1..64、连续重复至少 32 次且跨度至少
   512 字符的片段并集，当重复覆盖率达到 80% 时判定为 VLM 退化循环并拒绝入库。
"""

from __future__ import annotations

import re
import unicodedata
from html.parser import HTMLParser


# ---------------------------------------------------------------------------
# 1. 校验异常与核心公开质检入口
# ---------------------------------------------------------------------------
class OCRValidationError(ValueError):
    """OCR 输出未通过质检（携带机器可读拒绝原因 ``reason``）。"""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(f"invalid OCR output: {reason}")


def validate_ocr_text(raw: str) -> str:
    """规范化并严格校验 VLM OCR 原始输出。

    - 命中已知“无文字”回复时返回空串 ``""``（视为合法的无字图表）；
    - 若清洗后为空、缺少任何可读字母/数字/非分隔类 Unicode 符号或命中重复循环，抛出 ``OCRValidationError``。
    """
    text = normalize_ocr_text(raw)
    if _known_empty(text):
        return ""
    if not text:
        raise OCRValidationError("empty_content")
    if not any(ch.isalnum() or (ch not in "|~`" and unicodedata.category(ch).startswith("S")) for ch in text):
        raise OCRValidationError("no_readable_content")
    if has_ocr_repetition(text):
        raise OCRValidationError("repetitive_content")
    return text


def sanitize_ocr_text(raw: str) -> str:
    """容错版 OCR 清洗入口：面向无需区分“无字”与“非法输出”的调用方，质检失败统一返回空串。"""
    try:
        return validate_ocr_text(raw)
    except OCRValidationError:
        return ""


def normalize_ocr_text(raw: str) -> str:
    """剥离外层 Markdown 代码围栏、规范化 HTML 包装与表格，并折叠连续多余空行。"""
    text = raw.strip()
    if match := _FENCE.fullmatch(text):
        text = match[1].strip()
    if _TAG.search(text):
        text = _normalize_markup(text)
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def has_ocr_repetition(text: str) -> bool:
    """检测 VLM OCR 退化循环：统计周期 1..64、至少重复 32 次且跨度 >= 512 的片段并集，覆盖率 >= 80% 判为循环。"""
    chars = " ".join(text.split())
    size = len(chars)
    if size < 512:
        return False
    covered = bytearray(size)
    for period in range(1, min(64, size // 32) + 1):
        start = 0
        threshold = max(512, period * 32)
        for end in range(period, size):
            if chars[end] == chars[end - period]:
                continue
            if end - start >= threshold:
                covered[start:end] = b"\x01" * (end - start)
            start = end + 1 - period
        if size - start >= threshold:
            covered[start:] = b"\x01" * (size - start)
    return covered.count(1) * 5 >= size * 4


# ---------------------------------------------------------------------------
# 2. 内部 HTML 包装清理与表格规范化解析器
# ---------------------------------------------------------------------------
def _known_empty(text: str) -> bool:
    """判断文本是否属于提示词约定的标准无文字回复。"""
    return text.strip().lower().rstrip(".!?。！？") in _EMPTY


def _normalize_markup(text: str) -> str:
    """按 HTML 标签占比与文档头特征决定是否将正文转为 Markdown，同时独立转换非代码块内的 HTML 表格。"""
    plain = _TAG.sub("", text).strip()
    if _known_empty(plain):
        return plain
    if len(plain.encode()) < 10:
        return ""
    tag_size = sum(len(tag[0].encode()) for tag in _TAG.finditer(text))
    document = _DOCUMENT.match(text) or tag_size > 0.3 * len(text.encode())
    convert = _markdown if document else str
    parts, start = [], 0
    for match in _BLOCK.finditer(text):
        parts.append(convert(text[start:match.start()]))
        parts.append(match[0] if match["code"] else "\n\n" + _table(match[0]) + "\n\n")
        start = match.end()
    parts.append(convert(text[start:]))
    return "".join(parts)


def _table(block: str) -> str:
    """将简单等宽 HTML 表格转为 GFM；含合并单元格或嵌套列表/子表时去布局属性并按行降级保留。"""
    # 合并单元格及复杂嵌套无法用 GFM 无损表示。去掉样式并逐行保留原结构。
    def fallback() -> str:
        clean = _TAG.sub(lambda tag: _LAYOUT.sub("", tag[0]), block)
        return re.sub(r"(?<!\n)(?=<tr\b)", "\n", clean, flags=re.I)

    if _SPANS.search(block) or re.search(r"<(?:br|ul|ol|table)\b", block[6:], re.I):
        return fallback()
    rows = []
    for row in re.findall(r"<tr\b[^>]*>(.*?)</tr>", block, re.I | re.S):
        cells = re.findall(r"<t[dh]\b[^>]*>(.*?)</t[dh]>", row, re.I | re.S)
        if not cells or (rows and len(cells) != len(rows[0])):
            return fallback()
        rows.append([" ".join(_markdown(cell).split()).replace("|", r"\|") for cell in cells])
    if not rows:
        return fallback()
    lines = ["| " + " | ".join(row) + " |" for row in rows]
    lines.insert(1, "|" + "---|" * len(rows[0]))
    return "\n".join(lines)


def _markdown(fragment: str) -> str:
    """使用 ``_OCRMarkup`` 将 HTML 片段转为保留标题、列表与强调标记的 Markdown 文本。"""
    parser = _OCRMarkup()
    try:
        parser.feed(fragment)
        parser.close()
    except (AssertionError, ValueError):
        return fragment
    return "".join(parser.parts)


class _OCRMarkup(HTMLParser):
    """清理视觉模型在转录正文外附加的 HTML 包装标签，保留标题层级、段落、列表项与强调语法。"""

    _MARKS = {"b": "**", "strong": "**", "em": "*", "i": "*", "code": "`"}
    _BLOCKS = {"p", "div", "section", "article", "ul", "ol", "blockquote", "pre"}
    _HEADINGS = {"h1", "h2", "h3", "h4", "h5", "h6"}

    def __init__(self) -> None:
        super().__init__()
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self._HEADINGS:
            self.parts.append("\n\n" + "#" * int(tag[1]) + " ")
        elif tag in self._BLOCKS:
            self.parts.append("\n\n")
        elif tag == "br":
            self.parts.append("\n")
        elif tag == "li":
            self.parts.append("\n- ")
        elif tag in self._MARKS:
            self.parts.append(self._MARKS[tag])

    def handle_endtag(self, tag: str) -> None:
        if tag in self._BLOCKS or tag in self._HEADINGS:
            self.parts.append("\n\n")
        elif tag in self._MARKS:
            self.parts.append(self._MARKS[tag])

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


# ---------------------------------------------------------------------------
# 3. 内部正则与无字回复白名单常量
# ---------------------------------------------------------------------------
_EMPTY = frozenset({
    "无文字内容", "无法识别", "no text", "no text content", "no content", "empty",
    "图片中没有文字", "图片中没有可识别的文字",
})
_TAG = re.compile(r"<[^>]+>")
_DOCUMENT = re.compile(r"^\s*(?:<!DOCTYPE|<html|<body|<div|<p[\s>]|<table|<h[1-6][\s>])", re.I)
_FENCE = re.compile(r"^\s*```[a-zA-Z]*\s*\n(.*?)\n\s*```\s*$", re.S)
# 只处理模型答复中的表格。保留 Markdown 代码示例，避免改写示例里的标签。
_BLOCK = re.compile(r"(?P<code>(?:```|~~~)[^\n]*\n.*?(?:```|~~~))|<table\b[^>]*>.*?</table>", re.I | re.S)
_SPANS = re.compile(r"""\b(?:row|col)span\s*=\s*["']?(?:[2-9]|\d{2,})""", re.I)
_LAYOUT = re.compile(
    r"""\s+(?:style|class|align|valign|width|height|bgcolor)\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)""", re.I,
)
