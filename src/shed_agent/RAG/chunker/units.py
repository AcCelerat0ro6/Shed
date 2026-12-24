"""原子保护区间提取、递归分隔符切分与源码对齐单元构建。

在学术文献分块中，直接按字符数或换行符硬切极易破坏以下高价值语义结构：
- LaTeX 块级公式（``$$...$$``）
- Markdown 围栏代码块与行内代码（```` ```...``` ````、`` `...` ``）
- Markdown 表格行与表头分隔线（防止实验结果对比表被从单元格中间腰斩）
- Markdown 图片与超链接（避免图文引用与文献 URL 断裂）

本模块负责在 Unicode 码点坐标系下识别上述不可分割的保护区间（``Span``），
仅对保护区之间的普通正文按分隔符优先级递归切分，并生成严格携带原文起止偏移的 ``SplitUnit`` 序列。
"""

import re
from bisect import bisect_left
from collections.abc import Iterator, Sequence
from itertools import accumulate
from typing import NamedTuple

from .budget import rune_split_end
from .models import SplitUnit
from .patterns import _SPACE

# 单个切分单元允许保留的绝对字符硬上限，防止异常超长代码块或表格导致单块失控。
ABSOLUTE_MAX_SIZE = 7500


class Span(NamedTuple):
    """半开区间 ``[start, end)``；Python 正则与分块器全链路采用 Unicode 码点偏移。"""

    start: int
    end: int


def protected_spans(text: str) -> list[Span]:
    """扫描文献文本中所有不重叠的保护区间（Unicode 码点坐标）。

    起始位置相同时优先保留更长的区间（如完整表头+分隔线优先于单行表格），
    随后按贪心策略过滤重叠区间，返回按 ``start`` 升序排列的互不重叠区间列表。
    """
    matches = [
        Span(*match.span())
        for pattern in _PROTECTED_PATTERNS
        for match in pattern.finditer(text)
        if match.end() > match.start()
    ]
    for pattern in _TABLE_PATTERNS:
        matches.extend(_table_spans(text, pattern))
    matches.sort(key=lambda span: (span.start, -span.end))
    out: list[Span] = []
    last_end = 0
    for span in matches:
        if span.start >= last_end:
            out.append(span)
            last_end = span.end
    return out


def _utf8_offsets(text: str) -> list[int]:
    """仅供 Go 兼容接口转换坐标，内部切分全程保留 Unicode 码点偏移。"""
    return list(accumulate((len(char.encode("utf-8")) for char in text), initial=0))


def protectedSpans(text: str) -> list[Span]:
    """按 WeKnora 的 UTF-8 字节坐标返回保护区间。"""
    spans = protected_spans(text)
    if not spans or text.isascii():
        return spans
    offsets = _utf8_offsets(text)
    return [Span(offsets[start], offsets[end]) for start, end in spans]


def protectedSpansRune(text: str, spans: Sequence[Span]) -> list[Span]:
    """字节偏移落在字符内部时前进到下一个完整字符边界，越界时停在文末。"""
    if not spans:
        return []
    offsets = _utf8_offsets(text)

    def rune_index(offset: int) -> int:
        return min(len(text), bisect_left(offsets, offset))

    return [Span(rune_index(start), rune_index(end)) for start, end in spans]


def build_units_with_protection(
    text: str,
    protected: list[Span],
    separators: Sequence[str],
    chunk_size: int,
) -> list[SplitUnit]:
    """基于保护区间将原文拆分为携带精确源码坐标的 ``SplitUnit`` 序列。

    保护区间之外的普通正文交由 ``split_by_separators`` 按优先级递归细分；
    保护区间内部作为完整原子单元整体保留，仅在长度超过 ``ABSOLUTE_MAX_SIZE`` 时
    由 ``absolute_pieces`` 执行安全硬切。

    Args:
        text: 文献原文或章节片段。
        protected: 已按 ``start`` 排序且互不重叠的保护区间列表。
        separators: 按优先级从高到低排列的分隔符序列。
        chunk_size: 目标窗口字符大小，控制何时下降至下一级分隔符。

    Returns:
        覆盖全文且与原文偏移严格对齐的 ``SplitUnit`` 列表。
    """
    units: list[SplitUnit] = []

    def append_plain(start: int, end: int) -> None:
        for part in split_by_separators(text[start:end], separators, chunk_size):
            units.append(SplitUnit(part, start, start + len(part)))
            start += len(part)

    pos = 0
    for span in protected:
        if span.start > pos:
            append_plain(pos, span.start)
        protected_text = text[span.start : span.end]
        if len(protected_text) > ABSOLUTE_MAX_SIZE:
            units.extend(absolute_pieces(protected_text, span.start))
        else:
            units.append(SplitUnit(protected_text, span.start, span.end))
        pos = span.end
    if pos < len(text):
        append_plain(pos, len(text))
    return units


def split_by_separators(text: str, separators: Sequence[str], chunk_size: int) -> list[str]:
    """按分隔符优先级递归切分普通正文，保留分隔符本身作为独立片段以维持原文无损。

    仅当切分后的子片段长度仍超过 ``chunk_size`` 且尚有更低优先级分隔符时才继续向下递归。

    Args:
        text: 待切分的普通正文区间。
        separators: 按优先级排列的分隔符列表（如段落空行、换行、句末标点等）。
        chunk_size: 触发进一步细分的字符阈值。

    Returns:
        拼接后与原 ``text`` 完全一致的字符串片段列表。
    """
    if not text or not separators or 0 < len(text) <= chunk_size:
        return [text]
    for i, sep in enumerate(separators):
        if not sep or sep not in text:
            continue
        pieces = [piece for piece in re.split(f"({re.escape(sep)})", text) if piece]
        if len(pieces) <= 1:
            continue
        remaining = separators[i + 1 :]
        out: list[str] = []
        for piece in pieces:
            if chunk_size > 0 and len(piece) > chunk_size and remaining:
                out.extend(split_by_separators(piece, remaining, chunk_size))
            else:
                out.append(piece)
        return out
    return [text]


def absolute_pieces(text: str, start: int) -> Iterator[SplitUnit]:
    """将超出 ``ABSOLUTE_MAX_SIZE`` 的超长文本按绝对硬上限切分为连续 ``SplitUnit``。"""
    offset = 0
    while offset < len(text):
        end = rune_split_end(text, offset, ABSOLUTE_MAX_SIZE, absolute_limit=True)
        yield SplitUnit(text[offset:end], start + offset, start + end)
        offset = end


def units_text(units: list[SplitUnit]) -> str:
    """按顺序拼接一组切分单元的文本内容。"""
    return "".join(unit.text for unit in units)


# 对齐 Go regexp 的 ASCII \w 与 \s 语义；将图片与链接限定在单行且设长度上限，
# 防止 OCR 文本中残留孤立的 '[' 吞噬整段学术正文。
_TABLE_LINE = r"(?:\|[^|\n]*+)+\|[\r\n]++"
_TABLE_PATTERNS = (
    re.compile(_TABLE_LINE + rf"[{_SPACE}]*+(?:\|[{_SPACE}]*:?-{{3,}}:?[{_SPACE}]*)+\|[\r\n]+"),
    re.compile(_TABLE_LINE),
)
_PROTECTED_PATTERNS = (
    re.compile(r"(?s)\$\$.*?\$\$"),
    re.compile(r"!\[[^\]\n]{0,200}\]\([^)\n]{1,500}\)"),
    re.compile(r"\[[^\]\n]{1,200}\]\([^)\n]{1,500}\)"),
    re.compile(r"(?as)```(?:\w+)?[\r\n].*?```"),
    re.compile(r"`[^`\r\n]+`"),
)


def _table_spans(text: str, pattern: re.Pattern[str]) -> Iterator[Span]:
    """以线性扫描提取 Markdown 表格保护区间，规避长串 OCR 竖线引发的回溯退化。

    同一行中若从首个 ``|`` 处匹配失败，则该行后续任何 ``|`` 也必然无法构成完整表行，
    因此直接跳至下一行，同时保留行首前导空格与最左匹配语义一致。
    """
    pos = 0
    while (pipe := text.find("|", pos)) >= 0:
        match = pattern.match(text, pipe)
        if match is None:
            newline = text.find("\n", pipe)
            if newline < 0:
                break
            pos = newline + 1
            continue
        start = pipe
        while start > pos and text[start - 1] == " ":
            start -= 1
        pos = match.end()
        yield Span(start, pos)
