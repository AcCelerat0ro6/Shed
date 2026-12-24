"""Markdown 改写偏移维护与跨重写源码块精确重映射模块。

学术文献从解析产出到最终送入分块器期间，Markdown 正文会经历图片地址替换、内联 Base64 落盘、
套图解包及外部清洗等多轮文本改写。本模块提供两套互补机制确保 ``SourceBlock`` 原文定位零漂移：
1. **确定性编辑投影**（``rewrite_markdown`` / ``rewritten_edit_starts`` / ``remap_source_blocks``）：
   对已知有序不重叠的 ``TextEdit`` 序列在单趟线性扫描内同步平移所有块坐标；
2. **跨外部改写重对齐**（``remap_blocks_by_lines``）：
   当正文发生未知格式改写时，剥离 HTML 标签与链接目标并保留数值关键符号（区分 ``1.5``、``15``、
   ``-5`` 与 ``5%``），严格校验完整单元出现频次一致后重新绑定精确区间，主动丢弃含歧义定位。
"""

from __future__ import annotations

import html
import re
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace

from .models import BBox, PDFParseError, SourceBlock


@dataclass(frozen=True, slots=True)
class TextEdit:
    """Markdown 文本中单个半开码点区间的精确替换指令。"""

    start: int
    end: int
    replacement: str


def rewrite_markdown(markdown: str, edits: Sequence[TextEdit]) -> str:
    """按顺序将一组不重叠 ``TextEdit`` 应用到 Markdown 文本，校验每个区间合法不越界。"""
    parts = []
    offset = 0
    for edit in edits:
        if not offset <= edit.start < edit.end <= len(markdown):
            raise PDFParseError("invalid PDF image rewrite range")
        parts.extend((markdown[offset:edit.start], edit.replacement))
        offset = edit.end
    parts.append(markdown[offset:])
    return "".join(parts)


def rewritten_edit_starts(edits: Sequence[TextEdit]) -> tuple[int, ...]:
    """计算一组有序编辑在改写完成后的新 Markdown 中各自替换文本的起始码点偏移。"""
    offsets = []
    delta = 0
    for edit in edits:
        offsets.append(edit.start + delta)
        delta += len(edit.replacement) - (edit.end - edit.start)
    return tuple(offsets)


def remap_source_blocks(blocks: Sequence[SourceBlock], edits: Sequence[TextEdit]) -> tuple[SourceBlock, ...]:
    """在单趟扫描中将有序、互不重叠的 ``SourceBlock`` 投影穿过有序 ``TextEdit`` 序列。

    若某条编辑跨越单个 ``SourceBlock`` 的边界则抛出 ``PDFParseError``，提醒调用方切换至
    ``remap_blocks_by_lines`` 做内容对齐。
    """
    mapped = []
    index, delta = 0, 0
    for block in blocks:
        while index < len(edits) and edits[index].end <= block.start:
            edit = edits[index]
            delta += len(edit.replacement) - (edit.end - edit.start)
            index += 1
        start = block.start + delta
        while index < len(edits) and edits[index].start < block.end:
            edit = edits[index]
            if edit.start < block.start or edit.end > block.end:
                raise PDFParseError("image rewrite crosses a source block boundary")
            delta += len(edit.replacement) - (edit.end - edit.start)
            index += 1
        mapped.append(replace(block, start=start, end=block.end + delta))
    return tuple(mapped)


def remap_blocks_by_lines(
    blocks: Sequence[SourceBlock], old_md: str, new_md: str,
) -> tuple[SourceBlock, ...]:
    """在 Markdown 经历外部文本改写后，基于内容归一化键重新对齐完整 ``SourceBlock``。

    仅保留在新旧文本中出现次数完全一致且非数值截断的确定性匹配，主动丢弃含歧义定位以防虚假高亮。
    """
    if old_md == new_md or not blocks:
        return tuple(blocks)
    units = [
        (_normalize_key(_normalized_markdown(old_md[b.start:b.end])[0]), b.locator)
        for b in blocks if 0 <= b.start < b.end <= len(old_md)
    ]
    counts = Counter(key for key, _ in units if len(key) >= _ALIGN_MIN_RUNES)
    text, starts, ends = _normalized_markdown(new_md)
    encoded = text.encode("utf-8")
    short, long = defaultdict(list), defaultdict(list)
    for key in counts:
        key_bytes = key.encode("utf-8")
        if len(key_bytes) < _ALIGN_INDEX_PREFIX_BYTES:
            short[key[0]].append(key)
        else:
            long[key_bytes[:_ALIGN_INDEX_PREFIX_BYTES]].append(key)
    positions = defaultdict(list)
    byte_at = 0
    for at, first in enumerate(text):
        prefix = encoded[byte_at:byte_at + _ALIGN_INDEX_PREFIX_BYTES]
        for candidates in (short.get(first, ()), long.get(prefix, ())):
            for key in candidates:
                if not text.startswith(key, at):
                    continue
                end = at + len(key)
                if key[0].isdecimal() and at and (text[at - 1].isdecimal() or text[at - 1] in ".,:/+−-"):
                    continue
                if key[-1].isdecimal() and end < len(text) and (text[end].isdecimal() or text[end] in ".,:/%‰"):
                    continue
                positions[key].append(at)
        byte_at += len(first.encode("utf-8"))

    cursor, floor = 0, 0
    result = []
    for key, locator in units:
        hits = positions.get(key, ())
        if len(key) < _ALIGN_MIN_RUNES or len(hits) != counts[key]:
            continue
        index = bisect_left(hits, cursor)
        if index == len(hits):
            continue
        at = hits[index]
        end_key = at + len(key)
        start, end = starts[at], ends[end_key - 1]
        lead = max(floor, new_md.rfind("\n", 0, start) + 1)
        if start - lead <= _MAX_LINE_LEAD and not any(char.isalpha() for char in new_md[lead:start]):
            start = lead
        if end_key == len(text):
            end = len(new_md)
        else:
            next_lead = new_md.rfind("\n", 0, starts[end_key]) + 1
            if next_lead >= end:
                end = next_lead
        result.append(SourceBlock(start=start, end=end, locator=replace(locator, mapping="exact")))
        cursor, floor = end_key, end
    return tuple(result)


def normalize_bbox(box: BBox, display: BBox) -> BBox:
    """将左上原点展示坐标系下的矩形框归一化至 ``[0.0, 1.0]`` 并保留 4 位小数。"""
    x0, y0, x1, y1 = box
    left, top, right, bottom = display
    width, height = right - left, bottom - top

    def clamp(value: float) -> float:
        return round(min(1.0, max(0.0, value)), 4)

    return clamp((x0 - left) / width), clamp((y0 - top) / height), clamp((x1 - left) / width), clamp((y1 - top) / height)


def _normalized_markdown(markdown: str) -> tuple[str, list[int], list[int]]:
    """剥离 HTML 标签与 Markdown 链接目标、解码 HTML5 实体，输出归一化字符序列及原起止偏移表。"""
    keys: list[str] = []
    starts: list[int] = []
    ends: list[int] = []

    def emit(text: str, at: int, start: int, end: int) -> None:
        if char := _match_rune(text, at):
            keys.append(char)
            starts.append(start)
            ends.append(end)

    offset = 0
    position = 0
    while match := _MARKUP.search(markdown, position):
        position = match.end()
        raw = match[0]
        decoded = ""
        if raw == "(":
            end = _link_destination_end(markdown, match.start())
            if end is None:
                continue
            position = end
        elif raw.startswith("&"):
            # Python 的 html.unescape 也会宽松解析未知实体名前缀，需核验是否为标准 HTML5 命名实体。
            if raw[1] != "#" and raw[1:] not in html.entities.html5:
                continue
            decoded = html.unescape(raw)
            if decoded == raw:
                continue
        for idx in range(offset, match.start()):
            emit(markdown, idx, idx, idx + 1)
        if decoded:
            left = markdown[match.start() - 1] if match.start() else " "
            right = markdown[position] if position < len(markdown) else " "
            context = left + decoded + right
            for idx in range(1, len(context) - 1):
                emit(context, idx, match.start(), position)
        offset = position
    for idx in range(offset, len(markdown)):
        emit(markdown, idx, idx, idx + 1)
    return "".join(keys), starts, ends


def _normalize_key(text: str) -> str:
    """对纯文本字符串提取等价的归一化比对键。"""
    return "".join(_match_rune(text, at) for at in range(len(text)))


def _match_rune(text: str, at: int) -> str:
    """将单个字符归一化为对齐比对字符（全角转半角、保留有语义的数值标点、字母统一小写单码点）。"""
    char = text[at].translate(_FULLWIDTH)
    if char in _NUMERIC_PUNCTUATION:
        left, right = at - 1, at + 1
        while left >= 0 and text[left] in " \t":
            left -= 1
        while right < len(text) and text[right] in " \t":
            right += 1
        before = left >= 0 and text[left].isdecimal()
        after = right < len(text) and text[right].isdecimal()
        if (
            (char in ".,:/" and before and after) or (char in "-+−" and after)
            or (char in "%‰" and before) or char in "<>=≤≥≠"
        ):
            return char.replace("−", "-")
    if char.isalpha() or char.isdecimal():
        # 对齐单码点小写折叠语义（即使如 'İ' 等展开多码点字符也仅取首码点）。
        return char.lower()[0]
    return ""


def _link_destination_end(markdown: str, start: int) -> int | None:
    """跳过完整的 Markdown 行内链接目标（支持嵌套括号、转义符、尖括号及可选标题）。"""
    offset = start + 1
    # 限制单次链接扫描码点预算（1 MiB），既兼容超长 data URI 又防范畸形文档退化。
    stop = min(len(markdown), offset + _LINK_TARGET_LIMIT)
    simple = _SIMPLE_LINK_TARGET.match(markdown, offset, stop)
    if simple:
        return simple.end()
    depth = 1
    while offset < stop and markdown[offset] in " \t\r\n":
        if markdown[offset] in "\r\n" and _LINK_BLANK_LINE.match(markdown, offset, stop):
            return None
        offset += 1
    delimited_by = ">" if offset < stop and markdown[offset] == "<" else ""
    offset += bool(delimited_by)
    while offset < stop:
        char = markdown[offset]
        if char in "\r\n" and _LINK_BLANK_LINE.match(markdown, offset, stop):
            return None
        if char == "\\" and offset + 1 < stop and markdown[offset + 1] in "\\()<>\"'":
            offset += 2
            continue
        if delimited_by:
            if char == delimited_by:
                delimited_by = ""
        elif char in "\"'" and depth == 1 and markdown[offset - 1] in " \t\r\n":
            delimited_by = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if not depth:
                return offset + 1
        offset += 1
    return None


# 匹配 HTML 标签、Markdown 链接目标起点与 HTML 实体；保留关键数值符号以区分 1.5 / 15 / -5 / 5%。
_MARKUP = re.compile(
    r"<[A-Za-z/!](?:(?!\n[ \t\r]*\n)[^>]){0,4096}>"
    r"|(?<=\])\("
    # 32 字符实体预算从 '&' 之后起算并包含末尾 ';'。
    r"|&(?:[A-Za-z][A-Za-z0-9]{0,30}|#(?:[0-9]{1,30}|[xX][0-9a-fA-F]{1,29}));"
)
_SIMPLE_LINK_TARGET = re.compile(r"[^\\()<>\"'\r\n]*\)")
_LINK_BLANK_LINE = re.compile(r"(?:\r\n|\r(?!\n)|\n)[ \t]*(?:\r\n|\r(?!\n)|\n)")
_LINK_TARGET_LIMIT = 1 << 20
_NUMERIC_PUNCTUATION = ".,:/+−-%‰<>=≤≥≠"
_FULLWIDTH = {code: code - 0xFEE0 for code in range(0xFF01, 0xFF5F)}
_ALIGN_MIN_RUNES = 2
_ALIGN_INDEX_PREFIX_BYTES = 32
_MAX_LINE_LEAD = 16
