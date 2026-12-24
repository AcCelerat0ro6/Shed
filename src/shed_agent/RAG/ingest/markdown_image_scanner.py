"""Markdown 图片语法扫描器、目标路径拆解与套图链接解包模块。

在文献入库的图片解析与 MinerU ZIP 引用重写阶段，Markdown 图片目标常包含平衡括号
（如 ``fig(1).png``）、尖括号包裹含空格路径（``<images/fig 1.png>``）、可选引号/括号标题后缀，
以及被外层超链接包裹的套图写法（``[![alt](img)](href)``）。本模块在 Unicode 码点坐标系下
提供精确的语法级扫描、目标路径拆分、链接解包与图片剥离工具。
"""

from __future__ import annotations

import re
from collections.abc import Container, Iterator
from typing import NamedTuple

from ..common.image_markup import HTML_IMAGE_SRC as HTML_IMAGE_SRC
from .inline_images import _escaped, without_code_literals
from .source_remap import TextEdit, rewrite_markdown


class MarkdownImageTarget(NamedTuple):
    """单条 Markdown 图片标记及其括号内原始目标区间的 Unicode 码点起止偏移。"""

    image_start: int
    target_start: int
    target_end: int


def scan_markdown_image_targets(markdown: str) -> Iterator[MarkdownImageTarget]:
    """扫描 Markdown 文本中所有合法闭合的 ``![alt](...)`` 图片目标区间。

    自动跳过反斜杠转义的 ``\\![`` 与 ``\\](``，并正确支持目标路径内部的平衡括号与标题引号。
    """
    pos = 0
    while (image := markdown.find("![", pos)) >= 0:
        pos = image + 2
        if _escaped(markdown, image):
            continue
        alt_end = markdown.find("](", pos)
        while alt_end >= 0 and _escaped(markdown, alt_end):
            alt_end = markdown.find("](", alt_end + 2)
        if alt_end < 0:
            return
        pos = alt_end + 2
        end = _target_end(markdown, pos)
        if end is not None:
            yield MarkdownImageTarget(image, pos, end)
            pos = end + 1


def split_markdown_image_target(raw: str, refs: Container[str] | None = None) -> tuple[str, int, int] | None:
    """从图片括号内的原始目标字符串中剥离空白、尖括号与可选标题，提取真实路径及其局部偏移。

    当提供 ``refs`` 已知附件集合时，优先精确匹配完整路径（兼容含空格或引号的原始文件名），
    再按 Markdown 尖括号与标题语法拆解；``refs`` 为 ``None`` 时仅执行纯语法分析。

    Returns:
        三元组 ``(图片路径, 路径局部起点, 路径局部终点)``；语法非法或不在 ``refs`` 中时返回 ``None``。
    """
    start = len(raw) - len(raw.lstrip(_SPACE))
    end = len(raw.rstrip(_SPACE))
    if start >= end:
        return None
    trimmed = raw[start:end]
    if refs is not None and trimmed in refs:
        return trimmed, start, end
    if raw[start] == "<":
        close = raw.find(">", start + 1, end)
        while close >= 0 and _escaped(raw, close):
            close = raw.find(">", close + 1, end)
        if close < 0:
            return None
        suffix = raw[close + 1:end]
        if suffix.strip(_SPACE):
            title = parse_markdown_image_title_suffix(suffix)
            if title is None or suffix[:title].strip(_SPACE):
                return None
        start, end = start + 1, close
    elif (title := parse_markdown_image_title_suffix(trimmed)) is not None:
        end = start + len(trimmed[:title].rstrip(_SPACE))
    path = raw[start:end]
    if not path or (refs is not None and path not in refs):
        return None
    return path, start, end


def parse_markdown_image_title_suffix(raw: str) -> int | None:
    """从目标尾部反向定位引号（``"..."`` / ``'...'``）或括号（``(...)``）包裹的可选图片标题起点。"""
    end = len(raw.rstrip(_SPACE))
    if not end or raw[end - 1] not in "\"')":
        return None
    close = raw[end - 1]
    opening = "(" if close == ")" else close
    depth = 0
    for i in range(end - 2, 0, -1):
        ch = raw[i]
        if ch not in (opening, close) or _escaped(raw, i):
            continue
        if ch != opening:
            depth += 1
        elif depth:
            depth -= 1
        else:
            if raw[i - 1] not in _SPACE or any(not line.strip(" \t\r") for line in raw[i + 1:end - 1].split("\n")):
                return None
            return i
    return None


def linked_image_edits(markdown: str) -> list[TextEdit]:
    """生成将可见正文中的超链接套图 ``[![alt](img)](href)`` 解包为纯图片标记的文本编辑列表。"""
    if "[![" not in markdown:
        return []
    return [TextEdit(m.start(), m.end(), markdown[m.start(1):m.end(1)])
            for m in _LINKED.finditer(without_code_literals(markdown))]


def unwrap_linked_images(markdown: str) -> str:
    """解包可见正文中的超链接套图，保留内层 Markdown 图片语法。"""
    return rewrite_markdown(markdown, linked_image_edits(markdown))


def strip_markdown_images(markdown: str) -> str:
    """移除文本中全部 Markdown 图片标记（用于纯文本摘要或非图文统计）。"""
    return rewrite_markdown(markdown, [
        TextEdit(span.image_start, span.target_end + 1, "") for span in scan_markdown_image_targets(markdown)
    ])


def _target_end(text: str, start: int) -> int | None:
    """定位从 ``](`` 之后起始的图片目标对应的闭合右括号偏移。"""
    first = start
    while first < len(text) and text[first] in _SPACE:
        first += 1
    delimiter = ">" if text.startswith("<", first) else ""
    quote_start = first
    depth = 1
    pos = first
    while match := _SPECIAL.search(text, pos):
        pos = match.end()
        ch = match[0]
        if ch == "\\":
            pos += 1
        elif delimiter:
            if ch == delimiter:
                # 合法文件名也可能含引号；仅当未闭合标题跨越并吞入下一张图片标记时才放弃匹配以恢复扫描。
                if (delimiter != ">" and not _TITLE_END.match(text, pos)
                        and text.find("![", quote_start, pos) >= 0):
                    return None
                delimiter = ""
        elif ch in "\"'" and match.start() > start and text[match.start() - 1] in _SPACE:
            delimiter = ch
            quote_start = pos
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return match.start()
    return None


_SPACE = " \t\r\n"
_SPECIAL = re.compile(r"""[\\()'">]""")
_TITLE_END = re.compile(r"[ \t\r\n]*\)")
_LINK_TARGET = r"[^()\s]*(?:\([^)]*\)[^()\s]*)*"
_LINKED = re.compile(r"\[(!\[[^\]]*\]\(" + _LINK_TARGET + r"\))\]\(" + _LINK_TARGET + r"\)")
