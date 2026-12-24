"""PDF 折行网页链接恢复与散文块精确渲染编辑模块。

学术论文在双栏或窄栏排版中常将较长的代码仓库、数据集或项目主页 URL 折断在相邻多行中。
本模块结合 PyMuPDF 提取的 URI 注释边界框，在保持源码定位编辑链可追踪的前提下，
恢复被折断的可见网页链接为标准 ``<https://...>`` 自动链接语法，并与断词拼接、
字面 ``#`` 转义串联生成可供 ``remap_edited_page_blocks`` 精确投影的三阶段 ``TextEdit`` 序列。
"""

from __future__ import annotations

import re
from collections.abc import Mapping

from .models import BBox
from .source_remap import TextEdit, rewrite_markdown
from .text_cleaner import TextBlock, TextLine, literal_heading_edits, wrapped_word_edits


def render_prose_with_edits(
    block: TextBlock, links: Mapping[str, tuple[BBox, ...]],
) -> tuple[str, str, tuple[list[TextEdit], ...]]:
    """依次执行折行链接恢复、连字符断词拼接与行首 ``#`` 转义，返回原文、结果及三阶段编辑列表。"""
    raw = "\n".join(line.text for line in block.lines)
    link_edits = _wrapped_web_link_edits(block, links)
    linked = rewrite_markdown(raw, link_edits)
    wrap_edits = wrapped_word_edits(linked)
    joined = rewrite_markdown(linked, wrap_edits)
    heading_edits = literal_heading_edits(joined)
    return raw, rewrite_markdown(joined, heading_edits), (link_edits, wrap_edits, heading_edits)


def restore_wrapped_web_links(block: TextBlock, links: Mapping[str, tuple[BBox, ...]]) -> str:
    """对普通多行散文块恢复折行网页链接（表格、标题或无链接注释时直接返回原渲染文本）。"""
    if not links or len(block.lines) < 2 or block.is_table or block.heading_level:
        return block.text
    return render_prose_with_edits(block, links)[1]


def _wrapped_web_link_edits(block: TextBlock, links: Mapping[str, tuple[BBox, ...]]) -> list[TextEdit]:
    """扫描块内以未完结 HTTP(S) URL 结尾的行，匹配唯一对应的跨行注释链接并生成替换编辑。"""
    if not links:
        return []
    offsets: list[int] = []
    offset = 0
    for line in block.lines:
        offsets.append(offset)
        offset += len(line.text) + 1
    edits: list[TextEdit] = []
    for i, line in enumerate(block.lines[:-1]):
        match = _URL_AT_END.search(line.text)
        if not match:
            continue
        start = offsets[i] + match.start()
        if edits and start < edits[-1].end:
            continue
        prefix = match[0]
        matches = []
        for uri, boxes in links.items():
            if len(uri) <= len(prefix) or not uri.startswith(prefix) or not _annotated(line, boxes):
                continue
            end = _continuation_end(block.lines, offsets, i, uri[len(prefix):], boxes)
            if end is not None:
                matches.append(TextEdit(start, end, f"<{uri}>"))
        if len(matches) == 1:
            edits.append(matches[0])
    return edits


def _continuation_end(
    lines: list[TextLine], offsets: list[int], start_line: int, uri_suffix: str, boxes: tuple[BBox, ...],
) -> int | None:
    """沿同块连续视觉行匹配折行 URL 的剩余后缀，返回后缀结束的精确局部字符偏移。"""
    remaining = uri_suffix
    for i in range(start_line + 1, len(lines)):
        line = lines[i]
        previous = lines[i - 1]
        height = max(line.visual_height, previous.visual_height)
        # 仅拼接同一源码块内垂直间距正常的紧邻后续行。
        step = line.bbox[1] - previous.bbox[1]
        if not 0.3 * height <= step <= 1.8 * height or not _annotated(line, boxes):
            return None
        fragment = line.text.lstrip()
        if not fragment:
            return None
        if fragment.startswith(remaining):
            tail = fragment[len(remaining):]
            if tail and tail[0] not in _TRAILING_PUNCTUATION:
                return None
            return offsets[i] + len(line.text) - len(fragment) + len(remaining)
        if not remaining.startswith(fragment):
            return None
        remaining = remaining[len(fragment):]
    return None


def _annotated(line: TextLine, boxes: tuple[BBox, ...]) -> bool:
    """判断视觉行矩形框是否与指定链接注释的任一热区在水平和垂直方向充分重叠。"""
    x0, y0, x1, y1 = line.bbox
    for left, top, right, bottom in boxes:
        x_overlap = min(x1, right) - max(x0, left)
        y_overlap = min(y1, bottom) - max(y0, top)
        if x_overlap >= 0.55 * min(x1 - x0, right - left) and y_overlap >= 0.5 * min(y1 - y0, bottom - top):
            return True
    return False


_URL_AT_END = re.compile(r"https?://[^\s<>]+\Z", re.I)
_TRAILING_PUNCTUATION = frozenset(" \t.,;:!?…)]}")
