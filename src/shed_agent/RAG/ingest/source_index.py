"""文献源码定位索引构建、分块引文坐标投影与图表溯源绑定模块。

在文献深度调研助手的精准引用闭环中，最终检索命中的每个文本块（``CitationSource``）与
每张落盘图表（``StoredImage``）都需要精确映射回原始 PDF 页码/归一化 ``bbox`` 或原始
Markdown 字符偏移。本模块负责：
1. ``SourceIndex``：基于有序 ``SourceBlock`` 与前缀最大右端点数组提供 O(log N) 区间检索，
   合并同页/相邻定位器并在存在未覆盖正文间隙时自动标注 ``partial=True``；
2. ``build_source_index`` / ``index_document_sources``：在 Markdown 经历改写后重新对齐源码块，
   并将每张已存图表精准绑定至其正文出现位置的原件定位器；
3. ``assign_chunk_locators``：将分块器产出的起止字符偏移批量投影为可直接高亮的原件定位器。
"""

from __future__ import annotations

import html
import re
from bisect import bisect_right
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import replace
from itertools import accumulate

from ..retrieval.search import CitationSource, SourceLocator, SourceLocators
from .inline_images import without_code_literals
from .models import PreparedPDFDocument, SourceBlock, StoredImage
from .source_remap import _normalized_markdown, remap_blocks_by_lines

# 展示级引文摘录的最大字符长度（索引侧证据保留完整清洗引文）。
SOURCE_LOCATOR_QUOTE_MAX = 300


class SourceIndex:
    """基于有序 ``SourceBlock`` 的区间定位索引，将 Markdown 半开码点区间映射为原件定位器集合。"""

    def __init__(self, markdown: str, blocks: Sequence[SourceBlock]):
        self.markdown = markdown
        self.blocks = tuple(sorted(blocks, key=lambda block: block.start))
        self._max_end = tuple(accumulate((block.end for block in self.blocks), max))

    def locators(self, start: int, end: int) -> SourceLocators:
        """查询 Markdown 区间 ``[start, end)`` 覆盖的所有原件定位器并附带清洗引文。

        若区间内部存在未被任何 ``SourceBlock`` 覆盖的有效正文间隙，则将返回的所有定位器
        统一标记 ``partial=True``，提醒阅读器该分块仅部分具备精确原件坐标。
        """
        start = max(start, 0)
        end = min(end, len(self.markdown))
        if end <= start:
            return ()
        idx = bisect_right(self._max_end, start)
        out: list[SourceLocator] = []
        covered, partial = start, False
        while idx < len(self.blocks) and self.blocks[idx].start < end:
            block = self.blocks[idx]
            idx += 1
            lo, hi = max(block.start, start), min(block.end, end)
            if hi <= lo:
                continue
            if lo > covered and _normalized_markdown(_full_quote(self.markdown[covered:lo]))[0]:
                partial = True
            covered = max(covered, hi)
            quote = _full_quote(self.markdown[lo:hi])
            if quote or block.locator.type == "pdf":
                _append_locator(out, replace(block.locator, quote=quote))
        if covered < end and _normalized_markdown(_full_quote(self.markdown[covered:end]))[0]:
            partial = True
        return tuple(replace(locator, partial=True) for locator in out) if partial else tuple(out)

    def locators_at(self, pos: int) -> SourceLocators:
        """查询单个字符偏移 ``pos`` 命中的所有原件定位器（用于为图表引用绑定来源坐标）。"""
        if pos < 0:
            return ()
        idx = bisect_right(self._max_end, pos)
        out = []
        while idx < len(self.blocks) and self.blocks[idx].start <= pos:
            block = self.blocks[idx]
            idx += 1
            if block.end > pos:
                out.append(replace(block.locator, quote=""))
        return tuple(out)


def build_source_index(
    parsed: str, blocks: Sequence[SourceBlock], final: str, images: Sequence[StoredImage] = (),
    *, image_offsets: Sequence[int] | None = None,
) -> tuple[SourceIndex | None, tuple[StoredImage, ...]]:
    """将解析器产出的源码块重新对齐至最终 Markdown，并把每张图片绑定到其对应的源码定位。"""
    updated = [replace(image, source_locators=()) if image.source_locators else image for image in images]
    remapped = remap_blocks_by_lines(blocks, parsed, final)
    if not remapped:
        return None, tuple(updated)
    index = SourceIndex(final, remapped)
    # Python 字符串偏移原生按 Unicode 码点计数，定位到 URL 起点后可直接查询索引，无需字节到码点换算。
    if not images:
        return index, ()
    if image_offsets is None:
        image_offsets = tuple(at for at, _ in image_occurrences(without_code_literals(final), images))
    found = ((at, idx) for idx, (at, image) in enumerate(zip(image_offsets, images, strict=True))
             if at >= 0 and image.serving_url and final.startswith(image.serving_url, at))
    for at, idx in sorted(found):
        updated[idx] = replace(images[idx], source_locators=index.locators_at(at))
    return index, tuple(updated)


def index_document_sources(
    document: PreparedPDFDocument, final_markdown: str | None = None,
) -> tuple[SourceIndex | None, tuple[StoredImage, ...]]:
    """复用 ``PreparedPDFDocument`` 内置索引；若分块前正文经历过二次改写则自动重对齐。"""
    final = document.markdown if final_markdown is None else final_markdown
    if final == document.markdown and document.source_index is not None:
        return document.source_index, document.images
    return build_source_index(document.markdown, document.locator_blocks, final, document.images)


def assign_chunk_locators(index: SourceIndex | None, chunks: Sequence[CitationSource]) -> tuple[CitationSource, ...]:
    """根据各分块在已索引 Markdown 中的 ``start_at`` / ``end_at`` 偏移批量附加原件定位器。"""
    assigned = []
    for chunk in chunks:
        if chunk.start_at is None or chunk.end_at is None:
            assigned.append(chunk)
            continue
        locators = index.locators(chunk.start_at, chunk.end_at) if index is not None else ()
        assigned.append(replace(chunk, source_locators=locators or None))
    return tuple(assigned)


def image_occurrences(
    visible: str, images: Iterable[StoredImage], *, preserve_occurrences: bool = True,
) -> Iterator[tuple[int, StoredImage]]:
    """在可见正文中按顺序定位每张图片的出现偏移。

    ``preserve_occurrences=True`` 时为相同 URL 独立向后推进搜索游标（适配同一资源多次出现）；
    正文里未命中的图片统一排至文末偏移 ``len(visible)``，不借用已有坐标。
    """
    offsets: dict[str, int] = {}
    for image in images:
        url = image.serving_url
        at = visible.find(url, offsets.get(url, 0)) if url else -1
        if preserve_occurrences and at >= 0:
            offsets[url] = at + len(url)
        yield at if at >= 0 else len(visible), image


def clean_quote(text: str) -> str:
    """生成受长度上限约束的展示级纯文本引文摘录（剥离图片、链接目标与 HTML 标签）。"""
    return _full_quote(text)[:SOURCE_LOCATOR_QUOTE_MAX]


def _full_quote(text: str) -> str:
    """剥离 Markdown 图片、链接目标、HTML 标签并解码 HTML 实体，压缩空白为单空格。"""
    text = _QUOTE_IMAGE.sub(" ", text)
    text = _QUOTE_LINK.sub(r"\1", text)
    text = _QUOTE_TAG.sub(" ", text)
    return _QUOTE_SPACE.sub(" ", html.unescape(text)).strip()


def _append_locator(locators: list[SourceLocator], locator: SourceLocator) -> None:
    """尝试将新定位器折叠进末尾同源相邻定位器；不可折叠时作为新条目追加。"""
    if locators and (folded := _fold_into(locators[-1], locator)) is not None:
        locators[-1] = folded
    else:
        locators.append(locator)


def _fold_into(last: SourceLocator, locator: SourceLocator) -> SourceLocator | None:
    """在元数据一致且区间可安全合并时合并两条相邻定位器（带具体 ``bbox`` 的 PDF 块保持独立）。"""
    if (
        last.type != locator.type or last.partial != locator.partial or last.mapping != locator.mapping
        or last.source_hash != locator.source_hash or last.source_id != locator.source_id
    ):
        return None
    if locator.type == "pdf":
        if last.page != locator.page or last.bbox or locator.bbox:
            return None
    elif locator.type == "slide":
        if last.slide != locator.slide:
            return None
    elif locator.type == "section":
        if last.section != locator.section:
            return None
    elif locator.type == "sheet":
        if last.sheet != locator.sheet or locator.row_start > last.row_end + 1 or locator.row_end < last.row_start:
            return None
        last = replace(last, row_start=min(last.row_start, locator.row_start), row_end=max(last.row_end, locator.row_end))
    elif locator.type == "text":
        if locator.start > last.end + 2 or locator.end < last.start:
            return None
        last = replace(last, start=min(last.start, locator.start), end=max(last.end, locator.end))
    else:
        return None
    return replace(last, quote=" ".join(part for part in (last.quote, locator.quote) if part))


_QUOTE_IMAGE = re.compile(r"!\[[^\]\n]*\]\([^)\n]*\)")
_QUOTE_LINK = re.compile(r"\[([^\]\n]*)\]\([^)\n]*\)")
_QUOTE_TAG = re.compile(r"</?[a-zA-Z][^>\n]*>|<!--.*?-->")
_QUOTE_SPACE = re.compile(r"[\t\n\f\r ]+")
