"""PDF 视觉文本行对齐、段落几何聚合与渲染编辑重映射模块。

在本地 PyMuPDF 路径构建高精度原文高亮坐标时，单个文本块往往包含多个视觉段落，且后续还会经历
折行 URL 恢复、连字符断词拼接与字面 ``#`` 转义等渲染改写。本模块负责：
1. 将 PDF 视觉行（``VisualLine``）在数字安全与双栏游标约束下反定位至页面 Markdown 字符偏移；
2. 依据列宽、行距、列表起始与句末短行特征将相邻视觉行聚类为段落级归一化 ``bbox``（``PageGeometry``），
   对无法精确对齐的间隙退化为页级溯源以杜绝虚假高亮；
3. 沿各阶段精确渲染编辑序列（``TextEdit``）同步平移或合并段落定位区间（``remap_edited_page_blocks``）。
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from statistics import median
from typing import TypedDict, cast

from ..retrieval.search import SourceLocator
from .models import BBox, SourceBlock
from .source_remap import TextEdit
from .text_cleaner import union_bbox


class VisualLine(TypedDict):
    """单条 PDF 视觉行记录，``bbox`` 采用左下原点的 PDF 点坐标系。"""

    text: str
    bbox: BBox  # 以页面左下角为原点的 PDF 点坐标。


class PageGeometry:
    """将 PDF 用户空间（左下原点）坐标投影并旋转为展示裁剪框（左上原点）的 ``[0, 1]`` 归一化坐标。"""

    def __init__(self, cropbox: BBox, rotation: int = 0):
        left, bottom, right, top = cropbox
        self.left, self.bottom = min(left, right), min(bottom, top)
        self.width = abs(right - left) or 1.0
        self.height = abs(top - bottom) or 1.0
        self.rotation = int(rotation or 0) % 360

    def bbox(self, box: BBox) -> BBox:
        """将 PDF 用户空间矩形框转换为旋转后的 ``[0, 1]`` 归一化展示边界框。"""
        x0, y0, x1, y1 = box
        first = self._rotate((x0 - self.left) / self.width, 1.0 - (y1 - self.bottom) / self.height)
        second = self._rotate((x1 - self.left) / self.width, 1.0 - (y0 - self.bottom) / self.height)
        xs, ys = zip(first, second)
        return _clamp(min(xs)), _clamp(min(ys)), _clamp(max(xs)), _clamp(max(ys))

    def _rotate(self, x: float, y: float) -> tuple[float, float]:
        if self.rotation == 90:
            return 1.0 - y, x
        if self.rotation == 180:
            return 1.0 - x, 1.0 - y
        if self.rotation == 270:
            return y, 1.0 - x
        return x, y


def page_blocks(
    page_text: str, offset: int, page_number: int, lines: Sequence[VisualLine], geometry: PageGeometry | None,
    *, source_hash: str = "",
) -> list[SourceBlock]:
    """将可验证的 PDF 视觉行聚类为段落级边界框，并为中间未定位间隙补充页级溯源块。"""
    if not page_text:
        return []
    page_only = SourceLocator(type="pdf", page=page_number, mapping="exact", source_hash=source_hash)
    end = offset + len(page_text)
    placed: list[tuple[int, VisualLine]] = []
    if lines and geometry is not None:
        starts = locate_lines(page_text, [line["text"] for line in lines], [line["bbox"] for line in lines])
        placed = sorted(((at, line) for at, line in zip(starts, lines) if at is not None), key=lambda item: item[0])
    if not placed or geometry is None:
        return [SourceBlock(start=offset, end=end, locator=page_only)]

    heights = [line["bbox"][3] - line["bbox"][1] for _, line in placed if line["bbox"][3] > line["bbox"][1]]
    line_h = median(heights) if heights else 10.0
    gaps = [gap for (_, prev), (_, current) in zip(placed, placed[1:]) if (gap := _line_gap(prev, current)) is not None]
    usual_gap = min(median(gaps), line_h * 1.5) if gaps else line_h * 0.5
    normalized, positions = normalize_with_positions(page_text)

    def line_end(at: int, line: VisualLine) -> int:
        key = normalize(line["text"])
        norm_start = next((idx for idx, pos in enumerate(positions) if pos >= at), len(normalized))
        hit = normalized.find(key, norm_start)
        if hit < 0:
            return at
        stop = max(positions[hit:hit + len(key)]) + 1
        while stop < len(page_text) and not page_text[stop].isalnum():
            if page_text[stop] == "\n":
                return stop + 1
            stop += 1
        return stop

    paragraphs: list[tuple[int, list[tuple[VisualLine, int]]]] = []
    for at, line in placed:
        stop = line_end(at, line)
        if paragraphs:
            members = paragraphs[-1][1]
            prev, prev_end = members[-1]
            col_right = max(line["bbox"][2], max(member["bbox"][2] for member, _ in members))
            if not normalize(page_text[prev_end:at]) and not _starts_paragraph(prev, line, line_h, usual_gap, col_right):
                members.append((line, stop))
                continue
        paragraphs.append((at, [(line, stop)]))

    blocks: list[SourceBlock] = []
    cursor = 0
    for at, members in paragraphs:
        stop = members[-1][1]
        if stop <= at:
            continue
        if at > cursor and page_text[cursor:at].strip():
            blocks.append(SourceBlock(start=offset + cursor, end=offset + at, locator=page_only))
        box = union_bbox([line["bbox"] for line, _ in members])
        locator = replace(page_only, bbox=geometry.bbox(box), source_id=f"pdf:{page_number}:{at}:{stop}")
        blocks.append(SourceBlock(start=offset + at, end=offset + stop, locator=locator))
        cursor = stop
    if cursor < len(page_text) and page_text[cursor:].strip():
        blocks.append(SourceBlock(start=offset + cursor, end=end, locator=page_only))
    return blocks


def locate_lines(page_text: str, line_texts: Sequence[str], boxes: Sequence[BBox] | None = None) -> list[int | None]:
    """查找各视觉行在页面文本中的 Unicode 码点起点，优先沿同栏游标向前匹配。

    当行文本过短、归一化键频次不匹配或低权重重复键存在歧义时返回 ``None``，拒绝错位定位。
    """
    normalized, positions = normalize_with_positions(page_text)
    hits: list[int | None] = []
    ends: list[int | None] = []
    cursor = 0
    keys = [normalize(line) for line in line_texts]
    counts = Counter(keys)
    occurrences = {key: _numeric_safe_matches(normalized, key) for key in counts}
    for idx, key in enumerate(keys):
        matches = occurrences[key]
        if (
            len(unicodedata.normalize("NFC", key)) < _MIN_KEY_CHARS
            or len(matches) != counts[key]
            or (_key_weight(key) < _SHORT_KEY_WEIGHT and len(matches) > 1)
        ):
            hits.append(None)
            ends.append(None)
            continue
        cursors = [cursor]
        if boxes is not None and (column := _column_cursor(boxes, idx, ends)) is not None:
            cursors.insert(0, column)
        at = -1
        for start in cursors:
            at = next((hit for hit in matches if start <= hit <= start + _SEARCH_WINDOW), -1)
            if at >= 0:
                break
        if at < 0:
            if len(matches) != 1:
                hits.append(None)
                ends.append(None)
                continue
            at = matches[0]
        else:
            cursor = at + len(key)
        ends.append(at + len(key))
        start = positions[at]
        while start > 0 and page_text[start - 1] != "\n" and not page_text[start - 1].isalnum():
            start -= 1
        hits.append(start)
    return hits


def remap_edited_page_blocks(blocks: Sequence[SourceBlock], edits: Sequence[TextEdit]) -> list[SourceBlock]:
    """按文档顺序将已定位段落块投影穿过精确渲染编辑（跨段合并的编辑自动求并集框或降级）。"""
    out = []
    block_idx = edit_idx = delta = 0
    while block_idx < len(blocks):
        first = blocks[block_idx]
        block_idx += 1
        start, end = first.start, first.end
        while edit_idx < len(edits) and edits[edit_idx].end <= start:
            edit = edits[edit_idx]
            delta += len(edit.replacement) - (edit.end - edit.start)
            edit_idx += 1
        start_delta = delta
        members = [first]
        while edit_idx < len(edits) and edits[edit_idx].start < end:
            edit = edits[edit_idx]
            start, end = min(start, edit.start), max(end, edit.end)
            # 单条恢复的跨行链接可能跨越多个视觉段落，需将整个替换区间合并至同一源码块中。
            while block_idx < len(blocks) and blocks[block_idx].start < end:
                member = blocks[block_idx]
                members.append(member)
                end = max(end, member.end)
                block_idx += 1
            delta += len(edit.replacement) - (edit.end - edit.start)
            edit_idx += 1

        projected_start, projected_end = start + start_delta, end + delta
        if projected_end <= projected_start:
            continue
        locator = first.locator
        if len(members) > 1:
            boxes = [cast(BBox, member.locator.bbox) for member in members if member.locator.bbox]
            if len(boxes) == len(members):
                locator = replace(locator, bbox=union_bbox(boxes), source_id=f"pdf:{locator.page}:{start}:{end}")
            else:
                locator = replace(locator, bbox=None, source_id="")
        out.append(SourceBlock(start=projected_start, end=projected_end, locator=locator))
    return out


def normalize_with_positions(text: str) -> tuple[str, list[int]]:
    """提取用于行对齐的 NFKD 字母/组合音标/数值符号序列，并同步记录每个归一化字符对应的原文偏移。"""
    out: list[str] = []
    positions: list[int] = []
    for idx, char in enumerate(text):
        value = unicodedata.normalize("NFKC", char)
        folded = unicodedata.normalize("NFKD", char).lower() if (
            char.isalnum() or unicodedata.category(char).startswith("M")
        ) else ""
        if value in ".,:/+−-%‰<>=≤≥≠":
            before, after = idx - 1, idx + 1
            while before >= 0 and text[before] in " \t":
                before -= 1
            while after < len(text) and text[after] in " \t":
                after += 1
            prev_digit = before >= 0 and text[before].isdigit()
            next_digit = after < len(text) and text[after].isdigit()
            if (
                (value in ".,/:" and prev_digit and next_digit)
                or (value in "+-−" and next_digit)
                or (value in "%‰" and prev_digit)
                or value in "<>=≤≥≠"
            ):
                folded = value.replace("−", "-")
        out.extend(folded)
        positions.extend([idx] * len(folded))

    start = 0
    while start < len(out):
        if not unicodedata.combining(out[start]):
            start += 1
            continue
        stop = start + 1
        while stop < len(out) and unicodedata.combining(out[stop]):
            stop += 1
        ordered = sorted(zip(out[start:stop], positions[start:stop]), key=lambda item: unicodedata.combining(item[0]))
        out[start:stop] = [char for char, _ in ordered]
        positions[start:stop] = [idx for _, idx in ordered]
        start = stop
    return "".join(out), positions


def normalize(text: str) -> str:
    """返回文本的归一化对齐键字符串。"""
    return normalize_with_positions(text)[0]


def _starts_paragraph(prev: VisualLine, current: VisualLine, line_h: float, usual_gap: float, col_right: float) -> bool:
    """依据换栏、行距突增、列表头标记与前句未满行收尾特征判断当前行是否开启新段落。"""
    prev_x0, prev_y0, prev_x1, _ = prev["bbox"]
    x0, _, x1, y1 = current["bbox"]
    if x1 < prev_x0 or x0 > prev_x1:
        return True
    if y1 > prev_y0 + line_h * 0.5 or prev_y0 - y1 > usual_gap * 1.5 + line_h * 0.3:
        return True
    if _LIST_START.match(current["text"]):
        return True
    return prev["text"].rstrip().endswith(_SENTENCE_END) and col_right - prev_x1 > line_h * 2


def _line_gap(prev: VisualLine, current: VisualLine) -> float | None:
    """计算同一栏内上下相邻两视觉行的垂直空白间距（左下原点坐标系）。"""
    prev_x0, prev_y0, prev_x1, _ = prev["bbox"]
    x0, _, x1, y1 = current["bbox"]
    if x1 < prev_x0 or x0 > prev_x1 or y1 > prev_y0:
        return None
    return prev_y0 - y1


def _column_cursor(boxes: Sequence[BBox], idx: int, ends: Sequence[int | None]) -> int | None:
    """回溯寻找同栏正上方最近已定位视觉行的归一化结束游标。"""
    x0, y0, x1, _ = boxes[idx]
    for prev in range(idx - 1, max(-1, idx - 80), -1):
        if ends[prev] is None:
            continue
        prev_x0, prev_y0, prev_x1, _ = boxes[prev]
        if prev_x0 < x1 and x0 < prev_x1 and prev_y0 > y0:
            return ends[prev]
    return None


def _numeric_safe_matches(text: str, key: str) -> list[int]:
    """在归一化文本中查找 ``key`` 的全部非数值截断命中位置（避免把 ``15`` 误匹配进 ``150`` 或 ``1.5``）。"""
    if not key:
        return []
    out = []
    start = 0
    while (at := text.find(key, start)) >= 0:
        before = text[at - 1] if at else ""
        end = at + len(key)
        after = text[end] if end < len(text) else ""
        left = key[0].isdigit() and bool(before) and (before.isdigit() or before in ".,:/+−-")
        right = key[-1].isdigit() and bool(after) and (after.isdigit() or after in ".,:/%‰")
        if not left and not right:
            out.append(at)
        start = at + 1
    return out


def _key_weight(key: str) -> int:
    """计算归一化键的信息权重（全角/东亚宽字符权重为 4，其余字符为 1）。"""
    return sum(4 if unicodedata.east_asian_width(char) in ("W", "F") else 1 for char in unicodedata.normalize("NFC", key))


def _clamp(value: float) -> float:
    """将坐标比率钳位至 ``[0.0, 1.0]`` 并保留 4 位小数。"""
    return round(max(0.0, min(value, 1.0)), 4)


_SEARCH_WINDOW = 6000
_MIN_KEY_CHARS = 2
_SHORT_KEY_WEIGHT = 16
_LIST_START = re.compile(
    r"^\s*(?:\d{1,3}(?:\.\d{1,3}){0,4}[\.、．)）]?\s|[（(]\d{1,3}[)）]"
    r"|[一二三四五六七八九十百]+[、．.]|[•·●○■□◆◇▪\-–*]\s|第[一二三四五六七八九十百零\d]+[章节条款部分篇])"
)
_SENTENCE_END = tuple("。．.!?！？：:；;」』”)）")
