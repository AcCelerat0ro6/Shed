"""启发式结构边界切分引擎（Tier 2）。

面向缺少标准 Markdown ``#`` 标题但仍具备隐式版面结构的学术文献（如 PDF 经 OCR/纯文本提取后的
编号小节、中英文章节词、全大写学术小节名、换页符、页脚与连续空行段落），本模块按优先级收集
候选结构边界，利用有序双指针过滤落在代码块/公式/表格等受保护区间内部的切分点，随后采用贪心
装箱算法打包相邻语义块，并以二分查找将重叠起点对齐至自然结构边界，对超长单块回退至 Tier 3。
"""

from bisect import bisect_left, bisect_right
from operator import attrgetter
from typing import NamedTuple

from . import patterns
from .models import TRIM_SPACE, Chunk, SplitterConfig
from .profiler import DocProfile
from .splitter import split_text
from .units import Span, protected_spans


class Boundary(NamedTuple):
    """后续文本块在原文中的起始字符偏移（Unicode 码点）及边界信号优先级。

    文档首尾补充的哨兵边界优先级为 0。
    """

    rune_start: int
    priority: int = 0


def split_by_heuristics(text: str, cfg: SplitterConfig, profile: DocProfile | None = None) -> list[Chunk]:
    """执行 Tier 2 启发式结构边界切分。

    仅使用 ``cfg.languages`` 控制章节正则语种选择；``profile`` 参数用于保持与策略层
    ``run_tier`` 统一调用签名。默认配置补全、最终向量化预算截断及输出校验均由顶层
    ``split`` 统一完成。

    Args:
        text: 待切分的文献原文。
        cfg: 切分配置（包含窗口大小、重叠窗口、分隔符与目标语种）。
        profile: 可选文档画像，占位以兼容统一策略层签名。

    Returns:
        按原文顺序贪心装箱生成的文本块列表。
    """
    if not text:
        return []
    if len(text) <= cfg.chunk_size:
        return split_text(text, cfg)

    bounds = find_heuristic_boundaries(text, cfg.languages)
    bounds = drop_bounds_inside_spans(bounds, protected_spans(text))
    if not bounds:
        return split_text(text, cfg)

    bounds.append(Boundary(len(text)))
    if bounds[0].rune_start != 0:
        bounds.insert(0, Boundary(0))

    out: list[Chunk] = []
    start = cur_end = bounds[0].rune_start
    min_chunk_size = max(50, cfg.chunk_size // 4)
    for boundary in bounds[1:]:
        next_end = boundary.rune_start
        if next_end - cur_end > cfg.chunk_size:
            if cur_end > start:
                append_chunk(out, text, start, cur_end)
            append_oversize_block(out, text, cur_end, next_end, cfg)
            start = cur_end = next_end
            continue
        if next_end - start > cfg.chunk_size and cur_end - start >= min_chunk_size:
            append_chunk(out, text, start, cur_end)
            start = apply_overlap_aligned(text, cur_end, cfg.chunk_overlap, bounds)
        cur_end = next_end

    if cur_end > start:
        append_chunk(out, text, start, cur_end)
    return out


def all_rune_indices(text: str, rune: str) -> list[int]:
    """返回单个 Unicode 码点在原文中的全部字符偏移。"""
    if len(rune) != 1:
        return []
    return [i for i, char in enumerate(text) if char == rune]


def find_heuristic_boundaries(text: str, langs: list[str] | None = None) -> list[Boundary]:
    """在保护区间过滤之前扫描全篇，收集并按优先级去重所有候选启发式结构边界。

    同一偏移命中多种版面信号时仅保留优先级最高的一项；返回结果按 ``rune_start`` 升序排列。

    Args:
        text: 文献原文。
        langs: 目标语种列表，用于筛选中/英文章节匹配正则。

    Returns:
        按字符偏移升序且无重复偏移的候选边界列表。
    """
    bounds = [Boundary(m.start(), patterns.PRIO_FORM_FEED) for m in patterns.FORM_FEED_PATTERN.finditer(text)]
    chapters = patterns.chapter_patterns_for_langs(langs or [])
    line_patterns = (
        (patterns.NUMBERED_SECTION_PATTERN, patterns.PRIO_NUMBERED_HEAD),
        (patterns.ALL_CAPS_HEADING_PATTERN, patterns.PRIO_ALL_CAPS_HEADING),
        (patterns.VISUAL_SEPARATOR_PATTERN, patterns.PRIO_VISUAL_SEP),
        (patterns.PAGE_FOOTER_PATTERN, patterns.PRIO_PAGE_FOOTER),
    )
    pos = 0
    in_fence = False
    for line in text.split("\n"):
        # Tier 2 通过去除首尾空白后是否以 ``` 开头切换代码块状态（区别于 Tier 1 的 MarkdownFence）。
        if line.strip(TRIM_SPACE).startswith("```"):
            in_fence = not in_fence
        elif not in_fence:
            if any(pattern.search(line) for pattern in chapters):
                bounds.append(Boundary(pos, patterns.PRIO_CHAPTER_MARKER))
            else:
                for pattern, priority in line_patterns:
                    if pattern.search(line):
                        bounds.append(Boundary(pos, priority))
                        break
        pos += len(line) + 1

    for match in patterns.EXCESSIVE_BLANKS_PATTERN.finditer(text):
        bounds.append(Boundary(match.end(), patterns.PRIO_BLANK_BLOCK))

    bounds.sort(key=lambda b: (b.rune_start, -b.priority))
    deduped: list[Boundary] = []
    for boundary in bounds:
        if not deduped or boundary.rune_start != deduped[-1].rune_start:
            deduped.append(boundary)
    return deduped


def drop_bounds_inside_spans(bounds: list[Boundary], spans: list[Span]) -> list[Boundary]:
    """采用线性双指针过滤严格落在受保护区间内部的切分边界。

    要求 ``spans`` 按起始偏移有序且不重叠。恰好落在保护区间起止边缘上的边界予以保留，
    以允许在代码块、公式或表格前后正常切分。
    """
    if not spans:
        return bounds
    out: list[Boundary] = []
    i = 0
    for boundary in bounds:
        # 正常扫描的边界递增。外部传入的边界若倒序，重新定位区间并保持原输出顺序。
        if i and spans[i - 1].end > boundary.rune_start:
            i = bisect_right(spans, boundary.rune_start, key=attrgetter("end"))
        while i < len(spans) and spans[i].end <= boundary.rune_start:
            i += 1
        if i == len(spans) or boundary.rune_start <= spans[i].start:
            out.append(boundary)
    return out


def apply_overlap_aligned(text: str, cur_end: int, overlap: int, bounds: list[Boundary]) -> int:
    """利用二分查找将下一块重叠起点优先对齐至 ``[cur_end - 2 * overlap, cur_end)`` 内的最近结构边界。

    若区间内不存在结构边界，则自理想回退点 ``target`` 向左查找换行符 ``\\n``，兜底返回 ``target``。
    """
    if overlap <= 0:
        return cur_end
    target = max(0, cur_end - overlap)
    window_start = max(0, cur_end - 2 * overlap)
    i = bisect_left(bounds, cur_end, key=attrgetter("rune_start")) - 1
    if i >= 0 and bounds[i].rune_start >= window_start:
        return bounds[i].rune_start
    for i in range(min(target, len(text) - 1), window_start, -1):
        if text[i] == "\n":
            return i + 1
    return target


def append_chunk(out: list[Chunk], text: str, start: int, end: int) -> None:
    """将非空白原文切片追加为新文本块，跳过纯空白切片且不消耗序号。"""
    if end <= start:
        return
    raw = text[start:end]
    if raw.strip(TRIM_SPACE):
        out.append(Chunk(content=raw, seq=len(out), start=start, end=end))


def append_oversize_block(out: list[Chunk], text: str, start: int, end: int, cfg: SplitterConfig) -> None:
    """委托 Tier 3 细分超长区间，并将子块局部偏移重新映射回文献全文坐标系。"""
    if end <= start:
        return
    for sub in split_text(text[start:end], cfg):
        out.append(Chunk(content=sub.content, seq=len(out), start=start + sub.start, end=start + sub.end))


def applyOverlapAligned(text: str, cur_end: int, overlap: int, bounds: list[Boundary]) -> int:
    """兼容未排序的外部边界。内部切分循环直接对有序边界做二分查找。"""
    return apply_overlap_aligned(text, cur_end, overlap, sorted(bounds))


allRuneIndices = all_rune_indices
appendChunk = append_chunk
appendOversizeBlock = append_oversize_block
dropBoundsInsideSpans = drop_bounds_inside_spans
findHeuristicBoundaries = find_heuristic_boundaries
split_by_heuristics_impl = split_by_heuristics
splitByHeuristicsImpl = split_by_heuristics_impl
