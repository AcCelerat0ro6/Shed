"""基础分隔符切分引擎（Tier 3）与父子分块组装器。

本模块承担文献分块流水线的兜底切分与层级组装职责：
1. ``split_text`` / ``split_text_impl``：在保护代码块、LaTeX 公式、Markdown 表格等原子区间的前提下，
   按分隔符优先级将文本拆分为 ``SplitUnit``，并结合 ``HeaderTracker``（长表续块表头注入）与
   语义重叠窗口完成归并；
2. ``assemble_parent_child`` / ``split_text_parent_child``：将粗粒度父块二次细分为细粒度检索子块，
   并将子块坐标精确还原至文献原文坐标系，同时支持父子标题面包屑合并与向量化预算收敛。
"""

from collections.abc import Callable
from dataclasses import replace

from .backend import current_splitter_backend
from .budget import enforce_chunk_budget, split_oversize_units, token_rune_budget
from .header_tracker import HeaderTracker, header_already_present, header_column_mismatch
from .models import (
    DEFAULT_CHUNK_SIZE,
    ChildChunk,
    Chunk,
    ParentChildResult,
    SplitterConfig,
    SplitUnit,
    copy_splitter_config,
)
from .overlap import compute_overlap
from .units import ABSOLUTE_MAX_SIZE, absolute_pieces, build_units_with_protection, protected_spans, units_text


def split_text(text: str, cfg: SplitterConfig) -> list[Chunk]:
    """通过当前激活的分块后端执行 Tier 3 基础切分。

    在策略回退判定完成后调用本入口，并将底层后端可能返回的 ``None`` 统一归一化为空列表。

    Args:
        text: 待切分的文献文本或章节切片。
        cfg: 切分配置（传递隔离副本以防后端修改调用方配置）。

    Returns:
        切分产出的文本块列表。
    """
    chunks = current_splitter_backend().split_text(text, copy_splitter_config(cfg))
    return [] if chunks is None else chunks


def split_text_parent_child(text: str, parent_cfg: SplitterConfig, child_cfg: SplitterConfig) -> ParentChildResult:
    """使用 Tier 3 引擎直接构建传统双层父子分块结果。

    先按 ``parent_cfg`` 切分大窗口父块，再对每个父块按 ``child_cfg`` 细分小窗口检索子块。
    """
    return assemble_parent_child(split_text(text, parent_cfg), child_cfg, split_text)


def split_text_impl(text: str, cfg: SplitterConfig) -> list[Chunk]:
    """Python 原生 Tier 3 切分核心实现。

    保留调用方显式传入的空分隔符列表语义，并将负值重叠窗口钳位至 0；
    当配置指定了 Token 预算时，自动将切分窗口收敛至有效字符上限并对超长原子单元做硬拆分。

    Args:
        text: 待切分文本。
        cfg: 切分配置。

    Returns:
        保护原子语义结构并附带重叠与表格表头续接的文本块列表。
    """
    if not text:
        return []
    chunk_size = cfg.chunk_size if cfg.chunk_size > 0 else DEFAULT_CHUNK_SIZE
    chunk_overlap = max(0, cfg.chunk_overlap)
    budget = token_rune_budget(cfg)
    if 0 < budget < chunk_size:
        chunk_size = budget

    protected = protected_spans(text)
    units = build_units_with_protection(text, protected, cfg.separators, chunk_size)
    if budget > 0:
        units = split_oversize_units(units, budget)
    return merge_units(units, chunk_size, chunk_overlap)


def assemble_parent_child(
    parents: list[Chunk],
    child_cfg: SplitterConfig,
    split_child: Callable[[str, SplitterConfig], list[Chunk]],
    merge_headers: Callable[[str, str], str] | None = None,
) -> ParentChildResult:
    """对每个父块独立执行子块切分，完成源码坐标映射、预算收敛与全局子块编号。

    若某个父块细分后仅产生唯一子块且内容与父块完全一致，则不重复保留该父块（对应子块的
    ``parent_index`` 记为 ``-1``），以降低索引存储冗余。

    Args:
        parents: 上游策略产出的父块列表。
        child_cfg: 子块切分与 Token 预算配置。
        split_child: 子块切分函数（由策略层或传统路径注入）。
        merge_headers: 可选的父子 ``context_header`` 合并策略。

    Returns:
        包含保留父块集合与全局顺序编号子块集合的 ``ParentChildResult``。
    """
    result = ParentChildResult()
    if not parents:
        return result
    budget = token_rune_budget(child_cfg)
    for parent in parents:
        subs = map_children_to_source(parent, split_child(parent.content, child_cfg))
        if merge_headers is not None:
            for sub in subs:
                sub.context_header = merge_headers(parent.context_header, sub.context_header)
        if budget > 0:
            subs = enforce_chunk_budget(subs, budget)

        # 保留下来的父块维持其原始 seq，因此 parent.seq 可能与 result.parents 中的 parent_index 不同。
        parent_index = -1
        if len(subs) > 1 or (len(subs) == 1 and subs[0].content != parent.content):
            parent_index = len(result.parents)
            result.parents.append(parent)
        for sub in subs:
            result.children.append(
                ChildChunk(
                    content=sub.content,
                    context_header=sub.context_header,
                    seq=len(result.children),
                    start=sub.start,
                    end=sub.end,
                    parent_index=parent_index,
                )
            )
    return result


def merge_units(units: list[SplitUnit], chunk_size: int, chunk_overlap: int) -> list[Chunk]:
    """将原子切分单元序列按容量窗口归并为最终文本块。

    归并过程中协同处理以下生产级文献边界情况：
    - 单个单元超出绝对硬上限 ``ABSOLUTE_MAX_SIZE`` 时强制冲刷并按安全硬限切段；
    - 借助 ``HeaderTracker`` 追踪跨块长表格，当表格结束时主动截断，当表格跨块延续时为新块
      合成零宽度的表头单元（前提是不重复且列数匹配）；
    - 满窗冲刷后调用 ``compute_overlap`` 保留语义对齐的重叠上下文。

    Args:
        units: 已完成保护区划分与预算拆分的切分单元列表。
        chunk_size: 单块目标字符上限。
        chunk_overlap: 相邻块期望重叠字符数。

    Returns:
        归并完成的文本块列表。
    """
    if not units:
        return []
    tracker = HeaderTracker()
    chunks: list[Chunk] = []
    current: list[SplitUnit] = []
    current_len = 0

    for unit in units:
        size = len(unit.text)
        if size > ABSOLUTE_MAX_SIZE:
            if current:
                chunks.append(build_chunk(current, len(chunks)))
                current, current_len = [], 0
            tracker.update(unit.text)
            for piece in absolute_pieces(unit.text, unit.start):
                chunks.append(Chunk(content=piece.text, seq=len(chunks), start=piece.start, end=piece.end))
            continue

        tracker.update(unit.text)
        if tracker.header_ended_this_unit and current:
            chunks.append(build_chunk(current, len(chunks)))
            current, current_len = [], 0
        headers = tracker.get_headers()
        if len(headers) > chunk_size:
            headers = ""

        # 冲刷判定前即预留合成表头所需空间；仅在新块头部注入表头，且该表头不占用任何原文字符偏移。
        if current_len + size + len(headers) > chunk_size and current:
            chunks.append(build_chunk(current, len(chunks)))
            current, current_len = compute_overlap(current, chunk_overlap, chunk_size, size)
            if headers and len(headers) + size <= chunk_size:
                while current and current_len + size + len(headers) > chunk_size:
                    current_len -= len(current.pop(0).text)
                if not header_already_present(headers, units_text(current), unit.text) and not header_column_mismatch(
                    headers, unit.text
                ):
                    start = current[0].start if current else unit.start
                    current.insert(0, SplitUnit(headers, start, start))
                    current_len += len(headers)

        if current_len + size > ABSOLUTE_MAX_SIZE and current:
            chunks.append(build_chunk(current, len(chunks)))
            current, current_len = [], 0
        current.append(unit)
        current_len += size

    if current:
        chunks.append(build_chunk(current, len(chunks)))
    return chunks


def build_chunk(units: list[SplitUnit], seq: int) -> Chunk:
    """将当前累积的切分单元列表组装为单个 ``Chunk``，起止偏移取首尾单元端点。"""
    return Chunk(content=units_text(units), seq=seq, start=units[0].start, end=units[-1].end)


def map_children_to_source(parent: Chunk, children: list[Chunk]) -> list[Chunk]:
    """将子块基于父块内容的局部坐标映射回文献原文全局坐标系。

    使用 ``parent.end - len(parent.content)`` 作为基准偏移，自动兼容父块含零宽合成表头的情形；
    同时丢弃完全由虚拟前缀组成（映射后 ``end <= start``）的无效子块。

    Args:
        parent: 父文本块。
        children: 基于 ``parent.content`` 切分得到的子块列表。

    Returns:
        已还原至文献原文全局偏移的有效子块列表。
    """
    offset = parent.end - len(parent.content)
    out: list[Chunk] = []
    for child in children:
        start = max(parent.start, offset + child.start)
        end = offset + child.end
        if end > start:
            out.append(replace(child, start=start, end=end))
    return out
