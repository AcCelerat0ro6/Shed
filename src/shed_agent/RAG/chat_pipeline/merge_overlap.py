"""坐标感知的文献分块顺序拼接与部分重叠去重算法。

本模块是 ``CHUNK_MERGE`` 阶段的核心算法层，解决文献切片带 Overlap 召回后的两大难题：
1. 顺序无损拼接（``merge_sequential_chunks``）：
   - 当相邻块均未经过人工修订或改写（``chunk_trusted``）且码点偏移量精确可信时，
     优先按字符坐标计算精确重叠并平滑缝合（支持带偏移容差的滑动匹配）；
   - 当坐标不可信（已编辑修订或已扩展）时，退化为基于连续 ``chunk_index`` 或文本包含关系的
     最长公共前后缀去重拼接；
   - 合并全程保留最高相关性得分、并集 ``source_locators``、多模态 ``image_info`` 及图像证据归属。
2. 全局部分重叠淘汰（``remove_partial_overlaps``）：
   - 对独立扩展后的候选集执行两两比对，识别严格包含或词项高度重叠（重叠率 >= 0.85 且
     短块独有词占比 <= 0.02）的冗余片段，淘汰低分项并将其图像证据继承给高分保留项。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, replace
from enum import Enum, auto

from ..retrieval.image_evidence import image_infos, inherit_image_evidence
from ..retrieval.rerank_passage import tokenize_simple
from ..retrieval.search import ImageSearchResult, SearchResult, merge_source_locators

logger = logging.getLogger(__name__)

# 判定文本包含与边界重叠所需的最小 Unicode 字符长度。
_MIN_OVERLAP_RUNES = 12
# 默认首尾重叠搜索的最大窗口跨度。
_DEFAULT_SEARCH_SPAN = 400
# 触发部分重叠去重的最小词项覆盖率阈值。
_OVERLAP_THRESHOLD = 0.85
# 触发词项重叠比对的两段最大词数倍比上限。
_MAX_OVERLAP_SIZE_RATIO = 3
# 短块独有词项占比上限（超出 2% 说明短块包含独立增量信息，不予淘汰）。
_MAX_SHORTER_ONLY_FRACTION = 0.02


# ---------------------------------------------------------------------------
# 核心合并状态模型、分类枚举与主入口函数
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class MergeHit:
    """合并流水线内部使用的可变工作节点，用于暂存溯源轨迹直至引文终态收口。

    在进入最终引文挂载（``attach_citation_sources``）前，将关联分块 ID、已核实引文快照
    与待回查分块 ID 独立维护，避免过早写入 ``SearchResult.sub_chunk_id`` 干扰未改写判定。
    """

    row: SearchResult
    sub_chunk_ids: dict[str, None] = field(init=False)
    already_expanded: bool = field(init=False)
    verified_sources: dict[str, SearchResult] = field(init=False)
    pending_citation_ids: set[str] = field(init=False)

    def __post_init__(self) -> None:
        self.sub_chunk_ids = {} if self.row.sub_chunk_ids_are_matches else dict.fromkeys(self.row.sub_chunk_id or ())
        self.verified_sources = {source.id: source for source in self.row.citation_sources or ()}
        self.already_expanded = self.row.content_rewritten or bool(self.verified_sources)
        # 若输入已携带核实过的 citation_sources 快照，则无需重复把既有子块列入待查集。
        self.pending_citation_ids = set() if self.verified_sources else {self.row.id, *self.sub_chunk_ids}


class MergeSituation(Enum):
    """相邻两条候选分块在文档序合并时的五种关系分类。"""

    SEPARATE = auto()
    EXTEND = auto()
    SUBSUME = auto()
    JOIN_DISTINCT = auto()
    JOIN_TEXT = auto()


def merge_sequential_chunks(chunks: list[MergeHit]) -> list[MergeHit]:
    """按文档物理顺序合并同一篇文献、同一分块类型的有序候选组，返回按得分降序排列的合并结果。

    可信坐标区间支持跨多块连续增长，并同步维护合并后的最大分值、去重定位坐标与图表元数据。
    """
    if not chunks:
        return []
    groups = [chunks[0]]
    last_index = chunks[0].row.chunk_index
    for hit in chunks[1:]:
        group = groups[-1]
        last, current = group.row, hit.row
        situation = classify_merge(last, last_index, current)
        match situation:
            case MergeSituation.SEPARATE:
                groups.append(hit)
                last_index = current.chunk_index
                continue
            case MergeSituation.EXTEND:
                content = append_trusted_content(last.content, current.content, last.end_at - current.start_at)
                group.row = replace(last, content=content, end_at=current.end_at)
                warn_key = "image_merge"
            case MergeSituation.SUBSUME:
                warn_key = "image_merge_contained"
            case MergeSituation.JOIN_DISTINCT | MergeSituation.JOIN_TEXT:
                group.row = replace(last, content=join_chunk_content(last.content, current.content, "\n\n"))
                warn_key = "image_merge_contained" if situation is MergeSituation.JOIN_DISTINCT else "image_merge"

        record_merged_child(group, hit, warn_key)
        # 逐条独立引文已暂存在 verified_sources 中直至收口阶段；此处清空 row.citation_sources，
        # 避免 SearchResult.__post_init__ 仅依据旧引文元组覆盖刚合并好的 source_locators。
        group.row = replace(group.row, score=max(last.score, current.score),
                            source_locators=merge_source_locators(last.source_locators, current.source_locators),
                            citation_sources=None)
        last_index = max(last_index, current.chunk_index)

    return sorted(groups, key=lambda hit: hit.row.score, reverse=True)


def remove_partial_overlaps(results: list[MergeHit]) -> list[MergeHit]:
    """淘汰高度重复或被严格包含的冗余证据项，优先保留更高得分项并完整继承被淘汰项的图像证据。"""
    if len(results) <= 1:
        return results
    entries = [_OverlapEntry(hit) for hit in results]
    removed: set[int] = set()
    for i, left in enumerate(entries):
        if i in removed:
            continue
        for j in range(i + 1, len(entries)):
            if j in removed:
                continue
            right = entries[j]
            short, long = (i, j) if left.byte_length <= right.byte_length else (j, i)
            short_entry, long_entry = entries[short], entries[long]
            contained = bool(short_entry.normalized and short_entry.normalized in long_entry.normalized)
            if not contained:
                short_tokens, long_tokens = short_entry.tokens(), long_entry.tokens()
                small, large = sorted((len(short_tokens), len(long_tokens)))
                if (small * _MAX_OVERLAP_SIZE_RATIO < large
                        or token_overlap_ratio(short_tokens, long_tokens) < _OVERLAP_THRESHOLD
                        or shorter_only_fraction(short_tokens, long_tokens) > _MAX_SHORTER_ONLY_FRACTION):
                    continue

            victim = long if short_entry.hit.row.score > long_entry.hit.row.score else short
            removed.add(victim)
            kept = entries[j if victim == i else i].hit
            dropped = entries[victim].hit
            kept.row = inherit_image_evidence(kept.row, dropped.row)
            logger.info("Merge partial_overlap_drop kept_id=%s dropped_id=%s contained=%s",
                        kept.row.id, dropped.row.id, contained)
            if victim == i:
                break
    return [entry.hit for i, entry in enumerate(entries) if i not in removed]


# ---------------------------------------------------------------------------
# 坐标判定、重叠去重拼接、元数据合并与词项重合度计算原语
# ---------------------------------------------------------------------------


def classify_merge(last: SearchResult, last_index: int, current: SearchResult) -> MergeSituation:
    """依据坐标可信度、起止码点重叠关系、连续块号与文本包含关系判别两条相邻块的合并策略。"""
    if chunk_trusted(last) and chunk_trusted(current) and current.start_at >= last.start_at:
        if current.start_at > last.end_at:
            return MergeSituation.SEPARATE
        if current.end_at > last.end_at:
            return MergeSituation.EXTEND
        if contains_chunk_content(last.content, current.content):
            return MergeSituation.SUBSUME
        return MergeSituation.JOIN_DISTINCT

    if (current.chunk_index == last_index + 1 or contains_chunk_content(last.content, current.content)
            or contains_chunk_content(current.content, last.content)):
        return MergeSituation.JOIN_TEXT
    return MergeSituation.SEPARATE


def chunk_trusted(chunk: SearchResult) -> bool:
    """判定分块的 ``start_at`` / ``end_at`` 码点坐标是否与当前正文严格一致且未经编辑或扩展改写。"""
    return (chunk.content_revision == 0 and not chunk.content_rewritten
            and chunk.end_at > chunk.start_at and len(chunk.content) == chunk.end_at - chunk.start_at)


def contains_chunk_content(container: str, contained: str) -> bool:
    """判断 ``container`` 是否完全相等或以不少于 ``_MIN_OVERLAP_RUNES`` 字符的子串形式包含 ``contained``。"""
    return bool(container and contained and
                (container == contained or (len(contained) >= _MIN_OVERLAP_RUNES and contained in container)))


def join_chunk_content(acc: str, next_content: str, separator: str) -> str:
    """基于包含关系与最长首尾重叠自动拼接两段文本，无足够重叠时使用 ``separator`` 连接。"""
    if not next_content or contains_chunk_content(acc, next_content):
        return acc
    if not acc or contains_chunk_content(next_content, acc):
        return next_content
    max_overlap = min(len(acc), len(next_content), _DEFAULT_SEARCH_SPAN)
    for overlap in range(max_overlap, _MIN_OVERLAP_RUNES - 1, -1):
        if acc[-overlap:] == next_content[:overlap]:
            return acc + next_content[overlap:]
    return acc + separator + next_content


def append_trusted_content(acc: str, next_content: str, position_overlap: int) -> str:
    """对坐标可信的相邻分块，优先按精确码点重叠缝合，精确匹配失败时退回带前导容差的窗口匹配。"""
    merged = append_with_exact_overlap(acc, next_content, position_overlap)
    return merged if merged is not None else append_with_overlap(acc, next_content, position_overlap)


def append_with_exact_overlap(acc: str, next_content: str, overlap: int) -> str | None:
    """校验并按给定精确重叠字符数 ``overlap`` 缝合两段文本；首尾不完全相等时返回 ``None``。"""
    if not acc or not next_content or overlap == 0:
        return acc + next_content
    if 0 < overlap <= min(len(acc), len(next_content)) and acc[-overlap:] == next_content[:overlap]:
        return acc + next_content[overlap:]
    return None


def append_with_overlap(acc: str, next_content: str, position_overlap: int) -> str:
    """在 ``next_content`` 头部容差窗口内搜索与 ``acc`` 尾部最长的重叠片段并去重拼接。"""
    if not acc or not next_content or position_overlap <= 0:
        return acc + next_content
    max_overlap = min(len(acc), len(next_content), max(position_overlap * 3, _DEFAULT_SEARCH_SPAN))
    head_slack = max(position_overlap * 2, 320)
    for overlap in range(max_overlap, _MIN_OVERLAP_RUNES - 1, -1):
        pos = next_content.find(acc[-overlap:], 0, head_slack + overlap)
        if pos >= 0:
            return acc + next_content[pos + overlap:]
    return acc + next_content


def record_merged_child(target: MergeHit, source: MergeHit, warn_key: str) -> None:
    """将 ``source`` 吸收进 ``target``：继承图像证据、汇总子块与待核实引文 ID 并合并图表元数据。"""
    target.row = inherit_image_evidence(target.row, source.row)
    target.sub_chunk_ids.setdefault(source.row.id, None)
    # 再次分组归并可能吸收一条本身已经代表多个原始分块的合并结果，需传递其全部子块集合。
    target.sub_chunk_ids.update(source.sub_chunk_ids)
    target.pending_citation_ids.update(source.pending_citation_ids)
    for source_id, verified in source.verified_sources.items():
        target.verified_sources.setdefault(source_id, verified)
    target.already_expanded = target.already_expanded or source.already_expanded
    try:
        target.row = merge_image_info(target.row, source.row)
    except ValueError as exc:
        logger.warning("Merge %s knowledge_id=%s error=%s", warn_key, target.row.knowledge_id, exc)


def merge_image_info(target: SearchResult, source: SearchResult) -> SearchResult:
    """按非空 ``url`` 保序去重合并两条检索结果的 ``image_info`` JSON 数组。"""
    if not source.image_info:
        return target
    try:
        incoming = image_infos(source.image_info)
    except ValueError:
        logger.warning("Merge image_unmarshal_source chunk_id=%s", source.id, exc_info=True)
        raise
    if not incoming:
        return target
    try:
        existing = image_infos(target.image_info) if target.image_info else []
    except ValueError:
        logger.warning("Merge image_unmarshal_target chunk_id=%s", target.id, exc_info=True)
        return replace(ImageSearchResult.from_result(target), image_info=source.image_info)

    unique = {}
    for info in (*existing, *incoming):
        if info.url:
            unique.setdefault(info.url, info.to_dict())
    try:
        merged = json.dumps(list(unique.values()), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except ValueError:
        logger.warning("Merge image_marshal chunk_id=%s", target.id, exc_info=True)
        raise
    logger.info("Merge image_merged image_refs=%d", len(unique))
    return replace(ImageSearchResult.from_result(target), image_info=merged)


def token_overlap_ratio(left: set[str], right: set[str]) -> float:
    """计算两词项集合的 Szymkiewicz-Simpson 重叠系数（交集规模 / 较小集合规模）。"""
    smallest = min(len(left), len(right))
    return len(left & right) / smallest if smallest else 0.0


def shorter_only_fraction(short: set[str], long: set[str]) -> float:
    """计算较短段落独有词项占自身词项总数的比例，用于衡量信息增量。"""
    return len(short - long) / len(short) if short else 1.0


# ---------------------------------------------------------------------------
# 内部重叠比对惰性分词缓存节点
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _OverlapEntry:
    """缓存单条 ``MergeHit`` 的归一化文本、UTF-8 字节长度与惰性切词集合，减少重复分词开销。"""

    hit: MergeHit
    normalized: str = field(init=False)
    byte_length: int = field(init=False)
    _tokens: set[str] | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.normalized = " ".join(self.hit.row.content.lower().split())
        self.byte_length = len(self.normalized.encode("utf-8"))

    def tokens(self) -> set[str]:
        """按需惰性计算并缓存该合并正文的词项集合。"""
        if self._tokens is None:
            self._tokens = tokenize_simple(self.hit.row.content)
        return self._tokens
