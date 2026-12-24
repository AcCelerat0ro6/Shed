"""检索候选池权威回查水合与上下文预取模块。

Elasticsearch 召回并经 RRF 融合产生的 ``IndexWithScore`` 仅携带索引快照，可能滞后于
权威数据库中的软删除、启用开关、正文修订或关联图表信息。本模块以只读仓储为唯一真源：
1. 截断至安全池上限 ``_MAX_RETRIEVAL_POOL_SIZE``，批量回查文献记录并过滤已取消解析的文献；
2. 批量回查主候选分块，严格核验可检索状态、归属一致与预期正文修订号，取满 ``primary_limit``；
3. 若未跳过上下文富化，批量预取直接父块、文本前后邻块以及图像子块的二级祖先父块；
4. 若仓储支持 ``ImageChildRepository``，额外批量聚合子块中的图表 OCR/Caption 与页级引用片段。
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .image_evidence import IMAGE_CHILD_TYPES, capture_image_evidence, enrich_image_info
from .retriever import IndexWithScore, MatchType
from .search import ImageSearchResult, SearchResult, _MAX_RETRIEVAL_POOL_SIZE
from .search_result_repository import ImageChildRepository, SearchChunk, SearchKnowledge, SearchResultRepository

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 公开水合结果模型与核心回查入口
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class HydratedSearchResult(ImageSearchResult):
    """附带权威文献级来源字段的水合检索结果。

    上下文扩展合并与多模态重排阶段均会透传保留这些文献元信息，便于前端展示与引文核验。
    """

    knowledge_filename: str = ""
    knowledge_channel: str = ""
    knowledge_description: str = ""
    knowledge_custom_metadata: str = ""


async def process_search_results(
    repo: SearchResultRepository, hits: Sequence[IndexWithScore], primary_limit: int, skip_enrichment: bool,
    *, expected_revisions: Mapping[str, int] | None = None,
) -> list[SearchResult]:
    """基于权威仓储对融合候选池执行分阶段水合、修订校验、父邻块预取与图像子块富化。

    Args:
        repo: 检索结果只读仓储（若同时实现 ``ImageChildRepository`` 则自动执行子块图像富化）。
        hits: RRF 融合后按相关度降序排列的底层候选命中列表。
        primary_limit: 最多保留的主命中分块数（不含随后附加的父块与邻块）。
        skip_enrichment: 为 ``True`` 时跳过父块与前后邻块预取（例如重排前先精简打分候选）。
        expected_revisions: 可选的 ``chunk_id -> content_revision`` 映射；用于重排后的二次回查，
            剔除在重排期间已被编辑变更的过时分块，防止将旧重排分数挂到新正文上。

    Returns:
        包含主命中及可选上下文扩展块的水合 ``SearchResult`` 列表。
    """
    if not hits or primary_limit <= 0:
        return []
    pool = hits[:_MAX_RETRIEVAL_POOL_SIZE]
    knowledge_ids = list(dict.fromkeys(hit.knowledge_id for hit in pool))
    logger.info("fetching knowledge data for %d IDs", len(knowledge_ids))
    try:
        documents = await repo.get_knowledge_by_ids(knowledge_ids)
    except Exception:
        logger.exception("failed to fetch knowledge data: knowledge_ids=%s", knowledge_ids)
        raise
    knowledge = {doc.id: doc for doc in documents if doc.parse_status != "cancelled"}
    candidates = [hit for hit in pool if hit.knowledge_id in knowledge]
    if not candidates:
        return []

    ids = [hit.chunk_id for hit in candidates]
    logger.info("fetching chunk data for %d IDs", len(ids))
    try:
        chunks = await repo.list_chunks_by_ids(ids)
    except Exception:
        logger.exception("failed to fetch primary chunk data: chunk_ids=%s", ids)
        raise
    logger.info("fetched %d candidate chunks", len(chunks))
    selected, matches = _select_primaries(
        candidates, {row.source.chunk_id: row for row in chunks}, knowledge, expected_revisions or {}, primary_limit,
    )
    selected_knowledge = {row.source.knowledge_id: knowledge[row.source.knowledge_id] for row in selected.values()}
    results: list[SearchResult] = [
        capture_image_evidence(_build_search_result(row, selected_knowledge[row.source.knowledge_id], matches[chunk_id]))
        for chunk_id, row in selected.items()
    ]
    additional = {} if skip_enrichment else _collect_enrichment(selected, matches)
    if additional:
        logger.info("fetching %d additional chunks", len(additional))
        try:
            extra_rows = await repo.list_chunks_by_ids(list(additional))
        except Exception:
            logger.warning("failed to fetch enrichment chunks", exc_info=True)
        else:
            by_id = {row.source.chunk_id: row for row in extra_rows}
            if any(row.chunk_type in IMAGE_CHILD_TYPES for row in selected.values()):
                second = {}
                for row in extra_rows:
                    parent = row.source.parent_chunk_id
                    doc = selected_knowledge.get(row.source.knowledge_id)
                    link = additional.get(row.source.chunk_id)
                    if (parent and parent not in selected and parent not in additional and link is not None
                            and link.knowledge_id == row.source.knowledge_id and row.is_enabled
                            and row.index_status not in {"processing", "failed"}
                            and doc and doc.knowledge_base_id == row.source.knowledge_base_id):
                        second.setdefault(parent, _Match(MatchType.PARENT_CHUNK, link.score, knowledge_id=link.knowledge_id))
                if second:
                    try:
                        ancestors = await repo.list_chunks_by_ids(list(second))
                    except Exception:
                        logger.warning("failed to read second-level parent chunks", exc_info=True)
                    else:
                        by_id.update((row.source.chunk_id, row) for row in ancestors)
                        additional.update(second)
            for chunk_id, match in additional.items():
                row = by_id.get(chunk_id)
                if row is None or not row.searchable or match.knowledge_id != row.source.knowledge_id:
                    continue
                doc = selected_knowledge.get(row.source.knowledge_id)
                if doc is not None and doc.knowledge_base_id == row.source.knowledge_base_id:
                    results.append(_build_search_result(row, doc, match))

    if results and isinstance(repo, ImageChildRepository):
        results = await enrich_image_info(repo, results)
    if results:
        logger.info("search results by chunk type: %s", dict(Counter(row.chunk_type for row in results)))
    logger.info("processed %d search results", len(results))
    return results


# ---------------------------------------------------------------------------
# 内部候选筛选、上下文链接收集与结果组装辅助函数
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class _Match:
    """内部记录一条主命中或扩展块的匹配来源与原始得分快照。"""

    match_type: MatchType
    score: float = 0.0
    vector_score: float = 0.0
    matched_content: str = ""
    knowledge_id: str = ""


def _select_primaries(
    candidates: Sequence[IndexWithScore], chunks: Mapping[str, SearchChunk], knowledge: Mapping[str, SearchKnowledge],
    expected_revisions: Mapping[str, int], primary_limit: int,
) -> tuple[dict[str, SearchChunk], dict[str, _Match]]:
    """按候选顺序校验分块可检索性、文献/库归属一致性及修订号，选出不超过 ``primary_limit`` 条主命中。"""
    selected: dict[str, SearchChunk] = {}
    matches: dict[str, _Match] = {}
    invalid_count = 0
    invalid_samples = []
    for hit in candidates:
        chunk = chunks.get(hit.chunk_id)
        if chunk is None or not chunk.searchable:
            invalid_count += 1
            if len(invalid_samples) < 8:
                invalid_samples.append((hit.chunk_id, chunk.chunk_type if chunk else None))
            continue
        if hit.chunk_id in selected:
            continue
        source = chunk.source
        doc = knowledge[hit.knowledge_id]
        if source.knowledge_id != doc.id or source.knowledge_base_id != doc.knowledge_base_id:
            continue
        if hit.knowledge_base_id and hit.knowledge_base_id != doc.knowledge_base_id:
            continue
        # 仅重排后回查的主命中会携带 expected_revisions；必须在占用名额与收集父邻块前先行校验。
        if source.chunk_id in expected_revisions and source.content_revision != expected_revisions[source.chunk_id]:
            continue
        selected[hit.chunk_id] = chunk
        matches[hit.chunk_id] = _Match(hit.match_type, hit.score, hit.vector_score, hit.content)
        if len(selected) == primary_limit:
            break
    if invalid_count:
        logger.debug("skipped missing or non-searchable chunks: total=%d samples=%s", invalid_count, invalid_samples)
    return selected, matches


def _collect_enrichment(
    selected: Mapping[str, SearchChunk], matches: Mapping[str, _Match],
) -> dict[str, _Match]:
    """收集已选主命中需要补充拉取的直接父块及纯文本前后邻块 ID 映射。"""
    additional: dict[str, _Match] = {}
    for chunk_id, chunk in selected.items():
        parent = chunk.source.parent_chunk_id
        if parent and parent not in selected:
            additional.setdefault(parent, _Match(MatchType.PARENT_CHUNK, max(matches[chunk_id].score, 0.0),
                                                 knowledge_id=chunk.source.knowledge_id))
        if chunk.chunk_type == "text":
            for neighbor in (chunk.next_chunk_id, chunk.previous_chunk_id):
                if neighbor and neighbor not in selected:
                    additional.setdefault(neighbor, _Match(MatchType.NEARBY_CHUNK, knowledge_id=chunk.source.knowledge_id))
    return additional


def _build_search_result(chunk: SearchChunk, knowledge: SearchKnowledge, match: _Match) -> HydratedSearchResult:
    """将权威分块、文献元数据与匹配信息组装为 ``HydratedSearchResult``。"""
    return HydratedSearchResult(
        primary_source=chunk.source, match_type=match.match_type, score=match.score,
        vector_score=match.vector_score, matched_content=match.matched_content,
        knowledge_title=knowledge.title, knowledge_filename=knowledge.file_name,
        knowledge_source=knowledge.source, knowledge_channel=knowledge.channel,
        knowledge_description=knowledge.description, knowledge_custom_metadata=knowledge.custom_metadata_text(),
        metadata=knowledge.get_metadata(),
    )
