"""以知识与分块仓储为准回填有界候选池，然后为入选结果批量读取上下文。"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .retriever import IndexWithScore, MatchType
from .image_evidence import IMAGE_CHILD_TYPES, capture_image_evidence, enrich_image_info
from .search import ImageSearchResult, SearchResult, _MAX_RETRIEVAL_POOL_SIZE
from .search_result_repository import ImageChildRepository, SearchChunk, SearchKnowledge, SearchResultRepository

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True, kw_only=True)
class HydratedSearchResult(ImageSearchResult):
    """带有版本记录来源字段的 SearchResult。上下文扩展和重排都保留这些字段。"""

    knowledge_filename: str = ""
    knowledge_channel: str = ""
    knowledge_description: str = ""
    knowledge_custom_metadata: str = ""


@dataclass(frozen=True, slots=True)
class _Match:
    match_type: MatchType
    score: float = 0.0
    vector_score: float = 0.0
    matched_content: str = ""
    knowledge_id: str = ""


def _select_primaries(
    candidates: Sequence[IndexWithScore], chunks: Mapping[str, SearchChunk], knowledge: Mapping[str, SearchKnowledge],
    expected_revisions: Mapping[str, int], primary_limit: int,
) -> tuple[dict[str, SearchChunk], dict[str, _Match]]:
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
        # Only reranked primary rows carry an expected revision. Compare before
        # consuming a slot or collecting links from the row.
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
    return HydratedSearchResult(
        primary_source=chunk.source, match_type=match.match_type, score=match.score,
        vector_score=match.vector_score, matched_content=match.matched_content,
        knowledge_title=knowledge.title, knowledge_filename=knowledge.file_name,
        knowledge_source=knowledge.source, knowledge_channel=knowledge.channel,
        knowledge_description=knowledge.description, knowledge_custom_metadata=knowledge.custom_metadata_text(),
        metadata=knowledge.get_metadata(),
    )


async def process_search_results(
    repo: SearchResultRepository, hits: Sequence[IndexWithScore], primary_limit: int, skip_enrichment: bool,
    *, expected_revisions: Mapping[str, int] | None = None,
) -> list[SearchResult]:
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
