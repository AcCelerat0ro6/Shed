"""FAQ 的反例过滤和基于原存储组的迭代召回。"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Sequence
from dataclasses import replace

from .hybrid_search import _RecallBatch
from .knowledgebase_search_fanout import (
    VectorStoreBindingInvalidError,
    VectorStoreUnavailableError,
    retrieve_from_stores,
)
from .knowledgebase_search_fusion import RankedLists, classify_retrieval_results
from .knowledgebase_search_results import SearchChunk, SearchResultRepository
from .retriever import IndexWithScore, RetrieverType
from .search import SearchParams, _MAX_RETRIEVAL_POOL_SIZE, decode_chunk_metadata

logger = logging.getLogger(__name__)
_MAX_FAQ_ITERATIONS = 5


async def _load_chunks(
    repo: SearchResultRepository, ids: Sequence[str], deadline: float | None,
) -> dict[str, SearchChunk]:
    async with asyncio.timeout_at(deadline):
        try:
            rows = await repo.list_chunks_by_ids(ids)
        except Exception:
            logger.warning("failed to read chunks for FAQ negative questions", exc_info=True)
            return {}
    return {row.source.chunk_id: row for row in rows}


def _matches_negative_question(row: SearchChunk | None, query: str) -> bool:
    if row is None or row.source.chunk_type != "faq":
        return False
    try:
        questions = decode_chunk_metadata(row.source.chunk_metadata).get("negative_questions")
    except ValueError:
        return False
    if not isinstance(questions, list) or any(q is not None and not isinstance(q, str) for q in questions):
        return False
    return bool(query) and any(isinstance(q, str) and q.strip().lower() == query for q in questions)


async def apply_faq_post_processing(
    repo: SearchResultRepository, batch: _RecallBatch, hits: list[IndexWithScore], lists: RankedLists,
    params: SearchParams, fuse: Callable[[RankedLists], list[IndexWithScore]], *, deadline: float | None,
) -> list[IndexWithScore]:
    faq_ids = {kb.id for kb in batch.knowledge_bases if kb.knowledge_base_type == "faq"}
    if not faq_ids:
        return hits

    query = params.query_text.strip().lower()
    list_full = any(len(rows) >= batch.depth for rows in lists.get(RetrieverType.VECTOR, ()))
    if (batch.primary.id in faq_ids and len(hits) < params.match_count and list_full
            and batch.depth < _MAX_RETRIEVAL_POOL_SIZE):
        return await _iterative_retrieve(repo, batch, params.match_count, query, fuse, deadline=deadline)

    if not query:
        return hits
    ids = [hit.chunk_id for hit in hits if not hit.knowledge_base_id or hit.knowledge_base_id in faq_ids]
    if not ids:
        return hits
    rows = await _load_chunks(repo, ids, deadline)
    result = [hit for hit in hits if not _matches_negative_question(rows.get(hit.chunk_id), query)]
    logger.info("result count after negative question filtering: %d", len(result))
    return result


async def _iterative_retrieve(
    repo: SearchResultRepository, batch: _RecallBatch, match_count: int, query: str,
    fuse: Callable[[RankedLists], list[IndexWithScore]], *, deadline: float | None,
) -> list[IndexWithScore]:
    depth = min(max(match_count * 3, batch.depth * 2), _MAX_RETRIEVAL_POOL_SIZE)
    result: list[IndexWithScore] = []
    cache: dict[str, SearchChunk] = {}
    excluded: set[str] = set()
    for iteration in range(1, _MAX_FAQ_ITERATIONS + 1):
        groups = [replace(group, top_k=depth) for group in batch.groups]
        try:
            lists = classify_retrieval_results(await retrieve_from_stores(groups, deadline=deadline))
        except (VectorStoreUnavailableError, VectorStoreBindingInvalidError):
            raise
        except Exception:
            logger.warning("iterative FAQ retrieval failed at round %d", iteration, exc_info=True)
            break
        if not lists:
            break
        exhausted = all(len(rows) < depth for batches in lists.values() for rows in batches)
        fused = fuse(lists)
        ids = [hit.chunk_id for hit in fused if hit.chunk_id not in cache and hit.chunk_id not in excluded]
        if ids:
            cache.update(await _load_chunks(repo, ids, deadline))
        result = []
        for hit in fused:
            if hit.chunk_id in excluded:
                continue
            if _matches_negative_question(cache.get(hit.chunk_id), query):
                excluded.add(hit.chunk_id)
            else:
                result.append(hit)
        logger.info("FAQ round=%d depth=%d valid=%d target=%d", iteration, depth, len(result), match_count)
        if len(result) >= match_count or exhausted or depth >= _MAX_RETRIEVAL_POOL_SIZE:
            break
        depth = min(depth * 2, _MAX_RETRIEVAL_POOL_SIZE)
    return result
