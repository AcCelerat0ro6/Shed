"""FAQ 知识库命中的反例问题过滤与基于原存储组的迭代加深召回。

当检索目标包含 FAQ 类型知识库时，单个 FAQ 条目可能在 ``chunk_metadata.negative_questions``
中声明了需要明确排除的误匹配问句（反例问题）。本模块在 RRF 融合之后提供后处理：
- 常规场景：批量回查 FAQ 分块元数据，剔除与当前查询（大小写不敏感、去首尾空白）命中反例的候选；
- 候选池不足场景：若主库为 FAQ 库且首轮向量池已满但有效命中数仍低于 ``match_count``，
  则复用既有 ``StoreGroup`` 以倍增深度执行最多 ``_MAX_FAQ_ITERATIONS``（5）轮迭代补抽，
  同时缓存已查分块与黑名单 ID，避免重复查询数据库。
"""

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

# FAQ 迭代加深召回的最大轮次上限，防止深度翻倍循环失控。
_MAX_FAQ_ITERATIONS = 5


# ---------------------------------------------------------------------------
# 公开 FAQ 后处理入口
# ---------------------------------------------------------------------------


async def apply_faq_post_processing(
    repo: SearchResultRepository, batch: _RecallBatch, hits: list[IndexWithScore], lists: RankedLists,
    params: SearchParams, fuse: Callable[[RankedLists], list[IndexWithScore]], *, deadline: float | None,
) -> list[IndexWithScore]:
    """对融合后的候选池执行 FAQ 反例过滤，必要时触发迭代加深补抽。

    若本次检索未涉及任何 FAQ 知识库，直接零开销透传 ``hits``。

    Args:
        repo: 检索结果只读仓储，用于批量回查 FAQ 分块的 ``negative_questions`` 元数据。
        batch: 首轮原始召回上下文快照（含知识库列表、存储组与初始深度）。
        hits: 首轮 RRF 融合后的有序候选列表。
        lists: 首轮分通道召回列表，用于判定向量候选池是否已触达初始深度上限。
        params: 规范化后的检索请求参数。
        fuse: 供迭代补抽复用的一致性融合回调。
        deadline: 全局绝对截止时间。

    Returns:
        已剔除反例命中的最终候选列表。
    """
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


# ---------------------------------------------------------------------------
# 内部迭代加深召回与反例匹配辅助函数
# ---------------------------------------------------------------------------


async def _iterative_retrieve(
    repo: SearchResultRepository, batch: _RecallBatch, match_count: int, query: str,
    fuse: Callable[[RankedLists], list[IndexWithScore]], *, deadline: float | None,
) -> list[IndexWithScore]:
    """以倍增深度反复重查原存储组，边融合边过滤反例，直至凑齐 ``match_count`` 或耗尽索引池。"""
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


async def _load_chunks(
    repo: SearchResultRepository, ids: Sequence[str], deadline: float | None,
) -> dict[str, SearchChunk]:
    """在截止时间内批量读取待检查分块；读取失败时记录告警并返回空字典以降级保可用。"""
    async with asyncio.timeout_at(deadline):
        try:
            rows = await repo.list_chunks_by_ids(ids)
        except Exception:
            logger.warning("failed to read chunks for FAQ negative questions", exc_info=True)
            return {}
    return {row.source.chunk_id: row for row in rows}


def _matches_negative_question(row: SearchChunk | None, query: str) -> bool:
    """判断给定 FAQ 分块的 ``negative_questions`` 列表是否精确命中规范化后的用户查询。"""
    if row is None or row.source.chunk_type != "faq":
        return False
    try:
        questions = decode_chunk_metadata(row.source.chunk_metadata).get("negative_questions")
    except ValueError:
        return False
    if not isinstance(questions, list) or any(q is not None and not isinstance(q, str) for q in questions):
        return False
    return bool(query) and any(isinstance(q, str) and q.strip().lower() == query for q in questions)
