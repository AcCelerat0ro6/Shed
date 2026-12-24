"""多路检索结果分类、单路分数重标定去重与加权归一化 RRF 融合。

本模块承接来自多个存储引擎与检索通道（向量语义、BM25 关键词及扩展通道）的独立召回列表，
依据实际命中通道数量执行确定性融合：
- 单路召回：对非向量通道（如无界 BM25 分值）按批次最大值重标定至 ``[0, 1]``，再按
  ``chunk_id`` 去重保留最高分；
- 多路召回：采用加权倒数排名融合（Weighted Reciprocal Rank Fusion），按
  ``sum(w_c / (rrf_k + rank_c)) / max_rrf`` 归一化至 ``(0, 1]``，优先保留向量命中的
  元数据载荷（如原始 ``vector_score``），并写回各通道最优排名 ``vector_rank`` / ``keyword_rank``。
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from itertools import chain

from .retriever import IndexWithScore, RetrieveResult, RetrieverType
from .retriever_config import RetrievalConfig

logger = logging.getLogger(__name__)

# 按检索通道归类的多层有序命中列表映射：channel -> [每个存储组/引擎返回的一批有序命中]。
RankedLists = dict[RetrieverType, list[list[IndexWithScore]]]


# ---------------------------------------------------------------------------
# 公开融合与分类入口
# ---------------------------------------------------------------------------


def fuse_or_deduplicate(
    lists: RankedLists, config: RetrievalConfig, extra_weights: Mapping[RetrieverType, float],
) -> list[IndexWithScore]:
    """对按通道分类的召回结果执行单路去重或加权归一化 RRF 多路融合。

    Args:
        lists: 由 ``classify_retrieval_results`` 生成的分通道有序命中列表字典。
        config: 检索配置对象，提供生效的 ``rrf_k`` 与默认向量/关键词权重。
        extra_weights: 宿主额外注册通道的 RRF 权重映射。

    Returns:
        按最终得分降序（同分按 ``chunk_id`` 升序确定性打破平局）排列的去重命中列表。
    """
    if not lists:
        return []
    if len(lists) == 1:
        channel, batches = next(iter(lists.items()))
        if channel != RetrieverType.VECTOR:
            batches = [_rescale_unbounded_scores(hits) for hits in batches]
        result = _deduplicate_by_score(chain.from_iterable(batches))
        logger.info("result count after deduplication: %d", len(result))
        return result

    rrf_k = config.get_effective_rrf_k()
    vector_weight, keyword_weight = config.get_effective_rrf_weights()
    weights = {RetrieverType.VECTOR: vector_weight, RetrieverType.KEYWORDS: keyword_weight, **extra_weights}
    channels = [channel for channel in weights if channel in lists]
    max_rrf = sum(weights[channel] for channel in channels) / (rrf_k + 1)
    ranks = {channel: _best_ranks(lists[channel]) for channel in channels}

    # 代表命中优先选用向量通道（原始得分最高者）以完整保留 vector_score，再依次回退至其余通道首条命中。
    representatives: dict[str, IndexWithScore] = {}
    for hit in _deduplicate_by_score(chain.from_iterable(lists.get(RetrieverType.VECTOR, ()))):
        representatives[hit.chunk_id] = hit
    for channel in channels:
        if channel != RetrieverType.VECTOR:
            for hit in chain.from_iterable(lists[channel]):
                representatives.setdefault(hit.chunk_id, hit)

    result = []
    for chunk_id, hit in representatives.items():
        score = sum(weights[channel] / (rrf_k + ranks[channel][chunk_id])
                    for channel in channels if chunk_id in ranks[channel])
        result.append(replace(hit, score=score / max_rrf,
                              vector_rank=ranks.get(RetrieverType.VECTOR, {}).get(chunk_id),
                              keyword_rank=ranks.get(RetrieverType.KEYWORDS, {}).get(chunk_id)))
    result.sort(key=_score_order)
    logger.info("result count after RRF fusion: %d", len(result))
    for index, hit in enumerate(result[:15], 1):
        logger.debug("RRF rank %d: chunk_id=%s rrf_score=%.6f ranks=%s", index, hit.chunk_id, hit.score,
                     {channel: ranks[channel].get(hit.chunk_id) for channel in channels})
    return result


def classify_retrieval_results(results: Sequence[RetrieveResult]) -> RankedLists:
    """将扁平的 ``RetrieveResult`` 序列按 ``retriever_type`` 归类，忽略空命中批次。"""
    lists: RankedLists = {}
    for batch in results:
        logger.info("retrieval results: engine=%s channel=%s count=%d",
                    batch.retriever_engine_type, batch.retriever_type, len(batch.results))
        if batch.results:
            lists.setdefault(batch.retriever_type, []).append(batch.results)
    return lists


# ---------------------------------------------------------------------------
# 内部排序、去重、无界分数重标定与最优排名计算辅助函数
# ---------------------------------------------------------------------------


def _score_order(hit: IndexWithScore) -> tuple[float, str]:
    """确定性排序键：主序按分数降序，同分按 ``chunk_id`` 字典序升序打破平局。"""
    return -hit.score, hit.chunk_id


def _deduplicate_by_score(hits: Iterable[IndexWithScore]) -> list[IndexWithScore]:
    """按 ``chunk_id`` 去重（仅保留最高分命中）并按确定性顺序返回。"""
    best: dict[str, IndexWithScore] = {}
    for hit in hits:
        existing = best.get(hit.chunk_id)
        if existing is None or hit.score > existing.score:
            best[hit.chunk_id] = hit
    return sorted(best.values(), key=_score_order)


def _rescale_unbounded_scores(hits: Sequence[IndexWithScore]) -> Sequence[IndexWithScore]:
    """将最大值超过 1 的无界分数列表（如 BM25）按批内最大有限得分线性缩放至 ``[0, 1]``。"""
    maximum = max((hit.score for hit in hits if math.isfinite(hit.score)), default=0.0)
    if maximum <= 1:
        return hits
    return [
        replace(hit, score=0.0 if math.isnan(hit.score) or hit.score <= 0
                else min(hit.score / maximum, 1.0))
        for hit in hits
    ]


def _best_ranks(lists: Sequence[Sequence[IndexWithScore]]) -> dict[str, int]:
    """计算同一通道内每个 ``chunk_id`` 在各存储分片列表中取得的最佳名次（从 1 开始）。"""
    ranks: dict[str, int] = {}
    for hits in lists:
        for rank, hit in enumerate(_deduplicate_by_score(hits), 1):
            ranks[hit.chunk_id] = min(rank, ranks.get(hit.chunk_id, rank))
    return ranks
