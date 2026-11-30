"""按 WeKnora 的独立召回列表计算单路分数与加权 RRF。"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import replace
from itertools import chain

from .retriever import IndexWithScore, RetrieveResult, RetrieverType
from .retriever_config import RetrievalConfig

logger = logging.getLogger(__name__)
RankedLists = dict[RetrieverType, list[list[IndexWithScore]]]


def classify_retrieval_results(results: Sequence[RetrieveResult]) -> RankedLists:
    lists: RankedLists = {}
    for batch in results:
        logger.info("retrieval results: engine=%s channel=%s count=%d",
                    batch.retriever_engine_type, batch.retriever_type, len(batch.results))
        if batch.results:
            lists.setdefault(batch.retriever_type, []).append(batch.results)
    return lists


def _score_order(hit: IndexWithScore) -> tuple[float, str]:
    return -hit.score, hit.chunk_id


def _deduplicate_by_score(hits: Iterable[IndexWithScore]) -> list[IndexWithScore]:
    best: dict[str, IndexWithScore] = {}
    for hit in hits:
        existing = best.get(hit.chunk_id)
        if existing is None or hit.score > existing.score:
            best[hit.chunk_id] = hit
    return sorted(best.values(), key=_score_order)


def _rescale_unbounded_scores(hits: Sequence[IndexWithScore]) -> Sequence[IndexWithScore]:
    maximum = max((hit.score for hit in hits if math.isfinite(hit.score)), default=0.0)
    if maximum <= 1:
        return hits
    return [
        replace(hit, score=0.0 if math.isnan(hit.score) or hit.score <= 0
                else min(hit.score / maximum, 1.0))
        for hit in hits
    ]


def _best_ranks(lists: Sequence[Sequence[IndexWithScore]]) -> dict[str, int]:
    ranks: dict[str, int] = {}
    for hits in lists:
        for rank, hit in enumerate(_deduplicate_by_score(hits), 1):
            ranks[hit.chunk_id] = min(rank, ranks.get(hit.chunk_id, rank))
    return ranks


def fuse_or_deduplicate(
    lists: RankedLists, config: RetrievalConfig, extra_weights: Mapping[RetrieverType, float],
) -> list[IndexWithScore]:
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

    # WeKnora prefers vector metadata (highest raw score), then the first keyword hit.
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
