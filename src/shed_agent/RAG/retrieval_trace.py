"""retrieve span 的输入和输出。调用方可以接入自己的追踪系统。"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from contextvars import ContextVar
from dataclasses import dataclass
from itertools import islice, zip_longest
from time import monotonic
from typing import TYPE_CHECKING, Protocol

from .retriever import IndexWithScore, RetrieveResult, RetrieverType

if TYPE_CHECKING:
    from .search import SearchResult

logger = logging.getLogger(__name__)
_DEFAULT_HIT_PREVIEW_LIMIT = 25


class RetrieveSpan(Protocol):
    def finish(self, output: Mapping[str, object], error: BaseException | None) -> None: ...


current_retrieve_span: ContextVar[RetrieveSpan | None] = ContextVar("retrieve_span", default=None)


class RetrieveTracer(Protocol):
    def start_span(self, name: str, inputs: Mapping[str, object], metadata: Mapping[str, object]) -> RetrieveSpan: ...


@dataclass(slots=True)
class _LogSpan:
    name: str
    started_at: float

    def finish(self, output: Mapping[str, object], error: BaseException | None) -> None:
        logger.debug("finished %s", self.name, extra={
            "elapsed_seconds": monotonic() - self.started_at, "output": output, "error": repr(error) if error else None,
        })


class LogTracer:
    def start_span(self, name: str, inputs: Mapping[str, object], metadata: Mapping[str, object]) -> RetrieveSpan:
        logger.debug("starting %s", name, extra={"inputs": inputs, "metadata": metadata})
        return _LogSpan(name, monotonic())


def truncate_runes(text: str, limit: int) -> str:
    if limit <= 0:
        return ""
    return text if len(text) <= limit else text[:limit] + "..."


def _preview(hit: IndexWithScore, rank: int) -> dict[str, object]:
    return {
        "rank": rank, "chunk_id": hit.chunk_id, "knowledge_id": hit.knowledge_id,
        "knowledge_base_id": hit.knowledge_base_id, "score": f"{hit.score:.4f}",
        "match_type": hit.match_type, "source_type": hit.source_type,
        "vector_score": f"{hit.vector_score:.4f}", "preview": truncate_runes(hit.content, 160),
    }


def summarize_retrieve_output(results: Sequence[RetrieveResult]) -> dict[str, object]:
    """各列表内按分数排序，再轮询取 25 个预览，避免 BM25 分值遮蔽向量结果。"""
    limit = _DEFAULT_HIT_PREVIEW_LIMIT
    counts: dict[RetrieverType, int] = {}
    by_retriever = []
    top_by_retriever = []
    ranked_lists = []
    for batch in results:
        count = len(batch.results)
        channel = batch.retriever_type
        counts[channel] = counts.get(channel, 0) + count
        info = {"engine": batch.retriever_engine_type, "retriever": channel}
        by_retriever.append({**info, "count": count})
        if count:
            ordered = sorted(batch.results, key=lambda hit: (-hit.score, hit.chunk_id))
            previews = [_preview(hit, i) for i, hit in enumerate(ordered[:limit], 1)]
            top_by_retriever.append({**info, "count": count, "top_hits": previews})
            ranked_lists.append([{**info, **row} for row in previews])

    round_robin = (hit for row in zip_longest(*ranked_lists) for hit in row if hit is not None)
    top = [{**hit, "rank": i} for i, hit in enumerate(islice(round_robin, limit), 1)]
    return {
        "total_hits": sum(counts.values()), "vector_hits": counts.get(RetrieverType.VECTOR, 0),
        "keyword_hits": sum(n for channel, n in counts.items() if channel != RetrieverType.VECTOR),
        "group_count": len(results),
        "by_retriever": by_retriever, "top_hits": top, "top_hits_by_retriever": top_by_retriever,
        "top_hits_strategy": "round_robin_by_retriever",
    }


def summarize_passage_previews(
    candidates: Sequence[SearchResult | None], passages: Sequence[str], limit: int,
) -> list[dict[str, object]]:
    if limit <= 0:
        limit = _DEFAULT_HIT_PREVIEW_LIMIT
    entries = ((index, row, passage) for index, (row, passage) in enumerate(zip(candidates, passages)) if row is not None)
    return [
        {"index": index, "chunk_id": row.id, "knowledge_id": row.knowledge_id,
         "knowledge_title": row.knowledge_title, "retrieval_score": f"{row.score:.4f}",
         "match_type": row.match_type, "chunk_type": row.chunk_type,
         "vector_score": f"{row.vector_score:.4f}", "preview": truncate_runes(passage, 160)}
        for index, row, passage in islice(entries, limit)
    ]


def summarize_rank_scores(rows: list[dict[str, object]], limit: int) -> list[dict[str, object]]:
    return rows[:limit if limit > 0 else _DEFAULT_HIT_PREVIEW_LIMIT]


def summarize_search_results(results: Sequence[SearchResult | None], limit: int) -> dict[str, object]:
    if limit <= 0:
        limit = _DEFAULT_HIT_PREVIEW_LIMIT
    ordered = sorted((row for row in results if row is not None), key=lambda row: (-row.score, row.id))
    hits = []
    for rank, row in enumerate(ordered[:limit], 1):
        hit: dict[str, object] = {
            "rank": rank, "chunk_id": row.id, "knowledge_id": row.knowledge_id,
            "knowledge_title": row.knowledge_title, "composite_score": f"{row.score:.4f}",
            "match_type": row.match_type, "chunk_type": row.chunk_type,
            "vector_score": f"{row.vector_score:.4f}", "preview": truncate_runes(row.content, 160),
        }
        metadata = row.metadata or {}
        if "base_score" in metadata:
            hit["retrieval_score"] = metadata["base_score"]
        if "model_score" in metadata:
            hit["model_score"] = metadata["model_score"]
        hits.append(hit)
    summary: dict[str, object] = {"count": len(ordered), "top_hits": hits}
    if len(ordered) > limit:
        summary["truncated"] = len(ordered) - limit
    return summary
