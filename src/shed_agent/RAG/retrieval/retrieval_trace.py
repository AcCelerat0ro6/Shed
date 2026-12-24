"""文献检索与重排过程的可观测性追踪协议与摘要工具。

本模块为白盒透明面板及宿主监控系统（如 OpenTelemetry、Langfuse 或结构化日志）提供
统一的 Span 抽象与结果摘要生成器：
- 通过 ``RetrieveTracer`` / ``RetrieveSpan`` 与 ``current_retrieve_span`` 上下文变量，
  串联多库并发召回、图像池补抽、RRF 融合与多模态重排全链路诊断；
- 提供面向 BM25 与向量多通道公平轮询的命中预览摘要，避免高幅值 BM25 分数遮蔽向量命中。
"""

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

# 追踪 Span 默认记录的最大命中预览条目数，防止单次日志或监控上报载荷过大。
_DEFAULT_HIT_PREVIEW_LIMIT = 25

# 当前异步任务作用域内活跃的检索 Span，便于下游插件或诊断钩子关联同一调用链。
current_retrieve_span: ContextVar[RetrieveSpan | None] = ContextVar("retrieve_span", default=None)


# ---------------------------------------------------------------------------
# 追踪抽象协议与默认日志实现
# ---------------------------------------------------------------------------


class RetrieveTracer(Protocol):
    """检索追踪器协议，由宿主注入以对接自定义监控或可观测性后端。"""

    def start_span(self, name: str, inputs: Mapping[str, object], metadata: Mapping[str, object]) -> RetrieveSpan:
        """开启一个命名追踪 Span，记录结构化输入与元数据并返回可关闭句柄。"""
        ...


class RetrieveSpan(Protocol):
    """单次检索、重排或诊断阶段的追踪 Span 句柄协议。"""

    def finish(self, output: Mapping[str, object], error: BaseException | None) -> None:
        """结束当前 Span，上报结构化输出摘要与可选异常对象。"""
        ...


class LogTracer:
    """基于标准库 ``logging`` 的零依赖默认追踪器实现，以 DEBUG 级别输出耗时与快照。"""

    def start_span(self, name: str, inputs: Mapping[str, object], metadata: Mapping[str, object]) -> RetrieveSpan:
        logger.debug("starting %s", name, extra={"inputs": inputs, "metadata": metadata})
        return _LogSpan(name, monotonic())


# ---------------------------------------------------------------------------
# 检索与重排结果摘要构造工具
# ---------------------------------------------------------------------------


def summarize_retrieve_output(results: Sequence[RetrieveResult]) -> dict[str, object]:
    """汇总多通道召回结果用于追踪上报。

    每个通道列表内部先按分数降序（同分按 ``chunk_id`` 升序）排序，再跨列表轮询抽取最多
    25 条预览，确保无界 BM25 分值不会完全遮蔽 ``[0, 1]`` 区间的向量语义命中。

    Args:
        results: 多引擎、多通道返回的原始召回批次序列。

    Returns:
        包含各通道命中计数、轮询 Top 预览及分通道预览的结构化字典。
    """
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
    """生成送入重排模型前的候选段落预览列表，跳过稀疏列表中的 ``None`` 项。"""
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
    """按上限截断模型原始打分行列表，非正上限回退至默认预览条数。"""
    return rows[:limit if limit > 0 else _DEFAULT_HIT_PREVIEW_LIMIT]


def summarize_search_results(results: Sequence[SearchResult | None], limit: int) -> dict[str, object]:
    """按综合分数降序汇总最终检索结果预览，并附带重排前后得分对照与截断计数。"""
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


def truncate_runes(text: str, limit: int) -> str:
    """按 Unicode 码点数截断文本并在超出上限时追加省略号 ``...``。"""
    if limit <= 0:
        return ""
    return text if len(text) <= limit else text[:limit] + "..."


# ---------------------------------------------------------------------------
# 内部辅助类与格式化函数
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _LogSpan:
    """``LogTracer`` 使用的单次计时 Span 实现。"""

    name: str
    started_at: float

    def finish(self, output: Mapping[str, object], error: BaseException | None) -> None:
        logger.debug("finished %s", self.name, extra={
            "elapsed_seconds": monotonic() - self.started_at, "output": output, "error": repr(error) if error else None,
        })


def _preview(hit: IndexWithScore, rank: int) -> dict[str, object]:
    """将单条底层索引命中格式化为带排名与正文截断预览的字典。"""
    return {
        "rank": rank, "chunk_id": hit.chunk_id, "knowledge_id": hit.knowledge_id,
        "knowledge_base_id": hit.knowledge_base_id, "score": f"{hit.score:.4f}",
        "match_type": hit.match_type, "source_type": hit.source_type,
        "vector_score": f"{hit.vector_score:.4f}", "preview": truncate_runes(hit.content, 160),
    }
