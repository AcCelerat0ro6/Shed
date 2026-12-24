"""单存储组内的图像向量召回准入、候选池按需补抽与全链路诊断上报。

当文献库开启多模态图像向量检索（``image_vector_enabled``）且嵌入模型支持跨模态编码时，
文本分块与论文图表向量共存于同一向量索引池。为避免以下两类失衡：
1. 跨模态图文余弦相似度通常低于纯文本相似度，若共用高文本阈值会漏召回关键实验图；
2. 未开启图像检索的知识库或在 BM25 通道中误返的 ``IMAGE`` 条目会挤占文本候选名额；

本模块在跨引擎分数归一化之前执行：
- 准入扩展：将向量池深度放大至 1.5 倍并将下推阈值放宽至 ``min(vector_threshold, 0.2)``；
- 动态补抽（Refill）：若过滤掉非准入图像后有效候选数不足，按 2 倍步长自动扩大 ``top_k`` 补抽；
- 精细过滤与诊断：分别按文本阈值与图像阈值筛选，并在每阶段上报图像留存/淘汰样本至追踪器。
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING

from .embedder import as_image_embedder
from .retrieval_trace import LogTracer, RetrieveTracer
from .retriever import IndexWithScore, RetrieveParams, RetrieveResult, RetrieverType, SourceType
from .search import SearchParams, _MAX_RETRIEVAL_POOL_SIZE

if TYPE_CHECKING:
    from .knowledgebase_search_fanout import StoreGroup
    from .knowledgebase_search_storegroup import SearchKnowledgeBase, SearchModelService

logger = logging.getLogger(__name__)

# 跨模态图像向量召回的默认保底相似度阈值，低于常规纯文本阈值以提升论文图表召回率。
_IMAGE_THRESHOLD = 0.2
# 单次诊断 Span 内最多记录的图像候选样本条数。
_SAMPLE_LIMIT = 10


# ---------------------------------------------------------------------------
# 公开图像召回准入、补抽过滤与诊断入口
# ---------------------------------------------------------------------------


async def apply_image_recall(
    groups: list[StoreGroup], kbs: Sequence[SearchKnowledgeBase], params: SearchParams, models: SearchModelService,
) -> list[StoreGroup]:
    """探测目标知识库与嵌入模型是否具备图像向量召回条件，并为命中的存储组写入准入集合。

    当向量通道关闭、无知识库开启 ``image_vector_enabled``、或模型不支持 ``ImageEmbedder`` 时，
    原样返回输入 ``groups``，退化为纯文本召回。
    """
    opted_in = [kb for kb in kbs if kb.image_vector_enabled and kb.has_embedding_model]
    if params.disable_vector_match or not opted_in:
        return groups
    try:
        model = await models.get_embedding_model(opted_in[0].embedding_model_id)
    except Exception:
        logger.warning("cannot resolve image embedding model, using text recall", exc_info=True)
        return groups
    if as_image_embedder(model) is None:
        return groups
    ids = frozenset(kb.id for kb in opted_in)
    result = []
    for group in groups:
        members = ids.intersection(group.kb_ids)
        if members:
            group = replace(group, image_kb_ids=members, vector_threshold=params.vector_threshold)
        result.append(group)
    return result


def group_params(group: StoreGroup) -> tuple[RetrieveParams, ...]:
    """为指定存储组派生单轮执行的检索参数。

    对开启了图像向量召回的普通文档向量通道：
    - 将候选池深度扩大为 ``1.5 * top_k``（受 ``_MAX_RETRIEVAL_POOL_SIZE`` 封顶），为图表留出余量；
    - 将底层向量下推阈值放宽至 ``min(request.threshold, 0.2)``，随后在过滤阶段对文本与图像分治裁决。
    """
    params = []
    for request in group.base_params:
        depth, threshold = group.top_k, request.threshold
        if group.image_kb_ids and request.retriever_type == RetrieverType.VECTOR and not request.knowledge_type:
            depth = min(depth + depth // 2, _MAX_RETRIEVAL_POOL_SIZE)
            threshold = min(threshold, _IMAGE_THRESHOLD)
        params.append(replace(request, top_k=depth, threshold=threshold))
    return tuple(params)


async def observed_pool(group: StoreGroup, params: Sequence[RetrieveParams], phase: str, deadline: float | None):
    """执行存储组底层检索，并按通道上报初始/补抽候选池中的图像命中统计诊断。"""
    rows, error = await group.engine.retrieve(params, deadline=deadline)
    for batch in rows:
        requests = [{"top_k": p.top_k, "threshold": p.threshold, "knowledge_type": p.knowledge_type}
                    for p in params if p.retriever_type == batch.retriever_type]
        out = _summarize(batch, group)
        if len(requests) == 1:
            out["pool_limit_reached"] = len(batch.results) >= requests[0]["top_k"]
        out.update(phase=phase, requests=requests, engine=batch.retriever_engine_type, retriever=batch.retriever_type,
                   kb_ids=group.kb_ids, image_kb_ids=sorted(group.image_kb_ids),
                   result_complete=error is None and batch.error is None,
                   unreturned_images="未知：受限于引擎阈值、top_k 或无符合条件的已索引图像")
        record_decision(group.tracer, "result_pool." + phase, batch.retriever_type, out)
    return rows, error


async def refill_and_filter(
    group: StoreGroup, params: Sequence[RetrieveParams], rows: list[RetrieveResult], deadline: float | None,
) -> list[RetrieveResult]:
    """在剔除被拒图像造成候选名额缺口时自动倍增补抽，随后执行最终图文双阈值过滤。

    处理步骤：
        1. 若向量或关键词主通道中存在被策略丢弃的图像命中（未开启图像召回的库或关键词通道中的图像）
           且池子已满、保留条数不足目标 ``top_k``，则以 2 倍步长循环补抽直至补足或达到池上限；
        2. 补抽完成后按原目标有效名额截断多余尾部；
        3. 在最终过滤前将向量通道的原始得分写入 ``hit.vector_score``（保证归一化前保留原始相似度），
           上报过滤决策诊断并就地过滤每个批次的 ``results``。
    """
    for channel in (RetrieverType.VECTOR, RetrieverType.KEYWORDS):
        request = next((p for p in params if p.retriever_type == channel and not p.knowledge_type), None)
        index = next((i for i, row in enumerate(rows) if row.retriever_type == channel
                      and any(_dropped_image(hit, channel, group) for hit in row.results)), None)
        if request is None or index is None:
            continue
        want = request.top_k
        refilled = False
        while request.top_k < _MAX_RETRIEVAL_POOL_SIZE:
            hits = rows[index].results
            if len(hits) < request.top_k or sum(not _dropped_image(h, channel, group) for h in hits) >= want:
                break
            request = replace(request, top_k=min(2 * request.top_k, _MAX_RETRIEVAL_POOL_SIZE))
            more, error = await observed_pool(group, (request,), "refill", deadline)
            if error is not None or len(more) != 1 or more[0].error is not None:
                logger.warning("image refill incomplete, retaining smaller %s pool (top_k=%d)", channel, request.top_k)
                break
            rows[index] = more[0]
            refilled = True
        if refilled:
            kept = 0
            for pos, hit in enumerate(rows[index].results):
                kept += not _dropped_image(hit, channel, group)
                if kept == want:
                    del rows[index].results[pos + 1:]
                    break

    for batch in rows:
        out = _summarize(batch, group)
        out.update(retriever=batch.retriever_type, kb_ids=group.kb_ids)
        record_decision(group.tracer, "filter_decision", batch.retriever_type, out)
        kept_hits = []
        for hit in batch.results:
            if hit is not None and batch.retriever_type == RetrieverType.VECTOR:
                hit.vector_score = hit.score
            if not _drop_reason(hit, batch.retriever_type, group):
                kept_hits.append(hit)
        batch.results[:] = kept_hits
    return rows


def record_candidate_cut(tracer: RetrieveTracer, hits: Sequence[IndexWithScore], limit: int) -> None:
    """记录 RRF 融合后按 ``match_count`` 截断候选池时，图像命中的留存与淘汰诊断信息。"""
    samples = []
    count = kept = 0
    for rank, hit in enumerate(hits, 1):
        if hit.source_type != SourceType.IMAGE:
            continue
        count += 1
        kept += rank <= limit
        if len(samples) < _SAMPLE_LIMIT:
            samples.append({"rank": rank, "chunk_id": hit.chunk_id, "vector_score": f"{hit.vector_score:.4f}",
                            "fusion_score": f"{hit.score:.4f}", "decision": "kept" if rank <= limit else "match_count_cut"})
    record_decision(tracer, "fusion.candidate_selection", "", {
        "input_count": len(hits), "match_count": limit, "output_count": min(len(hits), limit),
        "input_image_count": count, "output_image_count": kept, "dropped_image_count": count - kept,
        "image_samples": samples, "image_samples_truncated": count - len(samples),
    })


def record_decision(tracer: RetrieveTracer | None, stage: str, channel: str, out: dict) -> None:
    """将图像召回/过滤/截断阶段的诊断字典输出至日志与 ``RetrieveTracer`` Span。"""
    name = ".".join(filter(None, ("diagnostics.retrieval", channel, stage)))
    logger.info("%s %s", name, out)
    (tracer or LogTracer()).start_span(name, {}, {
        "observation_kind": "diagnostic", "stage": stage, "sample_scope": "image_vectors",
    }).finish(out, None)


# ---------------------------------------------------------------------------
# 内部图像过滤裁决与统计汇总辅助函数
# ---------------------------------------------------------------------------


def _drop_reason(hit: IndexWithScore | None, channel: RetrieverType, group: StoreGroup) -> str:
    """判断单条召回命中是否应被过滤，返回空串表示保留，非空字符串表示淘汰原因码。"""
    if hit is None:
        return "nil_hit"
    image = hit.source_type == SourceType.IMAGE
    if channel == RetrieverType.KEYWORDS and image:
        return "duplicate_image_keyword"
    if channel == RetrieverType.VECTOR:
        if image:
            if hit.knowledge_base_id not in group.image_kb_ids:
                return "image_recall_disabled"
            if not hit.score >= min(group.vector_threshold, _IMAGE_THRESHOLD):
                return "below_image_threshold"
        elif group.image_kb_ids and not hit.score >= group.vector_threshold:
            return "below_text_threshold"
    return ""


def _dropped_image(hit: IndexWithScore, channel: RetrieverType, group: StoreGroup) -> bool:
    """判断命中是否属于会触发候选池补抽的非准入图像条目（不因低相似度触发补抽）。"""
    return hit is not None and hit.source_type == SourceType.IMAGE and (
        channel == RetrieverType.KEYWORDS or hit.knowledge_base_id not in group.image_kb_ids
    )


def _summarize(batch: RetrieveResult, group: StoreGroup) -> dict:
    """统计单批召回结果中的分数范围、过滤决策分布及前 10 条图像命中样本。"""
    reasons: Counter[str] = Counter()
    samples = []
    scores = []
    images = kept = 0
    for rank, hit in enumerate(batch.results, 1):
        reason = _drop_reason(hit, batch.retriever_type, group) or "kept"
        reasons[reason] += 1
        if hit is None:
            continue
        scores.append(hit.score)
        if hit.source_type == SourceType.IMAGE:
            images += 1
            kept += reason == "kept"
            if len(samples) < _SAMPLE_LIMIT:
                samples.append({"pool_rank": rank, "chunk_id": hit.chunk_id, "knowledge_id": hit.knowledge_id,
                                "raw_score": f"{hit.score:.4f}", "filter_decision": reason})
    out = {"returned_count": len(batch.results), "returned_image_count": images, "image_count_passing_filter": kept,
           "filter_decision_counts": dict(reasons), "has_returned_scores": bool(scores),
           "returned_min_score": str(min(scores, default=0)), "returned_max_score": str(max(scores, default=0)),
           "image_recall_enabled": bool(group.image_kb_ids), "image_samples": samples,
           "image_samples_truncated": images - len(samples)}
    if group.image_kb_ids:
        out.update(text_threshold=group.vector_threshold, image_threshold=min(group.vector_threshold, _IMAGE_THRESHOLD))
    return out
