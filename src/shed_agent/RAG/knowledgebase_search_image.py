"""Per-store image admission, pool refill and diagnostics before score normalization."""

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
_IMAGE_THRESHOLD = 0.2
_SAMPLE_LIMIT = 10


async def apply_image_recall(
    groups: list[StoreGroup], kbs: Sequence[SearchKnowledgeBase], params: SearchParams, models: SearchModelService,
) -> list[StoreGroup]:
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
    params = []
    for request in group.base_params:
        depth, threshold = group.top_k, request.threshold
        if group.image_kb_ids and request.retriever_type == RetrieverType.VECTOR and not request.knowledge_type:
            depth = min(depth + depth // 2, _MAX_RETRIEVAL_POOL_SIZE)
            threshold = min(threshold, _IMAGE_THRESHOLD)
        params.append(replace(request, top_k=depth, threshold=threshold))
    return tuple(params)


def _drop_reason(hit: IndexWithScore | None, channel: RetrieverType, group: StoreGroup) -> str:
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
    return hit is not None and hit.source_type == SourceType.IMAGE and (
        channel == RetrieverType.KEYWORDS or hit.knowledge_base_id not in group.image_kb_ids
    )


def record_decision(tracer: RetrieveTracer | None, stage: str, channel: str, out: dict) -> None:
    name = ".".join(filter(None, ("diagnostics.retrieval", channel, stage)))
    logger.info("%s %s", name, out)
    (tracer or LogTracer()).start_span(name, {}, {
        "observation_kind": "diagnostic", "stage": stage, "sample_scope": "image_vectors",
    }).finish(out, None)


def _summarize(batch: RetrieveResult, group: StoreGroup) -> dict:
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


async def observed_pool(group: StoreGroup, params: Sequence[RetrieveParams], phase: str, deadline: float | None):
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
