"""完整的 WeKnora HybridSearch 文本路径，供 Agent 或其他宿主复用。"""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import replace

from .hybrid_search import HybridSearchRecall
from .image_rerank import ImageLoader, image_keep_score_for
from .knowledge_image_reader import KnowledgeImageReader
from .knowledgebase_search_image import record_candidate_cut
from .knowledgebase_search_faq import apply_faq_post_processing
from .knowledgebase_search_fusion import RankedLists, classify_retrieval_results, fuse_or_deduplicate
from .knowledgebase_search_rerank import (
    DEFAULT_FALLBACK_MIN_SCORE, RerankModelService, RerankRunOptions, question_generation_off_ids, rerank,
    resolve_rerank_model, search_result_knowledge_base_ids,
)
from .knowledgebase_search_results import SearchResultRepository, process_search_results
from .knowledgebase_search_storegroup import SearchKnowledgeBase, SearchKnowledgeBaseRepository
from .retrieval_trace import LogTracer, RetrieveTracer
from .retriever import IndexWithScore, RetrieverType
from .retriever_config import DEFAULT_RETRIEVAL_TOP_K, RetrievalConfig
from .search import SearchParams, SearchResult, _MAX_RETRIEVAL_POOL_SIZE
from .type.rerank import ImageRerankDiagnostics, RerankDiagnostics, RerankOutcome, RetrievalMeta, RetrievalResult

logger = logging.getLogger(__name__)


class HybridSearchService:
    """实现 DocumentSearch，复用原始召回，按配置输出融合或重排结果。"""

    def __init__(
        self, *, recall: HybridSearchRecall, repo: SearchKnowledgeBaseRepository, results: SearchResultRepository,
        config: RetrievalConfig | None = None, rerank_models: RerankModelService | None = None,
        default_kb_id: str | None = None, extra_rrf_weights: Mapping[RetrieverType, float] | None = None,
        tracer: RetrieveTracer | None = None,
        load_image: ImageLoader | None = None,
    ) -> None:
        self._recall = recall
        self._repo = repo
        self._results = results
        self._load_image = load_image if load_image is not None else KnowledgeImageReader(repo)
        self._config = config if config is not None else RetrievalConfig()
        self._rerank_models = rerank_models
        self._default_kb_id = default_kb_id
        self._extra_rrf_weights = dict(extra_rrf_weights or {})
        self._tracer = tracer if tracer is not None else LogTracer()
        for channel, weight in self._extra_rrf_weights.items():
            if channel in (RetrieverType.VECTOR, RetrieverType.KEYWORDS) or not math.isfinite(weight) or weight <= 0:
                raise ValueError(f"invalid extra RRF channel or weight: {channel}")

    async def get_knowledge_bases_by_ids(self, kb_ids: Sequence[str]) -> Sequence[SearchKnowledgeBase]:
        return await self._repo.get_knowledge_bases_by_ids(kb_ids)

    async def read_chunk_image(self, row: SearchResult) -> bytes:
        """读取检索结果关联分块的首张图片字节（对应 WeKnora KnowledgeBaseService.ReadChunkImage）。"""
        return await self._load_image(row)

    async def get_query_embedding(self, kb_id: str, query_text: str) -> Sequence[float]:
        return await self._recall.get_query_embedding(kb_id, query_text)

    async def get_query_image_embedding(self, kb_id: str, image: bytes) -> Sequence[float]:
        return await self._recall.get_query_image_embedding(kb_id, image)

    async def search(self, params: SearchParams) -> list[SearchResult]:
        """通过现有 DocumentSearch 接口选定主库，并根据请求选择重排路径。"""
        params.validate()
        kb_id = params.primary_knowledge_base_id(self._default_kb_id)
        if not kb_id:
            raise ValueError("search requires a primary knowledge base")
        output = await self.hybrid_search_with_rerank(kb_id, params)
        return [row for row in output.results or () if row is not None]

    def _fuse(self, lists: RankedLists) -> list[IndexWithScore]:
        unknown = lists.keys() - {RetrieverType.VECTOR, RetrieverType.KEYWORDS} - self._extra_rrf_weights.keys()
        if unknown:
            raise ValueError(f"missing RRF weights for retrieval channels: {sorted(unknown)}")
        return fuse_or_deduplicate(lists, self._config, self._extra_rrf_weights)

    async def hybrid_search_candidates(
        self, kb_id: str, params: SearchParams, *, deadline: float | None = None,
    ) -> list[IndexWithScore]:
        """提取融合后的候选池。原文回填和最终截断由调用方完成。"""
        params = replace(params, match_count=params.effective_match_count)
        batch = await self._recall._recall(kb_id, params, deadline=deadline)
        lists = classify_retrieval_results(batch.results)
        if not lists:
            logger.info("no search results found")
            return []
        logger.info("result counts before fusion: %s",
                    {channel: sum(map(len, rows)) for channel, rows in lists.items()})
        return await apply_faq_post_processing(
            self._results, batch, self._fuse(lists), lists, params, self._fuse, deadline=deadline,
        )

    async def hybrid_search(
        self, kb_id: str, params: SearchParams, *, deadline: float | None = None,
    ) -> list[SearchResult]:
        hits = await self.hybrid_search_candidates(kb_id, params, deadline=deadline)
        if hits:
            record_candidate_cut(self._tracer, hits, params.effective_match_count)
        async with asyncio.timeout_at(deadline):
            return await process_search_results(
                self._results, hits, params.effective_match_count, params.skip_context_enrichment,
            )

    async def hybrid_search_with_rerank(
        self, kb_id: str, params: SearchParams, *, deadline: float | None = None,
    ) -> RetrievalResult:
        options = params.rerank
        if options is None or not options.is_enabled:
            rows = await self.hybrid_search(kb_id, params, deadline=deadline)
            diag = None if options is None else RerankDiagnostics(
                outcome=RerankOutcome.DISABLED, candidate_count=len(rows), result_count=len(rows),
            )
            return RetrievalResult(results=list(rows), meta=RetrievalMeta(rerank=diag))

        match_count = params.effective_match_count
        top_k = min(options.top_k or match_count, _MAX_RETRIEVAL_POOL_SIZE)
        async with asyncio.timeout_at(deadline):
            model_id, model_source = await resolve_rerank_model(
                self._rerank_models, options.model_id, self._config.rerank_model_id,
            )
        threshold = options.threshold
        if threshold is None:
            threshold = self._config.get_effective_rerank_threshold()
        diag = ImageRerankDiagnostics(model_id=model_id, model_source=model_source,
                                 threshold=threshold, effective_threshold=threshold)
        output = RetrievalResult(results=[], meta=RetrievalMeta(rerank=diag))
        hits = await self.hybrid_search_candidates(
            kb_id, replace(params, match_count=max(match_count, top_k)), deadline=deadline,
        )
        if not hits:
            diag.outcome = RerankOutcome.NO_CANDIDATES
            return output

        pool = hits[:_MAX_RETRIEVAL_POOL_SIZE]
        async with asyncio.timeout_at(deadline):
            candidates = await process_search_results(self._results, pool, max(top_k, DEFAULT_RETRIEVAL_TOP_K), True)
            diag.candidate_count = len(candidates)
            final = await self._rerank(params, candidates, top_k, diag)
            diag.result_count = len(final)
            logger.info("hybrid search rerank: model=%s(%s) outcome=%s candidates=%d results=%d",
                        model_id, model_source, diag.outcome, diag.candidate_count, diag.result_count)
            if final and not params.skip_context_enrichment:
                final = await self._enrich_reranked_results(pool, final)
        output.results = list(final)
        return output

    async def _rerank(
        self, params: SearchParams, candidates: list[SearchResult], top_k: int, diag: RerankDiagnostics,
    ) -> list[SearchResult]:
        if not candidates:
            diag.outcome = RerankOutcome.NO_CANDIDATES
            return []
        retrieval_order = candidates[:top_k]
        if not diag.model_id:
            diag.outcome = RerankOutcome.NO_MODEL
            return retrieval_order
        try:
            if self._rerank_models is None:
                raise LookupError("rerank model service is unavailable")
            model = await self._rerank_models.get_rerank_model(diag.model_id)
        except Exception as error:
            logger.warning("rerank model %s unavailable, keeping retrieval order", diag.model_id, exc_info=True)
            diag.outcome = RerankOutcome.MODEL_UNAVAILABLE
            diag.error = str(error)
            return retrieval_order
        ids = search_result_knowledge_base_ids(candidates)
        suppressed: set[str] = set()
        if ids:
            try:
                kbs = await self._repo.get_knowledge_bases_by_ids(ids)
            except Exception:
                logger.warning("failed to read question generation config for rerank", exc_info=True)
            else:
                suppressed = question_generation_off_ids(kbs)
        result = await rerank(
            model, params.query_text, candidates,
            RerankRunOptions(threshold=diag.threshold, top_k=top_k, fallback_min_score=DEFAULT_FALLBACK_MIN_SCORE,
                             load_image=self.read_chunk_image,
                             image_keep_score=image_keep_score_for(params.vector_threshold)),
            suppressed_questions=suppressed, diagnostics=diag, tracer=self._tracer,
        )
        return retrieval_order if diag.outcome == RerankOutcome.MODEL_ERROR else result.results

    async def _enrich_reranked_results(
        self, pool: Sequence[IndexWithScore], reranked: Sequence[SearchResult],
    ) -> list[SearchResult]:
        candidates = {hit.chunk_id: hit for hit in pool}
        by_id = {row.id: row for row in reranked if row.id in candidates}
        primary = [replace(candidates[row.id], score=row.score) for row in by_id.values()]
        revisions = {chunk_id: row.content_revision for chunk_id, row in by_id.items()}
        rows = await process_search_results(self._results, primary, len(primary), False, expected_revisions=revisions)
        for index, row in enumerate(rows):
            scored = by_id.get(row.id)
            if scored is not None and scored.content_revision == row.content_revision:
                rows[index] = scored
        return rows
