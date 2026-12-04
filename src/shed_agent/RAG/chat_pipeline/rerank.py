"""检索流水线的 CHUNK_RERANK（重排）阶段，参照 WeKnora chat_pipeline/rerank.go 实现。"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol, cast, runtime_checkable

from ..image_rerank import ImageLoader, image_keep_score_for
from ..knowledge_image_reader import KnowledgeImageReader
from ..knowledgebase_search import KnowledgeBaseRepository
from ..knowledgebase_search_fanout import sanitize_for_log
from ..knowledgebase_search_rerank import (
    DEFAULT_MAX_CANDIDATES, RerankModelService, RerankResult, RerankRunOptions, fallback_min_score,
    question_generation_off_ids, rerank, search_result_knowledge_base_ids,
)
from ..knowledgebase_search_storegroup import SearchKnowledgeBase, SearchKnowledgeBaseRepository
from ..retrieval_trace import (
    LogTracer, RetrieveTracer, current_retrieve_span, summarize_passage_previews, summarize_rank_scores,
    summarize_search_results, truncate_runes,
)
from ..retriever_config import RetrievalConfig
from ..search import SearchResult
from ..type.chatmanage import ChatManage, EventType, PipelineRequest, RetrievalStage
from ..type.qa import ExecutionContext, has_recall_threshold_override
from ..type.rerank import PipelineRerankOptions, RerankDiagnostics, RerankOutcome
from .events import ERR_SEARCH_NOTHING, Next, PluginError, StagePlugin

logger = logging.getLogger(__name__)


@runtime_checkable
class ChunkImageReader(Protocol):
    """按检索结果读取关联分块首张图片的协议（对应 WeKnora KnowledgeBaseService.ReadChunkImage）。"""

    async def read_chunk_image(self, result: SearchResult, /) -> bytes: ...


@runtime_checkable
class RerankKnowledgeBaseService(Protocol):
    """重排阶段查询知识库实时配置的协议（对应 WeKnora GetKnowledgeBasesByIDsOnly）。"""

    async def get_knowledge_bases_by_ids(self, kb_ids: Sequence[str]) -> Sequence[SearchKnowledgeBase]: ...


def _rerank_settings(request: PipelineRequest) -> tuple[str, float, int, bool]:
    """解析请求中的重排模型 ID、阈值、top_k 以及是否显式禁用重排。"""
    search = request.search
    options = search.rerank
    disabled = (not request.enable_rerank) or (options is not None and not options.is_enabled)
    top_k = request.effective_rerank_top_k
    if options is None:
        return "", 0.0, top_k, disabled
    if isinstance(options, PipelineRerankOptions):
        # 对话/流水线配置已完成解析，包含显式 0 阈值。
        return options.model_id, options.threshold if options.threshold is not None else 0.0, top_k, disabled
    defaults = RetrievalConfig()
    threshold = options.threshold if options.threshold is not None else defaults.get_effective_rerank_threshold()
    return options.model_id, threshold, top_k, disabled


def _log_rerank_input_score_sample(results: Sequence[SearchResult]) -> None:
    """记录前 8 条重排候选的输入检索分数摘要（对应 WeKnora logRerankInputScoreSample）。"""
    limit = 8
    for index, row in enumerate(results[:limit]):
        if row is not None:
            logger.info("Rerank input_score index=%d chunk_id=%s score=%.4f match_type=%s",
                        index, row.id, row.score, row.match_type)
    if len(results) > limit:
        logger.info("Rerank input_score_summary total=%d logged=%d truncated=%d",
                    len(results), limit, len(results) - limit)


def _build_rerank_span_output(result: RerankResult, top_k: int) -> dict[str, object]:
    """构建重排追踪 Span 的结构化输出载荷（对应 WeKnora buildRerankSpanOutput）。"""
    candidates, passages, model_scores = result.candidates, result.passages, result.model_scores
    model_rows = []
    for rank, score in enumerate(model_scores, 1):
        index = score.index
        row: dict[str, object] = {"rank": rank, "index": index, "model_score": score.relevance_score}
        if 0 <= index < len(candidates):
            candidate = candidates[index]
            row.update(chunk_id=candidate.id, knowledge_id=candidate.knowledge_id,
                       knowledge_title=candidate.knowledge_title, match_type=candidate.match_type,
                       retrieval_score=candidate.score)
            if index < len(passages):
                row["preview"] = truncate_runes(passages[index], 160)
        model_rows.append(row)

    diag = result.diagnostics
    output: dict[str, object] = {
        "candidate_count": len(candidates), "model_result_count": len(model_scores),
        "composite_count": len(result.scored), "final_count": len(result.results),
        "threshold": diag.threshold, "effective_threshold": diag.effective_threshold,
        "rerank_top_k": top_k, "outcome": diag.outcome,
        "threshold_degraded": diag.outcome == RerankOutcome.THRESHOLD_DEGRADED,
        "passages_preview": summarize_passage_previews(candidates, passages, 25),
        "model_scores": summarize_rank_scores(model_rows, 50),
        "composite_results": summarize_search_results(result.scored, 25),
        "final_results": summarize_search_results(result.results, 25),
    }
    if len(model_scores) > 50:
        output["model_scores_truncated"] = len(model_scores) - 50
    return output


@dataclass(kw_only=True)
class PluginRerank(StagePlugin):
    """对话与检索流水线的重排插件（对应 WeKnora chat_pipeline.PluginRerank）。"""

    model_service: RerankModelService | None = None
    kb_service: SearchKnowledgeBaseRepository | RerankKnowledgeBaseService | None = None
    load_image: ImageLoader | None = None
    tracer: RetrieveTracer = field(default_factory=LogTracer)

    events = (EventType.CHUNK_RERANK,)

    def __post_init__(self) -> None:
        if self.load_image is None and self.kb_service is not None:
            if isinstance(self.kb_service, ChunkImageReader):
                self.load_image = self.kb_service.read_chunk_image
            elif callable(getattr(self.kb_service, "get_knowledge_base_by_id", None)):
                self.load_image = KnowledgeImageReader(cast(KnowledgeBaseRepository, self.kb_service))

    async def on_event(self, ctx: ExecutionContext, event: EventType, chat: ChatManage, next: Next) -> PluginError | None:
        """处理 CHUNK_RERANK 事件：校验前提、拉取模型、执行重排、写入诊断并记录截断。"""
        if not chat.needs_retrieval():
            return await next()
        ctx.check_cancelled()
        request, state = chat.request, chat.state
        model_id, threshold, top_k, disabled = _rerank_settings(request)
        query = state.rewrite_query if state.rewrite_query.strip() else request.search.query_text
        results = [row for row in state.search_result or () if row is not None]
        candidate_count = len(results)
        effective_model_id = "" if disabled else model_id
        logger.info("Rerank input session_id=%s candidate_cnt=%d rerank_model=%s rerank_thresh=%s rewrite_query=%s",
                    request.session_id, candidate_count, effective_model_id, threshold, sanitize_for_log(query))
        diag = RerankDiagnostics(model_id=effective_model_id, threshold=threshold, effective_threshold=threshold,
                                 candidate_count=candidate_count, result_count=candidate_count)
        state.rerank_diagnostics = diag
        # 重跑此阶段时，跳过或降级的下游插件应读取本次召回结果。
        state.rerank_result = None
        if disabled:
            diag.outcome = RerankOutcome.DISABLED
            logger.info("Rerank skip reason=rerank_disabled")
            return await next()
        if not results:
            diag.outcome = RerankOutcome.NO_CANDIDATES
            logger.info("Rerank skip reason=empty_search_result")
            return await next()
        if not model_id:
            diag.outcome = RerankOutcome.NO_MODEL
            logger.warning("Rerank skip reason=empty_model_id")
            return await next()

        # 模型无法加载（已删除或配置异常）时降级保留原始检索顺序，而非阻断当前回合。
        try:
            if self.model_service is None:
                raise LookupError("rerank model service is unavailable")
            model = await self.model_service.get_rerank_model(model_id)
            if model is None:
                raise LookupError(f"rerank model {model_id!r} is unavailable")
        except Exception as error:
            ctx.check_cancelled()
            diag.outcome = RerankOutcome.MODEL_UNAVAILABLE
            diag.error = str(error)
            logger.warning("Rerank get_model_fallback model_id=%s error=%s", model_id, diag.error)
            return await next()
        ctx.check_cancelled()

        span = self.tracer.start_span("rerank", {
            "query": query, "candidate_count": candidate_count, "rerank_model_id": model_id,
            "threshold": threshold, "rerank_top_k": top_k,
        }, {"session_id": request.session_id})
        token = current_retrieve_span.set(span)
        try:
            _log_rerank_input_score_sample(results)
            suppressed = await self._skip_disabled_generated_questions(results)
            ctx.check_cancelled()
            targets = request.search_targets or state.resolved_search_targets
            explicit_scope = has_recall_threshold_override(targets)
            options = RerankRunOptions(
                threshold=threshold, top_k=max(1, top_k), max_candidates=max(DEFAULT_MAX_CANDIDATES, top_k),
                fallback_min_score=fallback_min_score(explicit_scope),
                image_keep_score=image_keep_score_for(request.search.vector_threshold), load_image=self.load_image,
            )
            result = await rerank(model, query, results, options,
                                  suppressed_questions=suppressed, diagnostics=diag, tracer=self.tracer)
            ctx.check_cancelled()
            if diag.outcome == RerankOutcome.MODEL_ERROR:
                # 重排模型调用失败时，回退至原始检索结果以保障流水线可用。
                logger.warning("Rerank api_error_fallback error=%s candidate_cnt=%d", diag.error, diag.candidate_count)
                span_output = {"stage": "api_error_fallback", "candidate_count": diag.candidate_count, "error": diag.error}
            else:
                state.rerank_result = result.results
                for rank, row in enumerate(result.scored[:3], 1):
                    logger.info("Rerank composite_top rank=%d chunk_id=%s base_score=%s final_score=%.4f",
                                rank, row.id, (row.metadata or {}).get("base_score", ""), row.score)
                span_output = _build_rerank_span_output(result, top_k)
        except BaseException as error:
            span.finish({}, error)
            raise
        else:
            span.finish(span_output, None)
        finally:
            current_retrieve_span.reset(token)

        if diag.outcome == RerankOutcome.MODEL_ERROR:
            return await next()
        if not result.results:
            logger.warning("Rerank output filtered_cnt=0 outcome=%s top_score=%s threshold=%s",
                           diag.outcome, diag.top_score, diag.effective_threshold)
            return ERR_SEARCH_NOTHING
        # 阈值过滤、候选上限和 MMR top-k 均会在 FILTER_TOP_K 前丢弃候选，在此记录首次截断。
        count = len(result.results)
        if count < candidate_count:
            chat.record_retrieval_cut(RetrievalStage.RERANK, candidate_count)
            logger.info("Rerank truncation stage=%s candidates=%d kept=%d dropped=%d",
                        RetrievalStage.RERANK, candidate_count, count, candidate_count - count)
        logger.info("Rerank output filtered_cnt=%d outcome=%s", count, diag.outcome)
        return await next()

    async def _skip_disabled_generated_questions(self, results: Sequence[SearchResult]) -> set[str]:
        """实时查询知识库的问题生成开关，避免其他召回路并入的已关闭派生问题混入重排段落。"""
        if self.kb_service is None or not results:
            return set()
        ids = search_result_knowledge_base_ids(results)
        if not ids:
            return set()
        try:
            libraries = await self.kb_service.get_knowledge_bases_by_ids(ids)
        except Exception as error:
            logger.warning("Rerank question_generation_lookup error=%s", error)
            return set()
        # SearchResult 不可变，共享重排器通过该集合在段落拼接与 MMR 中同步屏蔽派生问题。
        return question_generation_off_ids(libraries)
