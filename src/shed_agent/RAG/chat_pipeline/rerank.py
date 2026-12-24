"""文献检索流水线的 ``CHUNK_RERANK``（多模态重排）阶段插件。

本模块将底层通用重排引擎 ``retrieval.knowledgebase_search_rerank.rerank`` 接入事件流水线，
承担以下阶段编排职责：
- 配置与前提检查：解析重排开关、模型 ID、阈值与 Top-K，按需记录 ``DISABLED`` /
  ``NO_CANDIDATES`` / ``NO_MODEL`` / ``MODEL_UNAVAILABLE`` 诊断并优雅放行，不阻断对话；
- 派生问题实时屏蔽与纯图保底：实时查询候选所涉知识库的问题生成开关，并自动推导
  图表原件读取器（优先复用 ``ChunkImageReader``，其次回退至 ``KnowledgeImageReader``）；
- 追踪与截断记录：在独立 ``rerank`` Span 中上报段落预览、模型原始分、复合分与最终结果，
  并在候选数量收缩时调用 ``chat.record_retrieval_cut`` 记录首次截断规模；全部淘汰时返回
  ``ERR_SEARCH_NOTHING`` 触发上层兜底。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Protocol, cast, runtime_checkable

from ..retrieval.image_rerank import ImageLoader, image_keep_score_for
from ..retrieval.knowledge_image_reader import KnowledgeImageReader
from ..retrieval.knowledgebase_search import KnowledgeBaseRepository
from ..retrieval.knowledgebase_search_fanout import sanitize_for_log
from ..retrieval.knowledgebase_search_rerank import (
    DEFAULT_MAX_CANDIDATES, RerankModelService, RerankResult, RerankRunOptions, fallback_min_score,
    question_generation_off_ids, rerank, search_result_knowledge_base_ids,
)
from ..retrieval.knowledgebase_search_storegroup import SearchKnowledgeBase, SearchKnowledgeBaseRepository
from ..retrieval.retrieval_trace import (
    LogTracer, RetrieveTracer, current_retrieve_span, summarize_passage_previews, summarize_rank_scores,
    summarize_search_results, truncate_runes,
)
from ..retrieval.retriever_config import RetrievalConfig
from ..retrieval.search import SearchResult
from ..type.chatmanage import ChatManage, EventType, PipelineRequest, RetrievalStage
from ..type.qa import ExecutionContext, has_recall_threshold_override
from ..type.rerank import RerankDiagnostics, RerankOutcome
from .events import ERR_SEARCH_NOTHING, Next, PluginError, StagePlugin

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 核心重排阶段插件
# ---------------------------------------------------------------------------


@dataclass(kw_only=True)
class PluginRerank(StagePlugin):
    """检索与 QA 流水线的 ``CHUNK_RERANK`` 重排阶段插件。"""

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
        """处理 ``CHUNK_RERANK`` 事件：校验前置条件、拉取模型、执行多模态重排、上报追踪并记录截断。"""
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
        # 重置旧的重排结果，确保本阶段跳过或降级时下游插件读取到的是本轮原始召回结果。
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

        # 模型配置异常或已删除时降级保留原始检索顺序，避免单个重排服务故障阻断文献问答。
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
                # 重排模型调用异常时，保持原始召回顺序继续流转，保障检索可用性。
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
        # 阈值过滤、候选上限截断与 MMR Top-K 均会在 FILTER_TOP_K 前丢弃候选，在此记录首次截断规模。
        count = len(result.results)
        if count < candidate_count:
            chat.record_retrieval_cut(RetrievalStage.RERANK, candidate_count)
            logger.info("Rerank truncation stage=%s candidates=%d kept=%d dropped=%d",
                        RetrievalStage.RERANK, candidate_count, count, candidate_count - count)
        logger.info("Rerank output filtered_cnt=%d outcome=%s", count, diag.outcome)
        return await next()

    async def _skip_disabled_generated_questions(self, results: Sequence[SearchResult]) -> set[str]:
        """实时查询候选涉及知识库的问题生成开关，避免已关闭知识库的旧派生问题混入重排文本。"""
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
        # SearchResult 为不可变对象，通过该 ID 集合在重排段落构造与 MMR 分词中统一抑制派生问题。
        return question_generation_off_ids(libraries)


# ---------------------------------------------------------------------------
# 重排阶段依赖能力协议
# ---------------------------------------------------------------------------


@runtime_checkable
class ChunkImageReader(Protocol):
    """按检索结果读取关联分块首张图表原件字节的协议。"""

    async def read_chunk_image(self, result: SearchResult, /) -> bytes:
        """读取单条检索结果对应的首张图片原始字节。"""
        ...


@runtime_checkable
class RerankKnowledgeBaseService(Protocol):
    """重排阶段按 ID 批量读取知识库实时开关配置的服务协议。"""

    async def get_knowledge_bases_by_ids(self, kb_ids: Sequence[str]) -> Sequence[SearchKnowledgeBase]:
        """批量查询指定知识库的最新配置元数据。"""
        ...


# ---------------------------------------------------------------------------
# 内部重排参数解析、输入采样与 Span 输出构造辅助函数
# ---------------------------------------------------------------------------


def _rerank_settings(request: PipelineRequest) -> tuple[str, float, int, bool]:
    """解析请求中生效的重排模型 ID、相关性阈值、Top-K 以及是否禁用重排标志。"""
    search = request.search
    options = search.rerank
    disabled = (not request.enable_rerank) or (options is not None and not options.is_enabled)
    top_k = request.effective_rerank_top_k
    if options is None:
        return "", 0.0, top_k, disabled
    defaults = RetrievalConfig()
    threshold = options.threshold if options.threshold is not None else defaults.get_effective_rerank_threshold()
    return options.model_id, threshold, top_k, disabled


def _log_rerank_input_score_sample(results: Sequence[SearchResult]) -> None:
    """记录前 8 条送入重排模型的候选检索得分与匹配类型日志样本。"""
    limit = 8
    for index, row in enumerate(results[:limit]):
        if row is not None:
            logger.info("Rerank input_score index=%d chunk_id=%s score=%.4f match_type=%s",
                        index, row.id, row.score, row.match_type)
    if len(results) > limit:
        logger.info("Rerank input_score_summary total=%d logged=%d truncated=%d",
                    len(results), limit, len(results) - limit)


def _build_rerank_span_output(result: RerankResult, top_k: int) -> dict[str, object]:
    """构造重排阶段 ``RetrieveSpan`` 的结构化诊断输出（含段落预览、模型原始分与复合结果对比）。"""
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
