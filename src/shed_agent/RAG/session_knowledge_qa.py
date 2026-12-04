"""KnowledgeQA setup and KnowledgeQAByEvent dispatch, independent of the host transport."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Sequence
from contextlib import AbstractAsyncContextManager, AsyncExitStack
from dataclasses import replace
from time import monotonic
from typing import Protocol

from .chat_pipeline import EventManager, PipelinePlugins
from .chat_pipeline.events import ERR_SEARCH_NOTHING, PluginError
from .chat_pipeline.progress import StageProgress, emit, is_retrieval_stage
from .chat_pipeline.web_search import DEFAULT_WEB_SEARCH_MAX_RESULTS
from .knowledgebase_search_rerank import resolve_rerank_model
from .qa_config import ConversationConfig, apply_agent_overrides, language_name, reasoning_level
from .qa_fallback import FallbackModelService, event_id, handle_fallback
from .qa_resolution import (
    QAKnowledgeBaseRepository, QAKnowledgeRepository, QAModelService, build_search_targets,
    lookup_model, resolve_chat_model_id, resolve_knowledge_bases,
)
from .retrieval_trace import LogTracer, RetrieveTracer, current_retrieve_span
from .search import SearchParams
from .type.chatmanage import ChatManage, EventType, PipelineBuilder, PipelineRequest, PipelineState
from .type.qa import EventEmitter, ExecutionContext, PipelineContext, QARequest
from .type.rerank import PipelineRerankOptions

logger = logging.getLogger(__name__)


class TurnGuard(Protocol):
    async def reject_send_if_rewinding(self, ctx: ExecutionContext, session_id: str) -> None: ...
    def hold_turn(self, ctx: ExecutionContext, session_id: str) -> AbstractAsyncContextManager[ExecutionContext]: ...


def build_qa_pipeline(request: PipelineRequest) -> list[EventType]:
    builder = (PipelineBuilder().add_if(request.max_rounds > 0, EventType.LOAD_HISTORY)
               .add(EventType.MEMORY_RECALL))
    if request.has_knowledge_scope() or request.web_search_enabled:
        (builder.add(EventType.QUERY_UNDERSTAND)
         .add(EventType.CHUNK_SEARCH_PARALLEL)
         .add(EventType.CHUNK_RERANK)
         .add_if(request.web_search_enabled, EventType.WEB_FETCH)
         .add(EventType.CHUNK_MERGE)
         .add(EventType.FILTER_TOP_K)
         .add(EventType.INTO_CHAT_MESSAGE))
    return builder.add(EventType.CHAT_COMPLETION_STREAM).build()


class KnowledgeQAService:
    def __init__(
        self, *, libraries: QAKnowledgeBaseRepository, knowledge: QAKnowledgeRepository, models: QAModelService,
        config: ConversationConfig | None = None, event_manager: EventManager | None = None,
        plugins: PipelinePlugins | None = None, tracer: RetrieveTracer | None = None, turn_guard: TurnGuard | None = None,
        fallback_model: FallbackModelService | None = None, default_rerank_model_id: str = "",
        default_web_search_provider_id: str = "", default_web_search_max_results: int = DEFAULT_WEB_SEARCH_MAX_RESULTS,
        default_web_search_include_date: bool = False,
    ) -> None:
        self.libraries = libraries
        self.knowledge = knowledge
        self.models = models
        self.config = config or ConversationConfig()
        self.event_manager = event_manager if event_manager is not None else EventManager()
        if plugins is not None:
            plugins.register(self.event_manager)
        self.tracer = tracer or LogTracer()
        self.turn_guard = turn_guard
        self.fallback_model = fallback_model
        self.default_rerank_model_id = default_rerank_model_id
        self.default_web_search_provider_id = default_web_search_provider_id
        self.default_web_search_max_results = (
            default_web_search_max_results if default_web_search_max_results > 0 else DEFAULT_WEB_SEARCH_MAX_RESULTS
        )
        self.default_web_search_include_date = default_web_search_include_date
        self._response_streams: set[asyncio.Task[None]] = set()

    async def knowledge_qa(
        self, ctx: ExecutionContext, req: QARequest, event_bus: EventEmitter | None = None,
    ) -> ChatManage:
        """Dispatch one turn. A service-owned guard covers any stream started by that turn."""
        async with AsyncExitStack() as stack:
            owns_turn = False
            if self.turn_guard is not None and not req.turn_lease_held:
                await self.turn_guard.reject_send_if_rewinding(ctx, req.session_id)
                ctx = await stack.enter_async_context(self.turn_guard.hold_turn(ctx, req.session_id))
                owns_turn = True

            span = self.tracer.start_span("qa.setup", {}, {"session_id": req.session_id})
            token = current_retrieve_span.set(span)
            try:
                chat = await self._prepare(ctx, req, event_bus)
                stages = build_qa_pipeline(chat.request)
            except BaseException as exc:
                span.finish({}, exc)
                raise
            else:
                span.finish({"stages": len(stages), "knowledge_base_ids": chat.request.search.knowledge_base_ids,
                             "search_targets": len(chat.request.search_targets)}, None)
            finally:
                current_retrieve_span.reset(token)
            if req.custom_agent and req.custom_agent.memory_enabled is False:
                ctx = replace(ctx, memory_enabled=False)
            try:
                await self.knowledge_qa_by_event(ctx, chat, stages)
                if owns_turn and chat.context.stream_task is not None:
                    # Observe caller cancellation even if the stream catches it and returns normally.
                    await asyncio.shield(chat.context.stream_task)
            except asyncio.CancelledError:
                stream = chat.context.stream_task
                if owns_turn and stream is not None:
                    stream.cancel()
                    cleanup = asyncio.gather(stream, return_exceptions=True)
                    while not cleanup.done():
                        try:
                            await asyncio.shield(cleanup)
                        except asyncio.CancelledError:
                            # Keep the lease during stream cleanup even if the caller cancels again.
                            continue
                raise
            return chat

    async def _prepare(self, ctx: ExecutionContext, req: QARequest, event_bus: EventEmitter | None) -> ChatManage:
        cfg, agent = self.config, req.custom_agent
        web = req.web_search_enabled and (agent is None or agent.web_search_enabled)
        kb_ids, ids = await resolve_knowledge_bases(req, self.libraries)
        model_id = await resolve_chat_model_id(req, kb_ids, ids, self.libraries, self.knowledge, self.models)
        model = await lookup_model(self.models, model_id)
        targets = await build_search_targets(kb_ids, ids, self.knowledge)
        search = SearchParams(
            query_text=req.query, knowledge_base_ids=kb_ids, knowledge_ids=ids,
            vector_threshold=cfg.vector_threshold, keyword_threshold=cfg.keyword_threshold, match_count=cfg.embedding_top_k,
            rerank=PipelineRerankOptions(enabled=cfg.enable_rerank, top_k=cfg.rerank_top_k, threshold=cfg.rerank_threshold),
        )
        request = PipelineRequest(
            search=search, session_id=req.session_id, user_id=ctx.user_id, max_rounds=cfg.max_rounds,
            search_targets=targets, chat_model_id=model_id, summary_config=cfg.summary,
            fallback_strategy=cfg.fallback_strategy or "fixed", fallback_response=cfg.fallback_response,
            fallback_prompt=cfg.fallback_prompt, enable_rewrite=cfg.enable_rewrite,
            enable_rerank=cfg.enable_rerank, rerank_top_k=cfg.rerank_top_k,
            intent_system_prompts=dict(cfg.intent_system_prompts),
            enable_query_expansion=cfg.enable_query_expansion, rewrite_prompt_system=cfg.rewrite_prompt_system,
            rewrite_prompt_user=cfg.rewrite_prompt_user, web_search_enabled=web,
            web_search_provider_id=(agent.web_search_provider_id if agent else "") or self.default_web_search_provider_id,
            web_search_max_results=self.default_web_search_max_results,
            web_search_include_date=self.default_web_search_include_date,
            web_fetch_enabled=bool(agent and agent.web_fetch_enabled),
            web_fetch_top_n=agent.web_fetch_top_n if agent and agent.web_fetch_top_n > 0 else 3,
            images=req.image_urls, chat_model_supports_vision=bool(model and model.supports_vision),
            vlm_model_id=agent.vlm_model_id if agent else "", attachments=req.attachments,
            language=language_name(ctx.language.strip() or cfg.default_language),
        )
        if agent:
            request = apply_agent_overrides(request, agent, cfg)
        effort = reasoning_level(req.reasoning_effort)
        if effort:
            request = replace(request, summary_config=replace(request.summary_config, thinking=effort != "off", reasoning_effort=effort))
        rerank = request.search.rerank
        if rerank is not None and rerank.is_enabled and not rerank.model_id:
            rerank_id, _ = await resolve_rerank_model(self.models, "", self.default_rerank_model_id)
            request = replace(request, search=replace(request.search, rerank=replace(rerank, model_id=rerank_id)))
        state = PipelineState(rewrite_query=req.query, image_description=req.image_description, quoted_context=req.quoted_context)
        if not request.has_knowledge_scope() and not web:
            state.user_content = req.query
            if req.image_description and not request.chat_model_supports_vision:
                state.user_content += "\n\n[用户上传图片内容]\n" + req.image_description
            if req.quoted_context:
                state.user_content += "\n\n" + req.quoted_context
            if req.attachments:
                state.user_content += req.attachments.build_prompt()
        return ChatManage(request=request, state=state, context=PipelineContext(
            event_bus=event_bus, message_id=req.assistant_message_id, user_message_id=req.user_message_id,
            request_id=req.request_id,
        ))

    def _stream_finished(self, task: asyncio.Task[None]) -> None:
        self._response_streams.discard(task)
        if not task.cancelled() and (error := task.exception()) is not None:
            logger.error("QA response stream failed", exc_info=error)

    async def knowledge_qa_by_event(self, ctx: ExecutionContext, chat: ChatManage, event_list: Sequence[EventType]) -> None:
        ctx = replace(ctx, session_id=chat.request.session_id)
        started = monotonic()
        last = next((stage for stage in reversed(event_list) if is_retrieval_stage(stage, chat)), None)
        retrieval = None
        for stage in event_list:
            stage_start = monotonic()
            span = None
            token = None
            understand = None
            error = None
            cause = None
            if stage != EventType.CHAT_COMPLETION_STREAM:
                span = self.tracer.start_span(f"pipeline.{stage}", {}, {"event_type": stage, "session_id": ctx.session_id})
                token = current_retrieve_span.set(span)
            try:
                if stage == EventType.QUERY_UNDERSTAND and (chat.request.enable_rewrite or chat.request.images):
                    understand = await StageProgress.begin(ctx, chat, "query_understand", stage_start)
                if retrieval is None and is_retrieval_stage(stage, chat):
                    retrieval = await StageProgress.begin(ctx, chat, "knowledge_search", stage_start)
                if stage == EventType.CHAT_COMPLETION_STREAM:
                    references = [row for row in chat.state.merge_result or () if row is not None]
                    if references:
                        await emit(ctx, chat, "references", {"references": references}, event_id("references"))
                error = await self.event_manager.trigger(ctx, stage, chat)
                if stage == EventType.QUERY_UNDERSTAND:
                    last = next((candidate for candidate in reversed(event_list) if is_retrieval_stage(candidate, chat)), None)
                if error is not None and error is not ERR_SEARCH_NOTHING:
                    cause = error.err if error.err is not None else RuntimeError(f"{error.error_type}: {error.description}")
            except BaseException as exc:
                cause = exc
                error = PluginError(str(exc), "stage_failed", exc if isinstance(exc, Exception) else None)
                raise
            finally:
                try:
                    if understand is not None:
                        await understand.end(ctx, chat, error)
                    if retrieval is not None and (stage == last or error is not None or (ctx.cancelled and ctx.cancelled.is_set())):
                        await retrieval.end(ctx, chat, error)
                        retrieval = None
                finally:
                    if token is not None:
                        current_retrieve_span.reset(token)
                    if span is not None:
                        span.finish({"duration_ms": int((monotonic() - stage_start) * 1000)}, cause)
            ctx.check_cancelled()
            if error is not None and cause is not None:
                logger.error("stage_failed event=%s error_type=%s description=%s", stage, error.error_type, error.description)
                raise cause
            if error is ERR_SEARCH_NOTHING:
                logger.info("stage_fallback event=%s strategy=%s", stage, chat.request.fallback_strategy)
                await handle_fallback(ctx, chat, self.knowledge, self.fallback_model)
                break
            logger.debug("stage_complete event=%s duration_ms=%d", stage, (monotonic() - stage_start) * 1000)
        else:
            logger.info("all_stages_complete session_id=%s total_stages=%d duration_ms=%d",
                        ctx.session_id, len(event_list), (monotonic() - started) * 1000)
        task = chat.context.stream_task
        if task is not None and task not in self._response_streams:
            self._response_streams.add(task)
            task.add_done_callback(self._stream_finished)
