"""Exercise the QA entry point with host ports and test-only stage handlers."""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest

from shed_agent.RAG import (
    PIPELINES, AgentConfig, ChatManage, ConversationConfig, EventManager, EventType as E, ExecutionContext,
    ImageAttachment, KnowledgeQAService, PipelinePlugins, PipelineRequest, QAKnowledgeBase, QAModel, QARequestContext,
    QueryIntent, RagPrompts, RerankOptions, SearchKnowledge, SearchParams, SearchResult, SearchTarget, build_qa_pipeline,
    normalize_query_intent,
)
from shed_agent.RAG.chat_pipeline.events import ERR_RERANK, ERR_SEARCH_NOTHING
from shed_agent.RAG.chat_pipeline.plugins import PluginLoadHistory
from shed_agent.RAG.chat_pipeline.qa_config import apply_agent_overrides
from shed_agent.RAG.chat_pipeline.qa_fallback import StreamResponse
from shed_agent.RAG.chat_pipeline.qa_resolution import ListedKnowledge
from shed_agent.RAG.retrieval.retrieval_trace import current_retrieve_span


FULL = [E.LOAD_HISTORY, E.MEMORY_RECALL, E.QUERY_UNDERSTAND, E.CHUNK_SEARCH_PARALLEL, E.CHUNK_RERANK,
        E.WEB_FETCH, E.CHUNK_MERGE, E.FILTER_TOP_K, E.INTO_CHAT_MESSAGE, E.CHAT_COMPLETION_STREAM]


def request(**kwargs):
    return QARequestContext(session_id="session", assistant_message_id="reply", query="migrate?", **kwargs).build_qa_request()


def service(**kwargs):
    models = Mock(list_models=AsyncMock(return_value=[QAModel(id="chat"), QAModel(id="rank", type="Rerank")]),
                  get_model_by_id=AsyncMock(side_effect=lambda id: QAModel(id=id) if id in ("chat", "override") else None))
    versions = Mock(get_knowledge_by_ids=AsyncMock(return_value=[
        SearchKnowledge(id="v1", knowledge_base_id="lib"), SearchKnowledge(id="other-v2", knowledge_base_id="other"),
    ]), list_knowledge_by_knowledge_base_id=AsyncMock(return_value=[]))
    libraries = Mock(get_knowledge_base_by_id=AsyncMock(return_value=QAKnowledgeBase(id="lib")),
                     list_knowledge_bases=AsyncMock(return_value=[QAKnowledgeBase(id="lib")]))
    return KnowledgeQAService(libraries=libraries, knowledge=versions, models=models, **kwargs)


class Callback:
    def __init__(self, stages, handle):
        self.stages, self.handle = stages, handle

    def activation_events(self):
        return self.stages

    async def on_event(self, ctx, event, chat, next):
        return await self.handle(ctx, event, chat, next)


class Bus:
    def __init__(self):
        self.events = []

    async def emit(self, ctx, event):
        assert ctx.session_id == event.session_id == "session"
        self.events.append(event)


@pytest.mark.parametrize("history", [False, True])
@pytest.mark.parametrize("web", [False, True])
@pytest.mark.parametrize("kb", [False, True])
def test_dynamic_stage_matrix(history, web, kb):
    req = PipelineRequest(max_rounds=int(history), web_search_enabled=web, web_fetch_enabled=False,
                          search=SearchParams(knowledge_ids=("v2",) if kb else ()))
    expected = FULL if (kb or web) else [E.LOAD_HISTORY, E.MEMORY_RECALL, E.CHAT_COMPLETION_STREAM]
    assert build_qa_pipeline(req) == [s for s in expected if (history or s != E.LOAD_HISTORY) and (web or s != E.WEB_FETCH)]


def test_chain_snapshot_order_short_circuit_and_missing_listener():
    async def run():
        manager, trace = EventManager(), []
        chat, ctx = ChatManage(), ExecutionContext()
        stage = E.CHUNK_RERANK

        def plugin(name, *, stop=False):
            async def dispatch(c, stage, cm, next):
                assert c is ctx and cm is chat
                trace.append(name)
                error = ERR_RERANK if stop else await next()
                trace.append("/" + name)
                return error
            return Callback([stage], dispatch)

        manager.register(plugin("a"))
        manager.register(plugin("b", stop=True))
        manager.register(plugin("c"))
        assert await manager.trigger(ctx, stage, chat) is ERR_RERANK
        assert trace == ["a", "b", "/b", "/a"]
        assert await manager.trigger(ctx, E.ENTITY_SEARCH, chat) is None
        with pytest.raises(TypeError):
            PluginLoadHistory()
        class HistoryPlugin(PluginLoadHistory):
            async def on_event(self, ctx, event, chat, next):
                trace.append("history")
                return await next()
        PipelinePlugins(load_history=HistoryPlugin(message_service=Mock(), config=ConversationConfig())).register(manager)
        await manager.trigger(ctx, E.LOAD_HISTORY, chat)
        assert trace[-1] == "history"
        assert ERR_RERANK.with_error(ValueError("bad")).err is not ERR_RERANK.err
    asyncio.run(run())


@pytest.mark.parametrize("web_options", [{}, {"default_web_search_include_date": True}])
def test_request_defaults_scope_and_event_order(web_options):
    async def run():
        bus, seen, spans = Bus(), [], []
        tracer = Mock()
        tracer.start_span.side_effect = lambda name, *_: spans.append(name) or Mock(span_name=name)
        svc = service(tracer=tracer, **web_options)
        async def handle(ctx, stage, chat, next):
            assert ctx.session_id == "session"
            span = current_retrieve_span.get()
            if stage == E.CHAT_COMPLETION_STREAM:
                assert span is parent
            else:
                assert span.span_name == f"pipeline.{stage}"
            seen.append((stage, id(chat)))
            if stage == E.CHUNK_MERGE:
                chat.state.merge_result = [SearchResult(id="c1")]
            if stage == E.CHAT_COMPLETION_STREAM:
                assert bus.events[-1].type == "references" and bus.events[-1].data["references"][0].id == "c1"
            return await next()
        svc.event_manager.register(Callback(FULL, handle))
        req = request(knowledge_base_ids=("lib",), knowledge_ids=("v1", "other-v2"), web_search_enabled=True,
                      user_message_id="user", request_id="request", images=(ImageAttachment(url="remote", data="data:raw", caption="a"),
                      ImageAttachment(url="stored"), ImageAttachment(caption="b")), called_with_api_key=True)
        assert (req.image_urls, req.image_description, req.suspendable, req.mode) == (("data:raw", "stored"), "a\nb", False, "unattended")
        parent = Mock()
        token = current_retrieve_span.set(parent)
        try:
            cm = await svc.knowledge_qa(ExecutionContext(language="en"), req, bus)
            assert current_retrieve_span.get() is parent
        finally:
            current_retrieve_span.reset(token)
        assert seen == [(stage, id(cm)) for stage in FULL]
        assert spans == ["qa.setup"] + [f"pipeline.{stage}" for stage in FULL[:-1]]
        assert cm.request.search_targets == (SearchTarget("knowledge_base", "lib"), SearchTarget("knowledge", "other", ("other-v2",), True))
        assert (cm.context.message_id, cm.context.user_message_id) == ("reply", "user")
        assert cm.state.rewrite_query == req.query and cm.request.language == "English"
        assert (cm.request.max_rounds, cm.request.search.match_count, cm.request.search.vector_threshold,
                cm.request.search.keyword_threshold) == (5, 30, 0.2, 0.3)
        assert cm.request.search.rerank.model_id == "rank" and cm.request.search.rerank.top_k == 30
        assert cm.request.rerank_top_k == cm.request.effective_rerank_top_k == 30
        assert cm.request.search.rerank.threshold == 0.3 and cm.request.summary_config.max_completion_tokens == 1024
        assert (cm.request.enable_rewrite, cm.request.enable_query_expansion, cm.request.web_fetch_top_n,
                cm.request.web_search_max_results, cm.request.fallback_strategy) == (True, True, 3, 10, "model")
        assert cm.request.web_search_include_date is web_options.get("default_web_search_include_date", False)
        assert [v.type for v in bus.events] == ["tool_call", "tool_result", "tool_call", "tool_result", "references"]
        assert all(event.request_id == "request" for event in bus.events)
        assert bus.events[2].data["tool_call_id"] == bus.events[3].data["tool_call_id"]
        assert cm.clone().context.event_bus is None
        svc.knowledge.get_knowledge_by_ids.assert_awaited_once()
    asyncio.run(run())


def test_pure_chat_agent_overrides_turn_guard_and_input():
    async def run():
        svc = service()
        leases, seen = [], []
        @asynccontextmanager
        async def hold(ctx, session):
            leases.append("hold")
            try:
                yield replace(ctx, user_id="owner")
            finally:
                leases.append("release")
        svc.turn_guard = Mock(hold_turn=hold, reject_send_if_rewinding=AsyncMock())
        async def handle(ctx, event, chat, next):
            assert ctx.memory_enabled is False
            seen.append(event)
            return await next()
        svc.event_manager.register(Callback(FULL, handle))
        agent = AgentConfig(model_id="chat", retrieve_kb_only_when_mentioned=True, knowledge_bases=("lib",),
                            memory_enabled=False, web_search_enabled=False)
        req = request(custom_agent=agent, summary_model_id="override", reasoning_effort="high", web_search_enabled=True,
                      images=(ImageAttachment(caption="OCR"),), quoted_context="quote",
                      attachments=Mock(build_prompt=Mock(return_value="\nfile")))
        cm = await svc.knowledge_qa(ExecutionContext(), req)
        assert seen == [E.MEMORY_RECALL, E.CHAT_COMPLETION_STREAM]
        assert cm.state.user_content == "migrate?\n\n[用户上传图片内容]\nOCR\n\nquote\nfile"
        assert cm.request.user_id == "owner" and cm.request.chat_model_id == "override"
        assert cm.request.summary_config.thinking and cm.request.summary_config.reasoning_effort == "high"
        assert cm.request.web_search_max_results == 5 and cm.request.search.match_count == 10
        assert cm.request.search.vector_threshold == 0.5 and cm.request.search.rerank.top_k == 5
        assert cm.request.rerank_top_k == cm.request.effective_rerank_top_k == 5
        await svc.knowledge_qa(ExecutionContext(), replace(req, turn_lease_held=True))
        assert leases == ["hold", "release"]
        with pytest.raises(ValueError, match="not configured"):
            await svc.knowledge_qa(ExecutionContext(), replace(req, custom_agent=AgentConfig()))
        assert leases == ["hold", "release", "hold", "release"]
    asyncio.run(run())


@pytest.mark.parametrize("mode", ["empty", "error", "error_without_cause", "cancel"])
def test_retrieval_short_circuit_closes_progress_before_fallback(mode):
    async def run():
        bus, stopped, later = Bus(), asyncio.Event(), []
        svc = service(config=ConversationConfig(fallback_strategy="fixed", fallback_response="no evidence"))
        failure = RuntimeError("store failed")
        async def handle(ctx, stage, chat, next):
            if stage == E.CHUNK_SEARCH_PARALLEL:
                chat.state.search_result = [SearchResult(id="candidate")]
                if mode == "cancel":
                    stopped.set()
                if mode == "error":
                    return ERR_RERANK.with_error(failure)
                return ERR_RERANK if mode == "error_without_cause" else ERR_SEARCH_NOTHING
            later.append(stage)
            return await next()
        svc.event_manager.register(Callback([E.CHUNK_SEARCH_PARALLEL, E.CHUNK_MERGE], handle))
        req = request(knowledge_base_ids=("lib",))
        task = svc.knowledge_qa(ExecutionContext(cancelled=stopped), req, bus)
        if mode == "empty":
            cm = await task
            assert cm.state.chat_response.content == "no evidence"
            assert [e.type for e in bus.events[-2:]] == ["tool_result", "final_answer"]
            result = bus.events[-2].data
            assert result["success"] and result["data"]["count"] == 0 and result["data"]["candidate_count"] == 1
        else:
            with pytest.raises(asyncio.CancelledError if mode == "cancel" else RuntimeError) as caught:
                await task
            if mode == "error":
                assert caught.value is failure
            if mode == "error_without_cause":
                assert str(caught.value) == "rerank_failed: Reranking failed"
                assert bus.events[-1].data["error"] == "Reranking failed"
            assert bus.events[-1].type == "tool_result"
            assert not any(e.type == "final_answer" for e in bus.events)
        assert not later
    asyncio.run(run())


def test_model_fallback_delays_done_for_usage_and_uses_document_listing():
    async def run():
        bus = Bus()
        async def stream():
            assert current_retrieve_span.get() is None
            yield StreamResponse(content="answer", done=True, finish_reason="stop")
            yield StreamResponse(content="must be ignored", usage={"total_tokens": 16})
            yield StreamResponse(done=True, usage={"total_tokens": 17})
        model = Mock(open_stream=AsyncMock(return_value=stream()))
        svc = service(fallback_model=model)
        svc.knowledge.list_knowledge_by_knowledge_base_id.return_value = [
            ListedKnowledge(id="1", knowledge_base_id="lib", title="v2 changes", enable_status="enabled")]
        async def empty(*args):
            return ERR_SEARCH_NOTHING
        svc.event_manager.register(Callback([E.FILTER_TOP_K], empty))
        chat = await svc.knowledge_qa(ExecutionContext(), request(knowledge_base_ids=("lib",)), bus)
        await chat.context.stream_task
        messages = model.open_stream.await_args.args[2]
        assert messages[0].role == "system" and "- v2 changes" in messages[0].content
        assert messages[-1].role == "user" and messages[-1].content == "migrate?"
        assert model.open_stream.await_args.kwargs["thinking"] is False
        answers = [e for e in bus.events if e.type == "final_answer"]
        assert len(answers) == 2 and answers[0].id == answers[1].id
        assert answers[0].data["content"] == "answer" and answers[1].data["usage"]["total_tokens"] == 17
        assert answers[1].data["done"] and chat.state.chat_response.content == "answer"
        assert chat.state.chat_response.usage == {"total_tokens": 17}
        assert chat.state.chat_response.finish_reason == "stop"
    asyncio.run(run())


@pytest.mark.parametrize(("raw", "intent", "web_enabled", "retrieves"), [
    (" Image-Only ", QueryIntent.IMAGE_ONLY, False, False),
    ("image_only", QueryIntent.IMAGE_ONLY, True, False),
    ("web_search", QueryIntent.WEB_SEARCH, False, False),
    ("Web Search", QueryIntent.WEB_SEARCH, True, True),
    ("unexpected", QueryIntent.UNKNOWN, False, True),
])
def test_intent_routing_and_retrieval_progress(raw, intent, web_enabled, retrieves):
    async def run():
        bus, svc = Bus(), service()

        async def classify(ctx, stage, chat, next):
            chat.state.intent = normalize_query_intent(raw)
            return await next()

        svc.event_manager.register(Callback([E.QUERY_UNDERSTAND], classify))
        cm = await svc.knowledge_qa(ExecutionContext(), request(knowledge_base_ids=("lib",), web_search_enabled=web_enabled), bus)
        assert cm.state.intent is intent
        assert cm.needs_retrieval() is retrieves
        retrieval_events = [event.type for event in bus.events if event.data.get("tool_name") == "knowledge_search"]
        assert retrieval_events == (["tool_call", "tool_result"] if retrieves else [])
    asyncio.run(run())


def test_fallback_holds_service_lease_and_saves_replacement_after_incomplete_stream():
    async def run():
        started, resume = asyncio.Event(), asyncio.Event()
        bus = Bus()
        held = False

        @asynccontextmanager
        async def hold(ctx, session):
            nonlocal held
            held = True
            try:
                yield ctx
            finally:
                held = False

        async def stream():
            assert held
            started.set()
            await resume.wait()
            assert held
            yield StreamResponse(content="partial")
            raise OSError("stream interrupted")

        model = Mock(open_stream=AsyncMock(return_value=stream()))
        guard = Mock(hold_turn=hold, reject_send_if_rewinding=AsyncMock())
        svc = service(fallback_model=model, turn_guard=guard)

        async def empty(*args):
            return ERR_SEARCH_NOTHING

        svc.event_manager.register(Callback([E.CHUNK_SEARCH_PARALLEL], empty))
        turn = asyncio.create_task(svc.knowledge_qa(ExecutionContext(), request(knowledge_base_ids=("lib",)), bus))
        try:
            await asyncio.wait_for(started.wait(), 2)
            assert held and not turn.done()
        finally:
            resume.set()
        chat = await turn
        assert not held
        assert chat.state.chat_response.content == svc.config.fallback_response
        assert bus.events[-1].data["content"] == chat.state.chat_response.content and bus.events[-1].data["done"]
    asyncio.run(run())


@pytest.mark.parametrize("mode", ["cancel", "repeat_cancel", "timeout"])
def test_cancel_waits_for_stream_cleanup_before_releasing_service_lease(mode):
    async def run():
        started = asyncio.Event()
        cleaning = asyncio.Event()
        finish_cleanup = asyncio.Event()
        lifecycle = []

        @asynccontextmanager
        async def hold(ctx, session):
            lifecycle.append("hold")
            try:
                yield ctx
            finally:
                lifecycle.append("release")

        async def stream():
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cleaning.set()
                await finish_cleanup.wait()
                lifecycle.append("stream closed")
                # A plugin can close its stream and return normally on cancellation.

        async def complete(ctx, stage, chat, next):
            chat.context.stream_task = asyncio.create_task(stream())
            return await next()

        guard = Mock(hold_turn=hold, reject_send_if_rewinding=AsyncMock())
        svc = service(turn_guard=guard)
        svc.event_manager.register(Callback([E.CHAT_COMPLETION_STREAM], complete))
        turn = asyncio.create_task(svc.knowledge_qa(ExecutionContext(), request()))
        await asyncio.wait_for(started.wait(), 2)
        if mode == "timeout":
            waiter = asyncio.create_task(asyncio.wait_for(turn, timeout=0))
            expected_error = TimeoutError
        else:
            turn.cancel()
            waiter = turn
            expected_error = asyncio.CancelledError

        try:
            await asyncio.wait_for(cleaning.wait(), 2)
            assert lifecycle == ["hold"] and not turn.done()
            if mode == "repeat_cancel":
                turn.cancel()
                await asyncio.sleep(0)
                assert lifecycle == ["hold"] and not turn.done()
        finally:
            finish_cleanup.set()
        with pytest.raises(expected_error):
            await asyncio.wait_for(asyncio.shield(waiter), 2)
        assert waiter.done()
        assert lifecycle == ["hold", "stream closed", "release"]
        assert not svc._response_streams
    asyncio.run(run())


def test_detached_stream_exception_is_observed(caplog):
    async def run():
        svc = service()
        raised = asyncio.Event()

        async def stream():
            raised.set()
            raise RuntimeError("stream plugin failed")

        async def complete(ctx, stage, chat, next):
            chat.context.stream_task = asyncio.create_task(stream())
            return await next()

        svc.event_manager.register(Callback([E.CHAT_COMPLETION_STREAM], complete))
        await svc.knowledge_qa(ExecutionContext(), request())
        await raised.wait()
        await asyncio.sleep(0)
        assert "QA response stream failed" in caplog.text
        assert "stream plugin failed" in caplog.text
        assert not svc._response_streams
    asyncio.run(run())


def test_scope_ids_filter_blanks_and_duplicates_before_model_lookup_and_fanout():
    async def run():
        svc = service()
        agent = AgentConfig(use_workspace_model_fallback=True, knowledge_bases=("", "lib", "lib"))
        cm = await svc.knowledge_qa(ExecutionContext(), request(custom_agent=agent, knowledge_base_ids=("",),
                                                              knowledge_ids=(" ",)))
        assert cm.request.search_targets == (SearchTarget("knowledge_base", "lib"),)
        svc.libraries.get_knowledge_base_by_id.assert_awaited_once_with("lib")
        version = SearchKnowledge(id="other-v2", knowledge_base_id="other")
        svc.knowledge.get_knowledge_by_ids.return_value = [version, version, SearchKnowledge(id="unrequested", knowledge_base_id="other")]
        cm = await svc.knowledge_qa(ExecutionContext(), request(knowledge_base_ids=("lib", "", "lib"),
                                                              knowledge_ids=("", "other-v2", "other-v2")))
        assert cm.request.search_targets == (
            SearchTarget("knowledge_base", "lib"), SearchTarget("knowledge", "other", ("other-v2",), True),
        )
        svc.knowledge.get_knowledge_by_ids.assert_awaited_once_with(("other-v2",))
    asyncio.run(run())


def test_retrieval_extensions_and_branch_state():
    async def run():
        trace = []
        async def extra(ctx, stage, chat, next):
            trace.append(stage)
            return await next()
        chat = ChatManage()
        chat.state.entity = ["api"]
        chat.state.entity_kb_ids = ["lib"]
        chat.state.graph_result = {"nodes": ["api"]}
        chat.state.extra_state["third_recaller"] = {"ids": ["c1"]}
        fork = chat.clone()
        fork.state.entity.append("other")
        fork.state.entity_kb_ids.clear()
        fork.state.graph_result["nodes"].clear()
        fork.state.extra_state["third_recaller"]["ids"].clear()
        assert chat.state.entity == ["api"] and chat.state.entity_kb_ids == ["lib"]
        assert chat.state.graph_result == {"nodes": ["api"]}
        assert chat.state.extra_state == {"third_recaller": {"ids": ["c1"]}}
        svc = service(plugins=PipelinePlugins(extra_plugins=(Callback([E.ENTITY_SEARCH], extra),)))
        await svc.knowledge_qa_by_event(ExecutionContext(), chat, [E.ENTITY_SEARCH])
        assert trace == [E.ENTITY_SEARCH]
        assert PIPELINES["rag_stream"][-3:] == (E.FILTER_TOP_K, E.INTO_CHAT_MESSAGE, E.CHAT_COMPLETION_STREAM)
    asyncio.run(run())


def test_shared_prompts_and_trusted_rerank_config(monkeypatch):
    async def run():
        monkeypatch.setenv("WEKNORA_LANGUAGE", "ja")
        cfg = ConversationConfig(default_language="en", rerank_top_k=300, enable_rerank=False)
        svc = service(config=cfg)
        cm = await svc.knowledge_qa(ExecutionContext(), request(
            custom_agent=AgentConfig(model_id="chat", rerank_top_k=400),
            images=(ImageAttachment(url="image"),), knowledge_base_ids=("lib",),
        ))
        req = cm.request
        assert req.language == "English" and not req.enable_rerank and not req.search.rerank.is_enabled
        assert req.search.rerank.top_k == req.rerank_top_k == req.effective_rerank_top_k == 400
        assert E.CHUNK_RERANK in build_qa_pipeline(req)
        svc.models.list_models.assert_not_awaited()
        assert cfg.summary.max_input_chars == 8192 and cfg.summary.repeat_penalty == 1.0
        with pytest.raises(ValueError, match="must not exceed"):
            RerankOptions(top_k=400)
        with pytest.raises(ValueError, match="must not exceed"):
            req.search.validate()
        prompts = RagPrompts.load()
        assert req.rewrite_prompt_system == prompts.templates["rewrite.system"]
        assert req.rewrite_prompt_user == prompts.templates["rewrite.user"]
        system, user = prompts.rewrite_messages(req)
        assert all(f"`{intent}`" in system for intent in QueryIntent if intent)
        assert '<images_uploaded count="1" />' in user
        assert all(key in req.intent_system_prompts for key in ("image_only", "web_search"))
        assert "You are WeKnora" not in cfg.summary.prompt
        inherited = replace(req, intent_prompt_overrides={"greeting": "custom"})
        assert apply_agent_overrides(inherited, AgentConfig(), cfg).intent_prompt_overrides == {"greeting": "custom"}
    asyncio.run(run())


def test_agent_all_filters_libraries_and_selects_remote_model_before_workspace_default():
    async def run():
        svc = service()
        local = QAKnowledgeBase(id="first", summary_model_id="local")
        remote = QAKnowledgeBase(id="second", summary_model_id="remote")
        wiki = QAKnowledgeBase(id="wiki", vector_enabled=False, keyword_enabled=False,
                               additional_capabilities=frozenset({"wiki"}))
        svc.libraries.list_knowledge_bases.return_value = [local, wiki, remote]
        svc.libraries.get_knowledge_base_by_id.side_effect = {"first": local, "second": remote}.get
        svc.models.get_model_by_id.side_effect = lambda key: QAModel(id=key, source=key)
        agent = AgentConfig(use_workspace_model_fallback=True, kb_selection_mode="all",
                            allowed_tools=("search_knowledge", "read_document"), agent_mode="smart-reasoning",
                            system_prompt_id="pure_agent", context_template_id="simple_context")
        cm = await svc.knowledge_qa(ExecutionContext(), request(custom_agent=agent))
        assert cm.request.search.knowledge_base_ids == ("first", "second") and cm.request.chat_model_id == "remote"
        assert cm.request.max_rounds == 5
        assert cm.request.summary_config.prompt == svc.config.agent_system_prompts["pure_agent"]
        assert cm.request.summary_config.context_template == svc.config.context_templates["simple_context"]
        agent = replace(agent, retrieve_kb_only_when_mentioned=True)
        cm = await svc.knowledge_qa(ExecutionContext(), request(custom_agent=agent, question_origin_kb_id="wiki"))
        assert not cm.request.has_knowledge_scope()
        cm = await svc.knowledge_qa(ExecutionContext(), request(custom_agent=agent, question_origin_kb_id="second"))
        assert cm.request.search.knowledge_base_ids == ("second",)
    asyncio.run(run())


def test_fixed_fallback_disables_inline_citations_only_on_output():
    async def run():
        bus = Bus()
        svc = service()
        async def empty(*args):
            return ERR_SEARCH_NOTHING
        svc.event_manager.register(Callback([E.CHUNK_RERANK], empty))
        text = 'none <ref id="chunk://1"/> <web url="example"/> <ref id="literal"/>'
        agent = AgentConfig(model_id="chat", fallback_strategy="fixed", fallback_response=text, citation_enabled=False)
        cm = await svc.knowledge_qa(ExecutionContext(), request(custom_agent=agent, knowledge_base_ids=("lib",)), bus)
        assert cm.state.chat_response.content == text
        assert bus.events[-1].data["content"] == 'none   <ref id="literal"/>'
    asyncio.run(run())
