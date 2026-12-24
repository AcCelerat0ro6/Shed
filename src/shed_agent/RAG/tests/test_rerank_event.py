import asyncio
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, call

import pytest

from shed_agent.RAG import (
    ERR_SEARCH_NOTHING, AbstractImageReranker, AbstractRerankModelService, AbstractReranker, ChatManage,
    ChunkImageReader, EventManager, EventType, ExecutionContext, HybridSearchService, ImageLimits, ImageReranker,
    ImageSearchResult, PassageLimiter, PipelinePlugins, PipelineRequest, PipelineRerankOptions, PipelineState,
    PluginRerank, PluginSearch, PluginSearchParallel, QueryIntent, RankResult, RerankKnowledgeBaseService,
    RerankModel, RerankOptions, RerankOutcome, Reranker, RetrievalStage, RetrievalTruncation, SearchKnowledge,
    SearchKnowledgeBase, SearchParams, SearchResult, SearchTarget, has_recall_threshold_override,
    question_generation_off_ids, search_result_knowledge_base_ids,
)
from shed_agent.RAG.retrieval.retrieval_trace import current_retrieve_span, summarize_passage_previews, summarize_search_results
from shed_agent.RAG.types.rerank import PipelineRerankOptions as CompatPipelineRerankOptions


def make_chat(rows, *, options=PipelineRerankOptions(model_id="ranker", top_k=2, threshold=.3), **search):
    return ChatManage(
        request=PipelineRequest(session_id="session", search=SearchParams(query_text="original", rerank=options, **search)),
        state=PipelineState(rewrite_query="rewritten", search_result=rows),
    )


def model_service(*scores):
    model = SimpleNamespace(rerank=AsyncMock(return_value=[RankResult(i, score) for i, score in enumerate(scores)]))
    return SimpleNamespace(get_rerank_model=AsyncMock(return_value=model)), model


def test_rerank_event_registers_records_cut_and_finishes_trace_before_next():
    async def run():
        rows = [SearchResult(id="other", score=.4, content="another method"),
                SearchResult(id="best", score=.5, content="结" * 161, knowledge_title="Version 2")]
        chat = make_chat(rows)
        models, model = model_service(.08, .85)
        stage_span, selection_span, parent_span = Mock(), Mock(), Mock()
        tracer = Mock(start_span=Mock(side_effect=[stage_span, selection_span]))
        manager = EventManager()
        PipelinePlugins(rerank=PluginRerank(model_service=models, tracer=tracer)).register(manager)

        class Following:
            def activation_events(self):
                return (EventType.CHUNK_RERANK,)

            async def on_event(self, ctx, event, current, next):
                assert current is chat
                assert current_retrieve_span.get() is parent_span
                stage_span.finish.assert_called_once()
                assert chat.state.truncation == RetrievalTruncation(stage=RetrievalStage.RERANK, candidates=2)
                assert await next() is None

        manager.register(Following())
        token = current_retrieve_span.set(parent_span)
        try:
            assert await manager.trigger(ExecutionContext(), EventType.CHUNK_RERANK, chat) is None
        finally:
            current_retrieve_span.reset(token)

        models.get_rerank_model.assert_awaited_once_with("ranker")
        model.rerank.assert_awaited_once_with("rewritten", ["another method", "Version 2\n\n" + "结" * 161])
        assert chat.state.search_result is rows
        assert [row.id for row in chat.state.rerank_result] == ["best"]
        diag = chat.state.rerank_diagnostics
        assert (diag.model_id, diag.outcome, diag.top_score, diag.candidate_count, diag.result_count) == (
            "ranker", RerankOutcome.OK, .85, 2, 1,
        )
        assert not chat.state.search_result[-1].metadata
        assert tracer.start_span.call_args_list[0] == call("rerank", {
            "query": "rewritten", "candidate_count": 2, "rerank_model_id": "ranker", "threshold": .3, "rerank_top_k": 2,
        }, {"session_id": "session"})
        output, error = stage_span.finish.call_args.args
        assert error is None and output["threshold_degraded"] is False
        best = output["model_scores"][0]
        assert (best["index"], best["chunk_id"], best["model_score"]) == (1, "best", .85)
        assert best["preview"] == ("Version 2\n\n" + "结" * 161)[:160] + "..."
        assert output["passages_preview"][1]["index"] == 1
        assert output["composite_results"]["top_hits"][0]["retrieval_score"] == "0.5000"

    asyncio.run(run())


@pytest.mark.parametrize("case,outcome", [
    ("intent", None), ("empty", RerankOutcome.NO_CANDIDATES), ("no_model", RerankOutcome.NO_MODEL),
    ("load_error", RerankOutcome.MODEL_UNAVAILABLE), ("api_error", RerankOutcome.MODEL_ERROR),
])
def test_rerank_event_skips_or_falls_back_in_retrieval_order(case, outcome):
    rows = [] if case == "empty" else [SearchResult(id="first", content="passage"), SearchResult(id="blank")]
    options = PipelineRerankOptions(model_id="" if case == "no_model" else "ranker", threshold=.3)
    chat = make_chat(rows, options=options)
    models, model = model_service()
    tracer = Mock()
    plugin = PluginRerank(model_service=models, tracer=tracer)
    if case == "intent":
        chat.state.intent = QueryIntent.GREETING
    if case == "load_error":
        models.get_rerank_model.side_effect = LookupError("deleted")
    if case == "api_error":
        model.rerank.side_effect = RuntimeError("service offline")
    following = AsyncMock(return_value=None)

    assert asyncio.run(plugin.on_event(ExecutionContext(), EventType.CHUNK_RERANK, chat, following)) is None
    following.assert_awaited_once_with()
    assert chat.state.search_result is rows and chat.state.rerank_result is None and chat.state.truncation is None
    diag = chat.state.rerank_diagnostics
    if outcome is None:
        assert diag is None
    else:
        assert diag.outcome == outcome and diag.result_count == len(rows)
    if case == "api_error":
        assert diag.error == "service offline" and diag.candidate_count == 1
        tracer.start_span.return_value.finish.assert_called_with({
            "stage": "api_error_fallback", "candidate_count": 1, "error": "service offline",
        }, None)
    else:
        model.rerank.assert_not_awaited()
        tracer.start_span.assert_not_called()
        if case == "load_error":
            assert diag.error == "deleted"
        else:
            models.get_rerank_model.assert_not_awaited()


@pytest.mark.parametrize("parallel", [False, True])
def test_resolved_version_scope_survives_recall_and_preserves_negative_best_score(parallel):
    async def run():
        rows = [SearchResult(id="scoped", content="version excerpt", knowledge_base_id="lib")]
        backend = SimpleNamespace(search=AsyncMock(return_value=rows))
        knowledge = SimpleNamespace(get_knowledge_by_ids=AsyncMock(return_value=[
            SearchKnowledge(id="version", knowledge_base_id="lib"),
        ]))
        search = PluginSearch(knowledge_base_service=backend, knowledge_service=knowledge)
        models, _ = model_service(-.5)
        manager = EventManager()
        PipelinePlugins(search=search, search_parallel=PluginSearchParallel(search_plugin=search),
                        rerank=PluginRerank(model_service=models)).register(manager)
        chat = make_chat(None, knowledge_ids=("version",), vector_threshold=.4)
        stage = EventType.CHUNK_SEARCH_PARALLEL if parallel else EventType.CHUNK_SEARCH

        assert await manager.trigger(ExecutionContext(), stage, chat) is None
        assert backend.search.await_args.args[0].vector_threshold == 0
        assert chat.request.search_targets == ()
        assert chat.state.resolved_search_targets[0].disable_recall_thresholds
        assert await manager.trigger(ExecutionContext(), EventType.CHUNK_RERANK, chat) is None
        assert chat.state.rerank_diagnostics.outcome == RerankOutcome.FALLBACK_TOP1
        assert chat.state.rerank_result[0].id == "scoped" and chat.state.truncation is None

    asyncio.run(run())


def test_rerank_event_short_circuits_all_below_threshold():
    chat = make_chat([SearchResult(id="weak", content="low relevance")])
    models, _ = model_service(.12)
    following = AsyncMock()

    assert asyncio.run(PluginRerank(model_service=models).on_event(
        ExecutionContext(), EventType.CHUNK_RERANK, chat, following,
    )) is ERR_SEARCH_NOTHING
    following.assert_not_awaited()
    assert chat.state.rerank_result == [] and chat.state.truncation is None
    assert chat.state.rerank_diagnostics.outcome == RerankOutcome.ALL_BELOW_THRESHOLD


@pytest.mark.parametrize("lookup_error", [False, True])
def test_rerank_event_uses_live_library_settings_and_image_reader(lookup_error):
    metadata = {"generated_questions": [{"question": "Generated alias?"}]}
    rows = [SearchResult(id="a", knowledge_base_id="disabled", content="first", chunk_metadata=metadata),
            SearchResult(id="b", knowledge_base_id="enabled", content="second", chunk_metadata=metadata),
            ImageSearchResult(id="image", knowledge_base_id="disabled", content="diagram",
                              chunk_type="image_vector", vector_score=.7, image_info="[{}]")]
    chat = make_chat(rows, options=RerankOptions(model_id="ranker"), match_count=2, vector_threshold=.6)
    models, model = model_service(.05, .05)
    model.accepts_images = lambda: True
    model.image_limits = ImageLimits
    model.rerank_images = AsyncMock(return_value=[RankResult(0, .95)])
    libraries = SimpleNamespace(get_knowledge_bases_by_ids=AsyncMock(return_value=[
        SearchKnowledgeBase(id="disabled"), SearchKnowledgeBase(id="enabled", question_generation_enabled=True),
    ]))
    if lookup_error:
        libraries.get_knowledge_bases_by_ids.side_effect = RuntimeError("repository offline")
    load_image = AsyncMock(return_value=b"GIF89a")
    plugin = PluginRerank(model_service=models, kb_service=libraries, load_image=load_image)

    assert asyncio.run(plugin.on_event(ExecutionContext(), EventType.CHUNK_RERANK, chat, AsyncMock(return_value=None))) is None
    libraries.get_knowledge_bases_by_ids.assert_awaited_once_with(("disabled", "enabled"))
    load_image.assert_awaited_once_with(rows[2])
    model.rerank_images.assert_awaited_once()
    model.rerank.assert_awaited_once_with("rewritten", [
        "first\n\nGenerated alias?" if lookup_error else "first", "second\n\nGenerated alias?",
    ])
    diag = chat.state.rerank_diagnostics
    assert diag.threshold == .2 and diag.images_scored == 1
    assert [row.id for row in chat.state.rerank_result] == ["image"]


def test_rerank_event_keeps_pictorial_hits_above_the_request_vector_threshold():
    rows = [SearchResult(id="text", content="textual evidence"),
            ImageSearchResult(id="kept", content="first diagram", chunk_type="image_vector",
                              image_info="[{}]", vector_score=.7),
            ImageSearchResult(id="dropped", content="second diagram", chunk_type="image_vector",
                              image_info="[{}]", vector_score=.5)]
    chat = make_chat(rows, options=PipelineRerankOptions(model_id="ranker", top_k=1, threshold=.3), vector_threshold=.6)
    chat.state.truncation = RetrievalTruncation(stage=RetrievalStage.RERANK, candidates=4)
    models, _ = model_service(.9, .1, .05)

    assert asyncio.run(PluginRerank(model_service=models).on_event(
        ExecutionContext(), EventType.CHUNK_RERANK, chat, AsyncMock(return_value=None),
    )) is None
    assert [row.id for row in chat.state.rerank_result] == ["text", "kept"]
    assert chat.state.rerank_result[1].metadata["kept_by"] == "image_vector"
    assert chat.state.rerank_diagnostics.images_kept == 1
    assert chat.state.truncation.candidates == 4


@pytest.mark.parametrize("top_k,expected_candidates,expected_results", [(0, 200, 1), (201, 201, 201)])
def test_rerank_event_uses_candidate_cap_and_keeps_configured_top_k(top_k, expected_candidates, expected_results):
    rows = [SearchResult(id=str(i), score=i / 210, content=f"content {i}") for i in range(210)]
    chat = make_chat(rows, options=PipelineRerankOptions(model_id="ranker", top_k=top_k, threshold=.3))
    models, model = model_service(*([.8] * expected_candidates))
    tracer = Mock()
    plugin = PluginRerank(model_service=models, tracer=tracer)

    assert asyncio.run(plugin.on_event(ExecutionContext(), EventType.CHUNK_RERANK, chat, AsyncMock(return_value=None))) is None
    assert model.rerank.await_args.args[1] == [row.content for row in rows[-expected_candidates:]]
    assert chat.state.rerank_diagnostics.candidate_count == expected_candidates
    assert len(chat.state.rerank_result) == expected_results
    assert chat.state.truncation.candidates == 210
    output = tracer.start_span.return_value.finish.call_args.args[0]
    assert len(output["passages_preview"]) == 25
    assert len(output["model_scores"]) == 50 and output["model_scores_truncated"] == expected_candidates - 50


def test_abstract_rerank_classes_require_subclass_and_work_with_plugin_rerank():
    # 抽象基类不可直接实例化，需由具体模型子类实现声明的接口方法。
    for abstract_cls in (AbstractReranker, AbstractImageReranker, AbstractRerankModelService):
        with pytest.raises(TypeError):
            abstract_cls()
    assert "accepts_images" in AbstractImageReranker.__abstractmethods__

    class StubMultimodalReranker(AbstractImageReranker):
        def __init__(self):
            self.seen_passages = []
            self.seen_images = []

        def get_model_name(self) -> str:
            return "stub-rerank"

        def get_model_id(self) -> str:
            return "rr-stub"

        def accepts_images(self) -> bool:
            return True

        def max_passage_runes(self, query: str) -> int:
            return 10

        def image_limits(self) -> ImageLimits:
            return ImageLimits()

        async def rerank(self, query: str, documents):
            self.seen_passages.append((query, list(documents)))
            return [RankResult(i, 0.8) for i in range(len(documents))]

        async def rerank_images(self, query: str, images):
            self.seen_images.append((query, len(images)))
            return [RankResult(i, 0.95) for i in range(len(images))]

    class StubModelService(AbstractRerankModelService):
        def __init__(self, instance):
            self._instance = instance

        async def get_model_by_id(self, model_id: str):
            return RerankModel(id=model_id)

        async def list_models(self):
            return [RerankModel(id="rr-stub")]

        async def get_rerank_model(self, model_id: str):
            return self._instance

    ranker = StubMultimodalReranker()
    assert isinstance(ranker, Reranker)
    assert isinstance(ranker, ImageReranker)
    assert isinstance(ranker, PassageLimiter)

    rows = [
        SearchResult(id="text", content="0123456789abcdef"),
        ImageSearchResult(id="img", content="caption", chunk_type="image_vector", image_info="[{}]"),
    ]
    chat = make_chat(rows, options=PipelineRerankOptions(model_id="rr-stub", top_k=2, threshold=0.3))
    plugin = PluginRerank(model_service=StubModelService(ranker), load_image=AsyncMock(return_value=b"GIF89a"))

    assert asyncio.run(plugin.on_event(ExecutionContext(), EventType.CHUNK_RERANK, chat, AsyncMock(return_value=None))) is None
    assert ranker.seen_passages == [("rewritten", ["0123456789"])]
    assert ranker.seen_images == [("rewritten", 1)]
    assert [row.id for row in chat.state.rerank_result] == ["img", "text"]


@pytest.mark.parametrize("request_disabled,options", [
    (True, PipelineRerankOptions(model_id="ranker", top_k=2, threshold=0.3)),
    (False, RerankOptions(enabled=False, model_id="ranker", top_k=2, threshold=0.3)),
])
def test_rerank_event_skips_when_explicitly_disabled_even_with_model_id(request_disabled, options):
    rows = [SearchResult(id="first", content="passage")]
    chat = ChatManage(
        request=PipelineRequest(
            session_id="session", enable_rerank=not request_disabled,
            search=SearchParams(query_text="original", rerank=options),
        ),
        state=PipelineState(rewrite_query="rewritten", search_result=rows),
    )
    models, model = model_service(0.9)
    tracer = Mock()
    following = AsyncMock(return_value=None)

    assert asyncio.run(PluginRerank(model_service=models, tracer=tracer).on_event(
        ExecutionContext(), EventType.CHUNK_RERANK, chat, following,
    )) is None
    following.assert_awaited_once_with()
    models.get_rerank_model.assert_not_awaited()
    model.rerank.assert_not_awaited()
    tracer.start_span.assert_not_called()
    assert chat.state.rerank_result is None
    diag = chat.state.rerank_diagnostics
    assert (diag.outcome, diag.model_id, diag.candidate_count, diag.result_count) == (
        RerankOutcome.DISABLED, "", 1, 1,
    )


def test_rerank_event_disabled_after_success_does_not_reuse_old_ranking():
    async def run():
        rows = [SearchResult(id="first", content="first passage"), SearchResult(id="second", content="second passage")]
        chat = make_chat(rows)
        models, _ = model_service(.1, .9)
        manager = EventManager()
        manager.register(PluginRerank(model_service=models))

        assert await manager.trigger(ExecutionContext(), EventType.CHUNK_RERANK, chat) is None
        assert [row.id for row in chat.state.rerank_result] == ["second"]

        chat.request = replace(chat.request, enable_rerank=False)
        assert await manager.trigger(ExecutionContext(), EventType.CHUNK_RERANK, chat) is None
        assert chat.state.rerank_result is None
        assert chat.state.search_result is rows
        assert chat.state.rerank_diagnostics.outcome == RerankOutcome.DISABLED
        models.get_rerank_model.assert_awaited_once_with("ranker")

    asyncio.run(run())


def test_rerank_event_uses_hybrid_search_service_read_chunk_image_and_handles_missing_model_service():
    async def run():
        image_bytes = b"GIF89a"
        load_image = AsyncMock(return_value=image_bytes)
        repo = SimpleNamespace(get_knowledge_bases_by_ids=AsyncMock(return_value=[SearchKnowledgeBase(id="lib")]))
        kb_service = HybridSearchService(
            recall=Mock(), repo=repo, results=Mock(), load_image=load_image,
        )
        assert isinstance(kb_service, ChunkImageReader)
        assert isinstance(kb_service, RerankKnowledgeBaseService)

        models, model = model_service()
        model.accepts_images = lambda: True
        model.image_limits = ImageLimits
        model.rerank_images = AsyncMock(return_value=[RankResult(0, 0.92)])
        plugin = PluginRerank(model_service=models, kb_service=kb_service)
        assert plugin.load_image == kb_service.read_chunk_image

        row = ImageSearchResult(id="img", knowledge_base_id="lib", content="fig", chunk_type="image_vector", image_info="[{}]")
        chat = make_chat([row], options=PipelineRerankOptions(model_id="ranker", top_k=1, threshold=0.3))
        assert await plugin.on_event(ExecutionContext(), EventType.CHUNK_RERANK, chat, AsyncMock(return_value=None)) is None
        load_image.assert_awaited_once_with(row)
        assert chat.state.rerank_diagnostics.images_scored == 1
        assert [item.id for item in chat.state.rerank_result] == ["img"]

        # 仅实现 get_knowledge_bases_by_ids 时不包装无效的 KnowledgeImageReader。
        lookup_only = SimpleNamespace(get_knowledge_bases_by_ids=AsyncMock(return_value=[]))
        assert PluginRerank(kb_service=lookup_only).load_image is None

        # 未注入 model_service 时，空 model_id 走 NO_MODEL，非空 model_id 优雅降级为 MODEL_UNAVAILABLE。
        no_model_chat = make_chat([row], options=PipelineRerankOptions(model_id="", threshold=0.3))
        assert await PluginRerank().on_event(ExecutionContext(), EventType.CHUNK_RERANK, no_model_chat, AsyncMock(return_value=None)) is None
        assert no_model_chat.state.rerank_diagnostics.outcome == RerankOutcome.NO_MODEL

        missing_svc_chat = make_chat([row], options=PipelineRerankOptions(model_id="ranker", threshold=0.3))
        assert await PluginRerank().on_event(ExecutionContext(), EventType.CHUNK_RERANK, missing_svc_chat, AsyncMock(return_value=None)) is None
        assert missing_svc_chat.state.rerank_diagnostics.outcome == RerankOutcome.MODEL_UNAVAILABLE
        assert "unavailable" in missing_svc_chat.state.rerank_diagnostics.error

    asyncio.run(run())


@pytest.mark.parametrize("use_hybrid_service", [True, False])
def test_rerank_event_reads_local_images_with_default_binding(tmp_path, monkeypatch, use_hybrid_service):
    image_bytes = b"GIF89a"
    (tmp_path / "figure.gif").write_bytes(image_bytes)
    monkeypatch.setenv("LOCAL_STORAGE_BASE_DIR", str(tmp_path))
    library = SearchKnowledgeBase(id="lib")
    repo = SimpleNamespace(get_knowledge_bases_by_ids=AsyncMock(return_value=[library]),
                           get_knowledge_base_by_id=AsyncMock(return_value=library))
    kb_service = HybridSearchService(recall=Mock(), repo=repo, results=Mock()) if use_hybrid_service else repo
    models, model = model_service()
    model.accepts_images = lambda: True
    model.image_limits = ImageLimits
    model.rerank_images = AsyncMock(return_value=[RankResult(0, .9)])
    row = ImageSearchResult(id="img", knowledge_base_id=library.id, content="figure", chunk_type="image_vector",
                            image_info='[{"url":"local://figure.gif"}]')
    chat = make_chat([row])

    assert asyncio.run(PluginRerank(model_service=models, kb_service=kb_service).on_event(
        ExecutionContext(), EventType.CHUNK_RERANK, chat, AsyncMock(return_value=None),
    )) is None
    assert model.rerank_images.await_args.args[1][0].data == image_bytes
    model.rerank.assert_not_awaited()
    repo.get_knowledge_base_by_id.assert_awaited_once_with(library.id)


def test_rerank_event_falls_back_to_original_query_when_rewrite_query_blank():
    rows = [SearchResult(id="c1", content="evidence")]
    chat = ChatManage(
        request=PipelineRequest(
            session_id="session",
            search=SearchParams(query_text="original question", rerank=PipelineRerankOptions(model_id="ranker", top_k=1, threshold=0.2)),
        ),
        state=PipelineState(rewrite_query="   ", search_result=rows),
    )
    models, model = model_service(0.8)
    tracer = Mock()

    assert asyncio.run(PluginRerank(model_service=models, tracer=tracer).on_event(
        ExecutionContext(), EventType.CHUNK_RERANK, chat, AsyncMock(return_value=None),
    )) is None
    model.rerank.assert_awaited_once_with("original question", ["evidence"])
    assert tracer.start_span.call_args_list[0].args[1]["query"] == "original question"


def test_rerank_helper_functions_and_trace_null_safety():
    rows = [
        None,
        SearchResult(id="a", knowledge_base_id="kb-1"),
        SearchResult(id="b", knowledge_base_id=""),
        SearchResult(id="c", knowledge_base_id="kb-2"),
        SearchResult(id="d", knowledge_base_id="kb-1"),
    ]
    assert search_result_knowledge_base_ids(rows) == ("kb-1", "kb-2")
    assert question_generation_off_ids([
        None,
        SearchKnowledgeBase(id=""),
        SearchKnowledgeBase(id="off", question_generation_enabled=False),
        SearchKnowledgeBase(id="on", question_generation_enabled=True),
    ]) == {"off"}
    assert has_recall_threshold_override([None, SearchTarget("knowledge_base", "kb-1")]) is False
    assert has_recall_threshold_override([SearchTarget("knowledge", "kb-1", ("v1",), True)]) is True
    assert CompatPipelineRerankOptions is PipelineRerankOptions
    assert summarize_passage_previews([None, SearchResult(id="x", content="ok")], ["ignored", "ok"], 1) == [
        {"index": 1, "chunk_id": "x", "knowledge_id": "", "knowledge_title": "", "retrieval_score": "0.0000",
         "match_type": 0, "chunk_type": "", "vector_score": "0.0000", "preview": "ok"}
    ]
    summary = summarize_search_results([None, SearchResult(id="x", content="ok", score=.5), SearchResult(id="y")], 1)
    assert summary["count"] == 2 and summary["truncated"] == 1
    assert summary["top_hits"][0]["chunk_id"] == "x"
