import asyncio
import logging
from datetime import datetime, timedelta, timezone
from threading import Lock
from unittest.mock import AsyncMock, Mock

import pytest

from shed_agent.RAG import (
    ChatManage, CitationSource, CompositeRetrieveEngine, EventManager, EventType, ExecutionContext, HybridSearchRecall,
    HybridSearchService, ImageSearchParams, ImageSearchResult, IndexWithScore, MatchType, MatchedImage, PipelinePlugins,
    PipelineRequest, PipelineState, PluginSearch, PluginSearchParallel, RetrieveResult, RetrieverType,
    SearchChunk, SearchKnowledge, SearchKnowledgeBase, SearchParams, SearchResult, SearchTarget, SourceType,
)
from shed_agent.RAG.chat_pipeline import ERR_SEARCH, ERR_SEARCH_NOTHING, WebSearchRequest, WebSearchResult
from shed_agent.RAG.chat_pipeline import search as search_stage
from shed_agent.RAG.chat_pipeline.query_expansion import expand_queries
from shed_agent.RAG.chat_pipeline.web_search import convert_web_search_results
from shed_agent.RAG.type.rerank import PipelineRerankOptions


class SearchBackend:
    def __init__(self, *kbs):
        self.get_knowledge_bases_by_ids = AsyncMock(return_value=list(kbs))
        self.get_query_embedding = AsyncMock(return_value=[1.0, 2.0])
        self.get_query_image_embedding = AsyncMock(return_value=[3.0, 4.0])
        self.hybrid_search = AsyncMock(return_value=[])


def library(kb_id, **options):
    return SearchKnowledgeBase(id=kb_id, embedding_model_id="shared", **options)


def request(*targets, params=None, **options):
    return ChatManage(
        request=PipelineRequest(
            search=params or SearchParams(query_text="initial", match_count=30, vector_threshold=.2, keyword_threshold=.3),
            search_targets=targets, **options,
        ),
        state=PipelineState(rewrite_query="  refined query  "),
    )


def test_combined_and_version_searches_share_embedding_with_independent_scopes():
    async def run():
        backend = SearchBackend(SearchKnowledgeBase(id="a", vector_enabled=False), library("b"), library("c"), library("d"))
        both_started = asyncio.Event()
        submitted = {}

        async def recall(kb_id, params):
            submitted[kb_id] = params
            if len(submitted) == 3:
                both_started.set()
            await asyncio.wait_for(both_started.wait(), 2)
            return [SearchResult(id=kb_id, content=kb_id)]

        backend.hybrid_search.side_effect = recall
        chat = request(
            SearchTarget("knowledge_base", "a"), SearchTarget("knowledge_base", "b"),
            SearchTarget("knowledge", "c", ("c-v2",), True), SearchTarget("knowledge", "b"),
            SearchTarget("knowledge_base", "d", disable_recall_thresholds=True),
        )
        plugin = PluginSearch(knowledge_base_service=backend)
        rows, error = await plugin.search_by_targets(ExecutionContext(), chat)
        assert error is None and {row.id for row in rows} == {"a", "c", "d"}
        backend.get_knowledge_bases_by_ids.assert_awaited_once_with(("a", "b", "c", "b", "d"))
        backend.get_query_embedding.assert_awaited_once_with("b", "refined query")
        combined, restricted = submitted["a"], submitted["c"]
        assert combined.knowledge_base_ids == ("a", "b") and combined.knowledge_ids is None
        assert restricted.knowledge_base_ids is None and restricted.knowledge_ids == ("c-v2",)
        assert (combined.vector_threshold, combined.keyword_threshold) == (.2, .3)
        assert (restricted.vector_threshold, restricted.keyword_threshold) == (0, 0)
        assert combined.query_embedding is restricted.query_embedding
        assert combined.query_embedding == (1, 2)
        override = submitted["d"]
        assert override.knowledge_base_ids is None and override.knowledge_ids is None
        assert (override.vector_threshold, override.keyword_threshold) == (0, 0)
        assert override.query_embedding is combined.query_embedding
        assert all(p.match_count == 30 and p.rerank is None and p.skip_context_enrichment for p in submitted.values())

    asyncio.run(run())


def test_disabled_vector_target_never_encodes_image():
    async def run():
        backend = SearchBackend(library("a", vector_enabled=False))
        plugin = PluginSearch(knowledge_base_service=backend)
        chat = request(SearchTarget("knowledge_base", "a"), query_image=b"image")
        rows, error = await plugin.search_by_targets(ExecutionContext(), chat)
        assert not rows and error is not None
        backend.get_query_image_embedding.assert_not_awaited()
        backend.get_query_embedding.assert_not_awaited()

    asyncio.run(run())


def test_text_embedding_failure_keeps_keyword_fallback_and_propagates_vector_only_error():
    async def run():
        backend = SearchBackend(
            library("v", keyword_enabled=False), library("kw"), library("wiki", vector_enabled=False, keyword_enabled=False),
        )
        cause = RuntimeError("embedding offline")
        backend.get_query_embedding.side_effect = cause
        backend.hybrid_search.return_value = [SearchResult(id="kw-hit")]
        plugin = PluginSearch(knowledge_base_service=backend)
        manager = EventManager()
        manager.register(plugin)
        chat = request(*(SearchTarget("knowledge_base", name) for name in ("v", "kw", "wiki")))

        rows, error = await plugin.search_by_targets(ExecutionContext(), chat)
        assert [row.id for row in rows] == ["kw-hit"]
        assert error.__cause__ is cause and "knowledge base v" in str(error)
        fallback = backend.hybrid_search.await_args.args[1]
        assert fallback.knowledge_base_ids == ("kw", "wiki")
        assert fallback.disable_vector_match and not fallback.disable_keywords_match
        assert await manager.trigger(ExecutionContext(), EventType.CHUNK_SEARCH, chat) is None
        assert [row.id for row in chat.state.search_result] == ["kw-hit"]

        backend.hybrid_search.reset_mock()
        vector_only = request(SearchTarget("knowledge_base", "v"))
        failure = await manager.trigger(ExecutionContext(), EventType.CHUNK_SEARCH, vector_only)
        assert failure.error_type == ERR_SEARCH.error_type and failure.err.__cause__ is cause
        backend.hybrid_search.assert_not_awaited()

    asyncio.run(run())


@pytest.mark.parametrize("metadata_available", [True, False])
def test_image_embedding_failure_never_switches_to_text_embedding(metadata_available):
    async def run():
        backend = SearchBackend(library("a"), library("b"))
        if not metadata_available:
            backend.get_knowledge_bases_by_ids.side_effect = RuntimeError("metadata offline")
        cause = RuntimeError("image endpoint unavailable")

        async def embed(kb_id, image):
            assert image == b"image"
            if kb_id == "a":
                raise cause
            return [9, 8]

        backend.get_query_image_embedding.side_effect = embed
        backend.hybrid_search.return_value = [SearchResult(id="image-hit")]
        plugin = PluginSearch(knowledge_base_service=backend)
        chat = request(SearchTarget("knowledge_base", "a"), SearchTarget("knowledge_base", "b"), query_image=b"image")
        rows, error = await plugin.search_by_targets(ExecutionContext(), chat)
        assert error.__cause__ is cause
        backend.get_query_embedding.assert_not_awaited()
        if metadata_available:
            assert rows == []
            backend.hybrid_search.assert_not_awaited()
            backend.get_query_image_embedding.assert_awaited_once()
        else:
            assert [row.id for row in rows] == ["image-hit"]
            assert backend.get_query_image_embedding.await_count == 2
            kb_id, scoped = backend.hybrid_search.await_args.args
            assert kb_id == "b" and scoped.query_embedding == (9, 8)

    asyncio.run(run())


@pytest.mark.parametrize(("options", "expected"), [
    ({}, WebSearchRequest(query="  refined query  ")),
    ({"web_search_max_results": 4, "web_search_include_date": True},
     WebSearchRequest(query="  refined query  ", max_results=4, include_date=True)),
])
def test_web_helper_passes_provider_options_and_converts_hits(options, expected):
    async def run():
        class Web:
            async def resolve(self, provider_id):
                assert provider_id == "provider"
                return self

            async def search(self, request):
                assert request == expected
                return [None, WebSearchResult(title="Title", snippet="摘要", content="Full content", source="provider")]

        chat = request(
            web_search_enabled=True, web_search_provider_id="provider", **options,
        )
        plugin = PluginSearch(knowledge_base_service=SearchBackend(), web_search_service=Web())
        row, = await plugin.search_web_if_enabled(ExecutionContext(), chat.request, chat.state.rewrite_query)
        assert row.id == row.knowledge_id == "web_search_1"
        assert row.match_type == MatchType.WEB_SEARCH and row.score == .6
        assert row.content == "Title\n\n摘要\n\nFull content" and row.end_at == len(row.content)

    asyncio.run(run())


@pytest.mark.parametrize("fail_on_resolve", [True, False])
def test_web_failure_finishes_trace_without_converting_or_logging_hits(fail_on_resolve, monkeypatch, caplog):
    async def run():
        cause = RuntimeError("provider unavailable")
        service = Mock(resolve=AsyncMock())
        if fail_on_resolve:
            service.resolve.side_effect = cause
        else:
            service.resolve.return_value.search = AsyncMock(side_effect=cause)
        convert = Mock()
        monkeypatch.setattr(search_stage, "convert_web_search_results", convert)
        tracer = Mock()
        search = PluginSearch(knowledge_base_service=SearchBackend(), web_search_service=service, tracer=tracer)
        chat = request(web_search_enabled=True, web_search_provider_id="provider")
        assert await search.search_web_if_enabled(ExecutionContext(), chat.request, "query") == []
        tracer.start_span.return_value.finish.assert_called_once_with({"hit_count": 0}, cause)
        convert.assert_not_called()
        assert "Search web_search_error" in caplog.text
        assert "Search web_hits" not in caplog.text

    with caplog.at_level(logging.INFO, logger=search_stage.__name__):
        asyncio.run(run())


def test_web_result_conversion_accepts_sequence_override_and_emits_timezone():
    naive = datetime(2026, 6, 1, 12, 30, 45, 123456)
    local = naive.replace(tzinfo=timezone(timedelta(hours=8)))
    hits = [
        WebSearchResult(url="https://example.test/one", published_at=naive), None,
        WebSearchResult(published_at=local),
        WebSearchResult(published_at=naive.replace(tzinfo=timezone(timedelta(seconds=30)))),
    ]
    assert [row.seq for row in convert_web_search_results(hits)] == [1, 1, 1]
    converted = convert_web_search_results(hits, seq_func=lambda index: 100 + index)
    assert [(row.id, row.seq, row.metadata["published_at"]) for row in converted] == [
        ("https://example.test/one", 100, "2026-06-01T12:30:45Z"),
        ("web_search_2", 102, "2026-06-01T12:30:45+08:00"),
        ("web_search_3", 103, "2026-06-01T12:30:15Z"),
    ]


def test_query_expansion_uses_keyword_only_requests_with_per_target_thresholds(caplog):
    async def run():
        backend = SearchBackend(library("a"), library("b"))
        params = SearchParams(query_text='How can I compare "vision models", benchmarks?',
                              match_count=4, vector_threshold=.2, keyword_threshold=.3,
                              rerank=PipelineRerankOptions(top_k=6))
        chat = request(SearchTarget("knowledge_base", "a"), SearchTarget("knowledge", "b", ("v2",), True),
                       params=params)
        chat.state.rewrite_query = ""
        variants = expand_queries(params.query_text, params.query_text)
        assert variants == ["compare vision models benchmarks", "vision models", "compare", '"vision', 'models"']
        plugin = PluginSearch(knowledge_base_service=backend)
        assert await plugin.run_query_expansion(ExecutionContext(), chat) == []
        assert "Search expansion_done" not in caplog.text
        assert "Search kb_result kb_id=" not in caplog.text
        expanded = [call.args for call in backend.hybrid_search.await_args_list]
        assert len(expanded) == len(variants) * 2
        for kb, req in expanded:
            assert req.query_text in variants and req.query_embedding is None and req.disable_vector_match
            assert req.match_count == 12 and req.rerank is None and req.skip_context_enrichment
            expected = (.2, .24, None) if kb == "a" else (0, 0, ("v2",))
            assert (req.vector_threshold, req.keyword_threshold, req.knowledge_ids) == expected
        backend.get_query_embedding.assert_not_awaited()

    with caplog.at_level(logging.INFO, logger=search_stage.__name__):
        asyncio.run(run())


@pytest.mark.parametrize("outcome", ["no_scope", "no_hits", "failure", "hits", "partial"])
def test_chunk_search_dispatches_knowledge_results_only(outcome, monkeypatch, caplog):
    async def run():
        backend = SearchBackend(library("a"), library("b"))
        web_service = Mock(resolve=AsyncMock())
        expansion = AsyncMock(return_value=[SearchResult(id="expansion")])
        plugin = PluginSearch(knowledge_base_service=backend, web_search_service=web_service)
        monkeypatch.setattr(plugin, "run_query_expansion", expansion)

        main_target = SearchTarget("knowledge_base", "a")
        failing_target = SearchTarget("knowledge", "b", ("b-v1",))
        targets = {
            "no_scope": (), "no_hits": (main_target,), "failure": (failing_target,),
            "hits": (main_target,), "partial": (main_target, failing_target),
        }[outcome]
        chat = request(*targets, web_search_enabled=True, web_search_provider_id="provider", enable_query_expansion=True)
        start_results = [SearchResult(id="previous")]
        chat.state.search_result = start_results
        hits = [SearchResult(id="chunk", score=.53, knowledge_base_id="a", match_type=MatchType.KEYWORDS)]
        cause = ConnectionError("version store offline")
        next_error = ERR_SEARCH.with_error(RuntimeError("next handler result"))

        async def recall(kb_id, params):
            if kb_id == "b":
                raise cause
            return [] if outcome == "no_hits" else hits

        async def after_search(ctx, event, current_chat, next):
            assert current_chat is chat and current_chat.state.search_result == hits
            return next_error

        backend.hybrid_search.side_effect = recall
        follow = Mock(activation_events=Mock(return_value=(EventType.CHUNK_SEARCH,)),
                      on_event=AsyncMock(side_effect=after_search))
        manager = EventManager()
        manager.register(plugin)
        manager.register(follow)
        result = await manager.trigger(ExecutionContext(), EventType.CHUNK_SEARCH, chat)

        web_service.resolve.assert_not_awaited()
        expansion.assert_not_awaited()
        assert backend.hybrid_search.await_count == len(targets)
        if outcome in ("hits", "partial"):
            assert result is next_error
            follow.on_event.assert_awaited_once()
            assert chat.state.search_result == hits
            assert "Search result_score_before_normalize" in caplog.text and "Search final_score" in caplog.text
        else:
            follow.on_event.assert_not_awaited()
            if outcome == "no_scope":
                assert result is None and chat.state.search_result is start_results
            elif outcome == "no_hits":
                assert result is ERR_SEARCH_NOTHING and chat.state.search_result == []
            else:
                assert result.error_type == ERR_SEARCH.error_type and result.err is cause
                assert chat.state.search_result is start_results
        assert ("Search kb_search_partial_failure" in caplog.text) == (outcome == "partial")

    with caplog.at_level(logging.INFO, logger=search_stage.__name__):
        asyncio.run(run())


@pytest.mark.parametrize("rerank", [None, PipelineRerankOptions(top_k=0)])
def test_expansion_from_image_search_sends_text_params_and_uses_request_top_k(rerank, caplog):
    async def run():
        class TextSearch:
            def __init__(self):
                self.calls = []

            async def search(self, params):
                assert type(params) is SearchParams
                params.validate()
                self.calls.append(params)
                if params.query_text == "vision models":
                    return [SearchResult(id="hit")]
                raise ConnectionError("store unavailable")

        params = ImageSearchParams(
            query_text='How can I compare "vision models"?', query_image=b"image", query_embedding=(1, 2),
            match_count=10, rerank=rerank, knowledge_base_ids=("lib",),
        )
        chat = request(
            SearchTarget("knowledge", "lib", ("v2",)), SearchTarget("knowledge", "lib"), params=params,
        )
        chat.state.rewrite_query = ""
        backend = TextSearch()
        plugin = PluginSearch(knowledge_base_service=backend)
        hits = await plugin.run_query_expansion(ExecutionContext(), chat)
        assert [(row.id, row.knowledge_base_id) for row in hits] == [("hit", "lib")]
        assert len(backend.calls) == len(expand_queries(params.query_text, params.query_text))
        assert all(row.match_count == 20 and row.knowledge_base_ids == ("lib",) and row.skip_context_enrichment
                   for row in backend.calls)
        assert all(row.knowledge_ids == ("v2",) and row.disable_vector_match for row in backend.calls)
        assert all(row.query_embedding is None and row.rerank is None for row in backend.calls)
        assert chat.request.search.query_image == b"image"
        assert "Search expansion_hits" in caplog.text and "Search expansion_error" in caplog.text
        assert "Search expansion_done added=1" in caplog.text
        assert "Search kb_search_error" not in caplog.text and "Search kb_result" not in caplog.text

    with caplog.at_level(logging.INFO, logger=search_stage.__name__):
        asyncio.run(run())


def test_chinese_query_expansion_uses_search_segmentation_and_removes_question_prefix():
    query = "如何使用混合检索？"
    variants = expand_queries(query, query)
    assert "混合" in variants[0].split() or "混合检索" in variants[0].split()
    assert "使用混合检索？" in variants


def test_parallel_stage_isolates_additional_recall_and_keeps_image_evidence_on_deduplication():
    async def run():
        backend = SearchBackend(library("a"))
        backend.hybrid_search.return_value = [
            SearchResult(id="chunk", content="Same text", parent_chunk_id="parent"),
            SearchResult(id="sibling", content="Distinct text", parent_chunk_id="parent"),
        ]
        class Attachments:
            def __init__(self):
                self.lock = Lock()

            def build_prompt(self):
                return "source"

        attachments = Attachments()
        chat = request(SearchTarget("knowledge_base", "a"), attachments=attachments, intent_prompt_overrides={"key": "value"})
        chat.state.extra_state["shared"] = {"value": 1}

        class AdditionalRecall:
            def activation_events(self):
                return (EventType.ENTITY_SEARCH,)

            async def on_event(self, ctx, event, branch, next):
                assert event == EventType.ENTITY_SEARCH and branch is not chat
                assert branch.request.attachments is attachments
                branch.request.intent_prompt_overrides["key"] = "branch value"
                branch.state.extra_state["shared"]["value"] = 2
                branch.state.search_result = [
                    ImageSearchResult(
                        id="other-id", content=" SAME   TEXT ",
                        matched_images=(MatchedImage(chunk_id="image", knowledge_base_id="a", url="figure.png"),),
                    ),
                ]
                return await next()

        search = PluginSearch(knowledge_base_service=backend)
        parallel = PluginSearchParallel(search_plugin=search, additional_recall_plugins=(AdditionalRecall(),))
        manager = EventManager()
        PipelinePlugins(search=search, search_parallel=parallel).register(manager)
        assert await manager.trigger(ExecutionContext(), EventType.CHUNK_SEARCH_PARALLEL, chat) is None
        assert chat.state.extra_state == {"shared": {"value": 1}}
        assert chat.request.intent_prompt_overrides == {"key": "value"}
        assert [row.id for row in chat.state.search_result] == ["chunk", "sibling"]
        assert chat.state.search_result[0].matched_images[0].url == "figure.png"

    asyncio.run(run())


def test_parallel_stage_keeps_healthy_recall_when_an_extension_raises(caplog):
    async def run():
        backend = SearchBackend(library("a"))
        extension_started = asyncio.Event()

        async def recall(kb_id, params):
            await asyncio.wait_for(extension_started.wait(), 2)
            await asyncio.sleep(0)
            return [SearchResult(id="healthy", content="healthy")]

        class FailingRecall:
            def activation_events(self):
                return (EventType.ENTITY_SEARCH,)

            async def on_event(self, ctx, event, branch, next):
                extension_started.set()
                raise RuntimeError("extension failed")

        backend.hybrid_search.side_effect = recall
        chat = request(SearchTarget("knowledge_base", "a"))
        plugin = PluginSearch(knowledge_base_service=backend)
        manager = EventManager()
        manager.register(PluginSearchParallel(search_plugin=plugin, additional_recall_plugins=(FailingRecall(),)))
        assert await manager.trigger(ExecutionContext(), EventType.CHUNK_SEARCH_PARALLEL, chat) is None
        assert [row.id for row in chat.state.search_result] == ["healthy"]
        assert "branch_error stage=entity_search error=extension failed" in caplog.text

    asyncio.run(run())


@pytest.mark.parametrize("parallel", [False, True])
def test_cancelling_search_waits_for_inflight_recall_cleanup(parallel):
    async def run():
        backend = SearchBackend(library("a"))
        started = asyncio.Event()
        stopped = asyncio.Event()

        async def hybrid(kb_id, params):
            started.set()
            try:
                await asyncio.Future()
            finally:
                stopped.set()

        backend.hybrid_search.side_effect = hybrid
        chat = request(SearchTarget("knowledge_base", "a"))
        plugin = PluginSearch(knowledge_base_service=backend)
        ctx = ExecutionContext()
        if parallel:
            manager = EventManager()
            manager.register(PluginSearchParallel(search_plugin=plugin))
            task = asyncio.create_task(manager.trigger(ctx, EventType.CHUNK_SEARCH_PARALLEL, chat))
        else:
            task = asyncio.create_task(plugin.search_by_targets(ctx, chat))
        await asyncio.wait_for(started.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert stopped.is_set()

    asyncio.run(run())


def test_document_search_adapter_honors_resolved_versions_and_precomputed_vectors():
    async def run():
        class Backend:
            search = AsyncMock(return_value=[SearchResult(id="hit")])

        class Versions:
            get_knowledge_by_ids = AsyncMock(return_value=[SearchKnowledge(id="v2", knowledge_base_id="lib")])

        manager = EventManager()
        manager.register(PluginSearch(knowledge_base_service=Backend(), knowledge_service=Versions()))
        chat = request(params=SearchParams(query_text="refined query", knowledge_ids=("v2",), query_embedding=(1, 2)))
        chat.state.rewrite_query = chat.request.search.query_text
        assert await manager.trigger(ExecutionContext(), EventType.CHUNK_SEARCH, chat) is None
        params = Backend.search.await_args.args[0]
        assert params.knowledge_base_ids == ("lib",) and params.knowledge_ids == ("v2",)
        assert params.query_embedding == (1, 2) and params.skip_context_enrichment
        assert chat.request.search_targets == ()

    asyncio.run(run())


def test_target_stage_reuses_hybrid_service_through_engine_and_source_hydration():
    async def run():
        kb = library("lib")
        libraries = Mock(get_knowledge_bases_by_ids=AsyncMock(return_value=[kb]),
                         get_knowledge_base_by_id=AsyncMock(return_value=kb))
        model = Mock(embed=AsyncMock(return_value=[1, 2]), get_dimensions=Mock(return_value=2))
        models = Mock(get_embedding_model=AsyncMock(return_value=model))
        chunk = SearchChunk(source=CitationSource(chunk_id="hit", knowledge_id="v2", knowledge_base_id="lib",
                                                  text="canonical body", chunk_index=0, chunk_type="text"))
        chunks = Mock(
            get_knowledge_by_ids=AsyncMock(return_value=[SearchKnowledge(id="v2", knowledge_base_id="lib")]),
            list_chunks_by_ids=AsyncMock(return_value=[chunk]),
        )

        async def retrieve(params):
            assert params.knowledge_base_ids == ("lib",) and params.knowledge_ids == ("v2",)
            assert params.threshold == 0 and params.top_k == 150
            vector = params.retriever_type == RetrieverType.VECTOR
            if vector:
                assert params.embedding == (1, 2)
            return [RetrieveResult(retriever_type=params.retriever_type, results=[IndexWithScore(
                id="indexed", content="indexed content", chunk_id="hit", source_id="hit", source_type=SourceType.CHUNK,
                knowledge_id="v2", knowledge_base_id="lib", is_enabled=True, score=.8,
                match_type=MatchType.EMBEDDING if vector else MatchType.KEYWORDS,
            )])]

        engine = Mock(retrieve=AsyncMock(side_effect=retrieve),
                      support=Mock(return_value=(RetrieverType.VECTOR, RetrieverType.KEYWORDS)))
        recall = HybridSearchRecall(
            repo=libraries, models=models, resolve_engine=AsyncMock(return_value=CompositeRetrieveEngine.from_engine(engine)),
        )
        backend = HybridSearchService(recall=recall, repo=libraries, results=chunks)
        plugin = PluginSearch(knowledge_base_service=backend)
        manager = EventManager()
        manager.register(PluginSearchParallel(search_plugin=plugin))
        chat = request(SearchTarget("knowledge", "lib", ("v2",), True))
        assert await manager.trigger(ExecutionContext(), EventType.CHUNK_SEARCH_PARALLEL, chat) is None
        assert [row.content for row in chat.state.search_result] == ["canonical body"]
        assert engine.retrieve.await_count == 2
        model.embed.assert_awaited_once_with("refined query")

    asyncio.run(run())
