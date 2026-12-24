import asyncio
import json
import math
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import pytest

from shed_agent.RAG import (
    CitationSource, CompositeRetrieveEngine, EmbeddingModelIdentity, HybridSearchRecall, HybridSearchService, IndexWithScore,
    MatchType, RagContainer, RankResult, RerankDiagnostics, RerankModel, RerankOptions, RerankOutcome,
    RetrievalConfig, RetrieveResult, RetrieverType, SearchChunk, SearchKnowledge,
    SearchKnowledgeBase, SearchParams, SearchResult, SourceType, resolve_embedding_model_keys,
)
from shed_agent.RAG.retrieval.knowledgebase_search_fusion import fuse_or_deduplicate
from shed_agent.RAG.retrieval.knowledgebase_search_rerank import rerank_text
from shed_agent.RAG.retrieval.knowledgebase_search_results import process_search_results
from shed_agent.RAG.retrieval.rerank_passage import clean_passage, enriched_passage, tokenize_simple

VECTOR = RetrieverType.VECTOR
KEYWORDS = RetrieverType.KEYWORDS


def hit(chunk_id, score, *, channel=VECTOR, kb_id="lib", knowledge_id="v2", index_id=None):
    return IndexWithScore(
        id=index_id or chunk_id, content=f"indexed {chunk_id}", chunk_id=chunk_id,
        source_id=index_id or chunk_id, source_type=SourceType.CHUNK, knowledge_id=knowledge_id,
        knowledge_base_id=kb_id, score=score, is_enabled=True,
        vector_score=score if channel == VECTOR else 0,
        match_type=MatchType.EMBEDDING if channel == VECTOR else MatchType.KEYWORDS,
    )


def chunk(chunk_id, content=None, *, kb_id="lib", knowledge_id="v2", kind="text", parent=None, metadata=None, **kwargs):
    return SearchChunk(
        source=CitationSource(
            chunk_id=chunk_id, text=content or chunk_id, knowledge_id=knowledge_id, knowledge_base_id=kb_id,
            chunk_index=1, chunk_type=kind, parent_chunk_id=parent, chunk_metadata=metadata, content_revision=1,
            source_url="https://example.org/docs/v2", context_header="Heading",
        ),
        **kwargs,
    )


def service(retrieve, chunks, *, kb=None, configs=None, rerank_models=None):
    kb = kb or SearchKnowledgeBase(id="lib", embedding_model_id="model")
    repo = Mock()
    repo.get_knowledge_bases_by_ids = AsyncMock(return_value=[kb])
    results = Mock()
    docs = {row.source.knowledge_id: SearchKnowledge(
        id=row.source.knowledge_id, knowledge_base_id=row.source.knowledge_base_id, title="Library",
        parse_status="cancelled" if row.source.knowledge_id == "cancelled" else "",
    ) for row in chunks.values()}
    results.get_knowledge_by_ids = AsyncMock(side_effect=lambda ids: [docs[i] for i in ids if i in docs])
    results.list_chunks_by_ids = AsyncMock(side_effect=lambda ids: [chunks[i] for i in ids if i in chunks])
    engine = Mock()
    engine.support.return_value = (VECTOR, KEYWORDS)
    engine.retrieve = AsyncMock(side_effect=retrieve)
    composite = CompositeRetrieveEngine.from_engine(engine)
    recall = HybridSearchRecall(repo=repo, models=Mock(), resolve_engine=AsyncMock(return_value=composite))
    return HybridSearchService(
        recall=recall, repo=repo, results=results, config=configs, rerank_models=rerank_models, default_kb_id=kb.id,
    ), results


def test_rrf_ranks_each_list_independently_and_keeps_vector_metadata():
    a = hit("a", .9, index_id="vector-a")
    b = hit("b", .8)
    duplicates = [hit("a", .5), a, b]
    only_second_list = hit("d", .6)
    lists = {
        VECTOR: [duplicates, [only_second_list]],
        KEYWORDS: [[hit("b", 1000, channel=KEYWORDS), hit("a", 1, channel=KEYWORDS)]],
    }
    config = RetrievalConfig(rrf_k=20, rrf_vector_weight=2, rrf_keyword_weight=1)
    ranked = fuse_or_deduplicate(lists, config, {})
    assert [row.chunk_id for row in ranked] == ["a", "b", "d"]
    assert ranked[0].score == pytest.approx((2 / 21 + 1 / 22) / (3 / 21))
    assert (ranked[0].id, ranked[0].vector_rank, ranked[0].keyword_rank, ranked[0].vector_score) == (
        "vector-a", 1, 2, .9,
    )
    assert ranked[2].score == pytest.approx(2 / 3)
    assert (a.score, lists[KEYWORDS][0][0].score) == (.9, 1000)
    third = fuse_or_deduplicate(
        {**lists, RetrieverType.WEB_SEARCH: [[hit("d", .6)]]}, config, {RetrieverType.WEB_SEARCH: 3},
    )
    assert third[0].chunk_id == "d" and third[0].score == pytest.approx(5 / 6)


def test_single_channel_scales_each_bm25_list_and_preserves_raw_vector_score():
    config = RetrievalConfig()
    left = [hit("a", 80, channel=KEYWORDS), hit("b", 20, channel=KEYWORDS)]
    right = [hit("c", 5, channel=KEYWORDS), hit("b", 2, channel=KEYWORDS)]
    rows = fuse_or_deduplicate({KEYWORDS: [left, right]}, config, {})
    assert [(row.chunk_id, row.score) for row in rows] == [("a", 1.0), ("c", 1.0), ("b", .4)]
    assert left[0].score == 80
    vector = fuse_or_deduplicate({VECTOR: [[hit("a", .62), hit("a", .8)]]}, config, {})
    assert vector[0].score == .8


def test_search_recalls_concurrently_hydrates_before_top_k_and_enriches_once():
    async def run():
        channels = set()
        started = asyncio.Event()

        async def retrieve(request):
            assert request.top_k == 50
            channels.add(request.retriever_type)
            if channels == {VECTOR, KEYWORDS}:
                started.set()
            await asyncio.wait_for(started.wait(), 2)
            rows = [hit(i, score, channel=request.retriever_type) for i, score in
                    (("missing", .99), ("outdated", .95), ("primary", .9), ("other", .8))]
            rows.insert(0, hit("cancelled", 1, channel=request.retriever_type, knowledge_id="cancelled"))
            return [RetrieveResult(retriever_type=request.retriever_type, results=rows)]

        chunks = {
            "cancelled": chunk("cancelled", knowledge_id="cancelled"),
            "outdated": chunk("outdated", index_status="processing"),
            "primary": chunk("primary", "authoritative body", parent="parent", next_chunk_id="next",
                             previous_chunk_id="cross-version"),
            "parent": chunk("parent"),
            "cross-version": chunk("cross-version", knowledge_id="v3"),
            "next": chunk("next"),
        }
        search, repo = service(retrieve, chunks)
        params = SearchParams(query_text="migration", query_embedding=(.1, .2), match_count=1)
        candidates = await search.hybrid_search_candidates("lib", params)
        assert [row.chunk_id for row in candidates] == ["cancelled", "missing", "outdated", "primary", "other"]
        assert candidates[0].score == pytest.approx(1)
        assert candidates[1].score == pytest.approx((.7 / 62 + .3 / 62) / (1 / 61))
        results = await search.search(params)
        assert [row.id for row in results] == ["primary", "parent", "next"]
        assert results[0].content == "authoritative body" and results[0].matched_content == "indexed primary"
        assert results[1].match_type == MatchType.PARENT_CHUNK and results[1].score == results[0].score
        assert results[2].match_type == MatchType.NEARBY_CHUNK and results[2].score == 0
        assert repo.list_chunks_by_ids.await_args_list[0].args[0] == ["missing", "outdated", "primary", "other"]
        assert repo.list_chunks_by_ids.await_args_list[1].args[0] == ["parent", "next", "cross-version"]
        assert [row.id for row in await search.search(replace(params, skip_context_enrichment=True))] == ["primary"]

    asyncio.run(run())


def test_faq_expands_original_group_and_filters_exact_negative_questions():
    async def run():
        depths = []

        async def retrieve(request):
            assert request.retriever_type == VECTOR and request.knowledge_type == "faq"
            depths.append(request.top_k)
            rows = [hit("a", 1, index_id=f"a-{i}") for i in range(50)]
            if request.top_k > 50:
                rows = [hit("negative", 1), hit("a", .8), hit("b", .7)]
            return [RetrieveResult(retriever_type=VECTOR, results=rows)]

        chunks = {i: chunk(i, kind="faq") for i in ("a", "b")}
        chunks["negative"] = chunk("negative", kind="faq", metadata=b'{"negative_questions":[null,"  BLOCK ME  "]}')
        search, _ = service(retrieve, chunks, kb=SearchKnowledgeBase(
            id="lib", knowledge_base_type="faq", embedding_model_id="model",
        ))
        params = SearchParams(query_text="block me", query_embedding=(.1, .2), match_count=2)
        assert [row.chunk_id for row in await search.hybrid_search_candidates("lib", params)] == ["a", "b"]
        assert depths == [50, 100]

    asyncio.run(run())


def test_rerank_degrades_threshold_selects_diverse_hits_and_drops_changed_revision():
    async def run():
        async def retrieve(request):
            return [RetrieveResult(retriever_type=VECTOR, results=[
                hit("a", .9), hit("b", .8), hit("c", .7),
            ])]

        chunks = {
            "a": chunk("a", "same repeated prose", next_chunk_id="stale-neighbor"),
            "b": chunk("b", "same repeated prose"),
            "c": chunk("c", "different migration evidence", next_chunk_id="neighbor", previous_chunk_id="a",
                       metadata={"generated_questions": [{"question": "remove generated question"}]}),
            "neighbor": chunk("neighbor"),
            "stale-neighbor": chunk("stale-neighbor"),
        }
        model = Mock()

        async def rerank(query, passages):
            assert passages[-1] == "Library\n\nHeading\n\ndifferent migration evidence"
            chunks["a"] = replace(chunks["a"], source=replace(
                chunks["a"].source, content_revision=2, text="revised migration evidence",
            ))
            return [RankResult(0, .65), RankResult(1, .64), RankResult(2, .62), RankResult(9, .99)]

        model.rerank = AsyncMock(side_effect=rerank)
        models = Mock(
            list_models=AsyncMock(return_value=[RerankModel(id="first"), RerankModel(id="default", is_default=True)]),
            get_rerank_model=AsyncMock(return_value=model),
        )
        search, _ = service(retrieve, chunks, rerank_models=models)
        output = await search.hybrid_search_with_rerank("lib", SearchParams(
            disable_keywords_match=True, query_embedding=(.1, .2), query_text="upgrade", match_count=1,
            rerank=RerankOptions(top_k=2, threshold=.8),
        ))
        diag = output.meta.rerank
        assert diag.model_id == "default" and diag.outcome == RerankOutcome.THRESHOLD_DEGRADED
        assert diag.effective_threshold == pytest.approx(.56)
        assert diag.top_score == .65 and diag.candidate_count == 3 and diag.result_count == 2
        assert [row.id for row in output.results] == ["c", "neighbor", "a"]
        assert output.results[0].score == pytest.approx(.6 * .62 + .3 * .7 + .1)
        latest = output.results[-1]
        assert (latest.content, latest.content_revision, latest.match_type, latest.score) == (
            "revised migration evidence", 2, MatchType.NEARBY_CHUNK, 0,
        )
        # A valid row without metadata hydrates to an empty map (Knowledge.GetMetadata).
        assert latest.metadata == {}

    asyncio.run(run())


def test_passage_cleaning_preserves_code_and_chinese_search_tokens():
    assert clean_passage("# Title\n[link](https://example.org)\n```py\n<tag> **code**\n```\n") == (
        "Title\nlink\n<tag> **code**"
    )
    assert "索引" in tokenize_simple("保留原有索引")


def test_container_assembles_the_public_document_search():
    async def run():
        engine = Mock()
        engine.support.return_value = (KEYWORDS,)
        engine.retrieve = AsyncMock(return_value=[
            RetrieveResult(retriever_type=KEYWORDS, results=[hit("a", 10, channel=KEYWORDS)]),
        ])
        container = RagContainer(database=Mock(), elasticsearch=Mock(), prompts=Mock(), engine=engine)
        repo = Mock(get_knowledge_bases_by_ids=AsyncMock(return_value=[SearchKnowledgeBase(id="lib")]))
        rows = Mock(
            list_chunks_by_ids=AsyncMock(return_value=[chunk("a")]),
            get_knowledge_by_ids=AsyncMock(return_value=[SearchKnowledge(id="v2", knowledge_base_id="lib")]),
        )
        search = container.create_document_search(repo=repo, results=rows, models=Mock(), default_kb_id="lib")
        output = await search.search(SearchParams(query_text="keyword", disable_vector_match=True))
        assert [(row.id, row.score) for row in output] == [("a", 1)]
        assert engine.retrieve.await_args.args[0].top_k == 250

    asyncio.run(run())


def test_rerank_caps_ordinary_candidates_stably_and_scores_graph_rows(caplog):
    async def run():
        candidates = [
            SearchResult(id="low", content="low", score=.1),
            SearchResult(id="graph", content="图谱证据补充", match_type=MatchType.GRAPH),
            *[SearchResult(id=f"c{i}", content=f"body{i}", score=.8) for i in range(201)],
        ]
        model = Mock(
            max_passage_runes=Mock(return_value=4),
            rerank=AsyncMock(return_value=[RankResult(0, .6), RankResult(200, .3)]),
        )
        diagnostics = RerankDiagnostics(threshold=.2, effective_threshold=.2)
        tracer = Mock()
        output = await rerank_text(
            model, "query", candidates, suppressed_questions=set(), top_k=2, diagnostics=diagnostics, tracer=tracer,
        )
        model.rerank.assert_awaited_once_with("query", ["图谱证据", *(["body"] * 200)])
        assert [row.id for row in output] == ["graph", "c199"]
        assert output[0].score == pytest.approx(.6 * .6 + .3 * .6 + .1)
        assert output[0].metadata["base_score"] == "0.0000"
        assert diagnostics.candidate_count == 201
        assert tracer.start_span.return_value.finish.call_args.args[0]["max_candidates"] == 200
        assert "trimmed 201 rerank passages to the model's 4-character limit" in caplog.text

    caplog.set_level("INFO", logger="shed_agent.RAG.retrieval.knowledgebase_search_rerank")
    asyncio.run(run())


@pytest.mark.parametrize("scope_params", [
    {}, {"knowledge_base_ids": ("lib",)}, {"knowledge_ids": ("v2",)},
    {"knowledge_base_ids": ("lib",), "knowledge_ids": ("v2",)},
])
@pytest.mark.parametrize(("best", "outcome"), [
    (-.2, RerankOutcome.ALL_BELOW_THRESHOLD), (.1499, RerankOutcome.ALL_BELOW_THRESHOLD),
    (.15, RerankOutcome.FALLBACK_TOP1),
])
def test_hybrid_rerank_fallback_floor_is_independent_of_scope(scope_params, best, outcome):
    async def run():
        async def retrieve(request):
            return [RetrieveResult(retriever_type=KEYWORDS, results=[
                hit("a", 4, channel=KEYWORDS), hit("b", 3, channel=KEYWORDS),
            ])]

        model = Mock(rerank=AsyncMock(return_value=[RankResult(0, -.8), RankResult(1, best)]))
        models = Mock(list_models=AsyncMock(return_value=[RerankModel(id="model")]),
                      get_rerank_model=AsyncMock(return_value=model))
        search, _ = service(retrieve, {i: chunk(i) for i in ("a", "b")}, rerank_models=models)
        output = await search.hybrid_search_with_rerank("lib", SearchParams(
            query_text="upgrade", disable_vector_match=True, rerank=RerankOptions(), **scope_params,
        ))
        assert output.meta.rerank.outcome == outcome
        assert [row.id for row in output.results] == (["b"] if outcome == RerankOutcome.FALLBACK_TOP1 else [])

    asyncio.run(run())


def test_legacy_index_can_omit_kb_id_but_untyped_rows_cannot_seed_or_join_context():
    async def run():
        async def retrieve(request):
            assert request.knowledge_base_ids == ("lib",)
            return [RetrieveResult(retriever_type=KEYWORDS, results=[
                hit("conflicting", 4, channel=KEYWORDS, kb_id="other"),
                hit("untyped", 3.5, channel=KEYWORDS),
                hit("legacy", 3, channel=KEYWORDS, kb_id=""),
            ])]

        search, _ = service(retrieve, {
            "conflicting": chunk("conflicting"),
            "untyped": chunk("untyped", kind="", next_chunk_id="hidden"),
            "hidden": chunk("hidden"),
            "legacy": chunk("legacy", next_chunk_id="neighbor"),
            "neighbor": chunk("neighbor", kind=""),
        })
        rows = await search.search(SearchParams(
            query_text="upgrade", disable_vector_match=True, knowledge_base_ids=("lib",),
        ))
        assert [(row.id, row.match_type, row.knowledge_base_id) for row in rows] == [
            ("legacy", MatchType.KEYWORDS, "lib"),
        ]

    asyncio.run(run())


def test_passage_reads_serialized_generated_questions_and_logs_damaged_metadata(caplog):
    row = SearchResult(
        id="legacy", content="The source paragraph",
        chunk_metadata='{"generated_questions":[{"question":"How do I migrate?"},{"question":"What changed?"}]}',
    )
    assert enriched_passage(row, False) == "The source paragraph\n\nHow do I migrate?; What changed?"
    assert enriched_passage(row, True) == "The source paragraph"
    with caplog.at_level("WARNING", logger="shed_agent.RAG.retrieval.rerank_passage"):
        for value in ("{broken", '"invalid root"', '{"generated_questions":[{"question":false}]}'):
            assert enriched_passage(replace(row, chunk_metadata=value), False) == "The source paragraph"
    assert len(caplog.records) == 3
    assert all("failed to parse chunk metadata for rerank" in record.message
               and "legacy" in record.message for record in caplog.records)


def test_batch_hydration_projects_db_fields_and_expands_only_current_seeds():
    doc = SearchKnowledge(
        id="v2", knowledge_base_id="lib", title="Release 2", file_name="changes.html", source="manual",
        channel="api", description="Release notes", metadata=b'{"internal":true,"numbers":[1000000,2.5]}',
        custom_metadata='{"z":null,"series":" stable ","flags":{"b":false,"a":true}}',
    )
    chunks = {
        "edited": chunk("edited", next_chunk_id="hidden"),
        "failed": chunk("failed", index_status="failed", parent="hidden"),
        "disabled": chunk("disabled", is_enabled=False),
        "directory": chunk("directory", kind="parent_text"),
        "primary": chunk("primary", "stored body", parent="parent", index_status="",
                         next_chunk_id="next", previous_chunk_id="previous"),
        "parent": chunk("parent", kind="summary"),
        "next": chunk("next", kind="table_column"),
        "previous": chunk("previous", kind="table_summary"),
    }
    repo = Mock(
        get_knowledge_by_ids=AsyncMock(return_value=[doc]),
        list_chunks_by_ids=AsyncMock(side_effect=lambda ids: [chunks[i] for i in reversed(ids) if i in chunks]),
    )
    ids = ["edited", "failed", "gone", "disabled", "directory", "primary", "primary"]
    rows = asyncio.run(process_search_results(
        repo, [hit(i, .8) for i in ids], 1, False, expected_revisions={"edited": 0},
    ))
    repo.get_knowledge_by_ids.assert_awaited_once_with(["v2"])
    assert [c.args[0] for c in repo.list_chunks_by_ids.await_args_list] == [ids, ["parent", "next", "previous"]]
    assert [(r.id, r.match_type, r.score, r.vector_score) for r in rows] == [
        ("primary", MatchType.EMBEDDING, .8, .8), ("parent", MatchType.PARENT_CHUNK, .8, 0),
        ("next", MatchType.NEARBY_CHUNK, 0, 0), ("previous", MatchType.NEARBY_CHUNK, 0, 0),
    ]
    assert rows[0].content == "stored body" and rows[0].matched_content == "indexed primary"
    for row in rows:
        assert row.primary_source == chunks[row.id].source
        assert (row.knowledge_filename, row.knowledge_channel, row.knowledge_description) == (
            "changes.html", "api", "Release notes",
        )
        assert row.metadata == {"internal": "true", "numbers": "[1e+06 2.5]"}
        assert row.knowledge_custom_metadata == "flags: map[a:true b:false]\nseries: stable"


def test_search_hydration_limits_the_pool_before_either_read():
    hits = [hit(str(i), 1, knowledge_id=f"v{i}") for i in range(501)]
    repo = Mock(
        get_knowledge_by_ids=AsyncMock(side_effect=lambda ids: [SearchKnowledge(id=i, knowledge_base_id="lib")
                                                                for i in ids]),
        list_chunks_by_ids=AsyncMock(return_value=[]),
    )
    assert asyncio.run(process_search_results(repo, hits, 1, False)) == []
    repo.get_knowledge_by_ids.assert_awaited_once_with([f"v{i}" for i in range(500)])
    repo.list_chunks_by_ids.assert_awaited_once_with([str(i) for i in range(500)])


@pytest.mark.parametrize("failure", ["knowledge", "primary", "enrichment"])
def test_search_hydration_propagates_required_reads_and_keeps_primary_on_enrichment_error(failure):
    error = OSError("database read failed")
    doc = SearchKnowledge(id="v2", knowledge_base_id="lib")
    repo = Mock(
        get_knowledge_by_ids=AsyncMock(side_effect=error if failure == "knowledge" else None, return_value=[doc]),
        list_chunks_by_ids=AsyncMock(side_effect=error if failure == "primary" else [[chunk("a", parent="p")], error]),
    )
    request = process_search_results(repo, [hit("a", 1)], 1, False)
    if failure == "enrichment":
        assert [r.id for r in asyncio.run(request)] == ["a"]
    else:
        with pytest.raises(OSError) as exc:
            asyncio.run(request)
        assert exc.value is error
        assert repo.list_chunks_by_ids.await_count == (1 if failure == "primary" else 0)


@pytest.mark.parametrize("limit", [0, -1])
def test_nonpositive_primary_limit_skips_repository(limit):
    repo = Mock()
    assert asyncio.run(process_search_results(repo, [hit("a", 1)], limit, False)) == []
    assert not repo.mock_calls


def test_stored_passage_metadata_accepts_bytes_and_ignores_empty_payload(caplog):
    row = SearchResult(id="c", content="body", chunk_metadata=b'{"generated_questions":[{"question":"why?"}]}')
    assert enriched_passage(row, False) == "body\n\nwhy?"
    assert enriched_passage(row, True) == "body"
    assert enriched_passage(replace(row, chunk_metadata=b""), False) == "body"
    assert not caplog.records
    assert enriched_passage(replace(row, chunk_metadata=b"{"), False) == "body"
    assert "failed to parse chunk metadata" in caplog.text


@pytest.mark.parametrize(("metadata", "excluded"), [
    ({"negative_questions": [None, " Block me "]}, True),
    ('{"negative_questions":[null," Block me ",""]}', True),
    (b'{"negative_questions":[null," Block me "]}', True),
    (b'{"negative_questions":["block me",42]}', False),
    (b'{"negative_questions":["block me later"]}', False),
    (b"{", False),
])
def test_faq_filter_reads_stored_negative_questions(metadata, excluded):
    async def retrieve(request):
        return [RetrieveResult(retriever_type=VECTOR, results=[hit("faq", 1)])]

    search, _ = service(retrieve, {"faq": chunk("faq", kind="faq", metadata=metadata)}, kb=SearchKnowledgeBase(
        id="lib", knowledge_base_type="faq", embedding_model_id="model",
    ))
    rows = asyncio.run(search.hybrid_search_candidates("lib", SearchParams(
        query_text=" BLOCK ME ", disable_keywords_match=True, query_embedding=(.5,), match_count=1,
    )))
    assert [row.chunk_id for row in rows] == ([] if excluded else ["faq"])


@pytest.mark.parametrize("iterative", [False, True])
def test_faq_deadline_cancels_the_database_read(iterative, monkeypatch):
    from shed_agent.RAG.retrieval import knowledgebase_search_faq as faq

    async def run():
        kb = SearchKnowledgeBase(id="lib", knowledge_base_type="faq")
        batch = Mock(primary=kb, knowledge_bases=[kb], depth=1, groups=[])
        hits = [hit("a", 1)]
        calls = AsyncMock(return_value=[RetrieveResult(retriever_type=VECTOR, results=hits)])
        monkeypatch.setattr(faq, "retrieve_from_stores", calls)

        async def blocked_read(ids):
            await asyncio.Future()

        repo = Mock(list_chunks_by_ids=AsyncMock(side_effect=blocked_read))
        params = SearchParams(query_text="blocked", match_count=2 if iterative else 1)
        # An expired deadline is delivered at the first suspended read.
        task = asyncio.create_task(faq.apply_faq_post_processing(
            repo, batch, hits, {VECTOR: [hits]}, params, lambda lists: hits,
            deadline=asyncio.get_running_loop().time(),
        ))
        done, _ = await asyncio.wait([task], timeout=1)
        if task not in done:
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            pytest.fail("FAQ read ignored its deadline")
        with pytest.raises(TimeoutError):
            task.result()
        repo.list_chunks_by_ids.assert_awaited_once_with(["a"])
        assert calls.await_count == int(iterative)

    asyncio.run(run())


@pytest.mark.parametrize(("score", "display"), [(math.nan, "NaN"), (math.inf, "+Inf"), (-math.inf, "-Inf")])
def test_rerank_observation_accepts_strict_json(score, display):
    tracer = Mock()
    diag = RerankDiagnostics(threshold=-math.inf, effective_threshold=-math.inf)
    model = Mock(rerank=AsyncMock(return_value=[RankResult(0, score)]))
    asyncio.run(rerank_text(model, "q", [SearchResult(id="x", content="body")], suppressed_questions=set(),
                            top_k=1, diagnostics=diag, tracer=tracer, minimum_fallback_score=-math.inf))
    summary = tracer.start_span.return_value.finish.call_args.args[0]
    assert tuple(summary[k] for k in ("threshold", "effective_threshold", "fallback_min_score", "top_model_score")) == (
        "-Inf", "-Inf", "-Inf", display,
    )
    json.dumps(summary, allow_nan=False)
    json.dumps(diag.to_dict(), allow_nan=False)


@pytest.mark.parametrize("options", [None, RerankOptions(enabled=False), RerankOptions()])
def test_empty_service_response_has_a_list(options):
    search, _ = service(AsyncMock(return_value=[]), {})
    result = asyncio.run(search.hybrid_search_with_rerank("lib", SearchParams(
        query_text="missing", disable_vector_match=True, rerank=options,
    )))
    assert result.results == []
    if options is not None:
        assert result.meta.rerank.outcome == (RerankOutcome.NO_CANDIDATES if options.is_enabled else RerankOutcome.DISABLED)


def test_primary_kb_resolution_preserves_request_precedence():
    params = SearchParams(knowledge_ids=("paper-a",))
    assert params.primary_knowledge_base_id() == ""
    assert params.primary_knowledge_base_id("host") == "host"
    assert replace(params, knowledge_base_ids=("override",)).primary_knowledge_base_id("host") == "override"


def test_search_without_explicit_or_default_library_stops_before_recall():
    recall = Mock()
    search = HybridSearchService(recall=recall, repo=Mock(), results=Mock())
    with pytest.raises(ValueError, match="primary knowledge base"):
        asyncio.run(search.search(SearchParams(query_text="evidence", knowledge_ids=("paper-a",))))
    recall._recall.assert_not_called()


def test_public_embedding_keys_resolve_each_model_once_and_fall_back_to_id():
    models = Mock(get_model_by_id=AsyncMock(side_effect=[EmbeddingModelIdentity("encoder", "endpoint", 768),
                                                         LookupError("missing")]))
    kbs = [SearchKnowledgeBase(id=k, embedding_model_id=m) for k, m in [("a", "ok"), ("b", "ok"), ("c", "other")]]
    assert asyncio.run(resolve_embedding_model_keys(kbs, models)) == {
        "a": "encoder|endpoint|768", "b": "encoder|endpoint|768", "c": "other",
    }
    assert [call.args[0] for call in models.get_model_by_id.await_args_list] == ["ok", "other"]
