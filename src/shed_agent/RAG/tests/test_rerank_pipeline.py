"""Behavioral checks for the shared reranker with injected models."""

import asyncio
import json
import math
from dataclasses import asdict
from unittest.mock import AsyncMock, Mock

import pytest

from shed_agent.RAG import (
    ErrImagesUnsupported, ImageKnowledgeSearchOptions, ImageLimits, ImageSearchResult, KnowledgeSearchOptions,
    PipelineState, RankDocument, RankResult, RerankDiagnostics, RerankOutcome, RerankRunOptions, Reranker,
    RerankerConfig, RerankerIdentity, SearchResult, composite_score, enriched_passage, fallback_min_score,
    image_keep_score_for, pre_boost_score, rerank, rerank_with_indices, select_mmr,
)
from shed_agent.RAG.retrieval.knowledgebase_search_rerank import rerank_text


def run(rows, scores, options=None, **kwargs):
    model = Mock(rerank=AsyncMock(return_value=scores))
    return asyncio.run(rerank(model, "migration", rows, options, **kwargs))


def test_passages_trace_preserves_code_images_questions_and_source_positions():
    row = ImageSearchResult(
        id="diagram",
        content=("# Changes\n[docs](https://example.com)\n\n"
                 "~~~python\nx = '<API>'\nurl = 'https://example.com'\n~~~\n"),
        knowledge_title="Library 2",
        context_header="Migration / APIs",
        knowledge_base_id="lib",
        image_info='[{"caption":"Migration flow","ocr_text":"v1 → v2"}]',
        chunk_metadata={"generated_questions": [{"question": "What changed?", "content_revision": 1}]},
        content_revision=2,
        metadata={"original": "yes"},
    )
    empty = SearchResult(id="empty", knowledge_title="Title alone", content="![photo](https://example.com/x)")
    scores = [RankResult(-1, .99), RankResult(0, .8, RankDocument("provider evidence")), RankResult(1, .99)]
    result = run([empty, row], scores)

    assert result.candidates == [row]
    assert result.passages == [
        "Library 2\n\nMigration / APIs\n\nChanges\ndocs\n\nx = '<API>'\nurl = 'https://example.com'"
        "\n\nMigration flow\nv1 → v2\nWhat changed?"
    ]
    assert result.model_scores == [scores[1]]
    assert result.scored == result.results
    assert result.indices == [1]
    assert row.metadata == {"original": "yes"}
    assert result.results[0].metadata == {
        "original": "yes", "base_score": "0.0000", "model_score": "0.8000", "composite_score": "0.5800",
    }
    assert "What changed?" not in run([row], scores, suppressed_questions={"lib"}).passages[0]


@pytest.mark.parametrize(("threshold", "score", "floor", "outcome", "effective", "expected"), [
    (.2, .2, .15, RerankOutcome.OK, .2, [0]),
    (.5, .35, .15, RerankOutcome.THRESHOLD_DEGRADED, .35, [0]),
    (.4, .299, .15, RerankOutcome.FALLBACK_TOP1, .3, [0]),
    (.2, .149, .15, RerankOutcome.ALL_BELOW_THRESHOLD, .2, []),
    (.2, -.3, -math.inf, RerankOutcome.FALLBACK_TOP1, .2, [0]),
    (0.0, 0.0, .15, RerankOutcome.OK, 0.0, [0]),
])
def test_threshold_degrades_once_then_uses_floor(threshold, score, floor, outcome, effective, expected):
    result = run([SearchResult(content="body")], [RankResult(0, score)],
                 RerankRunOptions(threshold=threshold, fallback_min_score=floor))
    assert result.diagnostics.applied
    assert result.diagnostics.outcome == outcome
    assert result.diagnostics.effective_threshold == pytest.approx(effective)
    assert result.indices == expected
    assert fallback_min_score(False) == .15
    assert fallback_min_score(True) == -math.inf


def test_faq_ties_at_one_are_sorted_by_pre_boost_score():
    rows = [
        SearchResult(id="lower", chunk_type="faq", content="FAQ first", knowledge_title="hidden", score=.1),
        SearchResult(id="higher", chunk_type="faq", content="FAQ second", context_header="hidden", score=.9),
        SearchResult(id="web", content="positive web result", knowledge_source="WEB_SEARCH", score=.6),
    ]
    result = run(rows, [RankResult(0, .9), RankResult(1, .8), RankResult(2, .4)],
                 RerankRunOptions(faq_score_boost=2))
    assert [r.id for r in result.results] == ["higher", "lower", "web"]
    assert result.passages[:2] == ["FAQ first", "FAQ second"]
    assert [r.score for r in result.results[:2]] == [1, 1]
    assert [pre_boost_score(r) for r in result.results[:2]] == pytest.approx([.85, .67])
    assert result.results[0].metadata["faq_original_score"] == "0.8500"
    assert result.results[0].metadata["faq_boosted"] == "true"
    assert result.results[2].score == pytest.approx(.6 * .4 + .3 * .6 + .1 * .95)
    assert composite_score(rows[0], 99, 99) == 1 and composite_score(rows[0], -99, -99) == 0
    assert pre_boost_score(rows[0]) == .1 and pre_boost_score(None) == 0


def test_mmr_deduplicates_passages_by_jaccard_and_retains_stable_ties():
    rows = [
        SearchResult(content="upgrade shared phrase", score=.9),
        SearchResult(content="upgrade shared phrase", score=.89),
        SearchResult(content="independent evidence", score=.8),
        SearchResult(content="fourth document", score=.8),
    ]
    assert select_mmr(rows, 4) == [0, 2, 3, 1]
    assert select_mmr(rows, 2, 1.0) == [0, 1]
    assert select_mmr(rows, 1, 0.0) == [0]
    assert select_mmr(rows, 0) == []


def test_image_fallback_retains_an_omitted_score_without_fabricating_one():
    def image(chunk_id, vector, ocr="", image_info=None):
        return ImageSearchResult(
            id=chunk_id, content=chunk_id, chunk_type="image_vector", score=.7, vector_score=vector,
            image_info=image_info if image_info is not None else json.dumps([{"ocr_text": ocr}]),
        )

    rows = [
        image("omitted diagram", .95), image("rejected diagram", .9),
        image("lower diagram", .89), image("text-heavy", .99, ocr="字" * 200),
        image("unreadable", .99, image_info="{"), image("weak", .249),
        SearchResult(id="text", content="text"),
    ]
    tracer = Mock()
    result = run(rows, [RankResult(i, .8 if i == 6 else .1) for i in range(1, 7)],
                 RerankRunOptions(threshold=.2, top_k=1, image_keep_score=image_keep_score_for(.2)), tracer=tracer)

    assert result.indices == [6, 0, 1]
    assert result.results[1].score == rows[0].score
    assert result.results[1].metadata == {"kept_by": "image_vector"}
    assert result.results[2].metadata["model_score"] == "0.1000"
    assert result.diagnostics.images_kept == 2 and result.diagnostics.images_scored == 0
    summary = tracer.start_span.return_value.finish.call_args.args[0]
    assert summary["image_samples"][0]["decision"] == "image_vector_fallback"
    assert "model_score" not in summary["image_samples"][0]
    assert image_keep_score_for(.4) == .4


def test_visual_score_indices_are_mapped_before_text_fallback():
    rows = [
        SearchResult(content="text", id="text"),
        ImageSearchResult(content="first caption", id="first", chunk_type="image_vector",
                          vector_score=.99, image_info='[{"ocr_text":""}]'),
        ImageSearchResult(content="second caption", id="second", chunk_type="image_vector",
                          image_info='[{"ocr_text":""}]'),
    ]
    model = Mock(
        accepts_images=Mock(return_value=True), image_limits=Mock(return_value=ImageLimits()),
        rerank_images=AsyncMock(return_value=[RankResult(-1, 1), RankResult(0, .1), RankResult(2, 1)]),
        rerank=AsyncMock(return_value=[RankResult(1, .8), RankResult(0, .4)]),
    )
    # Already-accepted JPEG bytes use the same passthrough as Go imageprep.
    loader = AsyncMock(return_value=b"\xff\xd8\xff")
    result = asyncio.run(rerank(model, "migration", rows,
                                RerankRunOptions(threshold=.2, load_image=loader, image_keep_score=.25)))
    model.rerank.assert_awaited_once_with("migration", ["text", "second caption"])
    assert [score.index for score in result.model_scores] == [2, 0, 1]
    assert result.indices == [2, 0]
    assert result.diagnostics.images_scored == 1
    assert result.diagnostics.images_kept == 0


def test_model_error_keeps_original_input_even_with_a_cap():
    rows = [SearchResult(content="first", score=.1), SearchResult(content="second", score=.9)]
    model = Mock(rerank=AsyncMock(side_effect=RuntimeError("offline")))
    result = asyncio.run(rerank(model, "migration", rows, RerankRunOptions(max_candidates=1, top_k=1)))
    assert result.results is rows
    assert result.indices == [0, 1]
    assert result.candidates == [rows[1]]
    assert result.passages == ["second"]
    assert result.model_scores == result.scored == []
    assert result.diagnostics.outcome == RerankOutcome.MODEL_ERROR
    assert result.diagnostics.error == "offline"


def test_image_options_builder_preserves_the_text_only_dataclass_shape():
    base = KnowledgeSearchOptions(match_count=4, vector_threshold=0.0)
    image = base.with_encoded_query_image("R0lGODlh")
    assert type(image) is ImageKnowledgeSearchOptions
    assert image.query_image == b"GIF89a" and image.query_image_media_type == "image/gif"
    assert asdict(image) == dict(asdict(base), query_image=b"GIF89a", query_image_media_type="image/gif")
    assert "query_image" not in asdict(base)
    assert image.with_encoded_query_image("").query_image == b""


def test_reranker_contract_includes_identity_with_runtime_checks():
    class Model:
        def get_model_name(self):
            return "local scorer"

        def get_model_id(self):
            return "local"

        async def rerank(self, query, documents):
            raise ErrImagesUnsupported()

    class TextOnly:
        async def rerank(self, query, documents):
            return []

    assert isinstance(Model(), Reranker)
    assert isinstance(Model(), RerankerIdentity)
    assert not isinstance(TextOnly(), Reranker)
    assert str(ErrImagesUnsupported()) == "rerank model does not accept images"
    config = RerankerConfig(model_id="local", api_key="sensitive-test-value", spec={"api": "generic"})
    assert config.spec["api"] == "generic"
    assert "sensitive-test-value" not in repr(config)


@pytest.mark.parametrize(("payload", "expected"), [
    ('{"index":3,"score":0.8,"relevance_score":0,"document":"snippet"}', RankResult(3, 0, RankDocument("snippet"))),
    ('{"Index":2,"relevance_score":null,"score":-0.1,"document":{"TEXT":"excerpt"}}',
     RankResult(2, -.1, RankDocument("excerpt"))),
    ('{"document":null}', RankResult(0, 0)),
    ('{}', RankResult(0, 0)),
])
def test_provider_rank_result_uses_presence_and_accepts_both_document_shapes(payload, expected):
    assert RankResult.from_json(payload.encode()) == expected


@pytest.mark.parametrize("payload", [
    '{"index":true}', '{"index":1.0}', '{"score":"0.4"}', '{"score":1e999}',
    '{"relevance_score":0.3,"score":false}', '{"document":{"text":42}}', '{"document":[]}', '{"score":NaN}',
])
def test_malformed_provider_rank_result_is_rejected(payload):
    with pytest.raises(ValueError):
        RankResult.from_json(payload)


@pytest.mark.parametrize("entry_point", [rerank_with_indices, rerank_text])
def test_base_diagnostics_reports_visual_scoring_and_vector_fallback(entry_point):
    rows = [
        ImageSearchResult(id=key, content=key, chunk_type="image_vector", vector_score=.9, image_info=" [{}] ")
        for key in ("visual", "protected")
    ]
    model = Mock(
        accepts_images=Mock(return_value=True), image_limits=Mock(return_value=ImageLimits()),
        rerank_images=AsyncMock(return_value=[RankResult(0, .9)]), rerank=AsyncMock(return_value=[RankResult(0, .1)]),
    )
    diagnostics = RerankDiagnostics(threshold=.2)
    state = PipelineState(rerank_diagnostics=diagnostics)
    result = asyncio.run(entry_point(
        model, "q", rows, suppressed_questions=set(), top_k=1, diagnostics=diagnostics, tracer=Mock(),
        load_image=AsyncMock(return_value=b"GIF89a"), image_keep_score=.25,
    ))
    if entry_point is rerank_with_indices:
        assert result.diagnostics is diagnostics
        result = result.results
    assert [row.id for row in result] == ["visual", "protected"]
    assert (state.rerank_diagnostics.images_scored, state.rerank_diagnostics.images_kept) == (1, 1)
    assert diagnostics.to_dict()["images_scored"] == diagnostics.to_dict()["images_kept"] == 1
    assert "images_scored" not in asdict(diagnostics)
    assert "images_scored" not in RerankDiagnostics().to_dict()


def test_image_fallback_ignores_malformed_metadata_and_deduplicates_provider_indices():
    image = ImageSearchResult(content="diagram", chunk_type="image_vector", vector_score=.8, image_info="[{}]")
    malformed = ImageSearchResult(content="invalid", chunk_type="image_vector", vector_score=.9, image_info=42)
    assert enriched_passage(malformed, False) == "invalid"
    result = run(
        [image, malformed, SearchResult(content="match")],
        [RankResult(0, .045), RankResult(0, .1), RankResult(1, .03), RankResult(2, .9)],
        RerankRunOptions(threshold=.2, top_k=1, image_keep_score=.25),
    )
    assert result.indices == [2, 0]
    assert result.results[1].metadata["model_score"] == "0.1000"


def test_go_zero_value_options_and_standalone_mmr_question_suppression():
    options = RerankRunOptions()
    assert options.threshold == options.fallback_min_score == 0
    metadata = {"generated_questions": [{"question": "same shared words create large overlap here"}]}
    rows = [
        SearchResult(content="first", chunk_metadata=metadata, knowledge_base_id="lib", score=.9),
        SearchResult(content="second", chunk_metadata=metadata, knowledge_base_id="lib", score=.89),
        SearchResult(content="third", score=.8),
    ]
    assert select_mmr(rows, 2) == [0, 2]
    assert select_mmr(rows, 2, suppressed_questions={"lib"}) == [0, 1]
