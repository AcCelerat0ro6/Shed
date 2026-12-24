import asyncio
import base64
import json
from dataclasses import replace
from io import BytesIO
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from PIL import Image

from shed_agent import RAG
from shed_agent.RAG.retrieval import image_evidence, knowledge_image_reader, knowledgebase_search_rerank


def source(chunk_id="p", kind="text", **kwargs):
    return RAG.CitationSource(chunk_id=chunk_id, knowledge_id="version", knowledge_base_id="lib",
                              chunk_index=1, text="content", chunk_type=kind, **kwargs)


def test_capture_plain_result_and_keep_it_through_copy():
    info = '[{"original_url":" asset "}]'
    row = RAG.SearchResult(primary_source=source(kind="image_vector", image_info=info))
    saved = image_evidence.capture_image_evidence(row)
    assert saved.matched_images == (RAG.MatchedImage(chunk_id="p", knowledge_base_id="lib", url="asset"),)
    assert replace(saved, score=.8).image_info == info and not row.matched_images
    assert image_evidence.capture_image_evidence(saved) is saved


def test_child_evidence_survives_rewritten_citations_and_later_replace():
    locator = RAG.SourceLocator(type="pdf", page=2)
    primary = source(source_locators=(locator,))
    leaf = RAG.SearchResult(primary_source=primary)
    foreign = RAG.SearchResult(primary_source=replace(primary, chunk_id="foreign", knowledge_id="other"))
    rewritten = leaf.with_context("merged", citation_sources=(leaf, foreign))
    info = '[{"url":"local://diagram","ocr_text":"recognized"}]'
    child = RAG.SearchChunk(source=replace(source("ocr", "image_ocr", parent_chunk_id="p",
                                      source_locators=(locator,), image_info=info), text="recognized"))
    repo = Mock(list_chunks_by_parent_ids=AsyncMock(return_value=[child]))
    enriched, = asyncio.run(image_evidence.enrich_image_info(repo, [rewritten]))
    assert json.loads(enriched.image_info)[0]["url"] == "local://diagram"
    assert enriched.citation_sources[0].source_locators[0].quote == "recognized"
    assert enriched.citation_sources[1].source_locators[0].quote == ""
    assert replace(enriched, score=.7).source_locators == enriched.source_locators
    assert enriched.source_locators[0].quote == "recognized" and leaf.source_locators[0].quote == ""


def test_invalid_length_still_streams_under_limit(monkeypatch):
    data = b"some image bytes"
    make_client = httpx.AsyncClient
    transport = httpx.MockTransport(lambda _: httpx.Response(200, headers={"content-length": "unknown"}, content=data))
    monkeypatch.setattr(knowledge_image_reader.httpx, "AsyncClient", lambda **kwargs: make_client(transport=transport))
    monkeypatch.setattr(knowledge_image_reader, "_pinned_host", AsyncMock(return_value="93.184.216.34"))
    assert asyncio.run(knowledge_image_reader.download_image("https://example.org/img")) == data
    monkeypatch.setattr(knowledge_image_reader, "MAX_IMAGE_BYTES", 4)
    with pytest.raises(ValueError, match="exceeds"):
        asyncio.run(knowledge_image_reader.download_image("https://example.org/img"))


@pytest.mark.parametrize("raw", ["", "invalid", "{}", "[]", "null"])
def test_bad_image_metadata_has_chunk_error(raw):
    reader = RAG.KnowledgeImageReader(Mock())
    with pytest.raises(ValueError, match=r"^chunk test carries no image$"):
        asyncio.run(reader(RAG.ImageSearchResult(id="test", image_info=raw)))


def test_model_lookup_logs_failure_without_losing_exception(caplog):
    failure = RuntimeError("provider down")
    repo = Mock(get_knowledge_base_by_id=AsyncMock(return_value=Mock(embedding_model_id="vision-id")))
    models = Mock(get_embedding_model=AsyncMock(side_effect=failure))
    with pytest.raises(RuntimeError) as error:
        asyncio.run(RAG.get_query_image_embedding("lib", b"image", repo=repo, model_service=models))
    assert error.value is failure
    assert "vision-id" in caplog.text and "get_query_image_embedding" in caplog.text


@pytest.mark.parametrize("mode", ["RGB", "L"])
def test_png_conversion_preserves_opaque_source_mode(mode):
    image = Image.new(mode, (120, 120))
    image.putpixel((1, 1), 128 if mode == "L" else (255, 255, 255))
    data = BytesIO()
    image.save(data, format="BMP")
    expected = BytesIO()
    image.save(expected, format="PNG")
    result = RAG.prepare_image(data.getvalue(), RAG.ImageLimits(max_bytes=expected.tell(), mime_types=("image/png",)))
    with Image.open(BytesIO(result.data)) as prepared:
        assert prepared.size == image.size and prepared.mode == mode


def png_bytes():
    buf = BytesIO()
    Image.new("RGB", (10, 10), "blue").save(buf, "PNG")
    return buf.getvalue()


def test_query_image_through_request_branch_and_recall():
    data = png_bytes()
    encoded = base64.b64encode(data).decode()
    for value in (encoded[:8] + "\r\n" + encoded[8:], "data:;base64," + encoded,
                  " data:image/png;base64," + encoded + "\n"):
        assert RAG.decode_query_image(value) == (data, "image/png")
    assert RAG.decode_query_image(" \t") == (b"", "")
    # A supported declared MIME has precedence at the wire boundary, as in qa.go.
    assert RAG.decode_query_image("data:image/gif;base64," + encoded) == (data, "image/gif")
    options = RAG.KnowledgeSearchOptions(match_count=4, vector_threshold=.25).with_encoded_query_image(encoded)
    request = RAG.PipelineRequest.from_knowledge_search_options(
        RAG.SearchParams(knowledge_base_ids=("lib",), knowledge_ids=("paper-a",), query_embedding=[.9]), options)
    assert request.query_image == data and request.query_image_media_type == "image/png"
    assert request.search.query_embedding is None
    search = replace(request.search, query_embedding=[.4], query_text="user text")
    request = replace(request, search=search, images=["first"], vlm_model_id="vision", chat_model_supports_vision=True)
    state = RAG.PipelineState(rewrite_query="new text", context_images=["uri"],
                              context_image_chunk_ids=["c"], image_description="diagram")
    branch = RAG.ChatManage(request=request, state=state).clone()
    params = branch.recall_params()
    params.validate()
    assert branch.request.effective_rerank_top_k == 4
    assert (params.knowledge_base_ids, params.knowledge_ids) == (("lib",), ("paper-a",))
    assert (params.vector_threshold, params.match_count) == (.25, 50)
    assert (params.query_image, params.query_image_media_type, params.query_embedding) == (data, "image/png", (.4,))
    assert params.query_text == "new text" and request.images == ("first",)
    assert branch.request.chat_model_supports_vision and branch.request.vlm_model_id == "vision"
    assert branch.state.image_description == "diagram"
    branch.state.context_images.clear()
    branch.state.context_image_chunk_ids.clear()
    assert state.context_images == ["uri"] and state.context_image_chunk_ids == ["c"]
    assert replace(request, query_image=b"GIF89a", query_image_media_type="image/gif").search.query_embedding is None


@pytest.mark.parametrize("inherit_image", [False, True])
def test_pipeline_request_explicit_empty_image_clears_image_and_vector(inherit_image):
    data = png_bytes()
    scope = dict(knowledge_base_ids=("lib",), knowledge_ids=("paper-a",))
    search = RAG.ImageSearchParams(query_text="keep the text", query_image=data, query_image_media_type="image/png",
                                   query_embedding=(.4,), **scope)
    if inherit_image:
        request = RAG.PipelineRequest(search=search)
    else:
        request = RAG.PipelineRequest(search=RAG.SearchParams(query_text=search.query_text, **scope),
                                      query_image=data, query_image_media_type="image/png")
        request = replace(request, search=replace(request.search, query_embedding=(.4,)))
    assert request.query_image == data and request.search.query_embedding == (.4,)

    cleared = replace(request, query_image=b"")
    params = RAG.ChatManage(request=cleared).recall_params()
    assert isinstance(params, RAG.ImageSearchParams)
    params.validate()
    assert cleared.query_image == params.query_image == b""
    assert cleared.query_image_media_type == params.query_image_media_type == ""
    assert params.query_embedding is None
    assert params.query_text == "keep the text"
    assert (params.knowledge_base_ids, params.knowledge_ids) == (("lib",), ("paper-a",))
    assert request.query_image == data and request.search.query_embedding == (.4,)


@pytest.mark.parametrize("override", [None, RAG.RerankOptions(), RAG.RerankOptions(enabled=False)])
def test_pipeline_request_applies_only_explicit_rerank_override(override):
    inherited = RAG.RerankOptions(model_id="base", top_k=8, threshold=.25)
    search = RAG.ImageSearchParams(query_text="query", rerank=inherited, query_image=png_bytes(),
                                   query_image_media_type="image/png", query_embedding=(.4,))
    request = RAG.PipelineRequest.from_knowledge_search_options(search, RAG.KnowledgeSearchOptions(rerank=override))
    assert request.search.rerank is (inherited if override is None else override)
    assert request.query_image == search.query_image and request.search.query_embedding == (.4,)


@pytest.mark.parametrize("value", ["123!", "data:image/png;base64", "data:image/png,AA==",
                                   "data:image/png;base64,", "data:text/html;base64,YQ==",
                                   "YQ====", "YWJj=", "Y WJj", "YWJj"])
def test_invalid_query_image_fails_at_decode(value):
    with pytest.raises(ValueError):
        RAG.decode_query_image(value)


def test_query_image_byte_limit():
    size = 8 << 20
    for length in (size, size + 1):
        data = b"GIF89a" + bytes(length - 6)
        raw = base64.b64encode(data).decode()
        if length == size:
            assert RAG.decode_query_image(raw) == (data, "image/gif")
        else:
            with pytest.raises(ValueError, match="exceeds"):
                RAG.decode_query_image(raw)


def test_model_resolution_accepts_canonical_and_legacy_type_and_requires_native_rerank():
    models = [RAG.RerankModel(id="chat", type="KnowledgeQA", default_for=("Rerank",), capabilities=("rerank",)),
              RAG.RerankModel(id="off", default_for=("Rerank",), active=False),
              RAG.RerankModel(id="legacy", type="rerank", is_default=True),
              RAG.RerankModel(id="canonical", default_for=("Rerank",))]
    service = Mock(list_models=AsyncMock(return_value=models),
                   get_model_by_id=AsyncMock(side_effect={m.id: m for m in models}.get))
    resolve = knowledgebase_search_rerank.resolve_rerank_model
    for name in ("legacy", "canonical"):
        assert asyncio.run(resolve(service, name, "")) == (name, "request")
    assert asyncio.run(resolve(service, "", "")) == ("canonical", "auto")
    with pytest.raises(ValueError, match="not a rerank model"):
        asyncio.run(resolve(service, "chat", ""))
    service.list_models.return_value = [models[0]]
    assert asyncio.run(resolve(service, "", "")) == ("", "")


def rank(rows, scores, **kwargs):
    tracer = Mock()
    model = Mock(spec=["rerank"])
    model.rerank = AsyncMock(side_effect=scores if isinstance(scores, Exception) else None, return_value=scores)
    result = asyncio.run(RAG.rerank_with_indices(
        model, "query", rows, suppressed_questions=set(), diagnostics=RAG.ImageRerankDiagnostics(threshold=.5),
        tracer=tracer, **kwargs))
    return result, tracer.start_span.return_value.finish.call_args.args[0]


def test_selection_tracks_input_positions_for_duplicate_ids_and_repeated_object():
    item = RAG.ImageSearchResult(id="dup", chunk_type="image_vector", content="diagram", score=.9)
    empty = replace(item, content="", score=.95)
    extra = replace(item, vector_score=.8, image_info='[{"url":"stored"}]')
    rows = [empty, item, item, extra, replace(item, score=.1)]
    result, trace = rank(rows, [RAG.RankResult(1, .95), RAG.RankResult(0, .8), RAG.RankResult(2, .01)],
                         top_k=1, max_candidates=4, image_keep_score=.25)
    assert result.indices == [2, 3]
    assert [r.id for r in result.results] == ["dup", "dup"]
    assert result.diagnostics.images_kept == 1
    assert [s["decision"] for s in trace["image_samples"]] == [
        "candidate_cap_or_empty_passage", "top_k_mmr_cut", "kept", "image_vector_fallback",
        "candidate_cap_or_empty_passage",
    ]
    assert trace["image_decision_counts"]["kept"] == 1
    assert trace["image_samples"][1]["model_score"] == "0.8000"


def test_indices_on_model_failure_empty_and_mmr():
    item = RAG.ImageSearchResult(id="dup", content="first text", chunk_type="image_vector",
                                 metadata={"kept_by": "image_vector"})
    rows = [item, replace(item, content="second text"), replace(item, content="")]
    result, trace = rank(rows, RuntimeError("model failed"), top_k=1)
    assert result.results is rows and result.indices == [0, 1, 2]
    assert trace["image_decision_counts"] == {"model_error_fallback": 3}
    empty, _ = rank([rows[2]], [], top_k=1)
    assert empty.results == empty.indices == [] and empty.diagnostics.outcome == RAG.RerankOutcome.NO_CANDIDATES
    for k in (2, 0):
        sorted_rows, _ = rank(rows, [RAG.RankResult(0, .6), RAG.RankResult(1, .9)], top_k=k)
        assert sorted_rows.indices == [1, 0]
        assert [r.content for r in sorted_rows.results] == [rows[i].content for i in sorted_rows.indices]


def test_inherited_context_images_keep_original_identity_and_positions():
    data = png_bytes()
    def hit(chunk, kb, url):
        return RAG.ImageSearchResult(id=chunk, knowledge_base_id=kb, chunk_type="image_vector",
                                     image_info=json.dumps([{"url": url}]))
    plain = RAG.SearchResult(primary_source=source())
    merged = plain
    for chunk, kb, url in [("broken", "a", "bad"), ("one", "a", "shared"), ("one", "a", "shared"),
                           ("another", "a", "shared"), ("two", "b", "shared")]:
        merged = RAG.inherit_image_evidence(merged, hit(chunk, kb, url))
    assert len(merged.matched_images) == 4 and not plain.matched_images
    assert RAG.is_image_evidence(merged) and merged.metadata["image_vector_match"] == "true"
    reads = []
    async def read(row):
        url = json.loads(row.image_info)[0]["url"]
        reads.append((row.id, row.knowledge_base_id, url))
        if url == "bad":
            raise OSError("unreadable")
        return data
    rows = [plain, merged, hit("three", "c", "third"), hit("four", "d", "fourth")]
    uris, positions = asyncio.run(RAG.context_images(rows, read))
    assert positions == [1, 1, 2] and len(uris) == RAG.MAX_CONTEXT_IMAGES == 3
    assert all(RAG.decode_query_image(uri) == (data, "image/png") for uri in uris)
    assert reads == [("broken", "a", "bad"), ("one", "a", "shared"), ("two", "b", "shared"), ("three", "c", "third")]
    assert RAG.VISION_IMAGE_LIMITS.max_bytes == 5_000_000
    kept = replace(plain, metadata={"kept_by": "image_vector"})
    assert RAG.top_k_keeping_kept([kept, plain, merged], 1) == [plain, kept]
    assert RAG.top_k_keeping_kept([kept, plain], 0) == [kept]
    assert RAG.top_k_keeping_kept([kept, plain], -1) == [plain, kept]


def test_chat_image_enrichment_uses_only_original_markup_and_exact_body():
    raw = json.dumps([{"url": "x", "original_url": "old", "caption": "match", "ocr_text": "match"},
                      {"url": "y", "ocr_text": "line one\n![nested](x)"},
                      {"url": "absent", "caption": "orphan"}])
    for kind, field in [("image_ocr", "ocr_text"), ("image_caption", "caption"), ("image_vector", "caption")]:
        rest = json.loads(RAG.clear_image_info_text_matching_body(raw, "match", kind))[0]
        assert rest[field] == "" and "match" in rest.values()
    assert RAG.clear_image_info_text_matching_body(raw, " match ", "image_vector") == raw
    body = '![first](old)\n<IMG src=" y ">'
    text = RAG.enrich_content_with_image_info_for_chat(body, raw)
    assert text == ('![first](old)\n\n> **Image caption:** match\n> \n> **Image text (OCR):** match\n'
                    '<IMG src=" y ">\n\n> **Image text (OCR):** line one\n> ![nested](x)')
