import asyncio
import json
from contextlib import asynccontextmanager
from dataclasses import replace
from io import BytesIO
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from PIL import Image

from shed_agent.RAG import (
    CitationSource, CompositeRetrieveEngine, ElasticsearchRetrieveRepository, ElasticsearchSettings,
    ImageLimits, ImageRerankDiagnostics, ImageSearchParams, ImageSearchResult, ImageStorageBinding, IndexWithScore,
    KnowledgeImageReader, MatchType, MatchedImage, QueryEmbeddingDimensionError, RagContainer, RankResult,
    RerankModel, RerankOptions, RetrieveParams, RetrieveResult, RetrieverType, SearchChunk, SearchKnowledge, SearchKnowledgeBase,
    SearchResult, SourceLocator, SourceType, get_query_image_embedding, open_elasticsearch, prepare_image,
)
from shed_agent.RAG.retrieval.embedder import is_embed_query
from shed_agent.RAG.retrieval.knowledgebase_search_fanout import StoreGroup, retrieve_group
from shed_agent.RAG.retrieval.knowledgebase_search_rerank import rerank_text
from shed_agent.RAG.retrieval.knowledgebase_search_results import process_search_results
from shed_agent.RAG.retrieval.postgres_search_result_repository import PostgresSearchResultRepository
from shed_agent.RAG.retrieval.retrieval_trace import LogTracer


def picture(fmt="PNG", size=(128, 128)):
    buf = BytesIO()
    Image.new("RGBA", size, (20, 48, 115, 0)).save(buf, format=fmt)
    return buf.getvalue()


def hit(key, score, *, kb="lib", image=False):
    return IndexWithScore(id=key, chunk_id=key, source_id=key, knowledge_id="v2", knowledge_base_id=kb,
                          content="caption", is_enabled=True, score=score, match_type=MatchType.EMBEDDING,
                          source_type=SourceType.IMAGE if image else SourceType.CHUNK)


def chunk(key, kind="text", *, body="some text", parent=None, image="", locs=None, revision=0, **kwargs):
    source = CitationSource(chunk_id=key, chunk_index=0, knowledge_id="v2", knowledge_base_id="lib",
                            text=body, chunk_type=kind, parent_chunk_id=parent, image_info=image,
                            source_locators=locs, content_revision=revision)
    return SearchChunk(source=source, **kwargs)


class Chunks:
    def __init__(self, *rows):
        self.rows = {row.source.chunk_id: row for row in rows}
        self.children_reads = []

    async def get_knowledge_by_ids(self, ids):
        return [SearchKnowledge(id="v2", knowledge_base_id="lib")] if "v2" in ids else []

    async def list_chunks_by_ids(self, ids):
        return [self.rows[key] for key in ids if key in self.rows]

    async def list_chunks_by_parent_ids(self, ids):
        self.children_reads.append(tuple(ids))
        return [r for r in self.rows.values() if r.source.parent_chunk_id in ids]


class Model:
    def __init__(self):
        self.images = []
        self.accept = True
        self.vector = [1.0, 0.0]

    def get_dimensions(self):
        return 2

    def get_model_name(self):
        return "vision"

    def accepts_images(self):
        return self.accept

    def image_limits(self):
        return ImageLimits(mime_types=("image/png",))

    async def batch_embed_images(self, images):
        assert is_embed_query()
        self.images.extend(images)
        return [self.vector]

    async def embed(self, text):
        assert is_embed_query()
        return self.vector


def test_image_preparation_and_public_request_validation():
    raw = picture()
    assert prepare_image(raw, ImageLimits()).data is raw
    jpeg = prepare_image(raw, ImageLimits(mime_types=("image/jpeg",)))
    assert jpeg.mime_type == "image/jpeg" and jpeg.data_uri().startswith("data:image/jpeg;base64,")
    assert Image.open(BytesIO(jpeg.data)).getpixel((0, 0)) == (255, 255, 255)
    with pytest.raises(ValueError, match="64|scaled down"):
        prepare_image(raw, ImageLimits(max_bytes=1))
    with pytest.raises(ValueError, match="formats"):
        prepare_image(raw, ImageLimits(mime_types=("image/tiff",)))
    ImageSearchParams(query_image=raw).validate()
    with pytest.raises(ValueError, match="8 MiB"):
        ImageSearchParams(query_image=raw + bytes(8 << 20)).validate()
    with pytest.raises(ValueError, match="requires vector"):
        ImageSearchParams(query_image=raw, disable_vector_match=True).validate()


def test_image_query_rejects_incapable_model_or_bad_dimensions():
    async def run():
        model = Model()
        repo = Mock(get_knowledge_base_by_id=AsyncMock(return_value=SearchKnowledgeBase(id="lib", embedding_model_id="m")))
        models = Mock(get_embedding_model=AsyncMock(return_value=model))
        for accept, vector, error in [(False, [1, 0], ValueError), (True, [1], QueryEmbeddingDimensionError),
                                      (True, [], ValueError)]:
            model.accept, model.vector = accept, vector
            with pytest.raises(error):
                await get_query_image_embedding("lib", picture(), repo=repo, model_service=models)
            assert not is_embed_query()
    asyncio.run(run())


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("channel", [RetrieverType.KEYWORDS, RetrieverType.VECTOR])
def test_excluded_image_pool_refills_and_keeps_last_complete_answer(channel, partial):
    async def run():
        sizes = []

        async def retrieve(p):
            sizes.append(p.top_k)
            if len(sizes) == 1:
                hits = [hit("stale", .99, image=True), hit("saved", .8)]
            elif partial:
                return [RetrieveResult(retriever_type=channel, error=RuntimeError("shard failed"))]
            else:
                hits = [hit("stale", .99, image=True), hit("saved", .8), hit("next", .7), hit("outside", .6)]
            return [RetrieveResult(retriever_type=channel, results=hits)]

        engine = Mock(retrieve=AsyncMock(side_effect=retrieve))
        engine.support.return_value = (channel,)
        p = RetrieveParams(retriever_type=channel, knowledge_ids=("v2",))
        batch, = await retrieve_group(StoreGroup("", ("lib",), CompositeRetrieveEngine.from_engine(engine), (p,), 2))
        assert sizes == [2, 4]
        assert [r.id for r in batch.results] == (["saved"] if partial else ["saved", "next"])
        assert all(c.args[0].knowledge_ids == ("v2",) for c in engine.retrieve.await_args_list)
    asyncio.run(run())


def test_es_dual_recall_original_image_reranking_and_concurrent_revision(tmp_path):
    async def run(edit):
        raw = picture()
        address = "local://figure.png"
        info = json.dumps([{"url": address, "caption": "widget", "ocr_text": "axis"}])
        records = Chunks(chunk("fig", "image_vector", body="widget", image=info, parent="parent"),
                         chunk("ocr", "image_ocr", body="axis", image=info), chunk("parent"))
        model = Model()
        kb = SearchKnowledgeBase(id="lib", embedding_model_id="m", image_vector_enabled=True)
        repo = Mock(get_knowledge_bases_by_ids=AsyncMock(return_value=[kb]),
                    get_knowledge_base_by_id=AsyncMock(return_value=kb))
        kb_models = Mock(get_embedding_model=AsyncMock(return_value=model))
        search_bodies = []

        def respond(req):
            if req.url.path == "/":
                return httpx.Response(200, json={"version": {"number": "8.19.0"}})
            query = json.loads(req.content)
            search_bodies.append(query)
            vector = "script_score" in query["query"]
            candidates = [("fig", 3, .26), ("ocr", 0, .12)] if vector else [("fig", 3, 10), ("ocr", 0, 9)]
            return httpx.Response(200, json={"hits": {"hits": [
                {"_id": key, "_score": score, "_source": {"source_id": key, "chunk_id": key, "source_type": kind,
                 "knowledge_base_id": "lib", "knowledge_id": "v2", "content": "axis" if key == "ocr" else "widget"}}
                for key, kind, score in candidates]}})

        class Ranker:
            def accepts_images(self):
                return True

            def image_limits(self):
                return ImageLimits()

            async def rerank_images(self, query, images):
                assert query == "diagram" and [i.data for i in images] == [raw]
                if edit:
                    old = records.rows["fig"]
                    records.rows["fig"] = replace(old, source=replace(old.source, content_revision=1))
                return [RankResult(0, .99)]

            async def rerank(self, query, passages):
                assert passages == ["axis\n\nwidget"]
                return [RankResult(0, .3)]

        rank_models = Mock(list_models=AsyncMock(return_value=[RerankModel(id="r")]),
                           get_rerank_model=AsyncMock(return_value=Ranker()))
        async with open_elasticsearch(ElasticsearchSettings(), transport=httpx.MockTransport(respond)) as store:
            service = RagContainer(None, store, None, ElasticsearchRetrieveRepository(store)).create_document_search(
                repo=repo, models=kb_models, results=records, rerank_models=rank_models, default_kb_id="lib",
            )
            params = ImageSearchParams(query_text="diagram", query_image=raw, knowledge_ids=("v2",), vector_threshold=.5,
                                  match_count=2, rerank=RerankOptions(top_k=2))
            rows = await service.search(params)
            requests = {next(iter(b["query"])): b for b in search_bodies}
            vec = requests["script_score"]
            assert (vec["size"], vec["query"]["script_score"]["min_score"]) == (75, .2)
            assert vec["query"]["script_score"]["script"]["params"]["query_vector"] == [1., 0.]
            assert requests["bool"]["size"] == 50 and len(model.images) == 1
            assert "v2" in json.dumps(vec) and "v2" in json.dumps(requests["bool"])
            if edit:
                assert [r.id for r in rows] == ["ocr"]
            else:
                assert [r.id for r in rows] == ["fig", "ocr", "parent"]
                assert rows[0].matched_images == (MatchedImage(chunk_id="fig", knowledge_base_id="lib", url=address),)
                assert rows[0].vector_score == .26 and rows[0].metadata["model_score"] == "0.9900"
    import os
    from unittest.mock import patch
    (tmp_path / "figure.png").write_bytes(picture())
    with patch.dict(os.environ, {"LOCAL_STORAGE_BASE_DIR": str(tmp_path)}):
        asyncio.run(run(False))
        asyncio.run(run(True))


def test_page_quotes_two_levels_and_original_evidence_are_independent_of_context_expansion():
    locs = (SourceLocator(type="pdf", page=2, quote="![page](a)"),)
    url = "local://a"
    def info(**kwargs):
        return json.dumps([{"url": url, **kwargs}])
    repo = Chunks(chunk("top", locs=locs), chunk("body", parent="top", locs=locs),
                  chunk("img", "image_vector", image=info(caption="figure"), parent="body"),
                  chunk("cap", "image_caption", body="a caption", parent="body", locs=locs, image=info(caption="a caption")),
                  chunk("ocr", "image_ocr", body="  <b>page</b> &amp; label", parent="body", locs=locs,
                        image=info(ocr_text="page & label")),
                  chunk("off", "image_ocr", body="disabled", parent="body", locs=locs, is_enabled=False),
                  chunk("old", "image_ocr", body="stale", parent="body", locs=locs, index_status="processing"))
    rows = asyncio.run(process_search_results(repo, [hit("img", .7, image=True)], 1, False))
    assert [r.id for r in rows] == ["img", "body", "top"]
    assert rows[0].matched_images[0].url == url
    for row in rows[1:]:
        assert row.source_locators[0].quote == "page & label"
        data, = json.loads(row.image_info)
        assert (data["caption"], data["ocr_text"]) == ("a caption", "page & label")
    repo.children_reads.clear()
    primary, = asyncio.run(process_search_results(repo, [hit("top", .8)], 1, True))
    assert primary.source_locators[0].quote == "page & label"
    assert repo.children_reads == [("top",), ("body",)]


def test_reranker_partial_image_response_text_fallback_and_pictorial_limit():
    class Reranker:
        def accepts_images(self):
            return True

        def image_limits(self):
            return ImageLimits()

        async def rerank_images(self, query, images):
            assert len(images) == 6
            # Unscored positions still receive a text score; the one scored as an image gets no exemption.
            return [RankResult(4, .01), RankResult(-1, .99)]

        async def rerank(self, query, passages):
            return [RankResult(i, 1. if text == "pass" else .01) for i, text in enumerate(passages)]

    rows = [ImageSearchResult(id=str(i), content=str(i), chunk_type="image_vector", vector_score=score,
                         image_info=json.dumps([{"url": str(i), "ocr_text": "x" * length}]))
            for i, (score, length) in enumerate([(.9, 0), (.8, 199), (.7, 0), (.95, 200), (.99, 0), (.249, 0)])]
    rows.append(SearchResult(id="pass", content="pass"))
    diag = ImageRerankDiagnostics(threshold=.5)
    result = asyncio.run(rerank_text(Reranker(), "diagram", rows, suppressed_questions=set(), top_k=1,
                                     diagnostics=diag, tracer=LogTracer(), load_image=AsyncMock(return_value=picture()),
                                     image_keep_score=.25))
    assert [r.id for r in result] == ["pass", "0", "1"]
    assert diag.images_scored == 1 and diag.images_kept == 2
    assert all(r.metadata.get("kept_by") == "image_vector" for r in result[1:])


def test_stored_resource_uses_catalog_binding_and_closes_stream():
    url = "resource://" + "a" * 22
    binding = ImageStorageBinding("original-backend", "s3")
    opened = []
    @asynccontextmanager
    async def read(ref):
        opened.append(ref)
        async def chunks():
            yield b"first"
            yield b"second"
        yield chunks()
        opened.append("closed")
    repo = Mock(get_knowledge_base_by_id=AsyncMock(return_value=SearchKnowledgeBase(id="lib", storage_provider="local")))
    resolve = AsyncMock(return_value=Mock(open_image=read))
    reader = KnowledgeImageReader(repo, resolve_resource=AsyncMock(return_value=binding), resolve_file_service=resolve)
    data = asyncio.run(reader(ImageSearchResult(id="c", knowledge_base_id="lib", image_info=json.dumps([{"url": url}]))))
    assert data == b"firstsecond" and opened == [url, "closed"]
    resolve.assert_awaited_once_with("lib", binding)


def test_postgres_projection_reads_image_info_by_parent():
    row = dict(id="i", knowledge_id="v2", knowledge_base_id="lib", content="ocr", chunk_index=0, chunk_type="image_ocr",
               parent_chunk_id="p", pre_chunk_id=None, next_chunk_id=None, start_at=0, end_at=3, content_revision=3,
               is_enabled=True, index_status="ready", context_header="", metadata=None, source_locators=None,
               source_url="", section="", image_info='[{"url":"local://a"}]')
    pool = Mock(fetch=AsyncMock(return_value=[row]))
    repo = PostgresSearchResultRepository(pool)
    image, = asyncio.run(repo.list_chunks_by_parent_ids(["p"]))
    query, ids = pool.fetch.await_args.args
    assert ids == ["p"] and "parent_chunk_id = ANY" in query and "deleted_at IS NULL" in query
    assert image.searchable and image.source.image_info == row["image_info"] and image.source.content_revision == 3


@pytest.mark.parametrize("enabled,threshold,expected", [
    (True, .6, ["caption", "figure"]),
    (True, .1, ["caption", "figure", "low", "weak"]),
    (False, .6, ["caption"]),
])
def test_image_threshold_is_scoped_to_opted_in_libraries(enabled, threshold, expected):
    channel = RetrieverType.VECTOR

    async def retrieve(p):
        assert p.threshold == (min(.2, threshold) if enabled else threshold)
        assert p.top_k == (15 if enabled else 10)
        entries = [hit("caption", .9), hit("figure", .2, image=True), hit("low", .19, image=True),
                   hit("weak", .11), hit("stale", .99, kb="other", image=True)]
        return [RetrieveResult(retriever_type=channel, results=[h for h in entries if h.score >= p.threshold])]

    engine = Mock(retrieve=AsyncMock(side_effect=retrieve))
    engine.support.return_value = (channel,)
    p = RetrieveParams(retriever_type=channel, threshold=threshold)
    group = StoreGroup("", ("lib", "other"), CompositeRetrieveEngine.from_engine(engine), (p,), 10,
                       frozenset({"lib"}) if enabled else frozenset(), threshold)
    batch, = asyncio.run(retrieve_group(group))
    assert [h.id for h in batch.results] == expected


def test_unreadable_image_or_visual_scoring_failure_falls_back_to_its_own_text():
    class Ranker:
        def accepts_images(self):
            return True

        def image_limits(self):
            return ImageLimits()

        async def rerank_images(self, query, images):
            assert len(images) == 1
            raise RuntimeError("image model offline")

        async def rerank(self, query, texts):
            assert texts == ["first", "second"]
            return [RankResult(1, .9), RankResult(0, .5)]

    rows = [ImageSearchResult(id=name, content=name, chunk_type="image_vector", image_info="[]")
            for name in ("first", "second")]
    diag = ImageRerankDiagnostics(threshold=.2)
    output = asyncio.run(rerank_text(
        Ranker(), "widget", rows, suppressed_questions=set(), top_k=1, diagnostics=diag, tracer=LogTracer(),
        load_image=AsyncMock(side_effect=[OSError("removed"), picture()]), image_keep_score=.25,
    ))
    assert [r.id for r in output] == ["second"]
    assert diag.images_scored == diag.images_kept == 0 and diag.applied
