"""百炼 Qwen3-VL 离线契约测试。所有 HTTP 请求都经 MockTransport。"""

import asyncio
import json
from contextlib import asynccontextmanager
from io import BytesIO
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from PIL import Image

from shed_agent.RAG import (
    BailianAPIError, BailianSettings, CitationSource, ElasticsearchRetrieveRepository, ImageEmbedder, ImageReranker,
    ImageSearchResult, IndexInfo, QueryEmbeddingDimensionError, RagSettings, RerankOptions, RetrievalConfig, RetrieverType,
    SearchChunk, SearchKnowledge, SearchParams, SearchResult, ShedPostProcessModels, SourceType,
    open_bailian_models, open_rag_container, prepare_image,
)
from shed_agent.RAG.retrieval.embedder import embed_image_query, embed_query, is_embed_query
from shed_agent.RAG.retrieval.image_rerank import score_candidates
from shed_agent.RAG.retrieval.knowledgebase_search_rerank import resolve_rerank_model
from shed_agent.tools.search_papers import SearchPapersConfig, make_search_papers_tool


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def config():
    return BailianSettings(embedding_api_key="embedding-secret", rerank_api_key="ranking-secret", embedding_dimensions=256)


def _vector(x):
    return [float(x)] + [0.0] * 255


def _embedding(*values):
    rows = [{"index": i, "embedding": _vector(v)} for i, v in enumerate(values)]
    return httpx.Response(200, json={"output": {"embeddings": rows[::-1]}})


def _scores(*values):
    rows = [{"index": i, "relevance_score": v} for i, v in enumerate(values)]
    return httpx.Response(200, json={"output": {"results": rows[::-1]}})


def test_local_config(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text("EMBEDDING_API_KEY=local-embed\nRERANK_API_KEY=local-rank\nEMBEDDING_DIMENSIONS=512\n")
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("SHED_RAG_ENV_FILE", raising=False)
    monkeypatch.setenv("RERANK_API_KEY", "overridden-rank")
    monkeypatch.delenv("EMBEDDING_API_KEY", raising=False)
    monkeypatch.delenv("EMBEDDING_DIMENSIONS", raising=False)
    settings = RagSettings.from_env()
    assert settings.bailian == BailianSettings.from_env()
    assert settings.bailian.embedding_api_key == "local-embed"
    assert settings.bailian.rerank_api_key == "overridden-rank"
    assert settings.bailian.embedding_dimensions == 512
    assert "overridden-rank" not in repr(settings) and "local-embed" not in repr(settings)
    assert BailianSettings.from_env({}) == BailianSettings()
    assert BailianSettings.from_env({}, env_file=path).rerank_api_key == "local-rank"


@pytest.mark.parametrize("name,value", [
    ("BAILIAN_BASE_URL", "https://dashscope.aliyuncs.com@other.com/api/v1"),
    ("BAILIAN_BASE_URL", "http://dashscope.aliyuncs.com/api/v1"),
    ("EMBEDDING_MODEL", "text-embedding-v4"), ("RERANK_MODEL", "qwen3-rerank"),
    ("EMBEDDING_DIMENSIONS", "4096"), ("EMBEDDING_DIMENSIONS", "bad"),
    ("BAILIAN_TIMEOUT_SEC", "nan"), ("BAILIAN_TIMEOUT_SEC", "0"), ("RERANK_API_KEY", "x\ny"),
])
def test_reject_invalid_config(name, value):
    with pytest.raises(ValueError, match=name):
        BailianSettings.from_env({name: value})


@pytest.mark.anyio
async def test_catalogs_and_missing_credentials(config):
    async with open_bailian_models(config, transport=httpx.MockTransport(Mock())) as models:
        e, r = models.embedder, models.reranker
        assert isinstance(e, ImageEmbedder) and isinstance(r, ImageReranker)
        assert await e.get_embedding_model("qwen3-vl-embedding") is e
        identity = await e.get_model_by_id(e.get_model_id())
        assert (identity.dimension, identity.base_url, identity.name) == (256, config.base_url, e.get_model_name())
        assert await resolve_rerank_model(r, "", "") == ("qwen3-vl-rerank", "auto")
        assert await resolve_rerank_model(r, r.get_model_id(), "") == (r.get_model_id(), "request")
        assert await r.get_rerank_model("qwen3-vl-rerank") is r
        assert await r.get_model_by_id("wrong") is None and await e.get_model_by_id("wrong") is None
        with pytest.raises(LookupError):
            await e.get_embedding_model("another-vector-space")
        with pytest.raises(LookupError):
            await r.get_rerank_model("wrong")
        assert "embedding-secret" not in repr(models) and "ranking-secret" not in repr(models)
    assert e.client.is_closed and r.client.is_closed

    async with open_bailian_models(BailianSettings(), transport=httpx.MockTransport(Mock())) as missing:
        assert not await missing.reranker.list_models()
        assert await missing.embedder.get_embedding_model("qwen3-vl-embedding") is missing.embedder
        with pytest.raises(ValueError, match="EMBEDDING_API_KEY"):
            await missing.embedder.embed("text")
        with pytest.raises(ValueError, match="RERANK_API_KEY"):
            await missing.reranker.rerank("query", ["text"])


@pytest.mark.anyio
async def test_long_rerank_passages_respect_item_and_batch_budgets(config):
    query = "数" * 1300
    docs = ["a" * 8000, "𠮷" * 8000, "公式" * 4000, " " * 9000 + "a"] + [
        f"{i} " + r"\sum_{k=1}^{n} \alpha_k " * 600 for i in range(24)
    ]
    original = docs.copy()
    sent = []

    def respond(request):
        payload = json.loads(request.content)["input"]
        items = [d["text"] for d in payload["documents"]]
        assert payload["query"]["text"] == query
        assert all(t.strip() and len(t.encode()) <= 8_000 and "�" not in t for t in items)
        assert sum(len(t.encode()) + len(query.encode()) + 128 for t in items) <= 120_000
        sent.append(items)
        return _scores(*([.8] * len(items)))

    async with open_bailian_models(config, transport=httpx.MockTransport(respond)) as models:
        scores = await models.reranker.rerank(query, docs)
    assert docs == original and len(sent) > 1
    assert [row.index for row in scores] == list(range(len(docs)))
    assert sent[0][:4] == ["a" * 8000, "𠮷" * 2000, "公式" * 1333, "a"]


@pytest.mark.anyio
async def test_oversized_input_rejected_before_any_remote_calls(config):
    respond = Mock(return_value=_embedding(1))
    async with open_bailian_models(config, transport=httpx.MockTransport(respond)) as models:
        e, r = models.embedder, models.reranker
        docs = ["ok"] * 85 + ["𠮷" * 8001]
        for operation in (e.embed(docs[-1]), e.batch_embed(docs), e.batch_embed_with_pool(e, docs)):
            with pytest.raises(ValueError, match="32000"):
                await operation
        with pytest.raises(ValueError, match="4000"):
            await r.rerank("问" * 1334, ["a"])
        with pytest.raises(ValueError, match="4000"):
            await r.rerank_images("a" * 4001, [])
        respond.assert_not_called()
        assert await e.embed("𠮷" * 8000) == _vector(1)
        respond.assert_called_once()


@pytest.mark.anyio
async def test_embedding_pool_order_query_context_and_batches(config):
    active = peak = 0
    requests = []

    async def respond(request):
        nonlocal active, peak
        assert str(request.url) == config.base_url + "/services/embeddings/multimodal-embedding/multimodal-embedding"
        assert request.method == "POST" and request.headers["authorization"] == "Bearer embedding-secret"
        body = json.loads(request.content)
        assert body["model"] == "qwen3-vl-embedding"
        params = body["parameters"]
        assert params["dimension"] == 256 and params["enable_fusion"] is False
        texts = [int(item["text"]) for item in body["input"]["contents"]]
        assert ("instruct" in params) == (texts == [999])
        active += 1
        peak = max(peak, active)
        requests.append(len(texts))
        await asyncio.sleep(0.005 if texts[0] == 1 else 0)
        active -= 1
        return _embedding(*texts)

    async with open_bailian_models(config, transport=httpx.MockTransport(respond)) as models:
        e = models.embedder
        assert await e.batch_embed([]) == []
        assert await e.batch_embed_with_pool(e, []) == []
        docs = [str(i) for i in range(1, 104)]
        vectors = await e.batch_embed_with_pool(e, docs)
        assert [v[0] for v in vectors] == list(range(1, 104))
        assert 1 < peak <= 4 and sorted(requests) == [3, 20, 20, 20, 20, 20]
        query, plain = await asyncio.gather(embed_query(e, "999"), e.batch_embed(docs[:21]))
        assert query == _vector(999) and [v[0] for v in plain] == list(range(1, 22))
        assert not is_embed_query()
        with pytest.raises(ValueError, match="nonempty"):
            await e.embed("  ")


@pytest.mark.anyio
async def test_images_and_rerank_batch_indices(config):
    stream = BytesIO()
    Image.new("RGB", (96, 96), "white").save(stream, format="PNG")
    sizes = []

    def respond(request):
        body = json.loads(request.content)
        inputs = body["input"]
        if "contents" in inputs:
            items = inputs["contents"]
            assert request.headers["authorization"] == "Bearer embedding-secret"
            assert items == [{"image": image.data_uri()}] * len(items)
            assert ("instruct" in body["parameters"]) == (len(sizes) == 0)
            sizes.append(len(items))
            return _embedding(*range(1, len(items) + 1))
        assert str(request.url) == config.base_url + "/services/rerank/text-rerank/text-rerank"
        assert body["model"] == "qwen3-vl-rerank"
        assert request.headers["authorization"] == "Bearer ranking-secret"
        assert inputs["query"] == {"text": "evidence"}
        docs = inputs["documents"]
        assert body["parameters"]["return_documents"] is False and body["parameters"]["top_n"] == len(docs)
        sizes.append(len(docs))
        if "image" in docs[0]:
            assert len(docs) <= 40 and docs == [{"image": image.data_uri()}] * len(docs)
            return _scores(*[0.75] * len(docs))
        assert len(docs) <= 100
        return _scores(*(int(d["text"]) / 200 for d in docs))

    async with open_bailian_models(config, transport=httpx.MockTransport(respond)) as models:
        e, r = models.embedder, models.reranker
        image = prepare_image(stream.getvalue(), e.image_limits())
        assert await embed_image_query(e, image) == [_vector(1)]
        assert len(await e.batch_embed_images([image] * 11)) == 11
        assert sizes == [1, 10, 1]
        sizes.clear()
        scores = await r.rerank("evidence", [str(i) for i in range(103)])
        assert [s.index for s in scores] == list(reversed(range(103)))
        assert scores[0].relevance_score == 102 / 200 and sizes == [100, 3]
        scores = await r.rerank_images("evidence", [image] * 42)
        assert [s.index for s in scores] == list(range(42))
        assert await r.rerank("evidence", []) == await r.rerank_images("evidence", []) == []


@pytest.mark.anyio
@pytest.mark.parametrize("image_failure", [False, True])
async def test_mixed_candidates_keep_original_indices_and_fall_back_to_captions(config, image_failure):
    stream = BytesIO()
    Image.new("RGB", (96, 96), "red").save(stream, format="PNG")
    calls = []

    def respond(request):
        docs = json.loads(request.content)["input"]["documents"]
        calls.append(docs)
        if "image" in docs[0]:
            return httpx.Response(503, text="unavailable") if image_failure else _scores(.95)
        return _scores(.3, .6, .8) if image_failure else _scores(.3, .8)

    rows = [SearchResult(content="intro"), ImageSearchResult(chunk_type="image_vector", content="figure"),
            SearchResult(content="results")]
    async with open_bailian_models(config, transport=httpx.MockTransport(respond)) as models:
        scores, as_image = await score_candidates(
            models.reranker, "diagram", rows, [r.content for r in rows], AsyncMock(return_value=stream.getvalue()),
        )
        assert len(calls) == 2 and calls[0][0]["image"].startswith("data:image/png;base64,")
        assert as_image == (set() if image_failure else {1})
        assert [s.index for s in scores] == ([2, 1, 0] if image_failure else [1, 2, 0])
        assert ({"text": "figure"} in calls[1]) == image_failure


@pytest.mark.anyio
@pytest.mark.parametrize("bad", [
    [], [{"index": 0, "embedding": _vector(1)}] * 2,
    [{"index": True, "embedding": _vector(1)}, {"index": 1, "embedding": _vector(2)}],
    [{"index": 0, "embedding": _vector(1)}, {"index": 2, "embedding": _vector(2)}],
    [{"index": 0, "embedding": _vector(1)}, {"index": 1, "embedding": _vector(0)}],
    [{"index": 0, "embedding": _vector(1)}, {"index": 1, "embedding": [True] * 256}],
])
async def test_invalid_embedding_is_never_partially_accepted(config, bad):
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json={"output": {"embeddings": bad}}))
    async with open_bailian_models(config, transport=transport) as models:
        with pytest.raises(BailianAPIError):
            await models.embedder.batch_embed(["one", "two"])


@pytest.mark.anyio
@pytest.mark.parametrize("row", [
    {"index": 0}, {"relevance_score": 0.5}, {"index": 0, "relevance_score": True},
    {"index": -1, "relevance_score": 0.4}, {"index": 0, "relevance_score": 1.1},
])
async def test_invalid_score(config, row):
    transport = httpx.MockTransport(lambda _: httpx.Response(200, json={"output": {"results": [row]}}))
    async with open_bailian_models(config, transport=transport) as models:
        with pytest.raises(BailianAPIError):
            await models.reranker.rerank("query", ["one"])


@pytest.mark.anyio
async def test_failure_redaction_dimension_and_cancellation(config):
    def respond(request):
        text = json.loads(request.content)["input"]["contents"][0]["text"]
        if text == "dimension":
            return httpx.Response(200, json={"output": {"embeddings": [{"index": 0, "embedding": [1]}]}})
        if text == "cancel":
            raise asyncio.CancelledError
        if text == "timeout":
            raise httpx.ReadTimeout("embedding-secret")
        return httpx.Response(429, json={"request_id": "request-123", "code": "Throttling",
                                         "message": "embedding-secret private text"})

    async with open_bailian_models(config, transport=httpx.MockTransport(respond)) as models:
        with pytest.raises(QueryEmbeddingDimensionError, match="expected 256, got 1"):
            await models.embedder.embed("dimension")
        with pytest.raises(asyncio.CancelledError):
            await embed_query(models.embedder, "cancel")
        assert not is_embed_query()
        for text, pattern in [("timeout", "ReadTimeout"), ("private text", "429.*Throttling.*request-123")]:
            with pytest.raises(BailianAPIError, match=pattern) as error:
                await embed_query(models.embedder, text)
            assert "embedding-secret" not in str(error.value) and "private text" not in str(error.value)
            assert not is_embed_query()


@pytest.mark.anyio
async def test_container_indexes_and_searches_with_the_same_model(config, tmp_path):
    kb = json.dumps({"id": "lib", "embedding_model_id": config.embedding_model, "image_vector_enabled": True})
    db = Mock(fetchval=AsyncMock(return_value=kb), fetch=AsyncMock(return_value=[{"config": kb}]))
    text = "The red square is shown in the diagram."
    query, translated = "图中有什么？", "What is in the diagram?"
    calls, indexed, searches = [], [], []
    score = .95

    @asynccontextmanager
    async def database(settings):
        yield db

    def bailian(request):
        body = json.loads(request.content)
        calls.append(body)
        if body["model"] == config.embedding_model:
            return _embedding(2 if "instruct" in body["parameters"] else 1)
        return _scores(score)

    def elastic(request):
        assert "authorization" not in request.headers
        if request.url.path == "/":
            return httpx.Response(200, json={"version": {"number": "8.19.0"}})
        if request.url.path.endswith("/_mapping"):
            assert json.loads(request.content)["properties"]["embedding"]["dims"] == 256
            return httpx.Response(200, json={})
        if request.url.path.endswith("/_bulk"):
            indexed.append(json.loads(request.content.splitlines()[1]))
            return httpx.Response(200, json={"errors": False})
        assert request.url.path.endswith("/_search")
        searches.append(json.loads(request.content)["query"])
        hit = {"_id": "c", "_score": .8, "_source": indexed[0]}
        return httpx.Response(200, json={"hits": {"hits": [hit]}})

    source = CitationSource(chunk_id="c", knowledge_id="p", knowledge_base_id="lib", chunk_index=0,
                            text=text, chunk_type="text")
    records = Mock(
        get_knowledge_by_ids=AsyncMock(return_value=[SearchKnowledge(id="p", knowledge_base_id="lib")]),
        list_chunks_by_ids=AsyncMock(return_value=[SearchChunk(source=source)]),
        list_chunks_by_parent_ids=AsyncMock(return_value=[]),
    )
    async with open_rag_container(
        RagSettings(bailian=config), open_database=database, engine_factory=ElasticsearchRetrieveRepository,
        transport=httpx.MockTransport(elastic), bailian_transport=httpx.MockTransport(bailian),
    ) as rag:
        ingest = rag.create_knowledge_service()
        e = await ingest.models.get_embedding_model(config.embedding_model)
        assert rag.create_image_multimodal_service(storage_root=tmp_path).models is e
        post = rag.create_knowledge_post_process_service(models=ShedPostProcessModels(chats={}))
        assert post.models.embeddings is e
        custom = Mock()
        assert rag.create_knowledge_service(models=custom).models is custom
        info = IndexInfo(source_id="c", source_type=SourceType.CHUNK, chunk_id="c", knowledge_base_id="lib",
                         knowledge_id="p", knowledge_type="file", is_enabled=True, content=text)
        await ingest.index_engine.batch_index(e, [info], [RetrieverType.VECTOR])
        assert indexed[0]["embedding"] == _vector(1)
        assert "instruct" not in calls[0]["parameters"]

        search = rag.create_document_search(results=records, default_kb_id="lib")
        tool = make_search_papers_tool(search_service=search, config=SearchPapersConfig(default_kb_ids=("lib",)))
        result = await tool.execute({"query": query, "keyword_query_en": translated})
        assert result.ok and text in result.data
        assert result.meta["diagnostics"]["rerank_outcome"] == "ok"
        assert result.meta["bilingual_embedding_precomputed"]
        assert len(calls) == 3
        assert calls[1]["input"]["contents"] == [{"text": query}]
        assert calls[2]["input"]["query"] == {"text": translated}
        assert calls[2]["model"] == config.rerank_model
        vector_request = next(s["script_score"] for s in searches if "script_score" in s)
        assert vector_request["script"]["params"]["query_vector"] == _vector(2)

        rows = await search.search(SearchParams(query_text=translated, rerank=RerankOptions(top_k=1)))
        assert rows[0].metadata["model_score"] == "0.9500"
        assert len(calls) == 5

        disabled = make_search_papers_tool(
            search_service=search, config=SearchPapersConfig(default_kb_ids=("lib",), enable_rerank=False),
        )
        assert (await disabled.execute({"query": query, "keyword_query_en": translated})).ok
        assert len(calls) == 6 and calls[-1]["model"] == config.embedding_model

        score = .001
        strict = rag.create_document_search(
            results=records, default_kb_id="lib", config=RetrievalConfig(rerank_threshold=.41),
        )
        assert await strict.search(SearchParams(query_text=translated, rerank=RerankOptions(top_k=1))) == []
        for injected in (None, strict.rerank_models):
            strict_tool = make_search_papers_tool(
                search_service=strict, rerank_models=injected,
                config=SearchPapersConfig(default_kb_ids=("lib",), rerank_top_k=1),
            )
            filtered = await strict_tool.execute({"query": query, "keyword_query_en": translated})
            assert filtered.ok and not filtered.meta["citations"]
            assert filtered.meta["diagnostics"]["rerank_threshold"] == .41
            assert filtered.meta["diagnostics"]["rerank_outcome"] == "all_below_threshold"
            assert filtered.meta["diagnostics"]["hit_count"] == 0

        # 保留旧模型 ID 的关键词库，英文及中英双语检索均不能触发任何百炼请求。
        keyword = json.dumps({"id": "lib", "embedding_model_id": config.embedding_model,
                              "vector_enabled": False, "keyword_enabled": True})
        db.fetchval.return_value = keyword
        db.fetch.return_value = [{"config": keyword}]
        calls.clear()
        searches.clear()
        for args in ({"query": translated}, {"query": query, "keyword_query_en": translated}):
            result = await disabled.execute(args)
            assert result.ok and text in result.data and not result.meta["bilingual_embedding_precomputed"]
        assert not calls and len(searches) == 2 and all("script_score" not in s for s in searches)
    assert e.client.is_closed
