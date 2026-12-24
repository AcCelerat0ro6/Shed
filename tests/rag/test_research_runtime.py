"""内置检索工厂、连接生命周期和 research 会话边界。"""

import asyncio
import io
import json
import re
from collections import Counter
from contextlib import asynccontextmanager, nullcontext
from functools import partial
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from shed_agent import research_runtime as wiring
from shed_agent.agent import ShedAgent
from shed_agent.citations import CitationRegistry
from shed_agent.paths import AgentPaths
from shed_agent.RAG import (
    ChunkingConfig, KnowledgeBase, KnowledgeProcessOverrides, ParserEngineRule,
    PostgresKnowledgeBaseRepository, RagSettings, install_chunk_schema, open_rag_container,
)
from shed_agent.RAG.tests.live_elasticsearch import live_elasticsearch_settings
from shed_agent.RAG.tests.test_postgres_search_result_repository import _database
from shed_agent.RAG.worker import WorkerOptions
from shed_agent.rag_worker import build_rag_worker
from shed_agent.research_runtime import ResearchBackend, build_search_papers_runtime
from shed_agent.rpc_server import RpcServer
from shed_agent.tools.search_papers import LazySearchPapersRuntime, SearchPapersConfig, create_default_research_runtime
from shed_core.tools import ToolResult
from shed_llm import StreamChunk, ToolCall


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture(autouse=True)
def isolate(tmp_path, monkeypatch):
    monkeypatch.setenv("MY_AGENT_HOME", str(tmp_path / "home"))
    for key in ("SHED_RESEARCH_KB_IDS", "SHED_RESEARCH_RUNTIME_FACTORY", "SHED_AGENT_PROFILE"):
        monkeypatch.delenv(key, raising=False)


class Storage:
    """仅替换 PG 连接和 HTTP 传输层，保留真实回查、融合、重排与引文格式化。"""

    def __init__(self):
        self.calls = Counter()
        self.kb = json.dumps({"id": "lib", "embedding_model_id": "qwen3-vl-embedding"})
        self.text = "The red square is shown in the diagram."
        self.status = 200
        self.search_status = 200
        self.pg_error = False
        self.settings = RagSettings.from_env(environ={
            "EMBEDDING_API_KEY": "test", "RERANK_API_KEY": "test",
            "EMBEDDING_DIMENSIONS": "256", "ELASTICSEARCH_INDEX": "demo",
        })

    @asynccontextmanager
    async def database(self, settings):
        self.calls["open"] += 1
        try:
            yield self
        finally:
            self.calls["close"] += 1

    async def fetchval(self, sql, key):
        assert "rag_knowledge_bases" in sql
        return self.kb

    async def fetch(self, sql, ids):
        if self.pg_error:
            raise ConnectionError("sensitive-db-error")
        if "rag_knowledge_bases" in sql:
            return [{"config": self.kb}]
        if "FROM knowledges" in sql:
            return [dict(id="p", knowledge_base_id="lib", title="Red square", parse_status="completed")]
        assert "FROM chunks" in sql
        if "AND parent_chunk_id = ANY" in sql:
            return []
        return [dict(
            id="c", knowledge_id="p", knowledge_base_id="lib", content=self.text, chunk_type="text",
            chunk_index=0, parent_chunk_id=None, start_at=0, end_at=len(self.text), content_revision=1,
            metadata=None, section="", source_url="", image_info="", is_enabled=True, index_status="ready",
            pre_chunk_id="", next_chunk_id="", context_header="Diagram",
            source_locators=json.dumps([{"type": "pdf", "page": 3, "bbox": [.1, .2, .6, .8]}]),
        )]

    def es(self, request):
        path = request.url.path
        self.calls[request.method] += 1
        if path == "/":
            return httpx.Response(200, json={"version": {"number": "8.17.4"}})
        if path.endswith("/_mapping"):
            props = {"chunk_id": {"type": "keyword"}}
            return httpx.Response(self.status, json={"demo": {"mappings": {"properties": props}}})
        assert path == "/demo/_search"
        if self.search_status != 200:
            return httpx.Response(self.search_status, json={"error": "sensitive-es-error"})
        assert '"knowledge_base_id": ["lib"]' in json.dumps(json.loads(request.content))
        source = dict(chunk_id="c", knowledge_id="p", knowledge_base_id="lib",
                      content="Index content", is_enabled=True, source_id="c")
        return httpx.Response(200, json={"hits": {"hits": [{"_id": "c", "_score": .91, "_source": source}]}})

    def bailian(self, request):
        body = json.loads(request.content)
        self.calls[body["model"]] += 1
        if "embedding" in body["model"]:
            output = {"embeddings": [{"index": 0, "embedding": [1.0] + [0.0] * 255}]}
        else:
            output = {"results": [{"index": 0, "relevance_score": .91}]}
        return httpx.Response(200, json={"output": output})

    def open(self):
        return open_rag_container(
            self.settings, read_only=True, open_database=self.database,
            transport=httpx.MockTransport(self.es), bailian_transport=httpx.MockTransport(self.bailian),
        )


@pytest.mark.anyio
async def test_real_assembly_uses_one_repository_and_one_rerank():
    store = Storage()
    async with store.open() as container:
        registry = CitationRegistry()
        runtime = build_search_papers_runtime(
            container, config=SearchPapersConfig(default_kb_ids=("lib",)), citation_registry=registry,
        )
        assert runtime.chunk_repo is runtime.knowledge_repo is runtime.search_service._results
        assert runtime.citation_registry is registry
        result = await runtime.execute(query="图中有什么？", keyword_query_en="What is in the diagram?")
        assert result.ok and store.text in result.data and result.meta["bilingual_embedding_precomputed"]
        assert result.meta["citations"]["c1"]["source_locators"][0]["page"] == 3
        assert store.calls == {"open": 1, "GET": 2, "POST": 2, "qwen3-vl-rerank": 1, "qwen3-vl-embedding": 1}
        excluded = await runtime.execute(query="diagram", kb_ids=("another",), paper_ids=("p",))
        assert excluded.meta["diagnostics"]["filter_status"] == "no_matches" and store.calls["POST"] == 2
        store.pg_error = True
        for ids in [("lib",), ("another",)]:
            failed = await runtime.execute(query="diagram", kb_ids=ids, paper_ids=("p",))
            assert not failed.ok and failed.meta["diagnostics"]["error_code"] == "backend_unavailable"
            assert "sensitive-db-error" not in str(failed)
    assert container.elasticsearch.client.is_closed and container.bailian.embedder.client.is_closed


@pytest.mark.anyio
async def test_legacy_summary_hit_is_a_search_clue_without_a_citation():
    class LegacySummary(Storage):
        async def fetch(self, sql, ids):
            rows = await super().fetch(sql, ids)
            if "FROM chunks" in sql:
                for row in rows:
                    row.update(chunk_type="summary", parent_chunk_id="first", end_at=0, source_locators=None)
            return rows

    store = LegacySummary()
    async with store.open() as container:
        runtime = build_search_papers_runtime(container, config=SearchPapersConfig(default_kb_ids=("lib",)))
        result = await runtime.execute(query="diagram")
        assert result.ok and result.meta["diagnostics"]["hit_count"] == 1
        assert result.meta["citations"] == {} and "[c1]" not in result.serialize()
        assert "No citable passage" in result.data and store.text in result.data


@pytest.mark.anyio
async def test_read_only_failure_retry_concurrent_first_use_and_paper_only():
    store = Storage()
    backend = ResearchBackend(open_container=store.open)
    lazy = create_default_research_runtime(backend=backend)
    assert not (await lazy.execute(query="中文")).ok
    assert (await lazy.execute(query="test")).meta["diagnostics"]["error_code"] == "missing_scope"
    assert not store.calls
    store.status = 404
    error = await lazy.execute(query="test", paper_ids=["p"])
    assert error.meta["diagnostics"]["error_code"] == "index_not_ready"
    assert store.calls == {"open": 1, "GET": 2, "close": 1}
    store.status = 200
    results = await asyncio.gather(*(lazy.execute(query="square", paper_ids=["p"]) for _ in range(5)))
    assert all(r.ok and r.meta["citations"]["c1"]["paper_id"] == "p" for r in results)
    assert store.calls["open"] == 2 and store.calls["close"] == 1
    assert (await lazy.execute(query="test")).meta["diagnostics"]["error_code"] == "missing_scope"
    store.pg_error = True
    result = await lazy.execute(query="test", paper_ids=["p"])
    assert not result.ok and result.meta["diagnostics"]["retryable"]
    await asyncio.gather(backend.aclose(), backend.aclose())
    assert store.calls["close"] == 2
    assert (await lazy.execute(query="test", kb_ids=["lib"])).meta["diagnostics"]["error_code"] == "runtime_closed"


@pytest.mark.anyio
async def test_backend_failures_are_not_zero_hits():
    store = Storage()
    backend = ResearchBackend(open_container=store.open)
    lazy = create_default_research_runtime(backend=backend)
    try:
        store.status = 403
        denied = await lazy.execute(query="test", kb_ids=["lib"])
        assert not denied.ok and denied.meta["diagnostics"]["error_code"] == "configuration_error"
        assert not denied.meta["diagnostics"]["retryable"]
        assert store.calls["close"] == 1 and not store.calls["PUT"]
        store.status = 200
        store.search_status = 500
        failed = await lazy.execute(query="test", kb_ids=["lib"])
        assert not failed.ok and failed.meta["diagnostics"]["error_code"] == "backend_unavailable"
        assert failed.meta["citations"] == {} and "sensitive-es-error" not in str(failed)
        store.search_status = 200
        assert (await lazy.execute(query="test", kb_ids=["lib"])).ok
        assert store.calls["open"] == 2
    finally:
        await backend.aclose()


@pytest.mark.anyio
async def test_parallel_bindings_share_connection_and_keep_reader_snapshot():
    store = Storage()
    started, resume = asyncio.Event(), asyncio.Event()

    @asynccontextmanager
    async def opening():
        started.set()
        await resume.wait()
        async with store.open() as container:
            yield container

    backend = ResearchBackend(open_container=opening)
    reader = Mock(return_value=())
    first = create_default_research_runtime(
        backend=backend, default_kb_ids_provider=reader, citation_registry=CitationRegistry(),
    )
    second = create_default_research_runtime(backend=backend, citation_registry=CitationRegistry())
    try:
        pending = asyncio.create_task(first.execute(query="square", paper_ids=["p"]))
        await asyncio.wait_for(started.wait(), 3)
        reader.return_value = ("other",)
        other = asyncio.create_task(second.execute(query="square", kb_ids=["lib"]))
        resume.set()
        results = await asyncio.gather(pending, other)
        assert all(result.meta["citations"]["c1"]["paper_id"] == "p" for result in results)
        assert store.calls["open"] == 1 and first._delegate is not second._delegate
        reader.assert_called_once()
        assert (await first.execute(query="square", paper_ids=["p"])).meta["diagnostics"]["filtered_empty"]
        await first.aclose()
        assert (await second.execute(query="square", kb_ids=["lib"])).ok
        assert not store.calls["close"]
    finally:
        await backend.aclose()
    assert store.calls["close"] == 1


@pytest.mark.anyio
async def test_custom_factory_precedence_and_errors(monkeypatch):
    external = Mock(citation_registry=None, execute=AsyncMock(return_value=ToolResult(ok=True, data="external")))
    loader = AsyncMock(return_value=external)
    factory = AsyncMock(return_value=external)
    monkeypatch.setenv("SHED_RESEARCH_RUNTIME_FACTORY", "demo:factory")
    monkeypatch.setattr("shed_agent.tools.search_papers._import_runtime_factory", lambda _: factory)
    direct = LazySearchPapersRuntime(loader=loader)
    assert (await direct.execute(query="test")).data == "external"
    factory.assert_not_awaited()
    backend = ResearchBackend(open_container=Mock(side_effect=AssertionError))
    lazy = create_default_research_runtime(backend=backend)
    factory.side_effect = ValueError("private-token")
    error = await lazy.execute(query="test", kb_ids=["kb"])
    assert not error.ok and "private-token" not in str(error)
    factory.side_effect = None
    for invalid in (None, object(), lazy):
        factory.return_value = invalid
        error = await lazy.execute(query="test", kb_ids=["kb"])
        assert not error.ok and error.meta["diagnostics"]["error_code"] == "configuration_error"
    factory.return_value = external
    assert (await lazy.execute(query="test")).data == "external"
    backend._open.assert_not_called()
    await lazy.aclose()
    external.aclose.assert_not_called()
    await backend.aclose()


@pytest.mark.anyio
async def test_cancelled_initialization_and_shutdown_drain(monkeypatch):
    store = Storage()
    started, finish = asyncio.Event(), asyncio.Event()

    @asynccontextmanager
    async def opening():
        async with store.open() as container:
            started.set()
            await finish.wait()
            yield container

    backend = ResearchBackend(open_container=opening)
    lazy = create_default_research_runtime(backend=backend)
    request = asyncio.create_task(lazy.execute(query="test", kb_ids=["lib"]))
    await asyncio.wait_for(started.wait(), 3)
    request.cancel()
    with pytest.raises(asyncio.CancelledError):
        await request
    assert store.calls["open"] == store.calls["close"] == 1
    finish.set()
    assert (await lazy.execute(query="test", kb_ids=["lib"])).ok
    started.clear()
    finish.clear()

    async def hold(**kwargs):
        started.set()
        await finish.wait()
        return ToolResult(ok=True)

    monkeypatch.setattr(lazy._delegate, "execute", hold)
    request = asyncio.create_task(lazy.execute(query="test", kb_ids=["lib"]))
    await asyncio.wait_for(started.wait(), 3)
    closing = asyncio.create_task(backend.aclose())
    await asyncio.sleep(0)
    closing.cancel()
    with pytest.raises(asyncio.CancelledError):
        await closing
    assert store.calls["close"] == 1
    assert not (await lazy.execute(query="test", kb_ids=["lib"])).ok
    finish.set()
    assert (await request).ok
    await backend.aclose()
    assert store.calls["close"] == 2


@pytest.mark.anyio
async def test_open_timeout_and_assembly_failure_release_resources(monkeypatch):
    store = Storage()

    @asynccontextmanager
    async def opening():
        async with store.database(None):
            await asyncio.Event().wait()
            yield

    backend = ResearchBackend(open_container=opening, open_timeout=0.05)
    lazy = create_default_research_runtime(backend=backend)
    result = await lazy.execute(query="square", kb_ids=["lib"])
    assert not result.ok and result.meta["diagnostics"]["retryable"]
    assert store.calls["close"] == 1
    await backend.aclose()

    backend = ResearchBackend(open_container=store.open)
    lazy = create_default_research_runtime(backend=backend)
    with monkeypatch.context() as patch:
        patch.setattr(wiring, "build_search_papers_runtime", Mock(side_effect=ValueError("private")))
        result = await lazy.execute(query="square", kb_ids=["lib"])
        assert not result.ok and result.meta["diagnostics"]["error_code"] == "configuration_error"
        assert "private" not in str(result)
    assert store.calls["open"] == store.calls["close"] == 2
    assert (await lazy.execute(query="square", kb_ids=["lib"])).ok
    await backend.aclose()
    assert store.calls["open"] == store.calls["close"] == 3


@pytest.mark.anyio
async def test_settings_trust_and_sdk_ownership(monkeypatch, tmp_path):
    store = Storage()
    settings_seen = []

    def open_container(settings, *, read_only):
        assert read_only
        settings_seen.append((settings.postgres.database, settings.postgres.host))
        return store.open()

    monkeypatch.setattr(wiring, "open_rag_container", open_container)
    monkeypatch.setenv("SHED_RESEARCH_KB_IDS", "lib")
    monkeypatch.delenv("DB_NAME", raising=False)
    monkeypatch.setenv("DB_HOST", "process")
    (tmp_path / ".env").write_text("DB_NAME=workspace\nDB_HOST=workspace", encoding="utf-8")
    paths = AgentPaths()
    paths.home.mkdir(exist_ok=True)
    for choice in (False, True):
        (paths.home / "trust.json").write_text(json.dumps({str(tmp_path.resolve()): choice}), encoding="utf-8")
        async with ShedAgent.create_research_agent(
            workspace=tmp_path, llm=FakeLLM(), session=tmp_path / "session.jsonl", auto_load_mcp=False,
        ) as agent:
            assert (await agent.search_papers_runtime.execute(query="square")).ok
        await agent.aclose()
    assert settings_seen == [("my_pi_agent", "process"), ("workspace", "process")]
    assert store.calls["open"] == store.calls["close"] == 2

    external = create_default_research_runtime(tmp_path)
    agent = ShedAgent.create_research_agent(
        workspace=tmp_path, llm=FakeLLM(), session=tmp_path / "borrow.jsonl", search_papers_runtime=external,
    )
    await agent.aclose()
    assert (await external.execute(query="square")).ok
    await external.aclose()


class FakeLLM:
    async def achat_stream(self, messages, **kwargs):
        yield StreamChunk(content="done")


def server_for(tmp_path, **kwargs):
    return RpcServer(stdin=io.StringIO(), stdout=io.StringIO(), stderr=io.StringIO(),
                     llm=FakeLLM(), default_profile="research", **kwargs)


async def rpc(server, method, **params):
    reply = await server.handle_request({"id": 1, "method": method, "params": params})
    assert "error" not in reply, reply
    return reply["result"]


@pytest.mark.anyio
async def test_rpc_injection_takes_precedence_and_remains_owned_by_caller(tmp_path, monkeypatch):
    monkeypatch.setenv("SHED_RESEARCH_RUNTIME_FACTORY", "unknown:factory")
    external = LazySearchPapersRuntime()
    factory = Mock(return_value=external)
    for explicit in (external, None):
        server = server_for(tmp_path, search_papers_runtime=explicit, research_runtime_factory=factory)
        await rpc(server, "initialize", workspace=str(tmp_path))
        assert server.agent.search_papers_runtime is external and server._research_backend is None
        await rpc(server, "shutdown")
        assert not external._closed
    factory.assert_called_once()
    await external.aclose()


@pytest.mark.anyio
async def test_rpc_rebinds_session_state_shares_pool_and_closes_on_eof(tmp_path, monkeypatch):
    store = Storage()
    monkeypatch.setattr(wiring, "open_rag_container", lambda *a, **kw: store.open())
    server = server_for(tmp_path)
    init = await rpc(server, "initialize", workspace=str(tmp_path), kbIds=["lib"],
                     readerContext={"defaultKbIds": ["elsewhere"]})
    assert "search_papers" in init["tools"] and not store.calls
    original = server.agent
    scoped = await original.search_papers_runtime.execute(query="test", paper_ids=["p"])
    assert scoped.meta["diagnostics"]["filter_status"] == "no_matches"
    await rpc(server, "prompt", text="first")
    await rpc(server, "prompt", text="second")
    tree = await rpc(server, "session_tree")
    node = [n for n in tree["nodes"] if n["role"] == "user"][-1]
    for method, params in [
        ("session_fork", {"entry_id": node["id"]}), ("session_clone", {}),
        ("session_new", {}), ("session_resume", {"session_id": init["session_id"]}),
    ]:
        old = server.agent
        result = await rpc(server, method, **params)
        assert result["profile"] == "research"
        assert server.agent.citation_registry is not old.citation_registry
        assert server._active_reader_context is None
        built = server.agent.search_papers_runtime
        assert (await built.execute(query="diagram", paper_ids=["p"])).ok
        assert built._delegate.citation_registry is server.agent.citation_registry
        assert not (await old.search_papers_runtime.execute(query="test")).ok
    assert store.calls["open"] == 1 and not store.calls["close"]
    await rpc(server, "session_new", research_kb_ids=["other"])
    switched = server.agent.search_papers_runtime
    assert switched.config.default_kb_ids == ("other",)
    scoped = await switched.execute(query="test", paper_ids=["p"])
    assert scoped.meta["diagnostics"]["filter_status"] == "no_matches"
    await rpc(server, "initialize", workspace=str(tmp_path / "new"), citations_enabled=False)
    assert store.calls["close"] == 1
    lazy = server.agent.search_papers_runtime
    assert not lazy.config.citations_enabled and not lazy.config.default_kb_ids
    assert (await lazy.execute(query="diagram", kb_ids=["lib"])).ok
    await server.run_forever()
    await server.aclose()
    assert store.calls["open"] == store.calls["close"] == 2


@pytest.mark.anyio
@pytest.mark.parametrize("method", ["shutdown", "session_new"])
async def test_switch_cancels_active_prompt_and_invalidates_waiters(monkeypatch, tmp_path, method):
    server = server_for(tmp_path)
    await rpc(server, "initialize", workspace=str(tmp_path))
    running, stopped = asyncio.Event(), asyncio.Event()

    async def blocked(*args, **kwargs):
        try:
            running.set()
            await asyncio.Event().wait()
            yield
        finally:
            stopped.set()

    monkeypatch.setattr(server.agent, "run_stream", blocked)
    active = asyncio.create_task(rpc(server, "prompt", text="one"))
    await asyncio.wait_for(running.wait(), 3)
    waiter = asyncio.create_task(rpc(server, "prompt", text="two"))
    await asyncio.sleep(0)
    await asyncio.wait_for(rpc(server, method), 3)
    assert stopped.is_set()
    assert (await waiter)["status"] == "cancelled"
    await active
    await server.aclose()


class TableLLM:
    """只根据工具实际返回的表格生成带句柄的回答。"""

    async def achat_stream(self, messages, **kwargs):
        if messages[-1].role == "user":
            yield StreamChunk(content="", tool_calls=[ToolCall(
                id="call-table", name="search_papers", args={
                    "query": "表 2 中 Transformer base 和 big 的英德 BLEU 分数是多少？",
                    "keyword_query_en": "Table 2 Transformer base big BLEU English to German newstest2014",
                },
            )])
            return
        assert messages[-1].role == "tool"
        for block in re.split(r"(?m)(?=^\[c\d+\])", messages[-1].text_content):
            handle = re.match(r"\[c\d+\]", block)
            rows = re.findall(r"Transformer\s*\((base|big)(?: model)?\)[\s|]+(\d+\.\d+)", block)
            if handle and len(rows) == 2:
                yield StreamChunk(content=" / ".join(f"{name} {score}" for name, score in rows) + " " + handle[0])
                return
        raise AssertionError("No citable Transformer table in the tool result")


@pytest.mark.anyio
async def test_live_keyword_pdf_rpc_with_isolated_pg_and_es(tmp_path, monkeypatch):
    """可选的真实入库验收。只处理本地样本，完全不调用云端模型。"""
    es = live_elasticsearch_settings()
    sample = Path(__file__).resolve().parents[2] / "PaperTest/single_arXiv_1706_03762_Attention_Is_All_You_Need.pdf"
    if not sample.is_file():
        pytest.skip("requires the local Attention Is All You Need sample")
    index = es.index
    settings = RagSettings(elasticsearch=es)
    async with _database() as db:
        await install_chunk_schema(db)
        kb = KnowledgeBase(id="papers", vector_enabled=False, keyword_enabled=True, chunking_config=ChunkingConfig(
            parser_engine_rules=(ParserEngineRule(file_types=("pdf",), engine="pymupdf"),),
        ))
        await PostgresKnowledgeBaseRepository(db).save_knowledge_base(kb)
        async with open_rag_container(settings, open_database=lambda _: nullcontext(db)) as writer:
            server = RpcServer(stdin=io.StringIO(), stdout=io.StringIO(), stderr=io.StringIO(), llm=TableLLM())
            try:
                ingestion = writer.create_knowledge_service(storage_root=tmp_path)
                doc = await ingestion.import_document(
                    kb.id, sample, overrides=KnowledgeProcessOverrides(summary_enabled=False, enable_multimodel=False),
                )
                worker = build_rag_worker(
                    writer, storage_root=tmp_path,
                    options=WorkerOptions(concurrency={"default": 1, "postprocess": 1}),
                )
                assert await worker.drain_ready() == {"default": 1, "postprocess": 1}
                assert (await ingestion.repo.get_knowledge_by_id(doc.id)).parse_status == "completed"
                (await writer.elasticsearch.client.post(f"{index}/_refresh")).raise_for_status()

                # 使用当前测试的独立 PG schema，仍由默认工厂打开只读 ES 客户端。
                monkeypatch.setenv("ELASTICSEARCH_ADDR", es.addr)
                monkeypatch.setenv("ELASTICSEARCH_USERNAME", es.username)
                monkeypatch.setenv("ELASTICSEARCH_PASSWORD", es.password)
                monkeypatch.setenv("ELASTICSEARCH_INDEX", index)
                monkeypatch.setenv("SHED_RESEARCH_KB_IDS", kb.id)
                for key in ("EMBEDDING_API_KEY", "RERANK_API_KEY", "CAPTION_API_KEY", "OCR_API_KEY"):
                    monkeypatch.delenv(key, raising=False)
                monkeypatch.setattr(wiring, "open_rag_container", partial(
                    open_rag_container, open_database=lambda _: nullcontext(db),
                ))
                await rpc(server, "initialize", workspace=str(tmp_path), profile="research")
                for turn in range(2):
                    if turn:
                        await rpc(server, "session_new")
                    await rpc(server, "prompt", text="表 2 中 Transformer base 和 big 的英德 BLEU 分数是多少？")
                    rendered = server.agent.last_rendered_citations
                    assert rendered and rendered.text == "base 27.3 / big 28.4 [1]"
                    assert len(rendered.citations) == 1 and not rendered.invalid_handles
                    evidence = rendered.citations[0].entry.to_dict()
                    assert evidence["paper_id"] == doc.id and evidence["verified"]
                    assert "27.3" in evidence["text"] and "28.4" in evidence["text"]
                    assert any(loc.get("page") == 8 for loc in evidence["source_locators"])
            finally:
                await server.aclose()
                (await writer.elasticsearch.client.delete(index)).raise_for_status()
