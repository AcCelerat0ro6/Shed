"""Worker 调度、资源边界以及真实 PostgreSQL 事务和通知。"""

import asyncio
import base64
import json
import signal
from contextlib import asynccontextmanager, nullcontext
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from shed_agent import rag_worker as cli
from shed_agent.RAG import (
    BailianSettings, ElasticsearchRetrieveRepository, ElasticsearchStore, KnowledgeBase, KnowledgeProcessOverrides,
    KnowledgeService, PDFParserSettings,
    PostgresKnowledgeBaseRepository, PostgresTaskQueue, QuestionGenerationConfig, RagContainer, RagSettings, VLMConfig,
    install_chunk_schema, open_bailian_models,
)
from shed_agent.RAG.indexing.chunk_tasks import ImageMultimodalPayload, QueuedTask, check_and_finalize_all_images
from shed_agent.RAG.ingest import resolve_mineru_settings
from shed_agent.RAG.prompts import RagPrompts
from shed_agent.RAG.tests.test_postgres_search_result_repository import _database
from shed_agent.RAG.worker import RagWorker, WorkerOptions, check_schema, read_status
from shed_agent.RAG.worker import pool
from shed_agent.RAG.worker.postgres import listen
from shed_llm import Response


@pytest.fixture
def anyio_backend():
    return "asyncio"


def container(db):
    return RagContainer(db, Mock(), RagPrompts.load(), Mock())


@pytest.mark.anyio
async def test_drain_round_robin_counts_claims_and_stops_on_empty_round():
    calls = []
    results = {"default": [True, True, False], "summary": [False, True, False]}

    async def consume(name):
        calls.append(name)
        return results[name].pop(0)

    worker = RagWorker(
        {name: (lambda n=name: consume(n)) for name in results},
        options=WorkerOptions(concurrency={"default": 2, "summary": 1}),
    )
    assert await worker.drain_ready() == {"default": 2, "summary": 1}
    assert calls == ["default", "summary"] * 3


@pytest.mark.anyio
async def test_wakeup_during_claim_is_not_lost_and_wakes_only_matching_slots(monkeypatch):
    stop = asyncio.Event()
    callbacks = []
    calls = {"default": 0, "multimodal": 0}
    entered, release, done = asyncio.Event(), asyncio.Event(), asyncio.Event()

    async def listener(db, wake):
        callbacks.append(wake)
        await asyncio.Future()

    async def documents():
        calls["default"] += 1
        return False

    async def images():
        calls["multimodal"] += 1
        if calls["multimodal"] == 2:
            entered.set()
        if calls["multimodal"] == 4:
            done.set()
        await release.wait()
        return False

    monkeypatch.setattr(pool, "listen", listener)
    worker = RagWorker(
        {"default": documents, "multimodal": images}, database=Mock(),
        options=WorkerOptions(concurrency={"default": 1, "multimodal": 2}, poll_seconds=300),
    )
    async with asyncio.timeout(2), asyncio.TaskGroup() as group:
        group.create_task(worker.run(stop))
        await entered.wait()
        callbacks[0]("multimodal")
        callbacks[0]("unknown")
        release.set()
        await done.wait()
        stop.set()
    assert calls == {"default": 1, "multimodal": 4}


@pytest.mark.anyio
@pytest.mark.parametrize("graceful", [True, False])
async def test_shutdown_waits_for_active_task_or_cancels_and_awaits_cleanup(graceful):
    stop, working, finish = asyncio.Event(), asyncio.Event(), asyncio.Event()
    actions = []

    async def consume():
        working.set()
        try:
            await finish.wait()
            actions.append("completed")
        except asyncio.CancelledError:
            await asyncio.sleep(0)
            actions.append("returned")
            raise
        return True

    worker = RagWorker(
        {"default": consume},
        options=WorkerOptions(concurrency={"default": 1}, shutdown_seconds=1 if graceful else 0.03),
    )
    async with asyncio.timeout(2), asyncio.TaskGroup() as group:
        group.create_task(worker.run(stop))
        await working.wait()
        stop.set()
        if graceful:
            await asyncio.sleep(0)
            finish.set()
    assert actions == ["completed" if graceful else "returned"]


@pytest.mark.anyio
async def test_poll_and_recover_transient_errors_propagate_fatal_errors(caplog):
    options = WorkerOptions(concurrency={"postprocess": 1}, poll_seconds=0.01)
    consume = AsyncMock(side_effect=[ConnectionError("private"), False, RuntimeError("unexpected")])
    worker = RagWorker({"postprocess": consume}, options=options)
    with pytest.raises(ExceptionGroup) as result:
        await asyncio.wait_for(worker.run(asyncio.Event()), 3)
    assert isinstance(result.value.exceptions[0], RuntimeError)
    assert consume.await_count == 3 and "private" not in caplog.text


@pytest.mark.parametrize("args", [
    ["--queues", "unknown"], ["--queues", "default,default"], ["--queues", "default", "--concurrency", "summary=2"],
    ["--concurrency", "question=0"], ["--poll-seconds", "nan"], ["--chat-limit", "-1"],
])
def test_invalid_options(args):
    with pytest.raises(cli.WorkerConfigError):
        cli._options(cli._arguments(["run", *args]))


def test_config_and_selective_wiring(tmp_path):
    values = {"OPENAI_API_KEY": "dummy", "OPENAI_BASE_URL": "https://example.invalid/v1"}
    spec = "paper=openai/org/model"
    config = cli._chat_configs([spec], values)["paper"]
    assert config.model == "org/model" and config.base_url == values["OPENAI_BASE_URL"]
    for invalid in ([spec, spec], ["bad"], ["paper=unknown/model"], ["paper=deepseek/model"]):
        with pytest.raises(cli.WorkerConfigError):
            cli._chat_configs(invalid, values)
    writer = container(Mock())
    with pytest.raises(cli.WorkerConfigError, match="SmartOCR"):
        cli.build_rag_worker(writer)
    with pytest.raises(cli.WorkerConfigError, match="chat-model"):
        cli.build_rag_worker(writer, options=WorkerOptions(concurrency={"question": 1}))
    options = cli._options(cli._arguments(["run", "--queues", "default,postprocess", "--concurrency", "default=3"]))
    settings = RagSettings.from_env({"PDF_PARSER_BACKEND": "pymupdf"})
    worker = cli.build_rag_worker(writer, options=options, storage_root=tmp_path, pdf_parser=settings.pdf_parser)
    docs = worker.consumers["default"].__self__
    assert docs.document_reader.storage_root == tmp_path and docs.document_reader.options.parser == "pymupdf"
    assert not docs.document_reader.options.mineru_auto_discover
    assert options.concurrency == {"default": 3, "postprocess": 1}
    assert docs.task_queue is worker.consumers["postprocess"].func.__self__.task_queue
    assert docs.task_queue.uses_pool(writer.database)


def test_manual_worker_does_not_discover_untrusted_cwd(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("PDF_PARSER_BACKEND=invalid\n", encoding="utf-8")
    for name in ("SHED_RAG_ENV_FILE", "PDF_PARSER_BACKEND", "MINERU_MODEL_VERSION", "MINERU_API_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    worker = cli.build_rag_worker(container(Mock()), options=WorkerOptions(concurrency={"default": 1}))
    options = worker.consumers["default"].__self__.document_reader.options
    assert (options.parser, options.mineru_model_version, options.mineru_api_token) == ("mineru", "vlm", "")


@pytest.mark.parametrize("backend", ["mineru", "pymupdf"])
def test_service_and_worker_share_pdf_settings(tmp_path, monkeypatch, backend):
    monkeypatch.chdir(tmp_path)
    (tmp_path / ".env").write_text("PDF_PARSER_BACKEND=invalid\n", encoding="utf-8")
    path = tmp_path / "trusted.env"
    path.write_text(
        f"PDF_PARSER_BACKEND={backend}\nMINERU_API_TOKEN=test-token\nMINERU_API_BASE_URL=https://example.org/api/v4\n"
        "MINERU_MODEL_VERSION=pipeline\nMINERU_LANGUAGE=ch\nMINERU_POLL_INTERVAL_SEC=4\nMINERU_TIMEOUT_SEC=90\n",
        encoding="utf-8",
    )
    for name in ("PDF_PARSER_BACKEND", "MINERU_API_TOKEN", "MINERU_API_BASE_URL", "MINERU_MODEL_VERSION",
                 "MINERU_POLL_INTERVAL_SEC", "MINERU_TIMEOUT_SEC"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("SHED_RAG_ENV_FILE", str(path))
    monkeypatch.setenv("MINERU_LANGUAGE", "en")
    expected = KnowledgeService(storage_root=tmp_path).document_reader.options
    assert expected.parser == backend and expected.mineru_language == "en"
    assert expected.mineru_api_token == "test-token" and "test-token" not in repr(expected)
    assert expected.mineru_model_version == "pipeline" and not expected.mineru_auto_discover
    assert (expected.mineru_poll_interval_sec, expected.mineru_timeout_sec) == (4, 90)
    options = WorkerOptions(concurrency={"default": 1})
    manual = cli.build_rag_worker(container(Mock()), options=options)
    assert manual.consumers["default"].__self__.document_reader.options == expected
    writer = replace(container(Mock()), pdf_parser=RagSettings.from_env().pdf_parser)
    # 已装配的容器和服务不再读取后来变更的文件或进程变量。
    monkeypatch.setenv("SHED_RAG_ENV_FILE", str(tmp_path / "missing.env"))
    monkeypatch.setenv("PDF_PARSER_BACKEND", "invalid")
    assert writer.create_knowledge_service().document_reader.options == expected
    worker = cli.build_rag_worker(writer, options=options, storage_root=tmp_path)
    docs = worker.consumers["default"].__self__
    assert docs.document_reader.options == expected
    assert resolve_mineru_settings(expected) == writer.pdf_parser.mineru
    worker = cli.build_rag_worker(writer, options=options, pdf_parser=PDFParserSettings())
    assert worker.consumers["default"].__self__.document_reader.options.mineru_model_version == "vlm"


@pytest.mark.anyio
async def test_status_cli_only_needs_postgres_and_respects_explicit_file(tmp_path, monkeypatch, capsys):
    cfg = tmp_path / "worker.env"
    cfg.write_text("DB_HOST=file\nDB_NAME=isolated\nPDF_PARSER_BACKEND=invalid\n", encoding="utf-8")
    monkeypatch.setenv("DB_HOST", "environment")
    monkeypatch.setenv("SHED_RAG_ENV_FILE", str(tmp_path / "missing.env"))
    monkeypatch.delenv("DB_NAME", raising=False)
    db = AsyncMock()
    db.fetch.return_value = []
    db.fetchval.side_effect = [True, 0]
    open_db = Mock(return_value=nullcontext(db))
    monkeypatch.setattr(cli, "open_postgres", open_db)
    monkeypatch.setattr(cli, "open_rag_container", Mock(side_effect=AssertionError))
    await cli._execute(cli._arguments(["status", "--env-file", str(cfg)]))
    settings = open_db.call_args.args[0]
    assert (settings.host, settings.database) == ("environment", "isolated")
    assert json.loads(capsys.readouterr().out) == {
        "notify_trigger": True, "queues": [], "possibly_stalled_documents": 0,
    }


@pytest.mark.anyio
async def test_cli_signal_drains_before_closing_resources(monkeypatch):
    actions = []
    original = signal.getsignal(signal.SIGINT)

    @asynccontextmanager
    async def open_writer(settings):
        yield container(AsyncMock())
        actions.append("closed")

    async def run(stop):
        signal.getsignal(signal.SIGINT)(signal.SIGINT, None)
        await asyncio.wait_for(stop.wait(), 1)
        actions.append("stopped")

    monkeypatch.setattr(cli, "_load_env_mapping", lambda **kwargs: {})
    monkeypatch.setattr(cli, "open_rag_container", open_writer)
    monkeypatch.setattr(cli, "build_rag_worker", lambda *a, **kw: SimpleNamespace(run=run))
    await cli._execute(cli._arguments(["run", "--queues", "default"]))
    assert actions == ["stopped", "closed"] and signal.getsignal(signal.SIGINT) is original


@pytest.mark.anyio
async def test_postgres_failed_image_counter_never_bypasses_batch_barrier():
    db = AsyncMock()
    db.fetchval.side_effect = ConnectionError("unavailable")
    queue = PostgresTaskQueue(db)
    image = ImageMultimodalPayload(knowledge_id="k", knowledge_base_id="kb", image_url="img", counter_batch="batch")
    with pytest.raises(ConnectionError):
        await check_and_finalize_all_images(queue, image)
    db.execute.assert_not_awaited()


@pytest.mark.anyio
async def test_live_commit_rollback_retry_and_relisten_after_connection_loss():
    async with _database() as db:
        await install_chunk_schema(db)
        await install_chunk_schema(db)
        assert await check_schema(db)
        queue = PostgresTaskQueue(db)
        events = asyncio.Queue()
        connections = []

        @asynccontextmanager
        async def acquire(*, timeout):
            async with db.acquire(timeout=timeout) as conn:
                connections.append(conn)
                yield conn

        listener_db = SimpleNamespace(acquire=acquire, get_max_size=db.get_max_size)
        task = QueuedTask("summary:generation", "summary", b'{"knowledge_id":"k","attempt":1}')
        async with asyncio.timeout(8), asyncio.TaskGroup() as group:
            listener = group.create_task(listen(listener_db, events.put_nowait))
            assert await events.get() is None
            async with db.acquire() as conn:
                with pytest.raises(RuntimeError):
                    async with conn.transaction():
                        await queue.enqueue_in_transaction(conn, [task])
                        raise RuntimeError("rollback")
                async with conn.transaction():
                    await queue.enqueue_in_transaction(conn, [task, task])
                    assert events.empty()
                    assert await db.fetchval("SELECT count(*) FROM rag_tasks") == 0
            assert await events.get() == "summary"
            delivery = await queue.claim_task({task.task_type: task.queue})
            assert delivery is not None
            assert (await read_status(db))["queues"][0]["leased"] == 1
            assert events.empty()
            await queue.settle_task(delivery, next_retry=delivery.retry_count)
            assert await events.get() == "summary"
            delivery = await queue.claim_task({task.task_type: task.queue})
            await queue.settle_task(delivery, next_retry=delivery.retry_count + 1)
            # 用后续事务的不同通知作屏障，不依赖固定 sleep 判断负例。
            await db.execute("SELECT pg_notify('shed_rag_tasks', 'barrier')")
            assert await events.get() == "barrier"
            row = (await read_status(db))["queues"][0]
            assert (row["retried"], row["delayed"], row["ready"]) == (1, 1, 1)
            await queue.enqueue_unique(task, "delayed", 30)
            await db.execute("SELECT pg_notify('shed_rag_tasks', 'barrier')")
            assert await events.get() == "barrier"
            connections[0].terminate()
            assert await events.get() is None
            assert len(connections) == 2
            await queue.enqueue(task)
            assert await events.get() == "summary"
            listener.cancel()
        assert db.get_idle_size() == db.get_size()


@pytest.mark.anyio
async def test_live_worker_import_to_summary_and_profile_without_cloud(tmp_path):
    from shed_agent.RAG.post_process.post_process_models import KnowledgeBaseProfileConfig, PostProcessKnowledgeBase

    async with _database() as db:
        await install_chunk_schema(db)
        writer = container(db)
        kb = PostProcessKnowledgeBase(
            id="lib", summary_model_id="chat", vector_enabled=False, keyword_enabled=False,
            profile_config=KnowledgeBaseProfileConfig(enabled=True),
        )
        await PostgresKnowledgeBaseRepository(db).save_knowledge_base(kb)
        chat = Mock(achat=AsyncMock(return_value=Response(
            content='{"summary":"Finding","gist":"Research","topics":["Study"]}', model="chat",
        )))
        chat.config.provider = "openai"
        worker = cli.build_rag_worker(
            writer, storage_root=tmp_path, chats={"chat": chat},
            options=WorkerOptions(concurrency={"default": 1, "postprocess": 1, "summary": 1}, poll_seconds=60),
        )
        path = tmp_path / "paper.md"
        path.write_text("# Findings\n\n" + "This paper reports reproducible results. " * 30, encoding="utf-8")
        producer = writer.create_knowledge_service(storage_root=tmp_path)
        stop = asyncio.Event()
        async with asyncio.timeout(12), asyncio.TaskGroup() as group:
            group.create_task(worker.run(stop))
            doc = await producer.import_document(kb.id, path, overrides=KnowledgeProcessOverrides(enable_multimodel=False))
            while await db.fetchval("SELECT parse_status FROM knowledges WHERE id=$1", doc.id) != "completed":
                await asyncio.sleep(0.03)
            stop.set()
        assert chat.achat.await_count == 1
        assert await db.fetchval("SELECT count(*) FROM rag_post_process_slots") == 0
        assert (await read_status(db))["queues"][0]["delayed"] == 1
        assert sum((await worker.drain_ready()).values()) == 0
        await db.execute("UPDATE rag_tasks SET available_at=now()")
        assert (await worker.drain_ready())["summary"] == 1
        assert chat.achat.await_count == 2
        assert not (await read_status(db))["queues"]


@pytest.mark.anyio
async def test_live_stalled_diagnostics_exclude_retries_and_do_not_repair():
    async with _database() as db:
        await install_chunk_schema(db)
        await db.execute("""
            INSERT INTO knowledges(id,knowledge_base_id,type,title,source,parse_status,updated_at,parse_attempt)
            VALUES ('k','b','file','title','file','processing',now()-interval '3 hours',2)
        """)
        queue = PostgresTaskQueue(db)
        await queue.enqueue_unique(QueuedTask("document:process", "default", b'{"knowledge_id":"k","attempt":1}'), "d", 60)
        assert (await read_status(db))["possibly_stalled_documents"] == 1
        await db.execute("""UPDATE rag_tasks SET payload='{"knowledge_id":"k","attempt":2}'""")
        assert (await read_status(db))["possibly_stalled_documents"] == 0
        assert await db.fetchval("SELECT parse_status FROM knowledges") == "processing"
        await db.execute("UPDATE knowledges SET parse_status='pending', parse_attempt=1")
        assert (await read_status(db))["possibly_stalled_documents"] == 0


@pytest.mark.anyio
async def test_live_cancelled_consumer_returns_lease_without_charging_retry():
    async with _database() as db:
        await install_chunk_schema(db)
        await PostgresTaskQueue(db).enqueue(QueuedTask("document:process", "default", b"{}"))
        worker = cli.build_rag_worker(
            container(db), options=WorkerOptions(concurrency={"default": 2}, shutdown_seconds=0.05),
        )
        active, stop = asyncio.Event(), asyncio.Event()

        async def block(task):
            active.set()
            await asyncio.Future()

        docs = worker.consumers["default"].__self__
        docs.handle = AsyncMock(side_effect=block)
        async with asyncio.timeout(5), asyncio.TaskGroup() as group:
            group.create_task(worker.run(stop))
            await active.wait()
            assert (await read_status(db))["queues"][0]["leased"] == 1
            stop.set()
        docs.handle.assert_awaited_once()
        row = (await read_status(db))["queues"][0]
        assert row["ready"] == 1 and row["retried"] == row["leased"] == 0


@pytest.mark.anyio
async def test_live_five_queue_handoff_with_local_image_and_fake_models(tmp_path):
    from shed_agent.RAG.tests.test_image_multimodal import service
    from shed_agent.RAG.tests.test_process_document import png

    async def chat(messages, **options):
        if len(messages) == 2:
            assert "A blue chart." in messages[1].content
            return Response(content='{"summary":"Full summary","gist":"Results","topics":["Lab"]}', model="chat")
        return Response(content="What is the result?", model="chat")

    def index(request):
        return httpx.Response(200, json={"errors": False, "deleted": 0})

    async with _database() as db, httpx.AsyncClient(
        base_url="http://test", transport=httpx.MockTransport(index),
    ) as client:
        await install_chunk_schema(db)
        store = ElasticsearchStore(client, "papers")
        pipeline = service().pipeline
        writer = RagContainer(db, store, RagPrompts.load(), ElasticsearchRetrieveRepository(store), image_pipeline=pipeline)
        kb = KnowledgeBase(
            id="kb", keyword_enabled=True, vector_enabled=False, summary_model_id="chat",
            vlm_config=VLMConfig(enabled=True, model_id="vlm"),
            question_generation_config=QuestionGenerationConfig(enabled=True, model_id="questions"),
        )
        await PostgresKnowledgeBaseRepository(db).save_knowledge_base(kb)
        image = base64.b64encode(png()).decode()
        path = tmp_path / "chart.md"
        path.write_text("Here is the result of the experiment.\n\n"
                        f'<img src="data:image/png;base64,{image}" alt="plot">', encoding="utf-8")
        producer = writer.create_knowledge_service(storage_root=tmp_path)
        doc = await producer.import_document(kb.id, path)
        models = {name: Mock(achat=AsyncMock(side_effect=chat)) for name in ("chat", "questions")}
        worker = cli.build_rag_worker(writer, chats=models, storage_root=tmp_path)
        counts = await worker.drain_ready()
        assert counts == dict.fromkeys(cli.DEFAULT_CONCURRENCY, 1)
        assert not (await read_status(db))["queues"]
        record = await producer.repo.get_knowledge_by_id(doc.id)
        assert record.parse_status == record.summary_status == "completed"
        assert record.description == "Full summary"
        assert not await db.fetchval("SELECT count(*) FROM rag_multimodal_pending")
        assert not await db.fetchval("SELECT count(*) FROM rag_post_process_slots")
        assert models["questions"].achat.await_count >= 1


@pytest.mark.anyio
async def test_embedding_requests_share_one_limit_across_consumers():
    current = peak = 0

    async def embed(request):
        nonlocal current, peak
        current += 1
        peak = max(peak, current)
        await asyncio.sleep(0.01)
        current -= 1
        return httpx.Response(200, json={"output": {"embeddings": [{"index": 0, "embedding": [1.0] * 256}]}})

    settings = BailianSettings(embedding_dimensions=256, embedding_api_key="dummy")
    async with open_bailian_models(settings, transport=httpx.MockTransport(embed)) as models:
        writer = replace(container(Mock()), bailian=models)
        worker = cli.build_rag_worker(
            writer, options=WorkerOptions(concurrency={"default": 1, "postprocess": 1}, embedding_limit=2),
        )
        doc = worker.consumers["default"].__self__
        post = worker.consumers["postprocess"].func.__self__
        assert doc.models is post.models.embeddings
        await asyncio.gather(*(model.embed("text") for model in [doc.models, post.models.embeddings] * 4))
        assert peak == 2
        assert writer.bailian.embedder.limiter is None


@pytest.mark.anyio
async def test_live_offline_pdf_polling_without_trigger(tmp_path):
    sample = Path(__file__).resolve().parents[2] / "PaperTest/single_arXiv_1706_03762_Attention_Is_All_You_Need.pdf"
    if not sample.is_file():
        pytest.skip("requires the local Attention Is All You Need sample")
    pytest.importorskip("pymupdf")
    async with _database() as db:
        await install_chunk_schema(db)
        await db.execute("DROP TRIGGER shed_rag_task_ready ON rag_tasks")
        assert not await check_schema(db)
        kb = KnowledgeBase(id="lib", keyword_enabled=False, vector_enabled=False)
        await PostgresKnowledgeBaseRepository(db).save_knowledge_base(kb)
        writer = container(db)
        producer = writer.create_knowledge_service(storage_root=tmp_path)
        doc = await producer.import_document(
            kb.id, sample, overrides=KnowledgeProcessOverrides(summary_enabled=False, enable_multimodel=False),
        )
        await db.execute("UPDATE rag_tasks SET available_at=now()+interval '250 milliseconds'")
        worker = cli.build_rag_worker(
            writer, storage_root=tmp_path,
            options=WorkerOptions(concurrency={"default": 1, "postprocess": 1}, poll_seconds=0.1),
            pdf_parser=RagSettings.from_env({"PDF_PARSER_BACKEND": "pymupdf"}).pdf_parser,
        )
        stop = asyncio.Event()
        async with asyncio.timeout(60), asyncio.TaskGroup() as group:
            group.create_task(worker.run(stop))
            while await db.fetchval("SELECT parse_status FROM knowledges WHERE id=$1", doc.id) != "completed":
                await asyncio.sleep(0.1)
            stop.set()
        assert not (await read_status(db))["queues"]
        assert await db.fetchval("""SELECT count(*) FROM chunks WHERE knowledge_id=$1 AND content ILIKE '%attention%'
                                  AND source_locators IS NOT NULL""", doc.id)


@pytest.mark.anyio
async def test_cli_closes_chat_sdk_clients():
    client = cli.LLM(cli.Config(provider="openai", model="model", api_key="dummy"))
    await client.aclose()
    assert client._provider.client.is_closed()
    assert client._provider.async_client.is_closed()
