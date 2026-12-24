"""processChunks 的离线回归及可选 PostgreSQL / ES 8 联调。"""

import asyncio
import json
from dataclasses import replace
from unittest.mock import AsyncMock, Mock, call
from uuid import uuid4

import httpx
import pytest

from shed_agent.RAG import (
    ChunkingConfig, CompositeIndexEngine, DocumentProcessPayload, ElasticsearchRetrieveRepository,
    ElasticsearchStore, IndexInfo, KeywordsVectorHybridRetrieveEngineService, Knowledge, KnowledgeBase,
    KnowledgeProcessOverrides, KnowledgeService, LocalTaskQueue, ParsedChunk, ParsedImage, ParsedParentChunk,
    PostgresChunkRepository, PostgresKnowledgeRepository, PostgresSearchResultRepository, PostgresTaskQueue,
    ProcessChunksOptions, ReadResult, ResolvedDocument, RetrieveParams, RetrieverType, SourceLocator, SourceType, StoredChunk, StoredImage,
    enqueue_image_multimodal_tasks, enqueue_knowledge_post_process_task, install_chunk_schema, open_elasticsearch,
    resolve_process_config, sanitize_for_embedding, split_document,
)
from shed_agent.RAG.indexing.chunk_tasks import _release_unowned_slots
from shed_agent.RAG.ingest import SourceBlock
from shed_agent.RAG.retrieval.bailian import open_bailian_models
from shed_agent.RAG.retrieval.knowledgebase_search_fanout import VectorStoreUnavailableError
from shed_agent.RAG.settings import BailianSettings
from shed_agent.RAG.tests.live_elasticsearch import live_elasticsearch_settings
from shed_agent.RAG.tests.test_postgres_search_result_repository import _database


def paper(**kwargs):
    return Knowledge(id="doc", knowledge_base_id="kb", **kwargs)


def chunk_repo():
    return Mock(spec=["create_chunks", "delete_chunks_by_knowledge_id"], create_chunks=AsyncMock(),
                delete_chunks_by_knowledge_id=AsyncMock())


def model_service(dim=2):
    model = Mock()
    model.get_dimensions.return_value = dim
    model.batch_embed_with_pool = AsyncMock(side_effect=lambda _, texts: [[0.6, 0.8]] * len(texts))
    return Mock(get_embedding_model=AsyncMock(return_value=model))


def info(i):
    return IndexInfo(content=f"图{i}", source_id=str(i), source_type=SourceType.CHUNK, chunk_id=str(i),
                     knowledge_id="doc", knowledge_base_id="kb", knowledge_type="file", is_enabled=True)


def test_parent_id_order_sanitization_and_disabled_index():
    async def run():
        k = paper(summary_status="pending", error_message="old", enable_status="disabled")
        kb = KnowledgeBase(id="kb", vector_enabled=False, keyword_enabled=False)
        parents = [ParsedParentChunk(content="p\0", seq=3), ParsedParentChunk(content="q", seq=5)]
        image = ParsedImage(url="a\ud800", caption="b\0", original_url="\0c", ocr_text="d\0")
        parts = [ParsedChunk("second", seq=2, parent_index=-1), ParsedChunk(" \0 ", seq=1),
                 ParsedChunk("\ud800原文", "标题\0", seq=0, parent_index=1, images=[image])]
        models = model_service()
        queue = LocalTaskQueue()
        service = KnowledgeService(chunk_repo=chunk_repo(), models=models, task_queue=queue)
        rows = await service.process_chunks(kb, k, parts, ProcessChunksOptions(parent_chunks=parents))
        first, second, p, q = rows
        assert p.next_chunk_id == q.id and q.pre_chunk_id == p.id and p.content == "p"
        assert first.content == "原文" and first.context_header == "标题" and first.parent_chunk_id == q.id
        assert not first.next_chunk_id and not second.pre_chunk_id and not second.parent_chunk_id
        assert [c.chunk_id for c in parts] == [second.id, "", first.id]
        assert (image.url, image.caption, image.original_url, image.ocr_text) == ("a", "b", "c", "d")
        assert k.parse_status == "processing" and k.enable_status == "enabled" and k.summary_status == "none"
        assert k.storage_size == 0 and k.processed_at == k.updated_at and not k.error_message
        models.get_embedding_model.assert_not_awaited()
        assert queue.tasks.get_nowait().task_type == "knowledge:post_process"
        assert await service.process_chunks(kb, k, []) == []
        assert k.parse_status == "completed"
        assert await service.process_chunks(kb, k, parts) is None

    asyncio.run(run())


@pytest.mark.parametrize("loaded,attempt,expected", [(0, 0, 1), (2, 2, 2)])
def test_attempt_uses_one_snapshot_for_conversion_tracing_and_queue(tmp_path, loaded, attempt, expected):
    async def run():
        path = tmp_path / "input.md"
        path.write_text("原件", encoding="utf-8")
        k = paper(parse_attempt=loaded)
        kb = KnowledgeBase(id="kb", keyword_enabled=False, vector_enabled=False)
        task = DocumentProcessPayload(file_path=path, attempt=attempt)
        tracer = Mock()
        service = KnowledgeService(chunk_repo=chunk_repo(), tracer=tracer)
        rows = await service.process_document(task, kb, k)
        assert rows and rows[0].content == "原件" and k.file_path == ""
        assert k.parse_attempt == expected and task.attempt == attempt
        assert [(c.args[0], c.args[2]["attempt"]) for c in tracer.start_span.call_args_list] == [
            (name, expected) for name in ("docreader", "chunking", "embedding", "multimodal")
        ]
        assert json.loads(service.task_queue.tasks.get_nowait().payload)["attempt"] == expected
        k.file_path = "replaced.md"
        assert await service.process_document(task, kb, k) is None
        assert service.task_queue.tasks.empty()

    asyncio.run(run())


@pytest.mark.parametrize("entry_point", ["document", "chunks"])
@pytest.mark.parametrize("attempt", [0, -1])
def test_stale_task_cannot_use_generation_from_reloaded_knowledge(entry_point, attempt):
    async def run():
        database = Mock(
            fetchrow=AsyncMock(return_value={"id": "doc", "knowledge_base_id": "kb", "parse_attempt": 2}),
            fetchval=AsyncMock(return_value=True),
        )
        repo = PostgresKnowledgeRepository(database)
        chunks = chunk_repo()
        service = KnowledgeService(repo=repo, chunk_repo=chunks, task_queue=LocalTaskQueue())
        service.convert = AsyncMock(return_value=None)
        kb = KnowledgeBase(id="kb", vector_enabled=False, keyword_enabled=False)
        payload = DocumentProcessPayload(knowledge_id="doc", knowledge_base_id=kb.id, attempt=attempt)
        knowledge = await repo.get_knowledge_by_id(payload.knowledge_id)
        assert knowledge is not None and knowledge.parse_attempt == 2

        if entry_point == "document":
            work = service.process_document(payload, kb, knowledge)
        else:
            work = service.process_chunks(kb, knowledge, [ParsedChunk("stale")], payload=payload)
        if attempt < 0:
            with pytest.raises(ValueError, match="attempt must be non-negative"):
                await work
        else:
            assert await work is None
        database.fetchval.assert_not_awaited()
        service.convert.assert_not_awaited()
        chunks.delete_chunks_by_knowledge_id.assert_not_awaited()
        chunks.create_chunks.assert_not_awaited()
        assert service.task_queue.tasks.empty()

    asyncio.run(run())


def test_process_chunks_without_payload_keeps_loaded_generation():
    async def run():
        knowledge = paper(parse_attempt=2)
        kb = KnowledgeBase(id="kb", vector_enabled=False, keyword_enabled=False)
        service = KnowledgeService(chunk_repo=chunk_repo())
        assert await service.process_chunks(kb, knowledge, [ParsedChunk("current")])
        assert knowledge.parse_attempt == 2
        assert json.loads(service.task_queue.tasks.get_nowait().payload)["attempt"] == 2

    asyncio.run(run())


def test_crlf_keeps_prebound_image_coordinates_without_source_blocks():
    loc = SourceLocator(type="pdf", page=6, bbox=(0.1, 0.2, 0.3, 0.4))
    image = StoredImage(original_ref="x", serving_url="local://x", mime_type="image/png", source_locators=(loc,))
    document = ResolvedDocument("图\r\n![x](local://x)", (image,), None)
    parts, _, images = split_document(document, ChunkingConfig())
    assert images[0].source_locators == (loc,)
    assert all("\r" not in part.content for part in parts)


def test_composite_windowing_backoff_dedup_and_keyword_only(monkeypatch):
    async def run():
        model = model_service().get_embedding_model.return_value
        sleep = AsyncMock()
        monkeypatch.setattr(asyncio, "sleep", sleep)
        model.batch_embed_with_pool.side_effect = [OSError()] * 4 + [[[1, 0]] * 200, [[0, 1]]]
        repo = Mock(batch_save=AsyncMock())
        writer = KeywordsVectorHybridRetrieveEngineService(repo)
        engine = CompositeIndexEngine({RetrieverType.KEYWORDS: writer, RetrieverType.VECTOR: writer})
        await engine.batch_index(model, [info(i) for i in range(201)] + [replace(info(0), content="discard")])
        assert sleep.await_args_list == [call(0.2), call(0.4), call(0.8), call(1.6)]
        assert [len(c.args[0]) for c in repo.batch_save.await_args_list] == [40] * 5 + [1]
        assert repo.batch_save.await_args.args[1] == {"embedding": {"200": [0, 1]}}
        assert model.batch_embed_with_pool.await_args_list[0].args[1][0] == "图0"
        repo.batch_save.reset_mock()
        await writer.batch_index(model, [info(i) for i in range(51)], [RetrieverType.KEYWORDS])
        assert [len(c.args[0]) for c in repo.batch_save.await_args_list] == [10] * 5 + [1]
        assert all(c.args[1] == {} for c in repo.batch_save.await_args_list)
        assert model.batch_embed_with_pool.await_count == 6
        model.batch_embed_with_pool.side_effect = [[], [[1]]]
        for message in ("returned 0", "dimension"):
            with pytest.raises(ValueError, match=message):
                await writer.batch_index(model, [info(0)], [RetrieverType.VECTOR])

    assert sanitize_for_embedding("![x](data:image/png;base64,abc)") == "[image]"
    assert sanitize_for_embedding("汉" * 21000) == "汉" * 20000
    asyncio.run(run())


@pytest.mark.parametrize("shared,fail", [(False, False), (True, False), (True, True)])
def test_keyword_index_skips_model_and_still_writes_or_rolls_back(shared, fail):
    async def run():
        kb = KnowledgeBase(id="kb", vector_enabled=False, embedding_model_id="qwen3-vl-embedding")
        models = Mock(get_embedding_model=AsyncMock(side_effect=ValueError("no API key")))
        repo = Mock(batch_save=AsyncMock(side_effect=OSError("write failed") if fail else None),
                    estimate_storage_size=Mock(return_value=19), prepare_vector=AsyncMock(),
                    delete_by_knowledge_id_list=AsyncMock(), delete_by_chunk_id_list=AsyncMock())
        writer = KeywordsVectorHybridRetrieveEngineService(repo)
        engine = CompositeIndexEngine({RetrieverType.VECTOR: writer, RetrieverType.KEYWORDS: writer})
        svc = KnowledgeService(chunk_repo=chunk_repo(), models=models if shared else None, index_engine=writer,
                               resolve_index_engine=AsyncMock(return_value=engine) if shared else None)
        doc = paper()
        rows = await svc.process_chunks(kb, doc, [ParsedChunk("keyword evidence")], is_last_retry=True)
        models.get_embedding_model.assert_not_awaited()
        repo.prepare_vector.assert_not_awaited()
        repo.batch_save.assert_awaited_once()
        infos, params = repo.batch_save.await_args.args
        assert infos[0].content == "keyword evidence" and params == {}
        if fail:
            assert rows is None and doc.parse_status == "failed"
            repo.delete_by_chunk_id_list.assert_awaited_once_with([infos[0].chunk_id], 0, doc.type)
        else:
            # 正文已落库，后处理阶段才会将 processing 更新为 completed。
            assert rows and doc.parse_status == "processing" and doc.storage_size == 19
            repo.delete_by_chunk_id_list.assert_not_awaited()

    asyncio.run(run())


@pytest.mark.parametrize("atomic", [False, True])
@pytest.mark.parametrize("case", ["missing_key", "late_window", "title_and_header"])
def test_bailian_preflight_preserves_old_chunks_and_indexes(monkeypatch, case, atomic):
    async def run():
        repo, tracer = chunk_repo(), Mock()
        if atomic:
            repo = Mock(replace_chunks_if_current=AsyncMock(return_value=True), delete_chunks=AsyncMock())
        store = Mock(prepare_vector=AsyncMock(), estimate_storage_size=Mock(return_value=12),
                     delete_by_knowledge_id_list=AsyncMock(), delete_by_chunk_id_list=AsyncMock(), batch_save=AsyncMock())
        cfg = BailianSettings(embedding_api_key="" if case == "missing_key" else "test-key")
        kb = KnowledgeBase(id="kb", embedding_model_id=cfg.embedding_model)
        doc = paper(title="Title", parse_attempt=2)
        parts = [ParsedChunk("normal", seq=0)]
        if case == "late_window":
            parts = [ParsedChunk("short", seq=i) for i in range(200)] + [ParsedChunk("汉" * 11000, seq=200)]
        if case == "title_and_header":
            parts = [ParsedChunk("汉" * 10664, context_header="第一节")]
        sleep, http = AsyncMock(), Mock()
        monkeypatch.setattr(asyncio, "sleep", sleep)
        async with open_bailian_models(cfg, transport=httpx.MockTransport(http)) as models:
            service = KnowledgeService(chunk_repo=repo, models=models.embedder, tracer=tracer,
                                       index_engine=KeywordsVectorHybridRetrieveEngineService(store))
            assert await service.process_chunks(kb, doc, parts, is_last_retry=False) is None
        assert doc.parse_status == "failed"
        assert ("EMBEDDING_API_KEY" if case == "missing_key" else "32000") in doc.error_message
        output, error = tracer.start_span.return_value.finish.call_args.args
        assert isinstance(error, ValueError) and output["retryable"] is False
        assert repo.mock_calls == [] and store.mock_calls == []
        http.assert_not_called()
        sleep.assert_not_awaited()
        assert service.task_queue.tasks.empty()

    asyncio.run(run())


def test_bailian_keyword_reindex_and_input_sanitization(monkeypatch):
    async def run():
        store = Mock(prepare_vector=AsyncMock(), estimate_storage_size=Mock(return_value=12),
                     delete_by_knowledge_id_list=AsyncMock(), batch_save=AsyncMock())
        writer = KeywordsVectorHybridRetrieveEngineService(store)
        http, sleep = Mock(), AsyncMock()
        monkeypatch.setattr(asyncio, "sleep", sleep)
        cfg = BailianSettings(embedding_dimensions=256)
        kb = KnowledgeBase(id="kb", embedding_model_id=cfg.embedding_model)
        async with open_bailian_models(cfg, transport=httpx.MockTransport(http)) as models:
            svc = KnowledgeService(chunk_repo=chunk_repo(), models=models.embedder, index_engine=writer)
            assert await svc.process_chunks(replace(kb, vector_enabled=False), paper(), [ParsedChunk("汉" * 11000)])
            store.delete_by_knowledge_id_list.assert_awaited_once()
            assert store.batch_save.await_args.args[1] == {}
            with pytest.raises(ValueError, match="EMBEDDING_API_KEY"):
                await writer.batch_index(models.embedder, [info(1)], [RetrieverType.VECTOR])
        sleep.assert_not_awaited()
        http.assert_not_called()

        http.return_value = httpx.Response(200, json={"output": {"embeddings": [{"index": 0, "embedding": [1] * 256}]}})
        async with open_bailian_models(replace(cfg, embedding_api_key="test-key"), transport=httpx.MockTransport(http)) as models:
            svc = KnowledgeService(chunk_repo=chunk_repo(), models=models.embedder, index_engine=writer)
            content = "![图](data:image/png;base64," + "a" * 33000 + ")正文"
            assert await svc.process_chunks(kb, paper(title="Title"), [ParsedChunk(content)])
        http.assert_called_once()
        assert json.loads(http.call_args.args[0].content)["input"]["contents"] == [{"text": "Title\n[image]正文"}]

    asyncio.run(run())


def test_storage_resolution_precedes_cleanup_and_attempt_guards():
    async def run():
        repo = chunk_repo()
        kb = KnowledgeBase(id="kb", vector_store_id="bound")
        k = paper(parse_attempt=4)
        tracer = Mock()
        svc = KnowledgeService(chunk_repo=repo, models=model_service(), tracer=tracer,
                               resolve_index_engine=AsyncMock(side_effect=VectorStoreUnavailableError()))
        assert await svc.process_chunks(kb, k, [], payload=DocumentProcessPayload(attempt=3)) is None
        svc.models.get_embedding_model.assert_not_awaited()
        with pytest.raises(VectorStoreUnavailableError):
            await svc.process_chunks(kb, k, [])
        assert k.parse_status == "processing"
        svc.models.get_embedding_model.side_effect = ValueError("missing")
        assert await svc.process_chunks(kb, k, []) is None
        assert k.parse_status == "failed" and "failed to get embedding model" in k.error_message
        output, cause = tracer.start_span.return_value.finish.call_args.args
        assert output["error_message"] == k.error_message == "failed to get embedding model: missing"
        assert cause is svc.models.get_embedding_model.side_effect
        repo.delete_chunks_by_knowledge_id.assert_not_awaited()
        with pytest.raises(ValueError, match="unsupported"):
            await svc.process_chunks(kb, paper(file_type="mp4"), [])

    asyncio.run(run())


@pytest.mark.parametrize("kind", ["connect", "503", "timeout", "dimension"])
@pytest.mark.parametrize("last", [False, True])
def test_mapping_preflight_retry_and_failure_span(kind, last):
    async def run():
        def respond(req):
            assert req.method == "PUT" and req.url.path == "/test/_mapping"
            if kind == "connect":
                raise httpx.ConnectError("connection refused", request=req)
            if kind == "timeout":
                raise httpx.ReadTimeout("mapping timeout", request=req)
            return httpx.Response(503)

        async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(respond)) as client:
            props = {"embedding": {"type": "dense_vector", "dims": 99}} if kind == "dimension" else {}
            writer = KeywordsVectorHybridRetrieveEngineService(
                ElasticsearchRetrieveRepository(ElasticsearchStore(client, "test"), properties=props),
            )
            repo, k, tracer = chunk_repo(), paper(), Mock()
            svc = KnowledgeService(chunk_repo=repo, models=model_service(), index_engine=writer, tracer=tracer)
            coro = svc.process_chunks(KnowledgeBase(id="kb"), k, [ParsedChunk("x")], is_last_retry=last)
            retry = not last and kind != "dimension"
            if retry:
                with pytest.raises(httpx.HTTPError) as raised:
                    await coro
                assert k.parse_status == "processing" and not k.error_message
            else:
                assert await coro is None and k.parse_status == "failed"
            output, cause = tracer.start_span.return_value.finish.call_args.args
            assert cause and str(cause) in output["error_message"]
            assert output["error_code"] == "VECTORSTORE_WRITE_FAILED" and output["retryable"] == retry
            if retry:
                assert raised.value is cause
            else:
                assert k.error_message == output["error_message"]
            repo.delete_chunks_by_knowledge_id.assert_not_awaited()
            repo.create_chunks.assert_not_awaited()
            assert svc.task_queue.tasks.empty()

    asyncio.run(run())


def test_flat_order_and_extra_route_share_the_same_windows():
    async def run():
        def writer():
            return Mock(spec=["batch_index", "estimate_storage_size", "delete_by_knowledge_id_list"],
                        batch_index=AsyncMock(), estimate_storage_size=Mock(return_value=11),
                        delete_by_knowledge_id_list=AsyncMock())

        main, extra = writer(), writer()
        engine = CompositeIndexEngine({RetrieverType.KEYWORDS: main, RetrieverType.VECTOR: main, "extra": extra})
        service = KnowledgeService(chunk_repo=chunk_repo(), models=model_service(),
                                   resolve_index_engine=AsyncMock(return_value=engine))
        k = paper()
        parts = [ParsedChunk(str(i), seq=i) for i in reversed(range(201))]
        rows = await service.process_chunks(KnowledgeBase(id="kb"), k, parts)
        assert [c.chunk_index for c in rows] == list(range(201))
        assert rows[1].pre_chunk_id == rows[0].id and rows[1].next_chunk_id == rows[2].id
        assert not rows[0].pre_chunk_id and not rows[-1].next_chunk_id
        assert k.storage_size == 44
        for route in (main, extra):
            assert [len(c.args[1]) for c in route.batch_index.await_args_list] == [200, 1]
            assert route.delete_by_knowledge_id_list.await_count == 1
        assert extra.batch_index.await_args.args[2] == ["extra"]
        assert main.batch_index.await_args.args[1] == extra.batch_index.await_args.args[1]

    asyncio.run(run())


def test_worker_interruption_and_chunk_insert_failure():
    async def run():
        k, repo, models = paper(), chunk_repo(), model_service()
        models.get_embedding_model.side_effect = asyncio.CancelledError()
        service = KnowledgeService(chunk_repo=repo, models=models)
        with pytest.raises(asyncio.CancelledError):
            await service.process_chunks(KnowledgeBase(id="kb"), k, [ParsedChunk("paper")])
        assert k.parse_status == "processing"
        repo.delete_chunks_by_knowledge_id.assert_not_awaited()
        repo.create_chunks.side_effect = OSError("database insert")
        kb = KnowledgeBase(id="kb", vector_enabled=False, keyword_enabled=False)
        assert await service.process_chunks(kb, k, [ParsedChunk("paper")]) is None
        assert k.parse_status == "failed" and k.error_message == "database insert"
        assert service.task_queue.tasks.empty()

    asyncio.run(run())


@pytest.mark.parametrize("outcome", ["retry", "failed", "deleting", "cancelled", "replaced", "newer"])
def test_rollback_and_aborted_windows(outcome):
    async def run():
        k = paper(parse_attempt=1)
        repo, writer = chunk_repo(), Mock(spec=["batch_index", "estimate_storage_size", "delete_by_knowledge_id_list"])
        writer.estimate_storage_size.return_value = 50
        writer.delete_by_knowledge_id_list = AsyncMock()

        async def index(*args):
            if outcome in ("retry", "failed"):
                raise RuntimeError("429")
            if outcome == "replaced":
                k.file_path = "new.pdf"
            elif outcome == "newer":
                k.parse_attempt += 1
            else:
                k.parse_status = outcome

        writer.batch_index = AsyncMock(side_effect=index)
        svc = KnowledgeService(chunk_repo=repo, models=model_service(), index_engine=writer)
        coro = svc.process_chunks(KnowledgeBase(id="kb"), k, [ParsedChunk("x") for _ in range(201)],
                                  is_last_retry=outcome != "retry")
        if outcome == "retry":
            with pytest.raises(RuntimeError, match="429"):
                await coro
        else:
            assert await coro is None
        assert writer.batch_index.await_count == 1
        assert k.parse_status == (outcome if outcome in ("failed", "cancelled", "deleting") else "processing")
        count = 2 if outcome in ("retry", "failed", "deleting") else 1
        assert repo.delete_chunks_by_knowledge_id.await_count == writer.delete_by_knowledge_id_list.await_count == count
        assert svc.task_queue.tasks.empty()

    asyncio.run(run())


@pytest.mark.parametrize("superseded", [False, True])
def test_cancel_second_window_and_protect_newer_attempt(superseded):
    async def run():
        repo, k, blocked = chunk_repo(), paper(), asyncio.Event()
        writer = Mock(spec=["batch_index", "estimate_storage_size", "delete_by_knowledge_id_list"])
        writer.delete_by_knowledge_id_list = AsyncMock()
        writer.estimate_storage_size.return_value = 1

        async def index(_, infos, channels):
            if len(infos) == 1:
                blocked.set()
                await asyncio.Event().wait()

        writer.batch_index = AsyncMock(side_effect=index)
        svc = KnowledgeService(chunk_repo=repo, models=model_service(), index_engine=writer)
        task = asyncio.create_task(svc.process_chunks(KnowledgeBase(id="kb"), k, [ParsedChunk("x") for _ in range(201)]))
        await asyncio.wait_for(blocked.wait(), 2)
        if superseded:
            k.parse_attempt += 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        count = 1 if superseded else 2
        assert repo.delete_chunks_by_knowledge_id.await_count == writer.delete_by_knowledge_id_list.await_count == count
        assert k.parse_status == "processing" and not k.error_message
        assert svc.task_queue.tasks.empty()

    asyncio.run(run())


def test_repeated_index_cancellation_waits_for_deleting_cleanup():
    async def run():
        chunks, knowledge = chunk_repo(), paper()
        indexing, cleaning, finish_cleanup = asyncio.Event(), asyncio.Event(), asyncio.Event()
        writer = Mock(
            spec=["batch_index", "estimate_storage_size", "delete_by_knowledge_id_list"],
            batch_index=AsyncMock(), estimate_storage_size=Mock(return_value=1),
            delete_by_knowledge_id_list=AsyncMock(),
        )

        async def block_index(*args):
            indexing.set()
            await asyncio.Event().wait()

        async def block_cleanup(*args):
            cleaning.set()
            await finish_cleanup.wait()

        writer.batch_index.side_effect = block_index
        service = KnowledgeService(chunk_repo=chunks, models=model_service(), index_engine=writer)
        task = asyncio.create_task(service.process_chunks(KnowledgeBase(id="kb"), knowledge, [ParsedChunk("text")]))
        try:
            await asyncio.wait_for(indexing.wait(), 2)
            knowledge.parse_status = "deleting"
            chunks.delete_chunks_by_knowledge_id.side_effect = block_cleanup
            task.cancel("index interrupted")
            await asyncio.wait_for(cleaning.wait(), 2)
            task.cancel("worker still stopping")
            await asyncio.sleep(0)
            assert not task.done()
        finally:
            finish_cleanup.set()
        done, _ = await asyncio.wait({task}, timeout=2)
        assert task in done
        with pytest.raises(asyncio.CancelledError, match="index interrupted"):
            await task
        assert chunks.delete_chunks_by_knowledge_id.await_count == 2
        assert writer.delete_by_knowledge_id_list.await_count == 2
        assert service.task_queue.tasks.empty()

    asyncio.run(run())


@pytest.mark.parametrize("phase", ["verify", "cleanup"])
def test_index_cancellation_bounds_the_entire_rollback(phase, monkeypatch, caplog):
    async def run():
        chunks, knowledge = chunk_repo(), paper(parse_attempt=1)
        indexing, stuck = asyncio.Event(), asyncio.Event()
        finalized, release = asyncio.Event(), asyncio.Event()
        database = Mock(
            fetchrow=AsyncMock(return_value={"id": "doc", "knowledge_base_id": "kb", "parse_attempt": 1}),
            fetchval=AsyncMock(return_value=True),
        )
        writer = Mock(spec=["batch_index", "estimate_storage_size", "delete_by_knowledge_id_list"],
                      estimate_storage_size=Mock(return_value=1), delete_by_knowledge_id_list=AsyncMock())

        async def block_index(*args):
            indexing.set()
            await asyncio.Event().wait()

        async def hang(*args):
            stuck.set()
            try:
                await release.wait()
            finally:
                finalized.set()

        monkeypatch.setattr("shed_agent.RAG.indexing.knowledge_process._INDEX_ROLLBACK_TIMEOUT", 0.1)
        writer.batch_index = AsyncMock(side_effect=block_index)
        service = KnowledgeService(repo=PostgresKnowledgeRepository(database), chunk_repo=chunks,
                                   task_queue=LocalTaskQueue(), models=model_service(), index_engine=writer)
        task = asyncio.create_task(service.process_chunks(KnowledgeBase(id="kb"), knowledge, [ParsedChunk("text")]))
        try:
            await asyncio.wait_for(indexing.wait(), 2)
            if phase == "verify":
                database.fetchrow.side_effect = hang
            else:
                chunks.delete_chunks_by_knowledge_id.side_effect = hang
            task.cancel("index interrupted")
            await asyncio.wait_for(stuck.wait(), 2)
            done, _ = await asyncio.wait({task}, timeout=2)
            assert task in done
            with pytest.raises(asyncio.CancelledError, match="index interrupted"):
                await task
            assert finalized.is_set()
        finally:
            release.set()
            await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), 2)
        assert "Timed out rolling back interrupted indexing for doc" in caplog.text
        assert service.task_queue.tasks.empty()

    asyncio.run(run())


@pytest.mark.parametrize("sent", [0, 1])
def test_cancel_image_fanout_releases_only_unowned_slots(sent):
    async def run():
        queue, blocked = LocalTaskQueue(), asyncio.Event()
        original = queue.enqueue

        async def enqueue(task):
            if task.queue == "multimodal" and queue.tasks.qsize() == sent:
                blocked.set()
                await asyncio.Event().wait()
            await original(task)

        queue.enqueue = enqueue
        image = StoredImage(original_ref="a", serving_url="local://a", mime_type="image/png")
        task = asyncio.create_task(enqueue_image_multimodal_tasks(
            queue, paper(), KnowledgeBase(id="kb"), [image] * 3, [], {},
        ))
        await asyncio.wait_for(blocked.wait(), 2)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert queue.tasks.qsize() == sent
        if sent:
            assert queue.tasks.get_nowait().queue == "multimodal" and queue.pending["doc"][1] == sent
        else:
            assert not queue.pending

    asyncio.run(run())


@pytest.mark.parametrize("phase", ["discard", "enqueue", "postprocess", "timeout"])
def test_repeated_fanout_cancellation_drains_cleanup(phase, monkeypatch, caplog):
    async def run():
        blocked, cleaning, finish, cleaned = (asyncio.Event() for _ in range(4))
        queue = LocalTaskQueue()

        async def enqueue(task):
            data = json.loads(task.payload)
            if phase != "discard" and data.get("image_index", 0) == 0:
                await queue.release("doc", data["counter_batch"], 1)
                return
            if phase == "postprocess":
                raise OSError("image enqueue failed")
            blocked.set()
            await asyncio.Event().wait()

        async def cleanup(*args, **kwargs):
            cleaning.set()
            try:
                await finish.wait()
                raise OSError("queue closed")
            finally:
                cleaned.set()

        queue.enqueue = enqueue
        queue.discard = AsyncMock(side_effect=cleanup)
        post = AsyncMock(side_effect=cleanup)
        monkeypatch.setattr("shed_agent.RAG.indexing.chunk_tasks.enqueue_post_process_payload", post)
        if phase == "timeout":
            monkeypatch.setattr("shed_agent.RAG.indexing.chunk_tasks.IMAGE_FANOUT_CLEANUP_TIMEOUT", 0.05)
        image = StoredImage(original_ref="a", serving_url="local://a", mime_type="image/png")
        task = asyncio.create_task(enqueue_image_multimodal_tasks(
            queue, paper(), KnowledgeBase(id="kb"), [image] * 2, [], {},
        ))
        if phase != "postprocess":
            await asyncio.wait_for(blocked.wait(), 2)
            task.cancel("original")
        await asyncio.wait_for(cleaning.wait(), 2)
        if phase == "postprocess":
            task.cancel("original")
            await asyncio.sleep(0)
        task.cancel("again")
        await asyncio.sleep(0)
        if phase != "timeout":
            finish.set()
        with pytest.raises(asyncio.CancelledError) as exc:
            await asyncio.wait_for(task, 2)
        assert exc.value.args == ("original",)
        assert cleaned.is_set()
        assert post.await_count == (phase != "discard")
        assert queue.discard.await_count == (phase == "discard")
        assert ("TimeoutError" if phase == "timeout" else "queue closed") in caplog.text

    asyncio.run(run())


def test_image_sources_prioritize_per_image_data_and_skip_document_placeholder():
    async def run():
        queue = LocalTaskQueue()
        images = [StoredImage(original_ref=str(i), serving_url=f"local://{i}", mime_type="image/png",
                              image_source_type=kind) for i, kind in enumerate(("document", "mineru_figure", "inline"))]
        await enqueue_image_multimodal_tasks(
            queue, paper(), KnowledgeBase(id="kb"), images, [],
            {"image_source_type": "scanned_pdf", "image_source_types": '{"2":"page"}'},
        )
        assert [json.loads(queue.tasks.get_nowait().payload)["image_source_type"] for _ in images] == [
            "scanned_pdf", "mineru_figure", "page",
        ]

    asyncio.run(run())


def test_slot_timeout_and_discard_are_best_effort_but_post_failure_propagates(monkeypatch, caplog):
    async def run():
        queue, k, payload = LocalTaskQueue(), paper(), DocumentProcessPayload(attempt=1)
        original_timeout = asyncio.timeout
        monkeypatch.setattr(asyncio, "timeout", lambda seconds: original_timeout(0.01))

        async def blocked_release(*args):
            await asyncio.Event().wait()

        queue.release = blocked_release
        await _release_unowned_slots(queue, k, payload, "batch", 3, 2)
        assert "Could not release unused image slots" in caplog.text and queue.tasks.empty()

        async def slow_enqueue(task):
            await asyncio.sleep(0.03)
            queue.tasks.put_nowait(task)

        queue.release = AsyncMock(return_value=0)
        queue.enqueue = slow_enqueue
        queue.discard = AsyncMock(side_effect=OSError("discard failed"))
        await _release_unowned_slots(queue, k, payload, "batch", 3, 2)
        assert queue.tasks.get_nowait().queue == "postprocess"
        queue.discard.assert_awaited_once_with("doc", "batch")
        queue.enqueue = AsyncMock(side_effect=OSError("post failed"))
        monkeypatch.setattr(asyncio, "sleep", AsyncMock())
        with pytest.raises(RuntimeError, match="post failed"):
            await _release_unowned_slots(queue, k, payload, "batch", 3, 2)
        assert queue.discard.await_count == 1

    asyncio.run(run())


def test_image_task_snapshot_unique_owner_and_release(monkeypatch):
    async def run():
        monkeypatch.setenv("WEKNORA_LANGUAGE", "en-US")
        queue = LocalTaskQueue()
        images = [StoredImage(original_ref=str(i), serving_url=f"local://{i}", mime_type="image/png",
                              source_locators=(SourceLocator(type="pdf", page=2),)) for i in range(3)]
        chunks = [ParsedChunk("![x](local://0) ![a](local://1)", chunk_id="a"),
                  ParsedChunk("![b](local://1) local://2", chunk_id="b")]
        k = paper()
        k.set_process_overrides(KnowledgeProcessOverrides(image_pipeline_id="smartocr", image_vector_enabled=True))
        accepted = []

        async def enqueue(task):
            assert queue.pending["doc"][1] == 3
            if len(accepted) == 2:
                raise OSError("full")
            accepted.append(task)

        queue.enqueue = enqueue
        await enqueue_image_multimodal_tasks(
            queue, k, KnowledgeBase(id="kb"), images, chunks, {"image_source_types": '{"0":"page"}'},
            DocumentProcessPayload(attempt=7, lf_trace_id="trace"),
        )
        a, b = [json.loads(t.payload) for t in accepted]
        assert queue.pending["doc"] == (a["counter_batch"], 2)
        assert a["chunk_id"] == "a" and not b["chunk_id"] and b["image_index"] == 1
        assert a["image_pipeline"] == "smartocr" and a["image_attrs_enabled"] and a["image_vector_enabled"]
        assert a["attempt"] == 7 and a["language"] == "en-US" and a["lf_trace_id"] == "trace"
        assert a["image_source_type"] == "page" and a["source_locators"] == [{"type": "pdf", "page": 2}]
        assert a["image_actions"]["ocr"]["on"][0] == {"prop": "contain.text", "is": "block"}
        assert await queue.release("doc", "stale", 1) is None
        assert (accepted[0].queue, accepted[0].timeout_seconds, accepted[0].max_retry) == ("multimodal", 1800, 3)
        queue.enqueue = AsyncMock(side_effect=[OSError(), None])
        await enqueue_image_multimodal_tasks(queue, k, KnowledgeBase(id="kb"), images[:1], chunks, {})
        assert "doc" not in queue.pending
        assert queue.enqueue.await_args.args[0].queue == "postprocess"
        monkeypatch.setattr(asyncio, "sleep", AsyncMock())
        queue.enqueue = AsyncMock(side_effect=OSError())
        with pytest.raises(RuntimeError, match="after 3 attempts"):
            await enqueue_knowledge_post_process_task(queue, k)
        assert asyncio.sleep.await_args_list == [call(0.5), call(1.0)]
        with pytest.raises(RuntimeError, match="after 3 attempts"):
            await enqueue_image_multimodal_tasks(queue, k, KnowledgeBase(id="kb"), images[:1], chunks, {})

    asyncio.run(run())


def test_elasticsearch_source_id_checked_before_single_or_bulk_requests():
    async def run():
        requests = []

        def respond(req):
            requests.append(req)
            return httpx.Response(200, json={})

        async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(respond)) as client:
            repo = ElasticsearchRetrieveRepository(ElasticsearchStore(client, "test"))
            for source_id in ("", ".", "..", "a" * 513, "界" * 171):
                params = {"embedding": {"0": [1, 0], source_id: [1, 0]}}
                with pytest.raises(ValueError, match="source_id"):
                    await repo.save(info(source_id), params)
                with pytest.raises(ValueError, match="source_id"):
                    await repo.batch_save([info(0), info(source_id)], params)
            assert not requests
            with pytest.raises(ValueError, match="dimension"):
                await repo.batch_save([info(0), info(1)], {"embedding": {"0": [1, 0], "1": [1]}})
            assert not requests
            for source_id in ("a" * 512, "界" * 170 + "ab"):
                params = {"embedding": {source_id: [1, 0]}}
                await repo.save(info(source_id), params)
                await repo.batch_save([info(source_id)], params)
                assert requests[-2].url.path == f"/test/_doc/{source_id}"
                assert json.loads(requests[-1].content.splitlines()[0])["index"]["_id"] == source_id

    asyncio.run(run())


def test_elasticsearch_bulk_and_partial_failure():
    async def run():
        def respond(req):
            if req.url.path.endswith("_mapping"):
                assert json.loads(req.content)["properties"]["embedding"]["dims"] == 2
            if "/_doc/" in req.url.path:
                assert req.method == "PUT" and req.url.path == "/test/_doc/0"
            if req.url.path.endswith("_bulk"):
                action, doc = map(json.loads, req.content.splitlines())
                assert action == {"index": {"_index": "test", "_id": "0"}}
                assert doc["embedding"] == [1, 0] and doc["is_enabled"] is False
                assert req.content.endswith(b"\n")
                return httpx.Response(200, json={"errors": True, "items": [
                    {"index": {"status": 400, "error": {"type": "mapping_error", "reason": "private text"}}}
                ]})
            if req.url.path.endswith("_delete_by_query"):
                assert json.loads(req.content)["query"]["terms"] == {"knowledge_id.keyword": ["doc"]}
            return httpx.Response(200, json={})

        async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(respond)) as client:
            repo = ElasticsearchRetrieveRepository(ElasticsearchStore(client, "test"))
            params = {"embedding": {"0": [1, 0]}, "chunk_enabled": {"0": False}}
            assert repo.estimate_storage_size([info(0)], params) == 268
            with pytest.raises(ValueError, match="empty embedding"):
                await repo.save(info(0))
            await repo.save(info(0), params)
            with pytest.raises(ValueError, match="source_id"):
                await repo.batch_save([replace(info(0), source_id="")])
            with pytest.raises(RuntimeError, match="mapping_error") as exc:
                await repo.batch_save([info(0)], params)
            assert "private text" not in str(exc.value)
            await repo.delete_by_knowledge_id_list(["doc"], 2, "file")

    asyncio.run(run())


def test_pg_document_roundtrip_and_reparse(tmp_path):
    async def run():
        async with _database(bootstrap=False) as db:
            await install_chunk_schema(db)
            await install_chunk_schema(db)
            repo = PostgresKnowledgeRepository(db)
            path = tmp_path / "paper.md"
            path.write_bytes(("研究问题\r\n\r\n" + "多模态检索实验。" * 80).encode())
            k = paper(file_path=path, file_hash="hash", parse_status="pending")
            await repo.create_knowledge(k)
            svc = KnowledgeService(repo=repo)
            assert isinstance(svc.task_queue, PostgresTaskQueue)
            kb = KnowledgeBase(id="kb", vector_enabled=False, keyword_enabled=False,
                               chunking_config=ChunkingConfig(enable_parent_child=True, child_chunk_size=80))
            payload = DocumentProcessPayload.from_knowledge(k, resolve_process_config(kb), attempt=2)
            rows = await svc.process_document(payload, kb, k)
            assert rows and any(c.chunk_type == "parent_text" for c in rows), k.error_message
            actual = await PostgresSearchResultRepository(db).list_chunks_by_ids([c.id for c in rows])
            assert len(actual) == len(rows) and any(c.source.source_locators for c in actual)
            stored = await repo.get_knowledge_by_id(k.id)
            assert stored.parse_status == "processing" and stored.processed_at == k.processed_at
            assert stored.summary_status == "none" and stored.parse_attempt == 2
            assert not await repo.mark_failed_if_current(replace(k, parse_attempt=1), "stale", k.updated_at)
            assert not await repo.finalize_if_current(replace(k, file_hash="replaced"))
            # Worker 重载第二轮记录后，零代次载荷仍不得认领它。
            assert await svc.process_document(replace(payload, attempt=0), kb, stored) is None
            # 仓储守卫也必须拒绝仍持有零代次快照的调用方。
            stale = replace(k, parse_attempt=0)
            assert await svc.process_document(replace(payload, attempt=0), kb, stale) is None
            assert not await repo.is_current(stale)
            assert not await repo.mark_processing_if_current(stale, k.updated_at)
            assert not await repo.mark_failed_if_current(stale, "stale", k.updated_at)
            assert not await repo.finalize_if_current(stale)
            assert not await repo.chunks.replace_chunks_if_current(stale, [])
            assert (await repo.get_knowledge_by_id(k.id)).parse_attempt == 2
            assert await db.fetchval("SELECT count(*) FROM rag_tasks") == 1
            assert await db.fetchval("SELECT task_type FROM rag_tasks") == "knowledge:post_process"
            previous = [c.id for c in rows]
            with pytest.raises(Exception, match="duplicate key"):
                await repo.chunks.replace_chunks_if_current(k, [replace(rows[0], id=rows[1].id)])
            assert len(await PostgresSearchResultRepository(db).list_chunks_by_ids(previous)) == len(rows)
            assert await svc.process_document(payload, kb, k)
            assert await db.fetchval("SELECT count(*) FROM chunks WHERE id=ANY($1::varchar[])", previous) == 0

            chunks = PostgresChunkRepository(db)
            batch = [StoredChunk(knowledge_id="other", knowledge_base_id="kb", content="a\0", is_enabled=False,
                                 chunk_index=i, start_at=0, end_at=1) for i in range(500)]
            with pytest.raises(Exception, match="duplicate key"):
                await chunks.create_chunks(batch + [batch[0]])
            assert await db.fetchval("SELECT count(*) FROM chunks WHERE knowledge_id='other'") == 0
            await chunks.create_chunks(batch[:1])
            assert await db.fetchval("SELECT content FROM chunks WHERE NOT is_enabled") == "a"

            await db.execute("UPDATE knowledges SET parse_status='cancelled'")
            assert await svc.process_document(payload, kb, k) is None
            assert await db.fetchval("SELECT count(*) FROM rag_tasks") == 2

    asyncio.run(run())


def test_pg_pdf_image_enqueue(tmp_path):
    async def run():
        async with _database() as db:
            old_batch = str(uuid4())
            await db.execute("""
                CREATE TABLE rag_multimodal_pending (
                    knowledge_id varchar(36) PRIMARY KEY, counter_batch uuid NOT NULL,
                    pending integer NOT NULL, expires_at timestamptz NOT NULL
                )
            """)
            await db.execute("""
                INSERT INTO rag_multimodal_pending VALUES ('old', $1, 3, CURRENT_TIMESTAMP + interval '1 hour')
            """, old_batch)
            await install_chunk_schema(db)
            queue = PostgresTaskQueue(db)
            assert await queue.release("old", old_batch, 1) == 2
            await queue.discard("old", old_batch)
            await queue.seed("other", "string-batch", 1)
            assert await queue.release("other", "string-batch", 1) == 0
            await queue.discard("other", "string-batch")
            path = tmp_path / "a.pdf"
            path.write_bytes(b"%PDF-test")
            md = "第一张图 ![a](local://images/one.png)"
            from shed_agent.RAG import ImageRef
            result = ReadResult(
                markdown_content=md,
                source_blocks=(SourceBlock(start=0, end=len(md), locator=SourceLocator(type="pdf", page=3)),),
                image_refs=(ImageRef(filename="one.png", original_ref="one.png", storage_key="local://images/one.png",
                                     mime_type="image/png"),),
            )
            repo = PostgresKnowledgeRepository(db)
            k = paper(file_type="pdf", file_hash="hash")
            await repo.create_knowledge(k)
            kb = KnowledgeBase(id="kb", vector_enabled=False, keyword_enabled=False)
            svc = KnowledgeService(repo=repo, document_reader=Mock(read=AsyncMock(return_value=result)))
            task = DocumentProcessPayload(file_path=path, file_type="pdf", enable_multimodel=True)
            rows = await svc.process_document(task, kb, k)
            assert rows, k.error_message
            data = json.loads(await db.fetchval("SELECT payload FROM rag_tasks WHERE queue='multimodal'"))
            assert data["image_pipeline"] == "smartocr" and data["image_attrs_enabled"]
            assert data["attempt"] == k.parse_attempt == (await repo.get_knowledge_by_id(k.id)).parse_attempt == 1
            assert data["chunk_id"] == rows[0].id and data["source_locators"][0]["page"] == 3
            assert data["source_locators"][0]["source_hash"] == rows[0].source_locators[0].source_hash == k.file_hash
            assert data["image_vector_enabled"] is False
            await queue.discard(k.id, "stale")
            assert await queue.release(k.id, "stale", 1) is None
            assert await queue.release(k.id, str(uuid4()), 1) is None
            assert await queue.release(k.id, data["counter_batch"], 1) == 0
            await queue.discard(k.id, data["counter_batch"])
            assert not await db.fetchval("SELECT count(*) FROM rag_multimodal_pending")

    asyncio.run(run())


def test_live_dual_store():
    async def run():
        settings = live_elasticsearch_settings()
        async with _database() as db, open_elasticsearch(settings) as store:
            await install_chunk_schema(db)
            es = await ElasticsearchRetrieveRepository.open(store, number_of_replicas=0)
            repo = PostgresKnowledgeRepository(db)
            queue = PostgresTaskQueue(db)
            kb, k = KnowledgeBase(id="kb", embedding_model_id="model"), paper(title=" Study ")
            await repo.create_knowledge(k)
            svc = KnowledgeService(repo=repo, task_queue=queue, models=model_service(),
                                   index_engine=KeywordsVectorHybridRetrieveEngineService(es))
            try:
                for attempt in (1, 2):
                    rows = await svc.process_chunks(
                        kb, k, [ParsedChunk(" light scattering ", "Optics", end=18, parent_index=0)],
                        ProcessChunksOptions(parent_chunks=[ParsedParentChunk(content="context")]),
                        payload=DocumentProcessPayload(attempt=attempt),
                    )
                    assert rows, k.error_message
                    (await store.client.post(f"{store.index}/_refresh")).raise_for_status()
                    for kind in (RetrieverType.VECTOR, RetrieverType.KEYWORDS):
                        result, = await es.retrieve(RetrieveParams(retriever_type=kind, query="light",
                                                    knowledge_ids=("doc",), embedding=(0.6, 0.8), top_k=10))
                        hit, = result.results
                        assert hit.content == "Study\nOptics\n\nlight scattering"
                        assert hit.chunk_id == hit.source_id
                        child, = await PostgresSearchResultRepository(db).list_chunks_by_ids([hit.chunk_id])
                        assert child.source.text == " light scattering " and child.source.parent_chunk_id == rows[0].id
                        assert k.storage_size == 250 + (len(hit.content.encode()) + 8) * 3 // 2

                # 实际写完首批 200 条后在下一次编码处取消，同时检查两侧存储和队列。
                blocked = asyncio.Event()

                async def embed(_, texts):
                    if len(texts) == 1:
                        blocked.set()
                        await asyncio.Event().wait()
                    return [[0.6, 0.8]] * len(texts)

                svc.models.get_embedding_model.return_value.batch_embed_with_pool.side_effect = embed
                job = asyncio.create_task(svc.process_chunks(
                    kb, k, [ParsedChunk(f"window {i}", seq=i) for i in range(201)],
                    payload=DocumentProcessPayload(attempt=3),
                ))
                try:
                    await asyncio.wait_for(blocked.wait(), 30)
                    (await store.client.post(f"{store.index}/_refresh")).raise_for_status()
                    assert (await store.search({"size": 0}))["hits"]["total"]["value"] == 200
                finally:
                    job.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await job
                assert (await store.search({"size": 0}))["hits"]["total"]["value"] == 0
                assert await db.fetchval("SELECT count(*) FROM chunks WHERE deleted_at IS NULL") == 0
                assert await db.fetchval("SELECT count(*) FROM rag_tasks") == 2
                assert (await repo.get_knowledge_by_id(k.id)).parse_status == "processing"
            finally:
                (await store.client.delete(store.index)).raise_for_status()

    asyncio.run(run())
