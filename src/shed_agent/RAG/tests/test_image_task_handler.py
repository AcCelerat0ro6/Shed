"""图片任务从生产端到 SmartOCR 和后处理入队，模型使用测试替身。"""

import asyncio
import json
from dataclasses import replace
from unittest.mock import AsyncMock, Mock, call

import httpx
import pytest
import anthropic
import openai

from shed_agent.RAG import (
    DocumentProcessPayload, ElasticsearchRetrieveRepository, ImageDelivery, ImageExtractionError,
    ImageMultimodalPayload, Knowledge, KnowledgeBaseNotFoundError,
    KnowledgeProcessOverrides, LocalTaskQueue, ParseStatus, ParsedChunk, PostgresKnowledgeRepository, PostgresTaskQueue,
    ProcessChunksOptions, QueuedTask, RagContainer, RetrieveParams, RetrieverType, SkipImageRetry, SourceType,
    StoredImage, VLMConfig, enqueue_image_multimodal_tasks, enqueue_knowledge_post_process_task, install_chunk_schema,
    is_permanent_vlm_failure, open_elasticsearch,
)
from shed_agent.RAG.multimodal import image_multimodal
from shed_agent.RAG.multimodal.image_task_errors import image_failure_summary
from shed_agent.RAG.tests.test_image_multimodal import KB, OBSERVATION, PAYLOAD, PNG, service
from shed_agent.RAG.tests.live_elasticsearch import live_elasticsearch_settings
from shed_agent.RAG.tests.test_postgres_search_result_repository import _database

LIBRARY = replace(KB, vlm_config=VLMConfig(enabled=True, model_id="base", custom_instructions="KB instruction"))
SOURCE = replace(PAYLOAD, attempt=4, lf_session_id="session", lf_trace_id="trace")


def paper():
    return Knowledge(id="doc", knowledge_base_id="kb", parse_status=ParseStatus.PROCESSING, parse_attempt=4)


def delivery(payload=SOURCE, **options):
    return QueuedTask("image:multimodal", "multimodal", json.dumps(payload.to_dict()).encode(), **options)


async def consumer(count=1):
    queue = LocalTaskQueue()
    await queue.seed("doc", "batch", count)
    return replace(
        service(), knowledge_repo=Mock(get_knowledge_by_id=AsyncMock(return_value=paper())),
        kb_repo=Mock(get_knowledge_base_by_id=AsyncMock(return_value=LIBRARY)), task_queue=queue,
    )


def test_producer_snapshot_round_trip():
    assert ImageMultimodalPayload.from_json(delivery().payload) == SOURCE
    disabled = delivery(replace(SOURCE, image_vector_enabled=False))
    assert ImageMultimodalPayload.from_json(disabled.payload).image_vector_enabled is False
    minimal = {"knowledge_id": "doc", "knowledge_base_id": "kb", "image_url": "local://a.png"}
    decoded = ImageMultimodalPayload.from_json(json.dumps(minimal))
    assert decoded.image_index == decoded.attempt == 0 and not decoded.source_locators
    assert decoded.image_actions.ocr.on and decoded.image_vector_enabled is None
    legacy = minimal | {"image_actions": {"ocr": {"on": None}}, "source_locators": None}
    decoded = ImageMultimodalPayload.from_json(json.dumps(legacy))
    assert not decoded.source_locators and not decoded.image_actions.ocr.on
    disabled = replace(SOURCE, image_attrs_enabled=False, attempt=2**31 - 1)
    assert ImageMultimodalPayload.from_json(delivery(disabled).payload) == disabled
    for invalid in ({"image_vector_enabled": "false"}, {"attempt": True}, {"attempt": 2**31}, {"attempt": -1},
                    {"source_locators": [{"page": "oops"}]}, {"image_index": 2**63}):
        with pytest.raises(ValueError):
            ImageMultimodalPayload.from_json(json.dumps(minimal | invalid))


def test_consume_only_due_images_and_count_each_once():
    async def run():
        svc = await consumer(2)
        q = svc.task_queue
        await enqueue_knowledge_post_process_task(q, replace(paper(), id="first"))
        await q.enqueue(delivery())
        await q.enqueue(delivery())
        await enqueue_knowledge_post_process_task(q, replace(paper(), id="second"))
        await q.enqueue(delivery(replace(SOURCE, image_index=1)))
        assert await svc.consume_one()
        assert q.pending["doc"] == ("batch", 1)
        assert await svc.consume_one() and q.pending["doc"] == ("batch", 1)
        assert await svc.consume_one() and "doc" not in q.pending
        assert not await svc.consume_one()
        assert svc.pipeline.captioner.observe.await_count == 2
        assert svc.chunk_repo.create_chunks.await_count == 4
        assert q.tasks.qsize() == 3
        posts = [q.tasks.get_nowait() for _ in range(3)]
        assert all(t.task_type == "knowledge:post_process" and t.queue == "postprocess" for t in posts)
        assert [json.loads(t.payload)["knowledge_id"] for t in posts] == ["first", "second", "doc"]
        assert json.loads(posts[-1].payload) == {
            "knowledge_id": "doc", "knowledge_base_id": "kb", "attempt": 4,
            "language": "en-US", "lf_session_id": "session", "lf_trace_id": "trace",
        }
        for _ in posts:
            q.tasks.task_done()
        await asyncio.wait_for(q.tasks.join(), 1)

    asyncio.run(run())


def test_unbatched_task_cannot_finalize_a_new_batch():
    async def run():
        svc = await consumer()
        task = delivery(replace(SOURCE, counter_batch="", attempt=0))
        assert await svc.handle(task) is None
        svc.file_service.get_file.assert_not_awaited()
        assert svc.task_queue.tasks.empty() and svc.task_queue.pending["doc"] == ("batch", 1)
        await svc.task_queue.discard("doc", "batch")
        assert (await svc.handle(task)).indexed
        assert svc.task_queue.tasks.get_nowait().queue == "postprocess"

    asyncio.run(run())


def test_invalid_delivery_does_not_release_an_unrelated_counter():
    async def run():
        svc = await consumer()
        with pytest.raises(ValueError):
            await svc.handle(QueuedTask("knowledge:post_process", "postprocess", b"{}"))
        bad = replace(delivery(), payload=b"{bad")
        with pytest.raises(SkipImageRetry):
            await svc.handle(bad)
        await svc.task_queue.enqueue(bad)
        assert await svc.consume_one() and not await svc.consume_one()
        failed, = svc.task_queue.failed_images
        assert failed[0].retry_count == 0 and "invalid image task payload" in failed[1]
        svc.file_service.get_file.assert_not_awaited()
        assert svc.task_queue.pending["doc"][1] == 1 and svc.task_queue.tasks.empty()

    asyncio.run(run())


@pytest.mark.parametrize("reason", ["stale", "future", "wrong_batch", "missing", "cancelled", "deleting", "no_kb", "kb_error", "moved"])
def test_unusable_tasks_do_not_invoke_models(reason):
    async def run():
        svc = await consumer()
        doc = svc.knowledge_repo.get_knowledge_by_id.return_value
        if reason == "stale":
            doc.parse_attempt += 1
        elif reason == "future":
            doc.parse_attempt -= 1
        elif reason == "wrong_batch":
            await svc.task_queue.seed(doc.id, "new", 2)
        elif reason == "missing":
            svc.knowledge_repo.get_knowledge_by_id.return_value = None
        elif reason == "moved":
            doc.knowledge_base_id = "other"
        elif reason == "no_kb":
            svc.kb_repo.get_knowledge_base_by_id.return_value = None
        elif reason == "kb_error":
            svc.kb_repo.get_knowledge_base_by_id.side_effect = KnowledgeBaseNotFoundError()
        else:
            doc.parse_status = reason
        assert await svc.handle(delivery()) is None
        svc.file_service.get_file.assert_not_awaited()
        if reason in ("stale", "future", "wrong_batch"):
            assert svc.task_queue.tasks.empty() and svc.task_queue.pending["doc"][1] > 0
        else:
            assert not svc.task_queue.pending and svc.task_queue.tasks.get_nowait().queue == "postprocess"

    asyncio.run(run())


def test_document_vlm_and_fallback_use_resolved_configuration():
    async def run():
        svc = await consumer()
        cfg = VLMConfig(enabled=True, model_id="doc", custom_instructions="Doc instruction")
        svc.knowledge_repo.get_knowledge_by_id.return_value.set_process_overrides(KnowledgeProcessOverrides(vlm_config=cfg))
        resolver = AsyncMock(side_effect=[LookupError(), svc.pipeline])
        result = await replace(svc, resolve_pipeline=resolver, pipeline=None).handle(delivery())
        assert resolver.await_args_list == [call(cfg), call(LIBRARY.vlm_config)]
        assert "KB instruction" in svc.pipeline.captioner.observe.await_args.args[1]
        assert result.indexed and result.image_vector == "indexed"
        assert result.text_chunks[0].source_locators == SOURCE.source_locators
        await svc.task_queue.seed("doc", "batch", 1)
        resolver = AsyncMock(side_effect=[ValueError("doc"), LookupError("base")])
        with pytest.raises(ExceptionGroup) as exc:
            await replace(svc, resolve_pipeline=resolver).handle(delivery())
        assert [str(e) for e in exc.value.exceptions] == ["doc", "base"]
        assert svc.task_queue.pending["doc"][1] == 1

    asyncio.run(run())


def http_error(status):
    return httpx.HTTPStatusError("model", request=httpx.Request("POST", "https://model.invalid"), response=httpx.Response(status))


@pytest.mark.parametrize("sdk", [openai, anthropic])
@pytest.mark.parametrize("status,permanent", [(400, True), (401, True), (403, True), (404, True),
                                              (408, False), (429, False), (500, False)])
def test_sdk_status_and_safe_grouped_diagnostics(sdk, status, permanent):
    response = httpx.Response(status, request=httpx.Request("POST", "https://model.invalid"))
    error = sdk.APIStatusError("untrusted response body", response=response, body=None)
    assert is_permanent_vlm_failure(error) is permanent
    wrapped = RuntimeError("model unavailable")
    wrapped.__cause__ = error
    summary = image_failure_summary(ExceptionGroup("both failed", [wrapped, OSError("offline api_key=test-secret")]))
    assert f"APIStatusError HTTP {status}" in summary and "offline" in summary
    assert "test-secret" not in summary and "untrusted response body" not in summary


@pytest.mark.parametrize("message", [
    "disk-full: no space left", "task-123 failed", "mask-rcnn error", "local://images/desk-photo.png missing",
    "nonbasic auth failed", "cupbearer error", "basic check failed",
])
def test_failure_summary_preserves_diagnostics(message):
    assert image_failure_summary(RuntimeError(message)) == f"RuntimeError({message})"


@pytest.mark.parametrize("credential", ["Bearer abc.def-123", "BASIC dXNlcjpwYXNz", "sk-proj-a_b123"])
def test_failure_summary_redacts_only_standalone_credentials(credential):
    assert image_failure_summary(RuntimeError(f"bad {credential} rejected")) == "RuntimeError(bad [redacted] rejected)"
    assert image_failure_summary(RuntimeError("Authorization: Basic YTpi")) == "RuntimeError([redacted])"


def test_antigravity_and_read_timeout_policy():
    assert is_permanent_vlm_failure(RuntimeError("Antigravity request failed (401): bad key"))
    assert not is_permanent_vlm_failure(RuntimeError("Antigravity request failed (429): busy"))
    assert not is_permanent_vlm_failure(RuntimeError("unexpected 401 bytes"))
    assert not is_permanent_vlm_failure(httpx.ReadTimeout("first byte"))


@pytest.mark.parametrize("status,permanent", [(400, True), (401, True), (413, True), (408, False), (429, False), (503, False)])
def test_failed_extraction_classifies_wrapped_model_errors(status, permanent):
    async def run():
        svc = await consumer()
        cause = http_error(status)
        svc.pipeline.captioner.observe.side_effect = cause
        svc.pipeline.ocrer.ocr.side_effect = OSError()
        with pytest.raises(SkipImageRetry if permanent else ImageExtractionError) as exc:
            await svc.handle(delivery())
        if permanent:
            assert exc.value.__cause__.__cause__ is cause and not svc.task_queue.pending
        else:
            assert exc.value.__cause__ is cause and svc.task_queue.tasks.empty()
            assert svc.task_queue.pending["doc"][1] == 1
            with pytest.raises(ImageExtractionError):
                await svc.handle(delivery(), retry_count=3)
        assert svc.task_queue.tasks.qsize() == 1

    asyncio.run(run())


def test_partial_failure_keeps_valid_caption_and_finalizes():
    async def run():
        svc = await consumer()
        svc.pipeline.ocrer.ocr.side_effect = http_error(401)
        result = await svc.handle(delivery())
        assert result.outcome == "partial_failure" and result.text_chunks[0].chunk_type == "image_caption"
        assert svc.task_queue.tasks.qsize() == 1

    asyncio.run(run())


@pytest.mark.parametrize("event", ["cancelled", "reparse", "new_batch"])
def test_recheck_before_writing_when_document_changes_during_observation(event):
    async def run():
        svc = await consumer()
        doc = svc.knowledge_repo.get_knowledge_by_id.return_value

        async def observe(*args, **kwargs):
            if event == "cancelled":
                doc.parse_status = ParseStatus.CANCELLED
            elif event == "reparse":
                doc.parse_attempt += 1
            else:
                await svc.task_queue.seed("doc", "next", 7)
            return OBSERVATION

        svc.pipeline.captioner.observe.side_effect = observe
        assert await svc.handle(delivery()) is None
        svc.chunk_repo.create_chunks.assert_not_awaited()
        if event == "cancelled":
            assert not svc.task_queue.pending and svc.task_queue.tasks.qsize() == 1
        else:
            assert svc.task_queue.tasks.empty()
            assert svc.task_queue.pending["doc"][1] == (7 if event == "new_batch" else 1)

    asyncio.run(run())


def test_retry_and_archive_use_queue_retries_not_document_attempt(monkeypatch):
    async def run():
        assert is_permanent_vlm_failure(httpx.ConnectError("connect"))
        assert not is_permanent_vlm_failure(httpx.ReadError("response interrupted"))
        clock = Mock(return_value=10)
        monkeypatch.setattr("shed_agent.RAG.indexing.chunk_tasks.monotonic", clock)
        svc = await consumer()
        q = svc.task_queue
        svc.knowledge_repo.get_knowledge_by_id.side_effect = OSError("db")
        await q.enqueue(delivery(max_retry=2))
        assert await svc.consume_one() and not await svc.consume_one()
        assert q.pending["doc"][1] == 1
        clock.return_value = 15
        assert await svc.consume_one() and not await svc.consume_one()
        assert q.pending["doc"][1] == 1
        clock.return_value = 25
        assert await svc.consume_one() and not await svc.consume_one()
        failed, = q.failed_images
        assert failed[0].retry_count == 2 and "OSError(db)" in failed[1]
        assert not q.pending and json.loads(q.tasks.get_nowait().payload)["attempt"] == 4
        svc.file_service.get_file.assert_not_awaited()

    asyncio.run(run())


def test_post_process_retry_only_resends_and_counter_error_falls_back(monkeypatch, caplog):
    async def run():
        svc = await consumer()
        q = svc.task_queue
        original = q.enqueue
        q.enqueue = AsyncMock(side_effect=OSError("busy"))
        sleep = AsyncMock()
        monkeypatch.setattr(asyncio, "sleep", sleep)
        with pytest.raises(RuntimeError, match="after 3 attempts"):
            await svc.handle(delivery())
        assert sleep.await_args_list == [call(0.5), call(1.0)]
        assert q.pending["doc"] == ("batch", 0)
        q.enqueue = original
        await svc.handle(delivery(), retry_count=1)
        assert not q.pending and q.tasks.qsize() == 1
        svc.pipeline.captioner.observe.assert_awaited_once()
        await q.seed("doc", "batch", 1)
        q.release = AsyncMock(side_effect=OSError("counter offline"))
        await svc.handle(delivery())
        assert q.tasks.qsize() == 2 and "counter offline" in caplog.text

    asyncio.run(run())


def test_cancellation_returns_lease_and_timeout_uses_retry_policy():
    async def run():
        started = asyncio.Event()

        async def blocked(*args, **kwargs):
            started.set()
            await asyncio.Event().wait()

        svc = await consumer()
        svc.pipeline.captioner.observe.side_effect = blocked
        q = svc.task_queue
        await q.enqueue(delivery())
        worker = asyncio.create_task(svc.consume_one())
        await asyncio.wait_for(started.wait(), 2)
        worker.cancel()
        with pytest.raises(asyncio.CancelledError):
            await worker
        returned = q.tasks.get_nowait()
        assert returned.retry_count == 0 and q.pending["doc"][1] == 1
        with pytest.raises(TimeoutError):
            await svc.handle(replace(returned, max_retry=0, timeout_seconds=0.01))
        assert not q.pending and q.tasks.get_nowait().queue == "postprocess"

    asyncio.run(run())


@pytest.mark.parametrize("limit", [0, -5])
def test_nonpositive_timeout_has_no_execution_deadline(limit):
    async def run():
        svc = await consumer()
        assert (await svc.handle(delivery(timeout_seconds=limit))).indexed

    asyncio.run(run())


@pytest.mark.parametrize("mode", ["success", "failure", "timeout"])
def test_repeated_cancellation_waits_for_bounded_cleanup(mode, monkeypatch, caplog):
    async def run():
        svc = await consumer()
        started, settling, finish, settled = (asyncio.Event() for _ in range(4))

        async def blocked(*args, **kwargs):
            started.set()
            await asyncio.Event().wait()

        async def release(*args, **kwargs):
            settling.set()
            try:
                await finish.wait()
                if mode == "failure":
                    raise OSError("pool closed")
            finally:
                settled.set()

        if mode == "timeout":
            monkeypatch.setattr("shed_agent.RAG.multimodal.image_multimodal.IMAGE_RETURN_TIMEOUT", 0.05)
        svc.pipeline.captioner.observe.side_effect = blocked
        svc.task_queue.settle_image = release
        await svc.task_queue.enqueue(delivery())
        worker = asyncio.create_task(svc.consume_one())
        await asyncio.wait_for(started.wait(), 2)
        worker.cancel("original")
        await asyncio.wait_for(settling.wait(), 2)
        worker.cancel("again")
        await asyncio.sleep(0)
        assert not worker.done()
        if mode != "timeout":
            finish.set()
        with pytest.raises(asyncio.CancelledError, match="original"):
            await asyncio.wait_for(worker, 2)
        assert settled.is_set()
        if mode != "success":
            assert "Could not return cancelled" in caplog.text

    asyncio.run(run())


@pytest.mark.parametrize("cancel_handle", [True, False])
def test_heartbeat_shutdown_preserves_first_cancellation(monkeypatch, cancel_handle):
    async def run():
        started, stopping, finish = (asyncio.Event() for _ in range(3))
        order = []
        task = ImageDelivery("image:multimodal", "multimodal", delivery().payload, timeout_seconds=0)
        queue = Mock(spec=PostgresTaskQueue, claim_image=AsyncMock(return_value=task))
        svc = replace(await consumer(), task_queue=queue)

        async def heartbeat(*args):
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopping.set()
                await finish.wait()
                order.append("stopped")

        async def handle(*args):
            await started.wait()
            if cancel_handle:
                await asyncio.Event().wait()

        monkeypatch.setattr(image_multimodal, "_renew_unbounded_image", heartbeat)
        monkeypatch.setattr(type(svc), "handle", handle)
        queue.settle_image.side_effect = lambda *a, **kw: order.append("settled")
        worker = asyncio.create_task(svc.consume_one())
        await asyncio.wait_for(started.wait(), 2)
        if cancel_handle:
            worker.cancel("original")
        await asyncio.wait_for(stopping.wait(), 2)
        if not cancel_handle:
            worker.cancel("original")
            await asyncio.sleep(0)
        worker.cancel("again")
        await asyncio.sleep(0)
        finish.set()
        with pytest.raises(asyncio.CancelledError) as exc:
            await asyncio.wait_for(worker, 2)
        assert exc.value.args == ("original",)
        assert order == ["stopped", "settled"]
        queue.settle_image.assert_awaited_once_with(task, next_retry=0)

    asyncio.run(run())


def test_heartbeat_retries_after_renewal_timeout(monkeypatch, caplog):
    async def run():
        attempts = 0

        async def renew(task):
            nonlocal attempts
            attempts += 1
            if attempts == 1:
                await asyncio.Event().wait()
            return False

        monkeypatch.setattr(image_multimodal, "IMAGE_TASK_TIMEOUT", 0.03)
        monkeypatch.setattr(image_multimodal, "IMAGE_RENEW_TIMEOUT", 0.02)
        task = ImageDelivery("image:multimodal", "multimodal", b"", timeout_seconds=0)
        await asyncio.wait_for(image_multimodal._renew_unbounded_image(Mock(renew_image_lease=renew), task), 2)
        assert attempts == 2 and "TimeoutError" in caplog.text

    asyncio.run(run())


def test_pg_concurrent_consumers_use_producer_payload_and_leave_post_process(tmp_path):
    async def run():
        async with _database() as db:
            await install_chunk_schema(db)
            await install_chunk_schema(db)
            doc = paper()
            await PostgresKnowledgeRepository(db).create_knowledge(doc)
            base = service()
            container = RagContainer(db, Mock(), Mock(), Mock())
            svc = container.create_image_multimodal_service(
                pipeline=base.pipeline, models=base.models, index_engine=base.index_engine, storage_root=tmp_path,
                kb_repo=Mock(get_knowledge_base_by_id=AsyncMock(return_value=LIBRARY)),
            )
            queue = PostgresTaskQueue(db)
            url = await svc.file_service.save_bytes(PNG, "plot.png")
            image = StoredImage(original_ref="plot.png", serving_url=url, mime_type="image/png",
                                source_locators=SOURCE.source_locators)
            parent = ParsedChunk(f"![Plot]({url})", chunk_id="parent")
            await enqueue_knowledge_post_process_task(queue, replace(doc, id="other"))
            await enqueue_image_multimodal_tasks(queue, doc, LIBRARY, [image] * 4, [parent], {},
                                                DocumentProcessPayload(attempt=4, language="en-US"))
            assert sum(await asyncio.gather(*(svc.consume_one() for _ in range(8)))) == 4
            assert not await svc.consume_one()
            assert base.pipeline.captioner.observe.await_count == 4
            assert await db.fetchval("SELECT count(*) FROM rag_multimodal_pending") == 0
            posts = await db.fetch("SELECT task_type, payload FROM rag_tasks ORDER BY id")
            assert [row["task_type"] for row in posts] == ["knowledge:post_process"] * 2
            assert json.loads(posts[1]["payload"]) == {
                "knowledge_id": "doc", "knowledge_base_id": "kb", "language": "en-US", "attempt": 4,
            }
            rows = await db.fetch("SELECT chunk_type, count(*) FROM chunks WHERE status=2 AND parent_chunk_id='parent' GROUP BY 1")
            assert dict(rows) == {"image_caption": 4, "image_vector": 4, "image_ocr": 4}

    asyncio.run(run())


def test_pg_leases_expiry_retry_and_permanent_failure():
    async def run():
        async with _database() as db:
            await install_chunk_schema(db)
            svc = await consumer()
            queue = PostgresTaskQueue(db)
            svc = replace(svc, task_queue=queue)
            await queue.seed("doc", "old", 2)
            assert await queue.release("doc", "old", 1, image_index=0) == 1
            assert await queue.release("doc", "old", 1, image_index=0) is None
            await queue.seed("doc", "batch", 1)
            await queue.enqueue(delivery())
            first = await queue.claim_image()
            assert first and not await queue.claim_image()
            await db.execute("UPDATE rag_tasks SET available_at=now()")
            second = await queue.claim_image()
            assert second.row_id == first.row_id and second.lease_id != first.lease_id
            assert second.retry_count == 1
            await queue.settle_image(first)
            assert await db.fetchval("SELECT lease_id FROM rag_tasks") == second.lease_id
            await queue.settle_image(second, next_retry=second.retry_count)
            svc.file_service.get_file.side_effect = OSError()
            assert await svc.consume_one() and not await svc.consume_one()
            assert await db.fetchval("SELECT retry_count FROM rag_tasks") == 2
            assert await db.fetchval("SELECT pending FROM rag_multimodal_pending") == 1
            await db.execute("UPDATE rag_tasks SET available_at=now()")
            svc.file_service.get_file.side_effect = None
            svc.file_service.get_file.return_value = b"not an image"
            assert await svc.consume_one() and not await svc.consume_one()
            failure = await db.fetchval("SELECT failure FROM rag_tasks WHERE queue='multimodal'")
            assert "InvalidSourceImageError" in failure and "invalid source image" in failure
            assert await db.fetchval("SELECT count(*) FROM rag_tasks WHERE queue='postprocess'") == 1
            assert not await db.fetchval("SELECT count(*) FROM rag_multimodal_pending")
            svc.pipeline.captioner.observe.assert_not_awaited()

    asyncio.run(run())


def test_pg_repeated_crashes_exhaust_budget_and_finalize_without_vlm():
    async def run():
        async with _database() as db:
            await install_chunk_schema(db)
            q = PostgresTaskQueue(db)
            svc = replace(await consumer(), task_queue=q)
            await q.seed("doc", "batch", 1)
            await q.enqueue(delivery(max_retry=2, timeout_seconds=0))
            for count in range(3):
                lost = await q.claim_image()
                assert lost.retry_count == count
                assert await db.fetchval("SELECT available_at > now() + interval '20 minutes' FROM rag_tasks")
                await db.execute("UPDATE rag_tasks SET available_at=now()")
            assert await svc.consume_one() and not await svc.consume_one()
            svc.pipeline.captioner.observe.assert_not_awaited()
            assert "lease expired" in await db.fetchval("SELECT failure FROM rag_tasks WHERE queue='multimodal'")
            assert await db.fetchval("SELECT count(*) FROM rag_tasks WHERE queue='postprocess'") == 1
            assert not await db.fetchval("SELECT count(*) FROM rag_multimodal_pending")

    asyncio.run(run())


def test_pg_unbounded_task_renews_and_old_counter_completes(monkeypatch):
    async def run():
        async with _database() as db:
            await install_chunk_schema(db)
            repo, q = PostgresKnowledgeRepository(db), PostgresTaskQueue(db)
            await repo.create_knowledge(paper())
            svc = replace(await consumer(), task_queue=q, knowledge_repo=repo, chunk_repo=repo.chunks)
            await q.seed("doc", "batch", 2)
            await db.execute("UPDATE rag_multimodal_pending SET expires_at=now()-interval '1 day'")
            await q.enqueue(delivery(timeout_seconds=-1))
            renewed = asyncio.Event()
            renew = q.renew_image_lease

            async def heartbeat(task):
                assert await renew(task)
                renewed.set()
                return True

            async def observe(*args, **kwargs):
                await asyncio.wait_for(renewed.wait(), 2)
                return OBSERVATION

            monkeypatch.setattr("shed_agent.RAG.multimodal.image_multimodal.IMAGE_TASK_TIMEOUT", 0.06)
            q.renew_image_lease = heartbeat
            svc.pipeline.captioner.observe.side_effect = observe
            assert await svc.consume_one() and renewed.is_set()
            assert await db.fetchval("SELECT pending=1 AND expires_at>now() FROM rag_multimodal_pending")
            assert await db.fetchval("SELECT count(*) FROM chunks") == 3
            await db.execute("UPDATE rag_multimodal_pending SET expires_at=now()-interval '1 day'")
            await q.enqueue(delivery(replace(SOURCE, image_index=1)))
            svc.pipeline.captioner.observe.side_effect = http_error(401)
            svc.pipeline.ocrer.ocr.side_effect = OSError()
            assert await svc.consume_one() and not await svc.consume_one()
            failure = await db.fetchval("SELECT failure FROM rag_tasks WHERE queue='multimodal'")
            assert "ImageExtractionError" in failure and "HTTPStatusError HTTP 401" in failure
            assert await db.fetchval("SELECT count(*) FROM rag_tasks WHERE queue='postprocess'") == 1
            assert not await db.fetchval("SELECT count(*) FROM rag_multimodal_pending")

    asyncio.run(run())


def test_pg_image_writes_recheck_current_attempt_and_reuse_ids_on_redelivery():
    async def run():
        async with _database() as db:
            await install_chunk_schema(db)
            repo = PostgresKnowledgeRepository(db)
            await repo.create_knowledge(paper())
            queue = PostgresTaskQueue(db)
            svc = replace(await consumer(), knowledge_repo=repo, chunk_repo=repo.chunks, task_queue=queue)
            await queue.seed("doc", "batch", 1)

            async def reparse(*args, **kwargs):
                await db.execute("UPDATE knowledges SET parse_attempt=5")
                return OBSERVATION

            svc.pipeline.captioner.observe.side_effect = reparse
            assert await svc.handle(delivery()) is None
            assert not await db.fetchval("SELECT count(*) FROM chunks")
            assert await db.fetchval("SELECT pending FROM rag_multimodal_pending") == 1
            assert not await db.fetchval("SELECT count(*) FROM rag_tasks")

            svc.pipeline.captioner.observe.side_effect = None
            await queue.seed("doc", "next", 1)
            await queue.enqueue(delivery(replace(SOURCE, attempt=5, counter_batch="next")))
            blocked = asyncio.Event()

            async def pause_after_insert(*args, **kwargs):
                blocked.set()
                await asyncio.Event().wait()

            svc.index_engine.repository.batch_save.side_effect = pause_after_insert
            worker = asyncio.create_task(svc.consume_one())
            await asyncio.wait_for(blocked.wait(), 5)
            worker.cancel()
            with pytest.raises(asyncio.CancelledError):
                await worker
            original = await db.fetch("SELECT id FROM chunks")
            assert len(original) == 2
            await db.execute("UPDATE chunks SET deleted_at=now()")
            svc.index_engine.repository.batch_save.side_effect = None
            assert await svc.consume_one()
            rows = await db.fetch("SELECT id FROM chunks WHERE status=2 AND deleted_at IS NULL")
            assert len(rows) == 3 and set(original) < set(rows)
            assert await db.fetchval("SELECT count(*) FROM chunks") == 3
            assert await db.fetchval("SELECT count(*) FROM rag_tasks WHERE queue='postprocess'") == 1

    asyncio.run(run())


def test_pg_post_process_handoff_is_atomic_and_only_retried_once(monkeypatch):
    async def run():
        async with _database() as db:
            await install_chunk_schema(db)
            queue = PostgresTaskQueue(db)
            await queue.seed("doc", "batch", 1)
            svc = replace(await consumer(), task_queue=queue)
            await db.execute("ALTER TABLE rag_tasks ADD CONSTRAINT offline CHECK (queue <> 'postprocess')")
            with monkeypatch.context() as edits:
                edits.setattr(asyncio, "sleep", AsyncMock())
                with pytest.raises(RuntimeError, match="after 3 attempts"):
                    await svc.handle(delivery())
            assert await db.fetchval("SELECT pending FROM rag_multimodal_pending") == 0
            await db.execute("ALTER TABLE rag_tasks DROP CONSTRAINT offline")
            await asyncio.gather(svc.handle(delivery()), svc.handle(delivery()))
            assert not await db.fetchval("SELECT count(*) FROM rag_multimodal_pending")
            assert await db.fetchval("SELECT count(*) FROM rag_tasks WHERE queue='postprocess'") == 1
            svc.pipeline.captioner.observe.assert_awaited_once()

    asyncio.run(run())


def test_live_process_chunks_to_image_consumer_and_elasticsearch(tmp_path, monkeypatch):
    async def run():
        settings = live_elasticsearch_settings()
        async with _database() as db, open_elasticsearch(settings) as store:
            await install_chunk_schema(db)
            es = await ElasticsearchRetrieveRepository.open(store, number_of_replicas=0)
            try:
                container = RagContainer(db, store, Mock(), es)
                base = service()
                writer = container.create_knowledge_service(models=base.models)
                worker = container.create_image_multimodal_service(
                    pipeline=base.pipeline, models=base.models, storage_root=tmp_path,
                    kb_repo=Mock(get_knowledge_base_by_id=AsyncMock(return_value=LIBRARY)),
                )
                doc = Knowledge(id="doc", knowledge_base_id="kb", file_type="md")
                await PostgresKnowledgeRepository(db).create_knowledge(doc)
                url = await worker.file_service.save_bytes(PNG, "plot.png")
                image = StoredImage(original_ref="plot.png", serving_url=url, mime_type="image/png")
                rows = await writer.process_chunks(
                    LIBRARY, doc, [ParsedChunk(f"Chart ![Plot]({url})")],
                    ProcessChunksOptions(enable_multimodel=True, stored_images=[image]),
                )
                assert rows
                # 图片三个子块已写入 ES，尚未递减 pending。此时中断并从同一条任务重投。
                before_release = asyncio.Event()

                async def block_release(*args, **kwargs):
                    before_release.set()
                    await asyncio.Event().wait()

                async def indexed_ids():
                    (await store.client.post(f"{store.index}/_refresh")).raise_for_status()
                    hits = (await store.search({"size": 20}))["hits"]["hits"]
                    assert len(hits) == 4  # 正文加三个图片子块
                    assert all(h["_id"] == h["_source"]["source_id"] for h in hits)
                    return {h["_id"] for h in hits}

                with monkeypatch.context() as edits:
                    edits.setattr(worker.task_queue, "release", block_release)
                    first = asyncio.create_task(worker.consume_one())
                    try:
                        await asyncio.wait_for(before_release.wait(), 15)
                        original = await indexed_ids()
                    finally:
                        first.cancel()
                        with pytest.raises(asyncio.CancelledError):
                            await first
                assert await worker.consume_one() and not await worker.consume_one()
                assert await indexed_ids() == original
                assert await db.fetchval("SELECT task_type FROM rag_tasks") == "knowledge:post_process"
                children = await db.fetch("SELECT id, chunk_type FROM chunks WHERE parent_chunk_id=$1 AND status=2", rows[0].id)
                assert {row["chunk_type"] for row in children} == {"image_ocr", "image_caption", "image_vector"}
                result, = await es.retrieve(RetrieveParams(
                    retriever_type=RetrieverType.VECTOR, embedding=(0, 1), knowledge_ids=(doc.id,), top_k=10, threshold=0.9,
                ))
                hit, = result.results
                assert hit.source_type == SourceType.IMAGE and dict(children)[hit.chunk_id] == "image_vector"
            finally:
                (await store.client.delete(store.index)).raise_for_status()

    asyncio.run(run())
