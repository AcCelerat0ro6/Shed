"""文档投递、来源保护、正文预处理和 PostgreSQL 端到端回归。"""

import asyncio
import base64
import io
import json
from dataclasses import replace
from hashlib import sha256
from unittest.mock import AsyncMock, Mock

import httpx
import pytest
from PIL import Image

from shed_agent.RAG import (
    ChunkingConfig, DocumentProcessPayload, ElasticsearchRetrieveRepository,
    ImageMultimodalPayload, Knowledge, KnowledgeBase, KnowledgeProcessOverrides,
    KnowledgeService, LocalTaskQueue, ParserEngineRule, PostgresKnowledgeBaseRepository,
    QueuedTask, RagContainer, RagPrompts, SkipDocumentRetry, VLMConfig, build_document_task, decode_document_task,
    enqueue_document_process_task, install_chunk_schema, normalize_html_tables, open_elasticsearch, resolve_process_config,
)
from shed_agent.RAG.indexing import document_sources
from shed_agent.RAG.ingest.document_source import DocumentRejected
from shed_agent.RAG.tests.test_process_chunks import chunk_repo, model_service
from shed_agent.RAG.tests.live_elasticsearch import live_elasticsearch_settings
from shed_agent.RAG.tests.test_postgres_search_result_repository import _database

KB = KnowledgeBase(id="kb", vector_enabled=False, keyword_enabled=False)


def record(**kw):
    return Knowledge(id="doc", knowledge_base_id=KB.id, **kw)


def make_task(doc, **changes):
    data = DocumentProcessPayload.from_knowledge(doc, resolve_process_config(KB))
    return build_document_task(replace(data, **changes))


def service_for(doc, kb=KB, **kw):
    repo = Mock(get_knowledge_by_id=AsyncMock(return_value=doc),
                mark_processing_if_current=AsyncMock(return_value=True),
                mark_failed_if_current=AsyncMock(return_value=True),
                finalize_if_current=AsyncMock(return_value=True), is_current=AsyncMock(return_value=True))
    libs = Mock(get_knowledge_base_by_id=AsyncMock(return_value=kb))
    return KnowledgeService(repo=repo, chunk_repo=chunk_repo(), kb_repo=libs, **kw)


def png():
    data = io.BytesIO()
    Image.new("RGB", (128, 80), "navy").save(data, format="PNG")
    return data.getvalue()


def test_task_wire_and_timeouts(monkeypatch, tmp_path):
    monkeypatch.delenv("WEKNORA_DOCUMENT_PROCESS_TIMEOUT", raising=False)
    path = tmp_path / "paper.md"
    task = make_task(record(file_path=path), attempt=0, lf_trace_id="abc")
    assert (task.task_type, task.queue, task.timeout_seconds, task.max_retry) == ("document:process", "default", 7200, 3)
    data = decode_document_task(task)
    assert data.attempt == 1 and data.file_path == str(path) and data.lf_trace_id == "abc" and data.question_count == 3
    for raw in (b"{}", b"{", b'{"knowledge_id":"k","knowledge_base_id":"b","attempt":true}'):
        with pytest.raises(SkipDocumentRetry):
            decode_document_task(replace(task, payload=raw))
    monkeypatch.setenv("WEKNORA_DOCUMENT_PROCESS_TIMEOUT", "1h5m")
    monkeypatch.setenv("WEKNORA_DOCREADER_CALL_TIMEOUT", "500ms")
    assert build_document_task(data).timeout_seconds == 3900
    assert KnowledgeService().docreader_call_timeout == 0.5


@pytest.mark.parametrize("status", ["cancelled", "completed", "deleting", "finalizing"])
def test_guard_before_kb_lookup(status):
    async def run():
        doc = record(parse_status=status, file_path="x.md")
        svc = service_for(doc)
        assert await svc.handle(make_task(doc)) is None
        doc.parse_status = "pending"
        assert await svc.handle(make_task(doc, file_path="replaced.md")) is None
        doc.parse_attempt = 4
        assert await svc.handle(make_task(doc)) is None
        doc.metadata = {"_knowledge_transfer": {"operation": "move", "phase": "moving"}}
        with pytest.raises(SkipDocumentRetry):
            await svc.handle(make_task(doc, attempt=4))
        with pytest.raises(SkipDocumentRetry):
            await svc.handle(make_task(doc, knowledge_base_id="different"))
        svc.kb_repo.get_knowledge_base_by_id.assert_not_awaited()
        svc.repo.mark_processing_if_current.assert_not_awaited()
        svc.repo.mark_failed_if_current.assert_not_awaited()
    asyncio.run(run())


def test_missing_knowledge_and_library_vs_transient_error():
    async def run():
        doc = record(file_path="x.md")
        svc = service_for(doc, None)
        task = make_task(doc)
        svc.repo.get_knowledge_by_id.return_value = None
        assert await svc.handle(task) is None
        svc.repo.get_knowledge_by_id.return_value = doc
        svc.kb_repo.get_knowledge_base_by_id.side_effect = ConnectionError()
        with pytest.raises(ConnectionError):
            await svc.handle(task)
        svc.repo.mark_failed_if_current.assert_not_awaited()
        svc.kb_repo.get_knowledge_base_by_id.side_effect = None
        assert await svc.handle(task) is None
        svc.repo.mark_failed_if_current.assert_awaited_once()
        assert "knowledge base not found" in svc.repo.mark_failed_if_current.await_args.args[1]
        svc.repo.mark_processing_if_current.assert_not_awaited()
    asyncio.run(run())


def test_passages_preserve_original_sequence_and_unicode_offsets():
    async def run():
        doc = record(file_type="md", parse_status="failed", error_message="old")
        svc = service_for(doc)
        task = make_task(doc, passages=("𠮷文", "", "末尾"), language="en", lf_session_id="run")
        rows = await svc.handle(task)
        assert [(c.chunk_index, c.start_at, c.end_at) for c in rows] == [(0, 0, 2), (2, 2, 4)]
        assert doc.error_message == "" and doc.parse_attempt == 1
        post = json.loads(svc.task_queue.tasks.get_nowait().payload)
        assert post["language"] == "en" and post["lf_session_id"] == "run" and post["attempt"] == 1
    asyncio.run(run())


def test_consumer_retry_routes_cancellation_and_timeout(tmp_path):
    async def run():
        doc = record(file_path=tmp_path / "missing.md")
        queue = LocalTaskQueue()
        svc = service_for(doc, task_queue=queue)
        task = make_task(doc)
        await queue.enqueue(QueuedTask("other", "default", b"{}"))
        await enqueue_document_process_task(queue, decode_document_task(task))
        assert await svc.consume_one()
        assert not await svc.consume_one()
        assert doc.parse_status == "processing"
        svc.repo.mark_failed_if_current.assert_not_awaited()
        assert queue.tasks.get_nowait().task_type == "other"
        retry = queue.tasks.get_nowait()
        assert retry.retry_count == 1 and task.payload == retry.payload
        await queue.enqueue(replace(retry, ready_at=0, retry_count=3))
        assert await svc.consume_one() and doc.parse_status == "failed"
        assert queue.failed_tasks[0][1] == "DocReaderError"
        started = asyncio.Event()

        async def block(*args):
            started.set()
            await asyncio.Event().wait()

        svc.convert = block
        await queue.enqueue(task)
        work = asyncio.create_task(svc.consume_one())
        await asyncio.wait_for(started.wait(), 2)
        work.cancel()
        with pytest.raises(asyncio.CancelledError):
            await work
        assert queue.tasks.get_nowait().retry_count == 0
        with pytest.raises(TimeoutError):
            await svc.handle(replace(task, timeout_seconds=0.05), retry_count=3)
        assert "timed out" in svc.repo.mark_failed_if_current.await_args.args[1]
    asyncio.run(run())


@pytest.mark.parametrize("ext", ["html", "mp3", "mp4", "txt", "jpg", "docx"])
def test_unsupported_source_not_downloaded(monkeypatch, ext):
    async def run():
        download = AsyncMock()
        monkeypatch.setattr(document_sources, "_download", download)
        doc = record(type="file_url", file_type=ext, source="https://example.org/file." + ext)
        svc = service_for(doc)
        assert await svc.handle(make_task(doc)) is None
        assert doc.parse_status == "failed"
        download.assert_not_awaited()
        svc.chunk_repo.create_chunks.assert_not_awaited()
    asyncio.run(run())


def test_normalize_tables_preserves_fences_and_merged_rows():
    basic = '<table><tr><td style="color:red">A&B</td><td>C;</td></tr></table>'
    assert normalize_html_tables(basic).strip() == "| A&B | C; |\n| --- | --- |"
    code = "~~~html\n" + basic + "\n~~~"
    assert normalize_html_tables(code) == code
    for cell in ('<td colspan="2">abc</td>', "<td>A<br>B</td>", "<td><ul><li>Row</li></ul></td>"):
        table = '<table width="4"><tr class="a">' + cell + '</tr><tr><td>width="3"</td></tr></table>'
        out = normalize_html_tables(table)
        assert out.count("\n<tr>") == 2 and cell in out and 'width="3"' in out and 'width="4"' not in out
        assert out == normalize_html_tables(out)
    table = '<table><tr><td><img src="local://a.png" alt="figure"/></td></tr></table>'
    assert "![figure](local://a.png)" in normalize_html_tables(table)


def test_remote_images_in_document_order_with_partial_failure(tmp_path, monkeypatch):
    async def run():
        data = png()
        async def download(url, *, image):
            assert image
            if url.endswith("missing"):
                raise TimeoutError
            return data, httpx.Headers()
        mock = AsyncMock(side_effect=download)
        monkeypatch.setattr(document_sources, "_download", mock)
        path = tmp_path / "demo.md"
        text = ('前文\r\n<img src=" HTTPS://example.org/a?a=1&amp;b=2 ">\r\n'
                '![plot](https://example.org/b "caption")\r\n'
                '![noise](https://example.org/missing)\r\n`![skip](https://example.org/code)`\r\n')
        path.write_bytes(text.encode())
        doc = record(file_path=path, file_hash=sha256(text.encode()).hexdigest())
        svc = service_for(doc, storage_root=tmp_path)
        rows = await svc.handle(make_task(doc, enable_multimodel=True))
        body = "".join(c.content for c in rows)
        assert body.count("local://") == 2 and "/missing" in body and "/code" in body and "\r" not in body
        assert [c.args[0] for c in mock.await_args_list] == [
            "https://example.org/missing", "https://example.org/b", "https://example.org/a?a=1&b=2",
        ]
        payloads = [ImageMultimodalPayload.from_json(svc.task_queue.tasks.get_nowait().payload) for _ in range(2)]
        assert body.index(payloads[0].image_url) < body.index(payloads[1].image_url)
        for i, p in enumerate(payloads):
            assert p.image_index == i and p.source_locators[0].source_hash == doc.file_hash
            assert await svc.file_service.get_file(p.image_url) == data
    asyncio.run(run())


async def pg_service(db, kb, root):
    await install_chunk_schema(db)
    await PostgresKnowledgeBaseRepository(db).save_knowledge_base(kb)
    container = RagContainer(db, Mock(), RagPrompts.load(), Mock())
    return container, container.create_knowledge_service(storage_root=root)


def test_pg_ingest_local_dedup_redelivery_and_completion(tmp_path):
    async def run():
        async with _database() as db:
            kb = replace(KB, chunking_config=ChunkingConfig(enable_parent_child=True, child_chunk_size=70),
                         vlm_config=VLMConfig(api_key="sensitive"))
            container, svc = await pg_service(db, kb, tmp_path)
            raw = await db.fetchval("SELECT config::text FROM rag_knowledge_bases")
            assert "sensitive" not in raw and "enable_parent_child" in raw
            path = tmp_path / "paper.markdown"
            content = "# 第一章\r\n\r\n" + "实验数据与结论。" * 60
            path.write_bytes(content.encode())
            async def submit():
                return await svc.import_document(kb.id, path, overrides=KnowledgeProcessOverrides(summary_enabled=False))
            doc, same = await asyncio.gather(submit(), submit())
            assert doc.id == same.id and doc.file_hash == sha256(content.encode()).hexdigest()
            assert doc.file_path.startswith("local://") and doc.enable_status == "disabled"
            path.unlink()
            assert await svc.file_service.get_file(doc.file_path) == content.encode()
            task = await db.fetchval("SELECT payload::text FROM rag_tasks")
            await svc.task_queue.enqueue(QueuedTask("document:process", "default", task.encode()))
            first = await svc.task_queue.claim_task({"document:process": "default"})
            assert first is not None
            assert not await svc.consume_one()
            assert await svc.handle(first)
            await svc.task_queue.settle_task(first)
            assert await svc.consume_one() and not await svc.consume_one()
            assert await db.fetchval("SELECT count(*) FROM chunks WHERE chunk_type='parent_text'")
            ids = await db.fetch("SELECT id FROM chunks WHERE deleted_at IS NULL ORDER BY id")
            assert await svc.handle(QueuedTask("document:process", "default", task.encode())) is None
            assert ids == await db.fetch("SELECT id FROM chunks WHERE deleted_at IS NULL ORDER BY id")
            assert await db.fetchval("SELECT count(*) FROM rag_tasks") == 1
            assert await container.create_knowledge_post_process_service().consume_one()
            assert (await svc.repo.get_knowledge_by_id(doc.id)).parse_status == "completed"
            assert not await db.fetchval("SELECT count(*) FROM rag_tasks")
            with pytest.raises(DocumentRejected):
                await svc.import_document(kb.id, file_url="http://localhost/test.html", file_type="md")
    asyncio.run(run())


def test_pg_direct_link_retry_and_atomic_image_handoff(tmp_path, monkeypatch):
    async def run():
        async with _database() as db:
            kb = replace(KB, vlm_config=VLMConfig(enabled=True, model_id="vlm"))
            container, svc = await pg_service(db, kb, tmp_path)
            text = ('正文里的图示如下。\n<table><tr><td><img src="data:image/png;base64,' +
                    base64.b64encode(png()).decode() + '" alt="plot"></td></tr></table>')
            headers = httpx.Headers({"Content-Disposition": 'attachment; filename="demo.md"'})
            mock = AsyncMock(return_value=(text.encode(), headers))
            monkeypatch.setattr(document_sources, "_download", mock)
            monkeypatch.setattr("shed_agent.RAG.indexing.knowledge_process._pinned_host", AsyncMock(return_value="192.0.2.1"))
            doc = await svc.import_document("kb", file_url="https://example.org/download", file_type="md",
                                            overrides=KnowledgeProcessOverrides(summary_enabled=False))
            with monkeypatch.context() as patch:
                patch.setattr(svc.task_queue, "enqueue_in_transaction", AsyncMock(side_effect=OSError("outbox")))
                assert await svc.consume_one()
            stored = await svc.repo.get_knowledge_by_id(doc.id)
            assert stored.file_name == "demo.md" and stored.file_hash == sha256(text.encode()).hexdigest()
            assert stored.parse_status == "processing" and stored.enable_status == "disabled"
            assert not await db.fetchval("SELECT count(*) FROM rag_multimodal_pending")
            assert not await db.fetchval("SELECT count(*) FROM rag_document_images")
            assert await db.fetchval("SELECT retry_count FROM rag_tasks") == 1
            await db.execute("UPDATE rag_tasks SET available_at=now()")
            assert await svc.consume_one()
            mock.assert_awaited_once()
            assert await db.fetchval("SELECT pending FROM rag_multimodal_pending") == 1
            image = await db.fetchval("SELECT serving_url FROM rag_document_images")
            assert await svc.file_service.get_file(image) == png()
            assert await db.fetchval("SELECT task_type FROM rag_tasks") == "image:multimodal"
            assert image in await db.fetchval("SELECT content FROM chunks WHERE deleted_at IS NULL")
            from shed_agent.RAG.tests.test_image_multimodal import service
            worker = container.create_image_multimodal_service(storage_root=tmp_path, pipeline=service().pipeline)
            assert await worker.consume_one()
            assert await db.fetchval("SELECT task_type FROM rag_tasks") == "knowledge:post_process"
            assert await container.create_knowledge_post_process_service().consume_one()
            assert (await svc.repo.get_knowledge_by_id(doc.id)).parse_status == "completed"
    asyncio.run(run())


def test_pg_real_pdf_offline(tmp_path):
    async def run():
        pymupdf = pytest.importorskip("pymupdf")
        async with _database() as db:
            kb = replace(KB, chunking_config=ChunkingConfig(parser_engine_rules=(
                ParserEngineRule(file_types=("pdf",), engine="pymupdf"),
            )))
            _, svc = await pg_service(db, kb, tmp_path)
            path = tmp_path / "offline.pdf"
            with pymupdf.open() as pdf:
                page = pdf.new_page()
                page.insert_text((60, 120), "A local research paper with enough selectable text for a simple test.")
                pdf.save(path)
            doc = await svc.import_document("kb", path)
            assert await svc.consume_one()
            row = await db.fetchrow("SELECT content,source_locators FROM chunks WHERE deleted_at IS NULL")
            assert row and "local research" in row["content"]
            loc = json.loads(row["source_locators"])[0]
            assert loc["page"] == 1 and loc["source_hash"] == doc.file_hash
    asyncio.run(run())


def test_live_document_worker_writes_matching_pg_and_es_ids(tmp_path):
    async def run():
        cfg = live_elasticsearch_settings()
        async with _database() as db, open_elasticsearch(cfg) as store:
            await install_chunk_schema(db)
            kb = KnowledgeBase(id="papers", embedding_model_id="embedding")
            await PostgresKnowledgeBaseRepository(db).save_knowledge_base(kb)
            es = await ElasticsearchRetrieveRepository.open(store, number_of_replicas=0)
            try:
                container = RagContainer(db, store, RagPrompts.load(), es)
                svc = container.create_knowledge_service(storage_root=tmp_path, models=model_service())
                path = tmp_path / "study.md"
                path.write_bytes(b"Statistical inference in a local study.")
                doc = await svc.import_document(kb.id, path, overrides=KnowledgeProcessOverrides(summary_enabled=False))
                assert await svc.consume_one()
                assert await container.create_knowledge_post_process_service().consume_one()
                stored = await svc.repo.get_knowledge_by_id(doc.id)
                assert stored.parse_status == "completed" and stored.storage_size > 0
                (await store.client.post(f"{store.index}/_refresh")).raise_for_status()
                hit, = (await store.search({"query": {"match": {"content": "inference"}}}))["hits"]["hits"]
                assert hit["_id"] == await db.fetchval("SELECT id FROM chunks WHERE knowledge_id=$1", doc.id)
                assert hit["_source"]["knowledge_id"] == doc.id
            finally:
                (await store.client.delete(store.index)).raise_for_status()
    asyncio.run(run())
