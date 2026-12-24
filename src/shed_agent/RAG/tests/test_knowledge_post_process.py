"""离线验证编排、模型输入和索引。设置 RAG_TEST_POSTGRES_DSN 时在独立 schema 中验证实际 SQL。"""

import asyncio
import json
from dataclasses import replace
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from shed_agent.RAG import (
    ChatMessage, DocumentProcessPayload, ElasticsearchRetrieveRepository, Knowledge, KnowledgeBase, KnowledgeBaseProfileConfig,
    KnowledgePostProcessPayload,
    KnowledgePostProcessService, KnowledgeProcessOverrides, KnowledgeService, LocalTaskQueue, PostProcessKnowledgeBase,
    PostgresKnowledgeBaseRepository, PostgresPostProcessRepository, PostgresTaskQueue, QuestionGenerationConfig,
    QueuedTask, RagContainer, RagPrompts, ShedPostProcessModels, SkipPostProcessRetry, StoredChunk, enqueue_knowledge_post_process_task,
    install_chunk_schema, resolve_process_config,
)
from shed_agent.RAG.chat_pipeline.qa_resolution import QAModel
from shed_agent.RAG.post_process.knowledge_post_process import decode_task, plan_subtasks, release_subtask_slot
from shed_agent.RAG.post_process.knowledgebase_profile import build_profile_aggregate
from shed_agent.RAG.post_process.post_process_content import (
    chunk_has_extractable_text, completion_budget, enrich_content, merge_text_chunks, parse_document_summary,
    parse_generated_questions, sample_long_content,
)
from shed_agent.RAG.post_process.post_process_models import ROUTES
from shed_agent.RAG.post_process.post_process_generation import GenerationService
from shed_agent.RAG.retrieval.engine_factory import ElasticsearchStore
from shed_agent.RAG.tests.test_postgres_search_result_repository import _database
from shed_agent.RAG.type.qa import ChatResponse


def paper(**kwargs):
    return Knowledge(id="doc", knowledge_base_id="kb", parse_status="processing", parse_attempt=2, title="Title", **kwargs)


def text(i=0, value="Long enough text to summarize.", **kwargs):
    return StoredChunk(id=f"c{i}", chunk_index=i, start_at=i * 100, end_at=i * 100 + len(value),
                       knowledge_id="doc", knowledge_base_id="kb", content=value, **kwargs)


def post(attempt=2):
    return QueuedTask("knowledge:post_process", "postprocess", json.dumps({
        "knowledge_id": "doc", "knowledge_base_id": "kb", "attempt": attempt, "language": "en",
    }).encode())


def test_shed_models_preserve_provider_options_and_finish_reason():
    from shed_llm import Message, Response

    async def run():
        llm = Mock(model="chat", achat=AsyncMock(return_value=Response(content="Short", model="chat", finish_reason="length")))
        llm.config.provider = "openai"
        embeddings = AsyncMock()
        models = ShedPostProcessModels({"q": llm}, embeddings=embeddings)
        assert (await models.get_model_by_id("q")).active and await models.get_model_by_id("missing") is None
        chat = await models.get_chat_model("q")
        messages = [ChatMessage(role="user", content="Input")]
        response = await chat.chat(messages, temperature=0.7, max_tokens=2048, thinking=False)
        assert response.finish_reason == "length" and response.content == "Short"
        llm.achat.assert_awaited_once_with([Message(role="user", content="Input")], temperature=0.7, max_tokens=2048)
        llm.config.provider = "anthropic"
        await chat.chat(messages, temperature=0.3, max_tokens=1024, thinking=False)
        assert llm.achat.call_args.kwargs["thinking"] == {"type": "disabled"}
        assert await models.get_embedding_model("e") is embeddings.get_embedding_model.return_value
        embeddings.get_embedding_model.assert_awaited_once_with("e")

    asyncio.run(run())


def library(**kwargs):
    return PostProcessKnowledgeBase(id="kb", summary_model_id="chat", embedding_model_id="emb", **kwargs)


def test_keyword_summary_and_questions_index_without_embedding_service():
    async def run():
        doc, chunk = paper(), text()
        kb = library(vector_enabled=False, question_generation_enabled=True)
        payload = KnowledgePostProcessPayload(knowledge_id=doc.id, knowledge_base_id=kb.id)
        summary, questions = plan_subtasks(payload, doc, kb, [chunk])
        repo = AsyncMock()
        repo.list_chunks_by_knowledge_id_and_types.return_value = [chunk]
        repo.subtask_pending.return_value = repo.save_questions.return_value = True
        repo.image_info_by_parent.return_value = {}
        models = AsyncMock()
        models.get_chat_model.return_value.chat.return_value = ChatResponse(content='["What is the result?"]')
        writer = AsyncMock()
        service = GenerationService(repo=repo, prompts=RagPrompts.load(), models=models, index_engine=writer)
        await service._index_summary(summary, doc, kb, text(1, "Generated summary", chunk_type="summary"))
        await service.process_question_generation(questions, doc, kb, retry=False)
        models.get_embedding_model.assert_not_awaited()
        assert writer.batch_index.await_count == 2
        for call in writer.batch_index.await_args_list:
            assert call.args[0] is None and call.args[2] == ["keywords"]

    asyncio.run(run())


def test_generated_summary_has_no_first_paragraph_parent():
    async def run():
        doc, kb = paper(), library(vector_enabled=False)
        paragraphs = [text(0, "First paragraph."), text(1, "Another result.")]
        payload = KnowledgePostProcessPayload(knowledge_id=doc.id, knowledge_base_id=kb.id)
        summary = plan_subtasks(payload, doc, kb, paragraphs)[0]
        repo, models, writer = AsyncMock(), AsyncMock(), AsyncMock()
        repo.list_chunks_by_knowledge_id_and_types.return_value = paragraphs
        repo.image_info_by_parent.return_value = {}
        repo.subtask_pending.return_value = repo.save_summary.return_value = True
        models.get_chat_model.return_value.chat.return_value = ChatResponse(content="Whole paper summary.")
        service = GenerationService(repo=repo, prompts=RagPrompts.load(), models=models, index_engine=writer)
        await service.process_summary_generation(summary, doc, kb, final=True)
        saved = repo.save_summary.await_args.args[-1]
        assert saved.chunk_type == "summary" and saved.knowledge_id == doc.id
        assert not saved.parent_chunk_id
        writer.batch_index.assert_awaited_once()

    asyncio.run(run())


def test_plan_filters_sorts_and_uses_boundary_ids_and_latest_attempt():
    doc = paper()
    kb = library(question_generation_enabled=True)
    payload = KnowledgePostProcessPayload(knowledge_id="doc", knowledge_base_id="kb")
    texts = [text(i) for i in reversed(range(41))]
    texts += [text(90, "![page](local://p(a).png)"), text(91, chunk_type="image_caption"),
              text(92, chunk_type="image_ocr"), text(93, chunk_type="parent_text")]
    summary, a, b, c = plan_subtasks(payload, doc, kb, texts)
    assert summary.slot == "summary" and a.question_count == 3 and a.attempt == 2
    assert len(a.chunk_ids) == 20 and a.chunk_ids[0] == "c0" and a.next_chunk_id == "c20"
    assert b.batch_index == 1 and b.prev_chunk_id == "c19" and b.next_chunk_id == "c40"
    assert c.prev_chunk_id == "c39" and c.chunk_ids == ("c40",) and not c.next_chunk_id
    assert not plan_subtasks(payload, doc, kb, texts[-1:])
    assert plan_subtasks(payload, doc, kb, texts[-3:-1]) == [summary]
    doc.set_process_overrides(KnowledgeProcessOverrides(
        summary_enabled=False, question_generation_config=QuestionGenerationConfig(enabled=True, question_count=15),
    ))
    assert plan_subtasks(payload, doc, replace(kb, vector_enabled=False), texts)[0].question_count == 10
    assert not plan_subtasks(payload, doc, replace(kb, vector_enabled=False, keyword_enabled=False), texts)
    with pytest.raises(SkipPostProcessRetry):
        plan_subtasks(payload, doc, kb, [replace(text(), knowledge_id="other")])


@pytest.mark.parametrize("content", [
    "![a](local://img(1).png)", '<img src="local://img.png">', "<image><image_original>link</image_original></image>",
])
def test_placeholder(content):
    assert not chunk_has_extractable_text(content)
    assert chunk_has_extractable_text(content + "正文")


def test_generation_helpers(monkeypatch):
    info = json.dumps([dict(url="pic", caption="CAP", ocr_text="OCR")])
    assert enrich_content("![page](pic)", [info], summary=True) == (
        "![page](pic)\n<image_caption>CAP</image_caption>\n<image_ocr>OCR</image_ocr>")
    assert "OCR" not in enrich_content("文" * 200, [info], summary=True)
    assert "<image_original>![x](pic)</image_original>" in enrich_content("![x](pic)", [info])
    assert merge_text_chunks([text(1, "two"), text(0, "one", content_revision=1), text(3, is_enabled=False)]) == "one\n\ntwo"
    original = "文" * 9000 + "tail"
    sampled = sample_long_content(original)
    assert len(sampled) == 8192 and sampled.endswith("tail") and sampled.count("[...content omitted...]") == 2
    assert parse_generated_questions('<think>x</think>```json\n{"questions":[1,"什么是检索？"]}\n```', 3) == ["什么是检索？"]
    assert parse_generated_questions('{"questions":["cut off?', 3) == []
    assert parse_generated_questions("1. What is X?\n- What is Y?", 1) == ["What is X?"]
    monkeypatch.setenv("GENERATE_QUESTIONS_MAX_TOKENS", "-1")
    assert completion_budget("GENERATE_QUESTIONS_MAX_TOKENS") == 2048
    monkeypatch.setenv("GENERATE_QUESTIONS_MAX_TOKENS", "512")
    assert completion_budget("GENERATE_QUESTIONS_MAX_TOKENS") == 512
    assert parse_document_summary(ChatResponse(content="[1] prose", finish_reason="length")) == ("[1] prose", None)
    assert parse_document_summary(ChatResponse(content='{"summary":"Code ```x```"}')) == ("Code ```x```", None)
    assert parse_document_summary(ChatResponse(content='```json\n{"gist":" A  B ","topics":["x","X."]}\n```')) == (
        "A B", {"gist": "A B", "topics": ["x"]})
    for raw in ('{"summary":"ab"}', '["a"]', "\ufeff{", "<think>hidden</think>"):
        with pytest.raises(ValueError):
            parse_document_summary(ChatResponse(content=raw, finish_reason="max_tokens"))


def test_local_shortfall_and_cancelled_delivery():
    async def run():
        repo = AsyncMock()
        repo.get_knowledge_by_id.return_value = paper()
        repo.list_chunks_by_knowledge_id_and_types.return_value = [text(i) for i in range(23)]
        kb_repo = AsyncMock()
        kb_repo.get_knowledge_base_by_id.return_value = library(question_generation_enabled=True)
        queue = LocalTaskQueue()
        service = KnowledgePostProcessService(repo=repo, kb_repo=kb_repo, task_queue=queue)
        await queue.enqueue(QueuedTask("image:multimodal", "multimodal", b"{}"))
        await queue.enqueue(post())
        sent = queue.enqueue

        async def partial(task):
            if task.task_type == "summary:generation":
                raise OSError()
            await sent(task)

        queue.enqueue = partial
        await service.consume_one("postprocess")
        repo.finalize_subtask.assert_awaited_once()
        assert repo.finalize_subtask.call_args.args[0].slot == "summary"
        delivery = await queue.claim_task(ROUTES)
        assert delivery.max_retry == 3 and delivery.timeout_seconds == 1800
        assert b"Long enough" not in delivery.payload
        assert decode_task(delivery).next_chunk_id == "c20"
        assert await queue.claim_image()
        queue = LocalTaskQueue()
        service.task_queue = queue
        await queue.enqueue(post())
        started = asyncio.Event()

        async def blocked(task):
            started.set()
            await asyncio.Event().wait()

        queue.enqueue = blocked
        job = asyncio.create_task(service.consume_one())
        await started.wait()
        job.cancel()
        with pytest.raises(asyncio.CancelledError):
            await job
        assert repo.finalize_subtask.await_count == 4
        assert (await queue.claim_task(ROUTES)).retry_count == 0

    asyncio.run(run())


def test_local_skips_stale_and_other_statuses_and_retries_failed_handoff():
    async def run():
        queue, repo, kb_repo = LocalTaskQueue(), AsyncMock(), AsyncMock()
        kb_repo.get_knowledge_base_by_id.return_value = library()
        repo.list_chunks_by_knowledge_id_and_types.return_value = []
        svc = KnowledgePostProcessService(task_queue=queue, repo=repo, kb_repo=kb_repo)
        for status in ("deleting", "cancelled", "failed", "completed", "finalizing", "pending"):
            repo.get_knowledge_by_id.return_value = replace(paper(), parse_status=status)
            await svc.handle(post())
        repo.get_knowledge_by_id.return_value = paper()
        await svc.handle(post(1))
        repo.list_chunks_by_knowledge_id_and_types.assert_not_awaited()
        repo.complete_processing_without_subtasks.side_effect = OSError()
        await queue.enqueue(post())
        await svc.consume_one()
        assert not await svc.consume_one()
        assert (await queue.tasks.get()).retry_count == 1
        await queue.enqueue(replace(post(), payload=b"{"))
        await svc.consume_one()
        assert queue.failed_tasks[0][1] == "SkipPostProcessRetry"
    asyncio.run(run())


async def setup(db, kb, doc, chunks, *, queue=None):
    await install_chunk_schema(db)
    repo = PostgresPostProcessRepository(db)
    await repo.create_knowledge(doc)
    await repo.chunks.create_chunks(chunks)
    await PostgresKnowledgeBaseRepository(db).save_knowledge_base(kb)
    models = AsyncMock()
    models.get_model_by_id.return_value = QAModel(id="question")
    chat = models.get_chat_model.return_value
    writer = Mock(batch_index=AsyncMock())
    svc = RagContainer(db, Mock(), RagPrompts.load(), Mock()).create_knowledge_post_process_service(
        models=models, index_engine=writer, task_queue=queue,
    )
    return svc, chat, writer


def test_postgres_atomic_fanout_retry_duplicate_and_index(monkeypatch):
    async def run():
        async with _database() as db:
            doc = paper(custom_metadata={"author": "Shed"})
            kb = library(question_generation_config=QuestionGenerationConfig(
                enabled=True, model_id="question", custom_instructions="Use domain terminology.",
            ))
            chunks = [text(i, f"Study section {i}.", metadata={"keep": True}) for i in range(21)]
            chunks += [text(30, "OCR", chunk_type="image_ocr", parent_chunk_id="c0",
                            image_info='[{"url":"local://pic","ocr_text":"OCR","caption":"A caption"}]')]
            svc, chat, writer = await setup(db, kb, doc, chunks)
            await install_chunk_schema(db)
            await db.execute("ALTER TABLE rag_tasks ADD CONSTRAINT offline CHECK (queue <> 'question')")
            with pytest.raises(Exception, match="offline"):
                await svc.handle(post())
            assert (await svc.repo.get_knowledge_by_id("doc")).parse_status == "processing"
            assert not await db.fetchval("SELECT count(*) FROM rag_tasks")
            await db.execute("ALTER TABLE rag_tasks DROP CONSTRAINT offline")
            await asyncio.gather(*(svc.handle(post(0)) for _ in range(4)))
            status = await svc.repo.get_knowledge_by_id("doc")
            assert status.pending_subtasks_count == 3 and status.summary_status == "pending"
            assert await db.fetchval("SELECT count(*) FROM rag_tasks") == 3

            async def respond(messages, **options):
                assert not options["thinking"]
                if len(messages) == 2:
                    assert options == dict(temperature=0.3, max_tokens=1024, thinking=False)
                    assert messages[1].content.startswith("Document metadata:\nauthor: Shed\n\nDocument content:")
                    assert "<image_caption>A caption</image_caption>" in messages[1].content
                    return ChatResponse(content='{"summary":"Full summary","gist":"Short","topics":["A","a"]}')
                assert options == dict(temperature=0.7, max_tokens=2048, thinking=False)
                assert "<question_generation_business_instructions>\nUse domain terminology." in messages[0].content
                assert "Generate 3 questions" in messages[0].content
                return ChatResponse(content="What is this finding?")

            chat.chat.side_effect = respond
            await svc.consume_one("summary")
            status = await svc.repo.get_knowledge_by_id("doc")
            assert status.profile == {"gist": "Short", "topics": ["A"]}
            assert status.description == "Full summary" and status.summary_status == "completed"
            assert status.pending_subtasks_count == 2
            assert writer.batch_index.call_args.args[1][0].content == "# Summary\nShort\n\nFull summary"
            writer.batch_index.side_effect = [OSError(), None, None]
            assert await svc.consume_one("question")
            assert (await svc.repo.get_knowledge_by_id("doc")).pending_subtasks_count == 2
            original = writer.batch_index.call_args.args[1]
            assert len(original) == 20 and original[0].content == "Title\nWhat is this finding?"
            assert original[0].source_id.startswith("c0-q")
            assert "<image_ocr>OCR</image_ocr>" in chat.chat.call_args_list[1].args[0][0].content
            assert "<following_content>\nStudy section 20." in chat.chat.call_args.args[0][0].content
            assert await svc.consume_one("question")
            assert "<preceding_content>\nStudy section 19." in chat.chat.call_args.args[0][0].content
            await db.execute("UPDATE rag_tasks SET available_at=now()")
            task = await svc.task_queue.claim_task(ROUTES)
            assert task.retry_count == 1
            await svc.handle(task)
            await svc.handle(task)
            await svc.task_queue.settle_task(task)
            assert writer.batch_index.call_args.args[1] == original
            assert chat.chat.await_count == 22
            meta = json.loads(await db.fetchval("SELECT metadata FROM chunks WHERE id='c0'"))
            assert meta["keep"] and meta["generated_questions"][0]["content_revision"] == 0
            status = await svc.repo.get_knowledge_by_id("doc")
            assert status.parse_status == "completed" and status.pending_subtasks_count == 0
            assert not await db.fetchval("SELECT count(*) FROM rag_post_process_slots")
    monkeypatch.delenv("GENERATE_QUESTIONS_MAX_TOKENS", raising=False)
    asyncio.run(run())


def test_postgres_document_to_profile(tmp_path, monkeypatch):
    monkeypatch.setattr("shed_agent.RAG.post_process.knowledgebase_profile.time", lambda: 120)

    async def run():
        async with _database() as db:
            kb = library(keyword_enabled=False, vector_enabled=False,
                         profile_config=KnowledgeBaseProfileConfig(enabled=True), name="Lab")
            path = tmp_path / "paper.md"
            path.write_text("Document content for the profiling experiment.", encoding="utf-8")
            doc = replace(paper(file_type="md", file_name=path.name, file_path=path), parse_attempt=0, parse_status="pending")
            svc, chat, writer = await setup(db, kb, doc, [])
            payload = DocumentProcessPayload.from_knowledge(doc, resolve_process_config(kb), attempt=1)
            assert await KnowledgeService(repo=svc.repo).process_document(payload, kb, doc)
            assert await svc.consume_one()
            chat.chat.side_effect = [ChatResponse(content='{"summary":"Summary","gist":"Study","topics":["Lab"]}'),
                                     ChatResponse(content='{"gist":"Library","topics":["Lab","LAB"]}')]
            assert await svc.consume_one("summary")
            assert (await svc.repo.get_knowledge_by_id("doc")).parse_status == "completed"
            assert not await svc.consume_one()
            assert await db.fetchval("SELECT count(*) FROM rag_tasks WHERE task_type='kb:profile'") == 1
            await db.execute("UPDATE rag_tasks SET available_at=now()")
            assert await svc.consume_one()
            profile = await svc.kb_repo.get_generated_profile("kb")
            assert profile["gist"] == "Library" and profile["topics"] == ["Lab"]
            assert profile["stats"]["profiled_count"] == 1
            assert "Knowledge base name: Lab" in chat.chat.call_args.args[0][1].content
            assert "profiling experiment" not in chat.chat.call_args.args[0][1].content
            writer.batch_index.assert_not_awaited()
    asyncio.run(run())


@pytest.mark.parametrize("case", ["short", "error", "disabled", "stale", "cancel"])
def test_postgres_summary_terminal_paths(case):
    async def run():
        async with _database() as db:
            doc = paper()
            if case == "disabled":
                doc.set_process_overrides(KnowledgeProcessOverrides(summary_enabled=False))
            kb = KnowledgeBase(id="kb", summary_model_id="model", keyword_enabled=False, vector_enabled=False)
            svc, chat, _ = await setup(db, kb, doc, [text(0, "short" if case == "short" else "文" * 600)])
            await enqueue_knowledge_post_process_task(PostgresTaskQueue(db), doc)
            await svc.consume_one()
            if case == "disabled":
                result = await svc.repo.get_knowledge_by_id("doc")
                assert result.parse_status == "completed" and result.summary_status == "none"
                assert not await svc.consume_one()
                return

            async def generate(*args, **kwargs):
                if case == "error":
                    raise RuntimeError("secret unavailable")
                if case == "stale":
                    await db.execute("UPDATE chunks SET content_revision=1")
                if case == "cancel":
                    await db.execute("UPDATE knowledges SET parse_status='cancelled',summary_status='none'")
                return ChatResponse(content="stale")

            chat.chat.side_effect = generate
            assert await svc.consume_one()
            if case == "error":
                pending = await svc.repo.get_knowledge_by_id("doc")
                assert pending.summary_status == "pending" and pending.pending_subtasks_count == 1
                await db.execute("UPDATE rag_tasks SET available_at=now(),retry_count=max_retry")
                assert await svc.consume_one()
                assert "secret" not in await db.fetchval("SELECT failure FROM rag_tasks")
            if case == "short":
                chat.chat.assert_not_awaited()
            result = await svc.repo.get_knowledge_by_id("doc")
            assert result.description == ("文" * 500 if case == "error" else "")
            assert result.parse_status == ("cancelled" if case == "cancel" else "completed")
            assert result.summary_status == ("none" if case == "cancel" else "failed")
            assert result.pending_subtasks_count == 0
    asyncio.run(run())


def test_postgres_summary_bulk_retry_preserves_id_and_avoids_another_llm_call():
    async def run():
        docs = []

        def respond(request):
            assert request.url.path == "/papers/_bulk"
            action, doc = map(json.loads, request.content.splitlines())
            assert action["index"]["_id"] == doc["chunk_id"] == doc["source_id"]
            docs.append(doc)
            return httpx.Response(503 if len(docs) == 1 else 200, json={})

        async with _database() as db, httpx.AsyncClient(
            transport=httpx.MockTransport(respond), base_url="http://test",
        ) as client:
            base, chat, _ = await setup(db, library(vector_enabled=False), paper(), [text()])
            store = ElasticsearchStore(client, "papers")
            container = RagContainer(db, store, base.prompts, ElasticsearchRetrieveRepository(store))
            svc = container.create_knowledge_post_process_service(models=base.models)
            chat.chat.return_value = ChatResponse(content="Generated summary")
            await svc.handle(post())
            await svc.consume_one()
            assert await db.fetchval("SELECT retry_count FROM rag_tasks") == 1
            await db.execute("UPDATE rag_tasks SET available_at=now()")
            await svc.consume_one()
            assert len(docs) == 2 and docs[0] == docs[1]
            assert docs[0]["content"] == "# Summary\nGenerated summary"
            chat.chat.assert_awaited_once()
            assert (await svc.repo.get_knowledge_by_id("doc")).parse_status == "completed"
            assert await db.fetchval("SELECT count(*) FROM chunks WHERE chunk_type='summary'") == 1

    asyncio.run(run())


def test_postgres_duplicate_finalizers_and_superseded_tasks():
    async def run():
        async with _database() as db:
            svc, chat, _ = await setup(db, library(question_generation_enabled=True), paper(), [text()])
            await svc.handle(post())
            delivery = await svc.task_queue.claim_task(ROUTES)
            summary = decode_task(delivery)
            await asyncio.gather(*(release_subtask_slot(svc.repo, summary, failed=True) for _ in range(3)))
            result = await svc.repo.get_knowledge_by_id("doc")
            assert result.pending_subtasks_count == 1 and result.summary_status == "failed"
            old = await svc.task_queue.claim_task(ROUTES)
            await db.execute("UPDATE knowledges SET parse_attempt=3,parse_status='processing'")
            await svc.handle(post(3))
            await svc.handle(old)
            await release_subtask_slot(svc.repo, decode_task(old))
            assert (await svc.repo.get_knowledge_by_id("doc")).pending_subtasks_count == 2
            chat.chat.assert_not_awaited()
            await db.execute("UPDATE knowledges SET parse_status='cancelled'")
            await svc.consume_one()
            await svc.consume_one()
            result = await svc.repo.get_knowledge_by_id("doc")
            assert result.pending_subtasks_count == 0 and result.parse_status == "cancelled"

    asyncio.run(run())


def test_profile_aggregate_normalizes_and_limits():
    rows = [dict(id=str(i), title=str(i), file_name="", file_type=".PDF", tags=["AI"], created_at=None,
                 folder_path="lab/project", profile=dict(topics=["NLP"], gist=str(i), typical_question=str(i)))
            for i in range(100)]
    agg = build_profile_aggregate(rows)
    assert len(agg["sample_titles"]) == 60 and len(agg["sample_questions"]) == 40
    assert len(agg["sample_gists"]) == 20 and agg["stats"]["folders"] == ["lab"]
    assert agg["stats"]["raw_topics"] == [{"name": "NLP", "count": 100}]
    assert agg["hash"] == build_profile_aggregate(rows[::-1])["hash"]
