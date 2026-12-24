"""单图处理、存储状态和向量分流回归。模型只使用测试替身。"""

import asyncio
import base64
import hashlib
import json
from dataclasses import replace
from unittest.mock import AsyncMock, Mock, call

import httpx
import pytest

from shed_agent.RAG import (
    CompositeIndexEngine, ElasticsearchRetrieveRepository, ElasticsearchStore,
    ImageEmbedder, ImageExtractionError, ImageInfo, ImageMultimodalPayload, ImageMultimodalService,
    InvalidSourceImageError, KeywordsVectorHybridRetrieveEngineService, Knowledge, KnowledgeBase,
    KnowledgeProcessOverrides, LocalFileService, LocalTaskQueue, ParsedChunk,
    PostgresChunkRepository, PostgresSearchResultRepository, RagContainer, RetrieveParams, RetrieverType,
    SmartOCRPipeline, SourceLocator, SourceType, StoredImage, VLMConfig, build_image_multimodal_payloads,
    build_vlm_ocr_prompt, enqueue_image_multimodal_tasks, install_chunk_schema, open_elasticsearch,
)
from shed_agent.RAG.multimodal.image_multimodal import IMAGE_SOURCE_MAX_ORDINAL, set_image_source_attrs
from shed_agent.RAG.ingest.document_source import DocumentRejected
from shed_agent.RAG.retrieval.image_evidence import image_infos
from shed_agent.RAG.retrieval.imageprep import ImageLimits
from shed_agent.RAG.tests.live_elasticsearch import live_elasticsearch_settings
from shed_agent.RAG.tests.test_postgres_search_result_repository import _database

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
)
OBSERVATION = "contain.text: block\ncontain.data_visual: true\nDESCRIPTION: A blue chart."
KB = KnowledgeBase(id="kb", embedding_model_id="model", image_vector_enabled=True)
PAYLOAD = ImageMultimodalPayload(
    knowledge_id="doc", knowledge_base_id="kb", language="en-US", chunk_id="parent",
    image_url="local://images/plot.png", counter_batch="batch",
    image_source_type="document", image_index=0,
    source_locators=(SourceLocator(type="pdf", page=3, bbox=(0.1, 0.2, 0.6, 0.7)), SourceLocator(type="pdf", page=2)),
)


def service():
    vlm = Mock(observe=AsyncMock(return_value=OBSERVATION), ocr=AsyncMock(return_value="SALES 2026"))
    embedder = Mock(spec=ImageEmbedder, get_dimensions=Mock(return_value=2))
    embedder.accepts_images.return_value = True
    embedder.image_limits.return_value = ImageLimits()
    embedder.batch_embed_with_pool = AsyncMock(side_effect=lambda model, texts: [[1.0, 0.0] for _ in texts])
    embedder.batch_embed_images = AsyncMock(return_value=[[0.0, 1.0]])
    return ImageMultimodalService(
        chunk_repo=Mock(create_chunks=AsyncMock(), mark_chunks_indexed=AsyncMock()),
        pipeline=SmartOCRPipeline(captioner=vlm, ocrer=vlm),
        file_service=Mock(get_file=AsyncMock(return_value=PNG)),
        models=Mock(get_embedding_model=AsyncMock(return_value=embedder)),
        index_engine=KeywordsVectorHybridRetrieveEngineService(Mock(batch_save=AsyncMock())),
    )


def test_local_storage_through_real_elasticsearch_bulk_format(tmp_path):
    async def run():
        sent = []

        def respond(request):
            if request.url.path == "/papers/_mapping":
                assert json.loads(request.content)["properties"]["embedding"] == {"type": "dense_vector", "dims": 2}
            else:
                assert request.url.path == "/papers/_bulk"
                sent.append([json.loads(line) for line in request.content.splitlines()[1::2]])
            return httpx.Response(200, json={"errors": False})

        async with httpx.AsyncClient(base_url="http://test", transport=httpx.MockTransport(respond)) as client:
            base = service()
            store = ElasticsearchStore(client, "papers")
            reader = Mock(preprocess_image=AsyncMock(return_value=(b"rectified", False)))
            container = RagContainer(Mock(), store, Mock(), ElasticsearchRetrieveRepository(store))
            svc = container.create_image_multimodal_service(
                pipeline=replace(base.pipeline, preprocessor=reader), models=base.models, storage_root=tmp_path,
            )
            assert isinstance(svc.chunk_repo, PostgresChunkRepository)
            svc = replace(svc, chunk_repo=base.chunk_repo)
            url = await svc.file_service.save_bytes(PNG, "plot.png")
            payload = replace(PAYLOAD, image_url=url, image_pipeline_params={"smartocr.preprocess.mode": "always"})
            result = await svc.process_image(payload, KB)
            assert result.outcome == "done" and result.indexed and result.image_vector == "indexed"
            assert [len(rows) for rows in sent] == [2, 1]
            assert [row["content"] for row in sent[0]] == ["SALES 2026", "A blue chart."]
            assert all(row["source_type"] == SourceType.CHUNK and row["embedding"] == [1, 0] for row in sent[0])
            vector, = sent[1]
            assert vector["source_type"] == SourceType.IMAGE and vector["embedding"] == [0, 1]
            assert vector["content"] == "A blue chart."
            model = svc.models.get_embedding_model.return_value
            model.batch_embed_with_pool.assert_awaited_once_with(model, ["SALES 2026", "A blue chart."])
            assert model.batch_embed_images.await_args.args[0][0].data == PNG
            svc.pipeline.ocrer.ocr.assert_awaited_once_with(b"rectified", build_vlm_ocr_prompt(""), thinking=False)
            text, vector_insert = svc.chunk_repo.create_chunks.await_args_list
            original = text.args[0]
            child, = vector_insert.args[0]
            assert original == result.text_chunks and child.chunk_type == "image_vector"
            assert [c.chunk_type for c in original] == ["image_ocr", "image_caption"]
            assert all(c.source_locators == payload.source_locators for c in original)
            assert svc.chunk_repo.mark_chunks_indexed.await_args_list == [
                call([c.id for c in original]), call([child.id]),
            ]
            all_chunks = (*original, child)
            assert all(c.flags == 1 and c.status == 2 and c.parent_chunk_id == "parent" for c in all_chunks)
            assert len({c.id for c in all_chunks}) == 3
            for chunk, doc in zip(all_chunks, [*sent[0], vector], strict=True):
                assert chunk.id == doc["source_id"] == doc["chunk_id"]
                assert doc["is_enabled"] and doc["knowledge_id"] == "doc" and doc["knowledge_base_id"] == "kb"
                info, = image_infos(chunk.image_info)
                assert info == result.image_info and info.url == info.original_url == url
                assert info.sha256 == hashlib.sha256(PNG).hexdigest()
                assert info.attrs == {
                    "schema": "attrs/2", "source": {"schema": "attrs/2", "prompt": "observe/1"},
                    "attrs": {"contain.text": "block", "contain.data_visual": True, "source.page": 2, "source.image_index": 0},
                }
            assert "source.page" not in result.extraction.attrs
            assert not child.source_locators

    asyncio.run(run())


def test_snapshot_matches_producer_and_is_independent_of_later_changes():
    async def run():
        paper = Knowledge(id="doc", knowledge_base_id="kb")
        paper.set_process_overrides(KnowledgeProcessOverrides(
            image_pipeline_params={"smartocr.ocr.thinking_enabled": True},
            image_vector_enabled=False,
        ))
        image = StoredImage(
            original_ref="plot.png", serving_url=PAYLOAD.image_url, mime_type="image/png", source_locators=PAYLOAD.source_locators,
        )
        parent = ParsedChunk(f"![Plot]({image.serving_url})", chunk_id="parent")
        queue = LocalTaskQueue()
        await enqueue_image_multimodal_tasks(queue, paper, KB, [image], [parent], {})
        batch, count = queue.pending[paper.id]
        snapshot, = build_image_multimodal_payloads(paper, KB, [image], [parent], {}, counter_batch=batch)
        assert snapshot.image_pipeline_id == "smartocr" and snapshot.image_attrs_enabled
        assert count == 1 and json.loads(queue.tasks.get_nowait().payload) == json.loads(json.dumps(snapshot.to_dict()))
        paper.set_process_overrides(None)
        svc = service()
        result = await svc.process_image(snapshot, KB)
        assert result.text_chunks[0].parent_chunk_id == parent.chunk_id and not result.image_vector
        svc.pipeline.ocrer.ocr.assert_awaited_once_with(PNG, build_vlm_ocr_prompt(""), thinking=True)
        assert queue.pending[paper.id] == (batch, 1)
        with pytest.raises(ValueError, match="different knowledge base"):
            await svc.process_image(snapshot, KnowledgeBase(id="other"))
        svc.file_service.get_file.assert_awaited_once()

    asyncio.run(run())


def test_old_manual_switches_cannot_disable_smartocr_or_its_children():
    svc = service()
    old = replace(
        PAYLOAD, image_pipeline_id="default", image_attrs_enabled=False,
        image_pipeline_params={"default.caption_enabled": False, "default.ocr_enabled": False},
    )
    result = asyncio.run(svc.process_image(old, KB))
    svc.pipeline.captioner.observe.assert_awaited_once()
    svc.pipeline.ocrer.ocr.assert_awaited_once()
    assert [chunk.chunk_type for chunk in result.text_chunks] == ["image_ocr", "image_caption"]
    assert result.image_vector == "indexed"


def test_no_text_observation_keeps_caption_and_vector_without_ocr():
    svc = service()
    svc.pipeline.captioner.observe.return_value = (
        "contain.text: none\ncontain.data_visual: false\nDESCRIPTION: A tree."
    )
    result = asyncio.run(svc.process_image(PAYLOAD, KB))
    svc.pipeline.ocrer.ocr.assert_not_awaited()
    caption, = result.text_chunks
    vector, = svc.chunk_repo.create_chunks.await_args.args[0]
    assert caption.chunk_type == "image_caption" and vector.chunk_type == "image_vector"
    assert caption.content == vector.content == "A tree." and result.image_vector == "indexed"


def test_source_evidence_is_authoritative_and_bounded():
    attrs = {"source.page": 1, "source.image_index": 9, "contain.text": "sparse"}
    info = ImageInfo(attrs={"attrs": attrs})
    set_image_source_attrs(info, replace(PAYLOAD, image_index=-1, source_locators=(
        SourceLocator(type="text", page=2), SourceLocator(type="pdf", page=0),
        SourceLocator(type="pdf", page=IMAGE_SOURCE_MAX_ORDINAL + 1),
    )))
    assert info.attrs == {"schema": "attrs/2", "attrs": {"contain.text": "sparse"}}
    assert attrs["source.page"] == 1
    assert "image_vector_enabled" not in PAYLOAD.to_dict()
    assert replace(PAYLOAD, image_vector_enabled=False).to_dict()["image_vector_enabled"] is False
    assert "image_local_path" not in PAYLOAD.to_dict()


@pytest.mark.parametrize("url,exc", [
    ("https://example.org/no-download", InvalidSourceImageError), ("file:///private", InvalidSourceImageError),
    ("local://../escape.png", DocumentRejected), ("local://missing.png", FileNotFoundError),
    ("local://bad.png", InvalidSourceImageError),
])
def test_invalid_or_unreadable_source_never_reaches_models(tmp_path, url, exc):
    (tmp_path / "bad.png").write_bytes(b"<html>not an image</html>")
    svc = replace(service(), file_service=LocalFileService(tmp_path))
    with pytest.raises(exc):
        asyncio.run(svc.process_image(replace(PAYLOAD, image_url=url), KB))
    svc.pipeline.captioner.observe.assert_not_awaited()
    svc.chunk_repo.create_chunks.assert_not_awaited()


def test_scanned_page_uses_its_prompt_and_never_indexes_image():
    svc = service()
    cfg = VLMConfig(description_language="Chinese", custom_instructions="FOO")
    p = replace(PAYLOAD, image_source_type="scanned_pdf", image_pipeline_params={"smartocr.ocr.thinking_enabled": True})
    result = asyncio.run(svc.process_image(p, KB, vlm_config=cfg))
    assert "FOO" in svc.pipeline.captioner.observe.await_args.args[1]
    svc.pipeline.ocrer.ocr.assert_awaited_once_with(PNG, build_vlm_ocr_prompt("scanned_pdf"), thinking=True)
    assert result.indexed and result.image_vector == "skipped: scanned page"
    svc.models.get_embedding_model.return_value.batch_embed_images.assert_not_awaited()


def test_ocr_failure_is_partial_only_with_a_caption():
    svc = service()
    svc.pipeline.ocrer.ocr.return_value = "| --- | --- |"
    result = asyncio.run(svc.process_image(PAYLOAD, KB))
    assert result.outcome == "partial_failure" and result.image_vector == "indexed"
    assert result.extraction.rejection_reason == "no_readable_content"
    caption, = result.text_chunks
    assert caption.chunk_type == "image_caption" and not result.image_info.ocr_text

    svc = service()
    svc.pipeline.captioner.observe.return_value = "contain.text: block"
    svc.pipeline.ocrer.ocr.return_value = ""
    with pytest.raises(ImageExtractionError) as exc:
        asyncio.run(svc.process_image(PAYLOAD, KB))
    assert exc.value.result.ocr_error_code == "OCR_INVALID_OUTPUT"
    svc.chunk_repo.create_chunks.assert_not_awaited()


def test_first_model_error_is_preserved_when_nothing_survives():
    svc = service()
    cause = OSError("unavailable")
    svc.pipeline.captioner.observe.side_effect = cause
    svc.pipeline.ocrer.ocr.side_effect = RuntimeError()
    with pytest.raises(ImageExtractionError) as exc:
        asyncio.run(svc.process_image(PAYLOAD, KB))
    assert exc.value.__cause__ is cause
    svc.chunk_repo.create_chunks.assert_not_awaited()


@pytest.mark.parametrize("attrs,params,failed", [
    ("contain.text: none\ncontain.data_visual: false", {}, False),
    ("", {}, False), ("", {"smartocr.ocr_on_unobserved": False}, True),
])
def test_no_content_and_observation_failure(attrs, params, failed):
    svc = service()
    svc.pipeline.captioner.observe.return_value = attrs
    svc.pipeline.ocrer.ocr.return_value = "No text content."
    p = replace(PAYLOAD, image_pipeline_params=params)
    if failed:
        with pytest.raises(ImageExtractionError):
            asyncio.run(svc.process_image(p, KB))
    else:
        assert asyncio.run(svc.process_image(p, KB)).outcome == "skipped_no_content"
    svc.chunk_repo.create_chunks.assert_not_awaited()
    svc.models.get_embedding_model.assert_not_awaited()


def test_failed_observation_survives_with_ocr_and_drives_vector_context():
    svc = service()
    svc.pipeline.captioner.observe.side_effect = OSError()
    result = asyncio.run(svc.process_image(PAYLOAD, KB))
    assert result.outcome == "done" and result.image_vector == "indexed"
    ocr, = result.text_chunks
    assert ocr.chunk_type == "image_ocr" and not result.image_info.caption
    assert result.image_info.attrs["attrs"] == {"source.page": 2, "source.image_index": 0}
    vector, = svc.chunk_repo.create_chunks.await_args.args[0]
    assert vector.content == ocr.content and vector.image_info == ocr.image_info


@pytest.mark.parametrize("kb_enabled,override,vector_enabled,capable,expected", [
    (True, False, True, True, False), (False, True, True, True, True),
    (False, None, True, True, False), (True, None, True, True, True),
    (True, True, False, True, False), (True, True, True, False, False),
])
def test_vector_eligibility(kb_enabled, override, vector_enabled, capable, expected):
    kb = KnowledgeBase(id="kb", vector_enabled=vector_enabled, image_vector_enabled=kb_enabled)
    svc = service()
    model = svc.models.get_embedding_model.return_value
    model.accepts_images.return_value = capable
    result = asyncio.run(svc.process_image(replace(PAYLOAD, image_vector_enabled=override), kb))
    assert result.image_vector == ("indexed" if expected else "") and result.indexed
    assert model.batch_embed_images.await_count == int(expected)
    assert model.batch_embed_with_pool.await_count == int(vector_enabled)


def test_keyword_image_chunks_do_not_resolve_embedding_models():
    svc = service()
    kb = replace(KB, vector_enabled=False)
    result = asyncio.run(svc.process_image(PAYLOAD, kb))
    svc.models.get_embedding_model.assert_not_awaited()
    infos, params = svc.index_engine.repository.batch_save.await_args.args
    assert result.indexed and not result.image_vector and params == {}
    assert [info.content for info in infos] == ["SALES 2026", "A blue chart."]


def test_no_index_channels_marks_stored_chunks_and_does_not_resolve_models():
    svc = service()
    result = asyncio.run(svc.process_image(PAYLOAD, KnowledgeBase(id="kb", vector_enabled=False, keyword_enabled=False)))
    svc.models.get_embedding_model.assert_not_awaited()
    assert all(chunk.status == 2 for chunk in result.text_chunks)
    svc.chunk_repo.mark_chunks_indexed.assert_awaited_once()


@pytest.mark.parametrize("vectors", [[], [[]], [[1, 2, 3]], [[1, 2], [3, 4]]])
def test_malformed_image_embeddings_do_not_create_vector_rows(vectors):
    svc = service()
    svc.models.get_embedding_model.return_value.batch_embed_images.return_value = vectors
    result = asyncio.run(svc.process_image(PAYLOAD, KB))
    assert result.indexed and result.image_vector.startswith("failed:")
    svc.chunk_repo.create_chunks.assert_awaited_once()
    assert all(c.status == 2 for c in result.text_chunks)


def test_persistence_and_index_failures_have_different_boundaries():
    svc = service()
    svc.chunk_repo.create_chunks.side_effect = OSError("database")
    with pytest.raises(OSError, match="database"):
        asyncio.run(svc.process_image(PAYLOAD, KB))
    svc.models.get_embedding_model.assert_not_awaited()

    svc = service()
    svc.index_engine.repository.batch_save.side_effect = OSError("text index")
    result = asyncio.run(svc.process_image(PAYLOAD, KB))
    assert not result.indexed and all(c.status == 0 for c in result.text_chunks)
    svc.models.get_embedding_model.return_value.batch_embed_images.assert_not_awaited()
    svc.chunk_repo.mark_chunks_indexed.assert_not_awaited()

    svc = service()
    svc.index_engine.repository.batch_save.side_effect = [None, OSError("vector index")]
    result = asyncio.run(svc.process_image(PAYLOAD, KB))
    assert result.indexed and result.image_vector.startswith("failed:")
    vector, = svc.chunk_repo.create_chunks.await_args.args[0]
    assert vector.chunk_type == "image_vector" and vector.status == 0
    svc.chunk_repo.mark_chunks_indexed.assert_awaited_once()


def test_precomputed_vectors_only_reach_vector_writers_in_original_order():
    async def run():
        svc = service()
        model = svc.models.get_embedding_model.return_value
        repo = svc.index_engine.repository
        other = Mock(batch_index=AsyncMock(), batch_index_vectors=AsyncMock())
        engine = CompositeIndexEngine({RetrieverType.VECTOR: svc.index_engine, RetrieverType.KEYWORDS: other, "extra": other})
        resolve = AsyncMock(return_value=engine)
        result = await replace(svc, resolve_index_engine=resolve).process_image(PAYLOAD, replace(KB, vector_store_id="store"))
        assert result.image_vector == "indexed"
        resolve.assert_awaited_once_with("store")
        other.batch_index.assert_awaited_once()
        other.batch_index_vectors.assert_not_awaited()
        info, = repo.batch_save.await_args.args[0]
        with pytest.raises(ValueError, match="appears twice"):
            await engine.batch_index_vectors(model, [info, info], [[1, 0], [0, 1]])
        with pytest.raises(ValueError, match="embeddings"):
            await engine.batch_index_vectors(model, [info], [])
        assert repo.batch_save.await_count == 2
        repo.batch_save.reset_mock()
        infos = [replace(info, source_id=str(i)) for i in range(201)]
        await engine.batch_index_vectors(model, infos, [[1, i] for i in range(201)])
        assert repo.batch_save.await_count == 6
        for rows, params in (c.args for c in repo.batch_save.await_args_list):
            assert params["embedding"] == {row.source_id: [1, int(row.source_id)] for row in rows}
        model.batch_embed_with_pool.assert_awaited_once()

    asyncio.run(run())


def test_postgres_image_roundtrip_and_status_update():
    async def run():
        async with _database() as db:
            await install_chunk_schema(db)
            await install_chunk_schema(db)
            svc = replace(service(), chunk_repo=PostgresChunkRepository(db))
            result = await svc.process_image(PAYLOAD, KB)
            rows = await db.fetch("SELECT id, chunk_type, flags, status, image_info FROM chunks")
            assert len(rows) == 3
            assert {row["chunk_type"] for row in rows} == {"image_ocr", "image_caption", "image_vector"}
            assert all(row["flags"] == 1 and row["status"] == 2 for row in rows)
            assert all(image_infos(row["image_info"]) == [result.image_info] for row in rows)
            children = await PostgresSearchResultRepository(db).list_chunks_by_parent_ids(["parent"])
            assert len(children) == 3
            for child in children:
                if child.source.chunk_type != "image_vector":
                    assert child.source.source_locators == PAYLOAD.source_locators
            cid = result.text_chunks[0].id
            await db.execute("UPDATE chunks SET status=0, content='edited', content_revision=7 WHERE id=$1", cid)
            await svc.chunk_repo.mark_chunks_indexed([cid])
            assert tuple(await db.fetchrow("SELECT status,content,content_revision FROM chunks WHERE id=$1", cid)) == (2, "edited", 7)

    asyncio.run(run())


def test_live_default_pipeline_indexes_and_recalls_all_three_children(tmp_path):
    async def run():
        settings = live_elasticsearch_settings()
        async with _database() as db, open_elasticsearch(settings) as store:
            await install_chunk_schema(db)
            es = await ElasticsearchRetrieveRepository.open(store, number_of_replicas=0)
            try:
                files = LocalFileService(tmp_path)
                url = await files.save_bytes(PNG, "plot.png")
                image = StoredImage(original_ref="plot.png", serving_url=url, mime_type="image/png")
                parent = ParsedChunk(f"![Plot]({url})", chunk_id="parent")
                paper = Knowledge(id="doc", knowledge_base_id="kb", file_type="md")
                kb = replace(KB, vlm_config=VLMConfig(enabled=True, model_id="vlm"))
                snapshot, = build_image_multimodal_payloads(paper, kb, [image], [parent], {})
                assert snapshot.image_pipeline_id == "smartocr" and snapshot.chunk_id == parent.chunk_id
                svc = replace(service(), file_service=files, chunk_repo=PostgresChunkRepository(db),
                              index_engine=KeywordsVectorHybridRetrieveEngineService(es))
                result = await svc.process_image(snapshot, kb)
                assert result.indexed and result.image_vector == "indexed"
                (await store.client.post(f"{store.index}/_refresh")).raise_for_status()
                query = RetrieveParams(retriever_type=RetrieverType.VECTOR, embedding=(0, 1),
                                       knowledge_ids=("doc",), top_k=10, threshold=0.9)
                hits, = await es.retrieve(query)
                hit, = hits.results
                assert hit.source_type == SourceType.IMAGE
                texts, = await es.retrieve(replace(query, embedding=(1, 0)))
                assert {h.chunk_id for h in texts.results} == {c.id for c in result.text_chunks}
                assert all(h.source_type == SourceType.CHUNK for h in texts.results)
                ids = [hit.chunk_id, *(h.chunk_id for h in texts.results)]
                rows = await PostgresSearchResultRepository(db).list_chunks_by_ids(ids)
                assert {row.source.chunk_type: row.source.text for row in rows} == {
                    "image_ocr": "SALES 2026", "image_caption": "A blue chart.", "image_vector": "A blue chart.",
                }
                assert all(row.source.parent_chunk_id == parent.chunk_id for row in rows)
                assert all(image_infos(row.source.image_info) == [result.image_info] for row in rows)
            finally:
                (await store.client.delete(store.index)).raise_for_status()

    asyncio.run(run())
