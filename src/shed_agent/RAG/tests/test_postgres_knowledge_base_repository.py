"""知识库批量加载和检索服务默认值。真实 PostgreSQL 测试使用独立 schema。"""

import asyncio
import json
from unittest.mock import AsyncMock, Mock

import pytest

from shed_agent.RAG import (
    AutoTagConfig, CompositeRetrieveEngine, FAQConfig, HybridSearchService, ImageProcessingConfig,
    KnowledgeBase, KnowledgeBaseNotFoundError,
    PostgresKnowledgeBaseRepository, PostProcessKnowledgeBase, QuestionGenerationConfig, RagContainer,
    RetrieverType, SearchKnowledgeBase, SearchParams, VLMConfig, install_chunk_schema,
)
from shed_agent.RAG.tests.test_postgres_search_result_repository import _database
from shed_agent.tools.search_papers import SearchPapersConfig, make_search_papers_tool


def test_batch_is_one_bound_query_and_errors_propagate():
    async def run():
        db = Mock(fetch=AsyncMock(return_value=[{"config": '{"id":"lib"}'}]))
        repo = PostgresKnowledgeBaseRepository(db)
        assert await repo.get_knowledge_bases_by_ids(()) == []
        db.fetch.assert_not_awaited()

        ids = ("lib", "missing", "lib", "x' OR true --")
        assert await repo.get_knowledge_bases_by_ids(ids) == [PostProcessKnowledgeBase(id="lib")]
        db.fetch.assert_awaited_once()
        query, values = db.fetch.await_args.args
        assert "ANY($1::varchar[])" in query and "deleted_at IS NULL" in query
        assert ids[-1] not in query and values == list(ids)

        db.fetch.return_value = [{"config": '{"id":"lib"}'}, {"config": '[]'}]
        with pytest.raises(ValueError, match="config"):
            await repo.get_knowledge_bases_by_ids(ids)

        db.fetch.side_effect = ConnectionError("offline")
        with pytest.raises(ConnectionError, match="offline"):
            await repo.get_knowledge_bases_by_ids(ids)

    asyncio.run(run())


def test_service_applies_defaults_without_changing_the_repository_snapshot():
    async def run():
        empty = SearchKnowledgeBase(id="old", knowledge_base_type="", vector_enabled=False, keyword_enabled=False)
        keyword = SearchKnowledgeBase(id="text", vector_enabled=False)
        wiki = KnowledgeBase(id="wiki", vector_enabled=False, keyword_enabled=False,
                             additional_capabilities=frozenset({"wiki"}))
        repo = Mock(get_knowledge_bases_by_ids=AsyncMock(return_value=[empty, keyword, wiki]))
        service = HybridSearchService(recall=Mock(), repo=repo, results=Mock())
        assert await service.get_knowledge_bases_by_ids([]) == []
        repo.get_knowledge_bases_by_ids.assert_not_awaited()
        ids = ("old", "text", "wiki", "missing")
        assert await service.get_knowledge_bases_by_ids(ids) == [
            SearchKnowledgeBase(id="old", vector_enabled=False, keyword_enabled=False), keyword, wiki,
        ]
        repo.get_knowledge_bases_by_ids.assert_awaited_once_with(ids)
        assert not empty.vector_enabled and not empty.keyword_enabled and empty.knowledge_base_type == ""

    asyncio.run(run())


def test_weknora_configuration_defaults_and_nested_switches():
    async def run():
        configs = [
            {
                "id": "doc", "type": "", "indexing_strategy": None, "profile_config": None,
                "auto_tag_config": {"enabled": True, "max_tags": 0, "skip_if_tagged": None},
                "faq_config": {"index_mode": "question_only"}, "vector_store_id": "",
                "chunking_config": {"chunk_size": 512, "chunk_overlap": 50, "separators": None},
                "question_generation_config": {"enabled": True}, "image_processing_config": {"image_vector_enabled": True},
                "storage_provider_config": {"provider": "__pending_env__"}, "cos_config": {"provider": " Local "},
            },
            {
                "id": "text", "indexing_strategy": {"keyword_enabled": True},
                "image_processing_config": {"image_vector_enabled": True},
                "auto_tag_config": {"max_tags": 99, "skip_if_tagged": False},
                "storage_provider_config": {"provider": " MinIO "}, "storage_config": {"provider": "local"},
            },
            {
                "id": "faq", "type": "faq", "indexing_strategy": {"vector_enabled": True},
                "faq_config": {"index_mode": "", "question_index_mode": "separate"},
                "auto_tag_config": {"enabled": True}, "profile_config": {"enabled": True},
            },
            {"id": "legacy", "type": "faq", "indexing_strategy": {"keyword_enabled": "invalid"}},
            {"id": "wiki", "type": "wiki", "indexing_strategy": {"wiki_enabled": True}},
            {"id": "zero", "indexing_strategy": {}},
        ]
        db = Mock(fetch=AsyncMock(return_value=[{"config": json.dumps(c)} for c in configs]))
        repo = PostgresKnowledgeBaseRepository(db)
        ids = [c["id"] for c in configs]
        doc, text, faq, legacy, wiki, zero = await repo.get_knowledge_bases_by_ids(ids)
        assert doc.knowledge_base_type == "document" and doc.vector_enabled and doc.keyword_enabled
        assert doc.chunking_config.chunk_size == 512 and doc.chunking_config.separators == ()
        assert doc.vector_store_id is None and doc.storage_provider == "local"
        assert doc.auto_tag_config == AutoTagConfig(enabled=True, max_tags=3, skip_if_tagged=True)
        assert doc.faq_config is None and doc.question_generation_enabled and doc.image_vector_enabled
        assert text.keyword_enabled and not text.vector_enabled and not text.image_vector_enabled
        assert text.storage_provider == "minio" and text.auto_tag_config == AutoTagConfig(max_tags=10, skip_if_tagged=False)
        assert faq.vector_enabled and not faq.keyword_enabled and faq.knowledge_base_type == "faq"
        assert faq.faq_config == FAQConfig(index_mode="question_answer", question_index_mode="separate")
        assert faq.auto_tag_config is None and not faq.profile_config.enabled
        assert legacy.faq_config == FAQConfig(index_mode="question_answer", question_index_mode="combined")
        assert legacy.vector_enabled and legacy.keyword_enabled
        assert wiki.supports_any({"wiki"}) and not wiki.vector_enabled and not wiki.keyword_enabled
        assert zero.vector_enabled and zero.keyword_enabled
        service = HybridSearchService(recall=Mock(), repo=repo, results=Mock())
        *_, wiki_view, zero_view = await service.get_knowledge_bases_by_ids(ids)
        assert wiki_view == wiki
        assert zero_view == zero

    asyncio.run(run())


@pytest.mark.parametrize("strategy,expected", [
    ({}, (True, True)),
    ({"indexing_strategy": {}}, (True, True)),
    ({"indexing_strategy": {"vector_enabled": None}}, (True, True)),
    ({"vector_enabled": False, "keyword_enabled": False}, (False, False)),
    ({"indexing_strategy": {"vector_enabled": False, "keyword_enabled": False}}, (False, False)),
    ({"indexing_strategy": {"keyword_enabled": True}}, (False, True)),
    ({"indexing_strategy": {"wiki_enabled": True}}, (False, False)),
])
def test_config_defaults_match_single_batch_and_service_reads(strategy, expected):
    async def run():
        raw = json.dumps({"id": "kb", "embedding_model_id": "embed", **strategy})
        db = Mock(fetchval=AsyncMock(return_value=raw), fetch=AsyncMock(return_value=[{"config": raw}]))
        repo = PostgresKnowledgeBaseRepository(db)
        service = HybridSearchService(recall=Mock(), repo=repo, results=Mock())
        single = await repo.get_knowledge_base_by_id("kb")
        assert (single.vector_enabled, single.keyword_enabled) == expected
        assert await repo.get_knowledge_bases_by_ids(("kb",)) == [single]
        assert await service.get_knowledge_bases_by_ids(("kb",)) == [single]

    asyncio.run(run())


@pytest.mark.parametrize("ids", [("A", "B"), ("B", "A"), ("A", "C"), ("C", "A"), ("A",)])
@pytest.mark.parametrize("bilingual", [False, True])
def test_disabled_kb_never_anchors_multi_library_queries(ids, bilingual):
    async def run():
        configs = {
            key: json.dumps({"id": key, "embedding_model_id": "embed", "vector_enabled": key != "A",
                             "keyword_enabled": key == "C"})
            for key in ids
        }
        # PostgreSQL 的 ANY 查询不保证按传入顺序返回。
        db = Mock(fetchval=AsyncMock(side_effect=lambda sql, key: configs[key]),
                  fetch=AsyncMock(return_value=[{"config": configs[key]} for key in sorted(ids)]))
        engine = Mock(retrieve=AsyncMock(return_value=[]))
        engine.support.return_value = (RetrieverType.VECTOR, RetrieverType.KEYWORDS)
        resolve = AsyncMock(return_value=CompositeRetrieveEngine.from_engine(engine))
        model = Mock(embed=AsyncMock(return_value=[.2, .3]), get_dimensions=Mock(return_value=2))
        models = Mock(get_embedding_model=AsyncMock(return_value=model))
        search = RagContainer(db, Mock(), Mock(), engine).create_document_search(models=models, resolve_engine=resolve)
        tool = make_search_papers_tool(
            search_service=search, config=SearchPapersConfig(default_kb_ids=ids, enable_rerank=False),
        )
        args = {"query": "证据", "keyword_query_en": "evidence"} if bilingual else {"query": "evidence"}
        result = await tool.execute(args)
        assert result.ok
        if ids == ("A",):
            model.embed.assert_not_awaited()
            engine.retrieve.assert_not_awaited()
            return
        active = "B" if "B" in ids else "C"
        model.embed.assert_awaited_once_with(args["query"])
        assert [call.args[1] for call in db.fetchval.await_args_list] == [active]
        calls = [call.args[0] for call in engine.retrieve.await_args_list]
        expected = {RetrieverType.VECTOR} if active == "B" else {RetrieverType.VECTOR, RetrieverType.KEYWORDS}
        assert {p.retriever_type for p in calls} == expected
        assert all(p.knowledge_base_ids == (active,) for p in calls)

    asyncio.run(run())


def test_container_uses_postgres_configuration_for_each_retrieval_channel():
    async def run():
        async with _database() as db:
            await install_chunk_schema(db)
            repo = PostgresKnowledgeBaseRepository(db)
            await repo.save_knowledge_base(KnowledgeBase(
                id="vector", embedding_model_id="embed", vector_store_id="external", keyword_enabled=False,
                question_generation_config=QuestionGenerationConfig(enabled=True),
            ))
            await repo.save_knowledge_base(KnowledgeBase(id="text", vector_enabled=False))
            engine = Mock(retrieve=AsyncMock(return_value=[]))
            engine.support.return_value = (RetrieverType.VECTOR, RetrieverType.KEYWORDS)
            resolve = AsyncMock(return_value=CompositeRetrieveEngine.from_engine(engine))
            models = Mock(get_model_by_id=AsyncMock(return_value=None))
            search = RagContainer(db, Mock(), Mock(), engine).create_document_search(models=models, resolve_engine=resolve)
            params = SearchParams(query_text="q", query_embedding=(.2, .3),
                                  knowledge_base_ids=("text", "vector", "missing", "text"))
            assert await search.hybrid_search("text", params) == []
            assert {call.args[0] for call in resolve.await_args_list} == {None, "external"}
            requests = [call.args[0] for call in engine.retrieve.await_args_list]
            assert len(requests) == 2
            assert {(r.retriever_type, r.knowledge_base_ids, r.exclude_generated_question_kb_ids) for r in requests} == {
                (RetrieverType.VECTOR, ("vector",), ()), (RetrieverType.KEYWORDS, ("text",), ("text",)),
            }

    asyncio.run(run())


def test_postgres_batch_upgrade_membership_and_default_search():
    async def run():
        async with _database() as db:
            await db.execute("""
                CREATE TABLE rag_knowledge_bases (
                    id varchar(36) PRIMARY KEY, config jsonb NOT NULL, generated_profile jsonb
                );
                INSERT INTO rag_knowledge_bases(id, config) VALUES
                    ('old','{"knowledge_base_type":""}'), ('gone','{"id":"gone"}'),
                    ('actual','{"id":"wrong"}'), ('unrelated','{}');
            """)
            await install_chunk_schema(db)
            await db.execute("UPDATE rag_knowledge_bases SET deleted_at = now() WHERE id = 'gone'")
            await install_chunk_schema(db)
            repo = PostgresKnowledgeBaseRepository(db)
            kb = PostProcessKnowledgeBase(
                id="doc", name="研究资料", is_temporary=True, embedding_model_id="embed", summary_model_id="chat",
                vector_store_id="vectors", keyword_enabled=False, storage_provider="local", storage_backend_id="files",
                additional_capabilities=frozenset({"custom"}), image_processing_config=ImageProcessingConfig(
                    image_vector_enabled=True,
                ), question_generation_config=QuestionGenerationConfig(enabled=True, question_count=5),
                auto_tag_config=AutoTagConfig(enabled=True, max_tags=4, skip_if_tagged=False),
            )
            await repo.save_knowledge_base(kb)
            ids = ("gone", "doc", "missing", "actual", "old", "doc", "x' OR true --")
            rows = await repo.get_knowledge_bases_by_ids(ids)
            assert len(rows) == 3
            assert {row.id: row for row in rows} == {
                "doc": kb, "actual": PostProcessKnowledgeBase(id="actual"), "old": PostProcessKnowledgeBase(id="old"),
            }
            assert await repo.get_knowledge_base_by_id("doc") == kb
            assert await repo.get_knowledge_base_by_id("gone") is None
            assert await repo.get_knowledge_bases_by_ids(["gone", "missing"]) == []
            with pytest.raises(KnowledgeBaseNotFoundError, match="deleted"):
                await repo.save_knowledge_base(KnowledgeBase(id="gone"))
            assert await repo.get_knowledge_base_by_id("gone") is None
            await repo.update_generated_profile("doc", {"gist": "摘要"})

            container = RagContainer(database=db, elasticsearch=Mock(), engine=Mock(), prompts=Mock())
            search = container.create_document_search(models=Mock(), resolve_engine=AsyncMock())
            assert await search.get_knowledge_bases_by_ids(("doc", "gone")) == [kb]
            with pytest.raises(KnowledgeBaseNotFoundError):
                await search.hybrid_search("gone", SearchParams(query_text="q", knowledge_base_ids=("gone", "old")))

            await repo.save_knowledge_base(KnowledgeBase(id="doc", vlm_config=VLMConfig(api_key="not-stored")))
            assert await repo.get_generated_profile("doc") == {"gist": "摘要"}
            raw = await db.fetchval("SELECT config::text FROM rag_knowledge_bases WHERE id='doc'")
            assert "api_key" not in json.loads(raw)["vlm_config"]
            updated, = await search.get_knowledge_bases_by_ids(("doc",))
            assert not updated.image_vector_enabled and not updated.question_generation_enabled

    asyncio.run(run())
