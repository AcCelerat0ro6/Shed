import asyncio
import json
import os
from contextlib import asynccontextmanager
from importlib.resources import files
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest

from shed_agent.RAG import (
    IndexWithScore, MatchType, PostgresSearchResultRepository, RagContainer, RankResult, RerankModel,
    RerankOptions, RetrieveResult, RetrieverType, SearchKnowledgeBase, SearchParams, SourceLocator, SourceType,
)


def test_empty_batches_do_not_acquire_a_connection_and_read_errors_propagate():
    async def run():
        error = RuntimeError("connection lost")
        pool = Mock(fetch=AsyncMock(side_effect=error))
        repository = PostgresSearchResultRepository(pool)
        for read in (repository.get_knowledge_by_ids, repository.list_chunks_by_ids):
            assert await read([]) == []
        pool.fetch.assert_not_awaited()
        for read in (repository.get_knowledge_by_ids, repository.list_chunks_by_ids):
            with pytest.raises(RuntimeError) as exc:
                await read(["id"])
            assert exc.value is error

    asyncio.run(run())


def test_list_knowledge_by_knowledge_base_id_queries_knowledges_table():
    """验证 PostgresSearchResultRepository 按库枚举论文元数据以支持全库标签与年份前置筛选。"""
    async def run():
        pool = Mock(
            fetch=AsyncMock(
                return_value=[
                    {
                        "id": "paper-1",
                        "knowledge_base_id": "kb-ai",
                        "title": "Self-RAG",
                        "source": "pdf",
                        "parse_status": "completed",
                        "metadata": '{"year": 2024}',
                        "file_name": "self_rag.pdf",
                        "channel": "web",
                        "description": "",
                        "custom_metadata": '{"tags": ["rag", "iclr"]}',
                        "enable_status": "enabled",
                        "file_type": "pdf",
                    }
                ]
            )
        )
        repository = PostgresSearchResultRepository(pool)

        assert await repository.list_knowledge_by_knowledge_base_id("") == []
        assert await repository.list_knowledge_by_knowledge_base_id("   ") == []
        pool.fetch.assert_not_awaited()

        docs = await repository.list_knowledge_by_knowledge_base_id("kb-ai")
        pool.fetch.assert_awaited_once()
        sql_arg, kb_arg = pool.fetch.call_args.args
        assert "FROM knowledges" in sql_arg
        assert "knowledge_base_id = $1" in sql_arg
        assert "deleted_at IS NULL" in sql_arg
        assert kb_arg == "kb-ai"
        assert len(docs) == 1
        assert docs[0].id == "paper-1"
        assert docs[0].knowledge_base_id == "kb-ai"
        assert docs[0].enable_status == "enabled"
        assert docs[0].file_type == "pdf"
        assert docs[0].get_metadata() == {"year": "2024"}

    asyncio.run(run())


@asynccontextmanager
async def _database(*, bootstrap=True):
    """Run against a dedicated test database in an isolated schema, using the shipped DDL."""
    dsn = os.getenv("RAG_TEST_POSTGRES_DSN")
    if not dsn:
        pytest.skip("set RAG_TEST_POSTGRES_DSN to run the PostgreSQL integration test")
    import asyncpg

    schema = "rag_test_" + uuid4().hex
    admin = await asyncpg.connect(dsn)
    try:
        await admin.execute(f'CREATE SCHEMA "{schema}"')
        try:
            async with asyncpg.create_pool(
                dsn, min_size=1, max_size=3, server_settings={"search_path": f"{schema},public"},
            ) as pool:
                if bootstrap:
                    await pool.execute(_schema_sql())
                yield pool
        finally:
            await admin.execute(f'DROP SCHEMA "{schema}" CASCADE')
    finally:
        await admin.close()


def _schema_sql():
    return files("shed_agent.RAG").joinpath("sql", "search_result_schema.sql").read_text(encoding="utf-8")


def test_schema_upgrades_existing_records_and_can_be_reapplied():
    async def run():
        async with _database(bootstrap=False) as pool:
            # The preceding Shed bootstrap, with populated tables but no type,
            # original-content snapshot, timestamps, or secondary indexes.
            await pool.execute("""
                CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
                CREATE TABLE knowledges (
                    id varchar(36) PRIMARY KEY DEFAULT uuid_generate_v4(), knowledge_base_id varchar(36) NOT NULL,
                    title varchar(255) NOT NULL, description text, source varchar(2048) NOT NULL,
                    channel varchar(50) NOT NULL DEFAULT 'web', parse_status varchar(50) NOT NULL DEFAULT 'unprocessed',
                    file_name varchar(255), metadata jsonb, custom_metadata jsonb NOT NULL DEFAULT '{}', deleted_at timestamptz
                );
                CREATE TABLE chunks (
                    id varchar(36) PRIMARY KEY DEFAULT uuid_generate_v4(), knowledge_base_id varchar(36) NOT NULL,
                    knowledge_id varchar(36) NOT NULL, content text NOT NULL, chunk_index integer NOT NULL,
                    start_at integer NOT NULL, end_at integer NOT NULL, chunk_type varchar(20) NOT NULL DEFAULT 'text',
                    is_enabled boolean NOT NULL DEFAULT true, index_status varchar(16) NOT NULL DEFAULT 'ready',
                    content_revision integer NOT NULL DEFAULT 0, context_header text NOT NULL DEFAULT '',
                    parent_chunk_id varchar(36), pre_chunk_id varchar(36), next_chunk_id varchar(36),
                    metadata jsonb, source_locators jsonb, deleted_at timestamptz
                );
                INSERT INTO knowledges (id, knowledge_base_id, title, source) VALUES ('v','lib','V','manual');
                INSERT INTO chunks (id, knowledge_base_id, knowledge_id, content, chunk_index, start_at, end_at)
                VALUES ('a','lib','v','original',0,0,8), ('b','lib','v','',1,8,8);
            """)
            await pool.execute(_schema_sql())
            assert await pool.fetchval("SELECT source_content FROM chunks WHERE id='a'") == "original"
            assert await pool.fetchval("SELECT type FROM knowledges WHERE id='v'") == ""
            await pool.execute("""
                UPDATE chunks SET content='edited', content_revision=1, status=2, relation_chunks='["b"]' WHERE id='a';
                UPDATE chunks SET content='new text', content_revision=1 WHERE id='b';
                UPDATE knowledges SET type='file', enable_status='disabled' WHERE id='v';
            """)
            await pool.execute(_schema_sql())
            records = await pool.fetch("""
                SELECT id, source_content, content, content_revision, status, relation_chunks::text,
                       last_editor_id, created_at IS NOT NULL, updated_at IS NOT NULL
                FROM chunks ORDER BY id
            """)
            assert [tuple(record) for record in records] == [
                ("a", "original", "edited", 1, 2, '["b"]', "", True, True),
                ("b", "", "new text", 1, 0, None, "", True, True),
            ]
            assert tuple(await pool.fetchrow("""
                SELECT type, enable_status, created_at IS NOT NULL, updated_at IS NOT NULL
                FROM knowledges WHERE id='v'
            """)) == ("file", "disabled", True, True)
            assert tuple(await pool.fetchrow("""
                SELECT is_nullable, column_default FROM information_schema.columns
                WHERE table_schema=current_schema() AND table_name='knowledges' AND column_name='type'
            """)) == ("NO", None)
            indexes = {r["indexname"]: r["indexdef"] for r in await pool.fetch("""
                SELECT indexname, indexdef FROM pg_indexes WHERE schemaname=current_schema()
            """)}
            for name, columns in {
                "idx_knowledges_base_id": "knowledge_base_id", "idx_knowledges_parse_status": "parse_status",
                "idx_knowledges_enable_status": "enable_status", "idx_chunks_knowledge_id": "knowledge_id",
                "idx_chunks_parent_id": "parent_chunk_id", "idx_chunks_chunk_type": "chunk_type",
                "idx_chunks_knowledge_enabled": "knowledge_id, is_enabled, deleted_at",
            }.items():
                assert indexes[name].endswith(f"({columns})")

    asyncio.run(run())


def test_postgres_hydrates_search_and_rechecks_committed_edits_after_rerank():
    async def run():
        async with _database() as pool:
            await pool.execute("""
                INSERT INTO knowledges (id, knowledge_base_id, type, title, source, parse_status, metadata, custom_metadata)
                VALUES ('v1','lib','file','Version 1','manual','completed','{"version":"1"}','{"edition":"LTS"}'),
                       ('v2','lib','file','Version 2','manual','cancelled',NULL,'{}'),
                       ('deleted','lib','file','Old version','manual','completed',NULL,'{}');
                UPDATE knowledges SET deleted_at = now() WHERE id = 'deleted';
                INSERT INTO chunks (id, knowledge_base_id, knowledge_id, content, chunk_index, start_at, end_at)
                SELECT id, 'lib', CASE id WHEN 'cancelled' THEN 'v2' ELSE 'v1' END, 'db ' || id, 1, 5, 10
                FROM unnest(ARRAY['a','b','parent','neighbor','hidden','gone','off','pending','failed','cancelled']) AS id;
                UPDATE chunks SET deleted_at = now() WHERE id = 'gone';
                UPDATE chunks SET is_enabled = false WHERE id = 'off';
                UPDATE chunks SET index_status = 'processing' WHERE id = 'pending';
                UPDATE chunks SET index_status = 'failed' WHERE id = 'failed';
                UPDATE chunks SET next_chunk_id = 'hidden' WHERE id = 'a';
                UPDATE chunks SET parent_chunk_id = 'parent', pre_chunk_id = 'neighbor', context_header = 'Guide',
                    metadata = '{"source_url":"https://example.test/doc","section":"API"}',
                    source_locators = '[{"type":"pdf","page":2,"bbox":[0,0.1,0.9,1],"future_field":"ignored"}]'
                WHERE id = 'b';
            """)
            repository = PostgresSearchResultRepository(pool)
            documents = await repository.get_knowledge_by_ids(["deleted", "missing", "v1", "v1"])
            assert len(documents) == 1
            doc = documents[0]
            assert (doc.id, doc.channel, doc.file_name, doc.description) == ("v1", "web", "", "")
            assert doc.get_metadata() == {"version": "1"} and doc.custom_metadata_text() == "edition: LTS"

            records = await repository.list_chunks_by_ids(["gone", "missing", "b", "b", "off", "pending"])
            assert len(records) == 3
            chunks = {c.source.chunk_id: c for c in records}
            assert not chunks["off"].is_enabled and chunks["pending"].index_status == "processing"
            source = chunks["b"].source
            assert (source.content_revision, chunks["b"].index_status, source.chunk_type) == (0, "ready", "text")
            assert (source.start_at, source.end_at, source.context_header) == (5, 10, "Guide")
            assert (source.source_url, source.section) == ("https://example.test/doc", "API")
            assert json.loads(source.chunk_metadata)["section"] == "API"
            assert source.source_locators == (SourceLocator(type="pdf", page=2, bbox=(0., .1, .9, 1.)),)
            assert chunks["off"].source.source_locators is None

            # Older or externally managed schemas can contain NULL even for today's NOT NULL columns.
            await pool.execute("""
                ALTER TABLE knowledges ALTER COLUMN title DROP NOT NULL, ALTER COLUMN source DROP NOT NULL,
                    ALTER COLUMN parse_status DROP NOT NULL, ALTER COLUMN channel DROP NOT NULL;
                ALTER TABLE chunks ALTER COLUMN chunk_type DROP NOT NULL, ALTER COLUMN context_header DROP NOT NULL;
                UPDATE knowledges SET title=NULL, source=NULL, parse_status=NULL, channel=NULL WHERE id='v1';
                UPDATE chunks SET context_header=NULL WHERE id='a';
                INSERT INTO chunks (id, knowledge_base_id, knowledge_id, content, chunk_index, start_at, end_at, chunk_type)
                VALUES ('untyped','lib','v1','should not rank',1,0,15,NULL);
            """)
            legacy_doc, = await repository.get_knowledge_by_ids(["v1"])
            assert (legacy_doc.title, legacy_doc.source, legacy_doc.parse_status, legacy_doc.channel) == ("", "", "", "")
            legacy = {row.source.chunk_id: row for row in await repository.list_chunks_by_ids(["a", "untyped"])}
            assert legacy["a"].source.context_header == "" and legacy["a"].searchable
            assert legacy["untyped"].chunk_type == "" and not legacy["untyped"].searchable

            channel = RetrieverType.KEYWORDS
            ids = ["cancelled", "pending", "off", "gone", "failed", "untyped", "a", "b"]
            hits = [IndexWithScore(
                id=i, source_id=i, source_type=SourceType.CHUNK, chunk_id=i, content="indexed " + i,
                knowledge_base_id="lib", knowledge_id="v2" if i == "cancelled" else "v1",
                score=len(ids) - rank, match_type=MatchType.KEYWORDS, is_enabled=True,
            ) for rank, i in enumerate(ids)]
            engine = Mock(retrieve=AsyncMock(return_value=[RetrieveResult(retriever_type=channel, results=hits)]))
            engine.support.return_value = (channel,)
            kb_repo = Mock(get_knowledge_bases_by_ids=AsyncMock(return_value=[SearchKnowledgeBase(id="lib")]))

            async def edit_during_rerank(query, passages):
                assert len(passages) == 2 and "db a" in passages[0] and "db b" in passages[1]
                # A separate writer commits while the model is scoring the previous revision.
                await writer.execute("UPDATE chunks SET content='edited', content_revision=content_revision+1 WHERE id='a'")
                return [RankResult(0, .95), RankResult(1, .9)]

            models = Mock(list_models=AsyncMock(return_value=[RerankModel(id="rank")]),
                          get_rerank_model=AsyncMock(return_value=Mock(rerank=AsyncMock(side_effect=edit_during_rerank))))
            service = RagContainer(database=pool, engine=engine, elasticsearch=Mock(), prompts=Mock()).create_document_search(
                repo=kb_repo, models=Mock(), rerank_models=models, default_kb_id="lib",
            )
            params = dict(query_text="upgrade", disable_vector_match=True, match_count=2)
            primary = await service.search(SearchParams(**params, skip_context_enrichment=True))
            assert [(r.id, r.content) for r in primary] == [("a", "db a"), ("b", "db b")]
            async with pool.acquire() as writer:
                rows = await service.search(SearchParams(**params, rerank=RerankOptions(top_k=2, threshold=.1)))
            assert [(r.id, r.match_type) for r in rows] == [
                ("b", MatchType.KEYWORDS), ("parent", MatchType.PARENT_CHUNK), ("neighbor", MatchType.NEARBY_CHUNK),
            ]
            assert rows[0].primary_source == source and rows[0].knowledge_custom_metadata == "edition: LTS"
            assert rows[0].matched_content == "indexed b" and rows[0].metadata["model_score"] == "0.9000"
            assert rows[1].score == rows[0].score and rows[2].score == 0

            await pool.execute("""UPDATE chunks SET source_locators = '[{"page":"bad"}]' WHERE id='parent'""")
            with pytest.raises(ValueError, match="page"):
                await repository.list_chunks_by_ids(["parent"])
            # A decoding failure in the optional enrichment batch leaves the primary results usable.
            assert [r.id for r in await service.search(SearchParams(**params))] == ["a", "b"]

    asyncio.run(run())
