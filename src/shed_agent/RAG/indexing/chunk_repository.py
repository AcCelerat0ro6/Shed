"""PostgreSQL 文献写入状态机、分块批量仓储与表结构安装模块。

本模块复用文档转换阶段的原件一致性检查与检索侧基础表结构，为学术文献入库提供并发安全
的持久化保障：
1. **解析代次条件更新**（``PostgresKnowledgeRepository``）：所有状态迁移均绑定文献原件标识
   （ID、知识库、规范化路径与哈希）以及 ``parse_attempt`` 解析代次，防止旧任务覆盖重解析结果
   或误覆用户在前端手工编辑的元数据；
2. **分块事务写入与软删回收**（``PostgresChunkRepository``）：支持按 ``FOR UPDATE`` 锁原子
   替换分块、图片子块基于确定性 UUIDv5 的幂等重投（``ON CONFLICT DO UPDATE``），以及对已被
   新版本替代的旧软删分块进行安全物理清理；
3. **显式 DDL 安装升级**（``install_chunk_schema``）：幂等应用基础表与写入侧扩展 Schema。
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import fields
from datetime import datetime
from importlib.resources import files
from typing import TYPE_CHECKING, Protocol, runtime_checkable
from urllib.parse import quote
from uuid import NAMESPACE_URL, uuid5

from ..ingest.document_source import clean_invalid_utf8
from ..ingest.knowledge import (
    Knowledge as DocumentKnowledge,
    KnowledgeRepository,
    PostgresKnowledgeRepository as DocumentRepository,
    _CURRENT_SOURCE,
    _normalize_file_path,
)
from ..retrieval.search import SourceLocators
from .chunk_models import CHUNK_STATUS_INDEXED, Knowledge, StoredChunk

if TYPE_CHECKING:
    from asyncpg import Connection, Pool

    from .chunk_tasks import ImageDelivery, ImageMultimodalPayload

# PostgreSQL executemany 单批写入分块上限，平衡吞吐与单条事务内存开销。
CREATE_CHUNKS_BATCH_SIZE = 500


# ---------------------------------------------------------------------------
# 1. 写入侧仓储协议契约
# ---------------------------------------------------------------------------
@runtime_checkable
class IndexingKnowledgeRepository(KnowledgeRepository, Protocol):
    """文献入库状态仓储协议。

    所有状态变更均按原件标识、解析代次与非终止状态做条件更新，返回 ``False`` 表示
    当前任务已被更新的解析代次、换源或删除操作取代而失效。
    """

    async def get_knowledge_by_id(self, knowledge_id: str) -> Knowledge | None: ...

    async def mark_processing_if_current(self, knowledge: Knowledge, now: datetime) -> bool:
        """条件置为处理中：代次为 0 时仅能原子地将未启动记录从 0 置为 1；正代次只可保持或推进。"""
        ...

    async def finalize_if_current(self, knowledge: Knowledge) -> bool: ...


class ChunkRepository(Protocol):
    """文献分块写入与按文献清理的最小仓储协议。"""

    async def create_chunks(self, chunks: Sequence[StoredChunk]) -> None: ...
    async def delete_chunks_by_knowledge_id(self, knowledge_id: str) -> None: ...


class ImageChunkRepository(Protocol):
    """图片多模态入库专用的最小仓储协议：仅需追加子块与回写索引状态。"""

    async def create_chunks(self, chunks: Sequence[StoredChunk]) -> None: ...
    async def mark_chunks_indexed(self, ids: Sequence[str]) -> None: ...


# ---------------------------------------------------------------------------
# 2. PostgreSQL 核心仓储实现
# ---------------------------------------------------------------------------
class PostgresKnowledgeRepository(DocumentRepository):
    """PostgreSQL 文献记录与代次状态机仓储。

    在转换层 ``DocumentRepository`` 基础上扩展分块阶段的条件写回，所有更新均精确指定列，
    避免整行覆盖用户已编辑的文献标题、标签或自定义元数据。
    """

    def __init__(self, database: Pool) -> None:
        super().__init__(database)
        self.chunks = PostgresChunkRepository(database)

    @property
    def database(self) -> Pool:
        """暴露底层异步连接池，供事务性文档入口与后处理发件箱共享连接。"""
        return self._database

    async def create_knowledge(self, knowledge: Knowledge) -> None:
        """插入一条新的文献主记录。"""
        await self.insert_knowledge(self._database, knowledge)

    @staticmethod
    async def insert_knowledge(conn: Pool | Connection, knowledge: Knowledge) -> None:
        """在指定连接或事务上下文中插入文献主记录（供事务性入库与任务登记复用）。"""
        await conn.execute("""
            INSERT INTO knowledges (
                id, knowledge_base_id, file_path, file_hash, type, title, description, source, channel,
                parse_status, enable_status, embedding_model_id, file_name, file_type, file_size, storage_size,
                metadata, custom_metadata, created_at, updated_at, processed_at, error_message, summary_status,
                parse_attempt, pending_subtasks_count, profile
            ) VALUES (
                $1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,COALESCE($18::jsonb,'{}'),
                COALESCE($19,CURRENT_TIMESTAMP),COALESCE($20,CURRENT_TIMESTAMP),$21,$22,$23,$24,$25,$26
            )
        """, *_source(knowledge), knowledge.type, knowledge.title, knowledge.description, knowledge.source,
            knowledge.channel, knowledge.parse_status, knowledge.enable_status, knowledge.embedding_model_id,
            knowledge.file_name, knowledge.file_type, knowledge.file_size, knowledge.storage_size,
            _json(knowledge.metadata), _json(knowledge.custom_metadata), knowledge.created_at, knowledge.updated_at,
            knowledge.processed_at, knowledge.error_message, knowledge.summary_status, knowledge.parse_attempt,
            knowledge.pending_subtasks_count, _json(knowledge.profile))

    async def get_knowledge_by_id(self, knowledge_id: str) -> Knowledge | None:
        """按主键查询未软删除的文献记录，并反序列化 JSONB ``profile`` 字段。"""
        row = await self._database.fetchrow(
            "SELECT * FROM knowledges WHERE id = $1 AND deleted_at IS NULL", knowledge_id,
        )
        if row is None:
            return None
        data = {f.name: row[f.name] for f in fields(Knowledge) if row.get(f.name) is not None}
        if isinstance(data.get("profile"), str):
            data["profile"] = json.loads(data["profile"])
        return Knowledge(**data)

    async def is_current(self, knowledge: DocumentKnowledge) -> bool:
        """判断当前内存文献快照是否仍与数据库中对应原件及解析代次一致。"""
        if not isinstance(knowledge, Knowledge) or not knowledge.parse_attempt:
            return bool(await self._database.fetchval(
                "SELECT 1 FROM knowledges WHERE " + _UNSTARTED, *_source(knowledge),
            ))
        return bool(await self._database.fetchval(
            "SELECT 1 FROM knowledges WHERE " + _CURRENT_ATTEMPT, *_source(knowledge), knowledge.parse_attempt,
        ))

    async def mark_processing_if_current(self, knowledge: Knowledge, now: datetime) -> bool:
        """原子启动或承接当前代次解析，清空旧错误并重置待处理子任务计数。"""
        return bool(await self._database.fetchval(
            """UPDATE knowledges SET parse_status='processing', error_message='', updated_at=$6,
                   pending_subtasks_count=0, parse_attempt=GREATEST(1,$5) WHERE """ + _START_ATTEMPT + " RETURNING 1",
            *_source(knowledge), knowledge.parse_attempt, now,
        ))

    async def mark_failed_if_current(self, knowledge: DocumentKnowledge, message: str, now: datetime) -> bool:
        """仅在原件与代次仍有效时将文献标记为解析失败并记录诊断消息。"""
        if not isinstance(knowledge, Knowledge) or not knowledge.parse_attempt:
            return bool(await self._database.fetchval(
                "UPDATE knowledges SET parse_status='failed', error_message=$5, updated_at=$6 WHERE "
                + _UNSTARTED + " RETURNING 1", *_source(knowledge), message, now,
            ))
        return bool(await self._database.fetchval(
            "UPDATE knowledges SET parse_status='failed', error_message=$6, updated_at=$7 WHERE "
            + _CURRENT_ATTEMPT + " RETURNING 1",
            *_source(knowledge), knowledge.parse_attempt, message, now,
        ))

    async def finalize_if_current(self, knowledge: Knowledge) -> bool:
        """在独立语句中按当前代次提交索引完成后的文献状态。"""
        return await self.finalize_on(self._database, knowledge)

    @staticmethod
    async def finalize_on(conn: Pool | Connection, knowledge: Knowledge) -> bool:
        """在指定连接或事务内提交索引完成后的状态字段，供原子收尾与发件箱派发共用。"""
        return bool(await conn.fetchval(
            """UPDATE knowledges SET parse_status=$6, summary_status=$7, enable_status=$8, storage_size=$9,
                   processed_at=$10, updated_at=$10, error_message=$11 WHERE """ + _CURRENT_ATTEMPT + " RETURNING 1",
            *_source(knowledge), knowledge.parse_attempt, knowledge.parse_status, knowledge.summary_status,
            knowledge.enable_status, knowledge.storage_size, knowledge.processed_at, knowledge.error_message,
        ))


class PostgresChunkRepository:
    """PostgreSQL ``chunks`` 表批量写入、图片子块并发幂等落库与版本清理仓储。"""

    def __init__(self, database: Pool) -> None:
        self._database = database

    async def create_chunks(self, chunks: Sequence[StoredChunk]) -> None:
        """在单事务内分批插入一组分块行。"""
        if chunks:
            async with self._database.acquire() as connection, connection.transaction():
                await self._insert(connection, chunks)

    async def replace_chunks_if_current(self, knowledge: Knowledge, chunks: Sequence[StoredChunk]) -> bool:
        """锁定文献主行，在同一事务中软删旧分块并分批插入新分块；插入失败自动回滚恢复旧块。"""
        async with self._database.acquire() as connection, connection.transaction():
            if not await connection.fetchval(
                "SELECT 1 FROM knowledges WHERE " + _CURRENT_ATTEMPT + " FOR UPDATE",
                *_source(knowledge), knowledge.parse_attempt,
            ):
                return False
            await connection.execute(_DELETE, knowledge.id)
            await self._insert(connection, chunks)
            return True

    async def create_image_chunks_if_current(
        self, chunks: Sequence[StoredChunk], payload: ImageMultimodalPayload, delivery: ImageDelivery | None,
    ) -> bool:
        """在写事务内通过 ``FOR SHARE`` 复核文献代次、任务租约与图片批次归属后写入图片子块。

        共享锁允许同一篇文献的多张图表并发写入而互不阻塞；对带 ``counter_batch`` 的新任务，
        基于转义后的复合键生成确定性 UUIDv5 主键并采用 ``ON CONFLICT DO UPDATE``，确保“入库后、
        队列确认前崩溃重投”时 PostgreSQL 与 ES 仍复用原主键，不产生重复子块。
        """
        async with self._database.acquire() as conn, conn.transaction():
            if not await conn.fetchval("""
                SELECT 1 FROM knowledges
                 WHERE id=$1 AND knowledge_base_id=$2 AND deleted_at IS NULL
                   AND ($3::integer=0 OR parse_attempt=$3) AND parse_status NOT IN ('cancelled','deleting')
                 FOR SHARE
            """, payload.knowledge_id, payload.knowledge_base_id, payload.attempt):
                return False
            if delivery is not None and delivery.lease_id is not None and not await conn.fetchval(
                "SELECT 1 FROM rag_tasks WHERE id=$1 AND lease_id=$2 FOR SHARE", delivery.row_id, delivery.lease_id,
            ):
                return False
            if not payload.counter_batch:
                if await conn.fetchval("""
                    SELECT 1 FROM rag_multimodal_pending
                     WHERE knowledge_id=$1 AND counter_batch<>'' FOR SHARE
                """, payload.knowledge_id):
                    return False
                await self._insert(conn, chunks)
                return True
            if not await conn.fetchval("""
                SELECT 1 FROM rag_multimodal_pending
                 WHERE knowledge_id=$1 AND counter_batch=$2
                   AND pending>0 AND NOT $3=ANY(completed_images) FOR SHARE
            """, payload.knowledge_id, payload.counter_batch, payload.image_index):
                return False
            # 入库后、队列确认前中断，重投时让 PG 与 ES 继续使用原来的子块 ID。
            # 保留已有 UUID 批次的 ID，转义自定义键中的冒号及百分号，避免跨字段碰撞。
            key = f"shed:image:{quote(payload.knowledge_id, safe='')}:{quote(payload.counter_batch, safe='')}:{payload.image_index}"
            for chunk in chunks:
                chunk.id = str(uuid5(NAMESPACE_URL, f"{key}:{chunk.chunk_type}"))
            await conn.executemany(_INSERT + """
                ON CONFLICT (id) DO UPDATE SET content=EXCLUDED.content, image_info=EXCLUDED.image_info,
                    status=EXCLUDED.status, deleted_at=NULL, updated_at=CURRENT_TIMESTAMP
            """, [_chunk_values(chunk) for chunk in chunks])
            return True

    async def mark_chunks_indexed(self, ids: Sequence[str]) -> None:
        """仅回写 ``status`` 字段为已索引，避免整行更新覆盖数据库生成列、原文或并发写入的元数据。"""
        if ids:
            await self._database.execute(
                "UPDATE chunks SET status=$2, updated_at=CURRENT_TIMESTAMP "
                "WHERE id=ANY($1::varchar[]) AND deleted_at IS NULL",
                list(ids), CHUNK_STATUS_INDEXED,
            )

    async def delete_chunks_by_knowledge_id(self, knowledge_id: str) -> None:
        """按文献 ID 软删其名下全部有效分块。"""
        await self._database.execute(_DELETE, knowledge_id)

    async def delete_chunks(self, ids: Sequence[str]) -> None:
        """按分块 UUID 列表精准软删（用于本轮写入失败时的定向补偿，不误伤并发新版本）。"""
        if ids:
            await self._database.execute(
                "UPDATE chunks SET deleted_at=CURRENT_TIMESTAMP WHERE id=ANY($1::varchar[]) AND deleted_at IS NULL",
                list(ids),
            )

    async def purge_superseded_chunks_by_knowledge_id(self, knowledge_id: str) -> int:
        """物理回收已被新版本替代的旧软删分块（仅清理存在同类型、同序号且创建时间不早于软删时间的记录）。"""
        result = await self._database.execute("""
            DELETE FROM chunks old
             WHERE old.knowledge_id=$1 AND old.deleted_at IS NOT NULL AND EXISTS (
                 SELECT 1 FROM chunks replacement
                  WHERE replacement.knowledge_id=old.knowledge_id AND replacement.deleted_at IS NULL
                    AND replacement.chunk_index=old.chunk_index AND replacement.chunk_type=old.chunk_type
                    AND replacement.created_at >= old.deleted_at
             )
        """, knowledge_id)
        return int(result.split()[-1])

    @staticmethod
    async def _insert(connection: Connection, chunks: Sequence[StoredChunk]) -> None:
        """按 ``CREATE_CHUNKS_BATCH_SIZE`` 分批执行 ``executemany`` 插入。"""
        for start in range(0, len(chunks), CREATE_CHUNKS_BATCH_SIZE):
            batch = chunks[start:start + CREATE_CHUNKS_BATCH_SIZE]
            await connection.executemany(_INSERT, [_chunk_values(c) for c in batch])


# ---------------------------------------------------------------------------
# 3. 公开 Schema 安装与定位器序列化工具
# ---------------------------------------------------------------------------
async def install_chunk_schema(database: Pool) -> None:
    """在当前连接池 ``search_path`` 下幂等安装或升级检索基础表及入库写入侧扩展表与触发器。"""
    root = files("shed_agent.RAG")
    async with database.acquire() as connection:
        for resource in (root.joinpath("sql", "search_result_schema.sql"), root.joinpath("chunk_schema.sql")):
            await connection.execute(resource.read_text(encoding="utf-8"))


def locator_records(locators: SourceLocators) -> list[dict[str, object]]:
    """将 ``SourceLocators`` 元组清洗并序列化为仅保留非空字段的字典列表，供 JSONB 与任务消息存储。"""
    return [
        {f.name: clean_invalid_utf8(value) if isinstance(value, str) else value
         for f in fields(loc) if (value := getattr(loc, f.name))}
        for loc in locators
    ]


# ---------------------------------------------------------------------------
# 4. 内部 SQL 片段与参数编解码辅助
# ---------------------------------------------------------------------------
# 只有启动解析可以推进代次，其余写入必须严格归属已经登记的同一代次。
_START_ATTEMPT = _CURRENT_SOURCE + " AND (($5 = 0 AND parse_attempt = 0) OR ($5 > 0 AND parse_attempt <= $5))"
_CURRENT_ATTEMPT = _CURRENT_SOURCE + " AND parse_attempt = $5 AND $5 > 0"
_UNSTARTED = _CURRENT_SOURCE + " AND parse_attempt = 0"

_INSERT = """
    INSERT INTO chunks (
        id, knowledge_id, knowledge_base_id, content, chunk_index, start_at, end_at, chunk_type, context_header,
        is_enabled, parent_chunk_id, pre_chunk_id, next_chunk_id, source_locators, source_content, content_revision,
        index_status, status, image_info, metadata, created_at, updated_at, flags
    ) VALUES ($1,$2,$3,$4,$5,$6,$7,$8,$9,$10,$11,$12,$13,$14,$15,$16,$17,$18,$19,$20,
              GREATEST($21,CURRENT_TIMESTAMP),GREATEST($21,CURRENT_TIMESTAMP),$22)
"""
_DELETE = "UPDATE chunks SET deleted_at=CURRENT_TIMESTAMP WHERE knowledge_id=$1 AND deleted_at IS NULL"


def _json(value: object) -> str | None:
    """将 Python 对象或 JSON 字符串/字节规范化为紧凑 UTF-8 JSON 文本（拒绝 NaN）。"""
    if value is None or value == "" or value == b"":
        return None
    if isinstance(value, (str, bytes)):
        value = json.loads(value)
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def _source(knowledge: DocumentKnowledge) -> tuple[str, str, str, str]:
    """提取用于原件一致性条件检查的四元组 ``(id, kb_id, normalized_file_path, file_hash)``。"""
    return (knowledge.id, knowledge.knowledge_base_id, _normalize_file_path(knowledge.file_path), knowledge.file_hash)


def _chunk_values(c: StoredChunk) -> tuple:
    """将 ``StoredChunk`` 打包为与 ``_INSERT`` 占位符严格对齐的参数元组。"""
    return (
        c.id, c.knowledge_id, c.knowledge_base_id, clean_invalid_utf8(c.content), c.chunk_index,
        c.start_at, c.end_at, c.chunk_type, clean_invalid_utf8(c.context_header), c.is_enabled,
        c.parent_chunk_id or None, c.pre_chunk_id or None, c.next_chunk_id or None,
        _json(locator_records(c.source_locators)) if c.source_locators else None,
        clean_invalid_utf8(c.source_content), c.content_revision, c.index_status or "ready",
        c.status, c.image_info, _json(c.metadata), c.created_at, c.flags,
    )
