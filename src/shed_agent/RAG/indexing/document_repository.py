"""PostgreSQL 文档事务性入口与下游任务原子移交仓储。

本模块严格界定数据库事务边界：所有事务仅包裹记录登记、原件元信息绑定、图片资产表更新
与发件箱消息写入，绝不跨越网络下载、本地磁盘 I/O 或远程模型调用，确保长尾故障下数据库
连接池不被长时间占满且重投幂等可恢复：
1. ``register``：使用 ``pg_advisory_xact_lock`` 对同知识库同原件哈希（或直链 URL）去重，
   并在同一事务中创建 ``knowledges`` 行与投递 ``document:process`` 任务；
2. ``attach_original``：直链文献首次下载落盘后按代次原子认领本地路径与哈希；
3. ``finalize_and_dispatch``：在单一事务内提交索引终态、记录 ``document_dispatched_attempt``、
   落盘 ``rag_document_images`` 原图定位记录、初始化图片批次计数并投递下游图片/后处理任务。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol
from uuid import uuid4

from ..ingest.knowledge import DocumentProcessPayload
from ..ingest.knowledge_process_config import KnowledgeBase
from ..ingest.models import StoredImage
from .chunk_models import Knowledge, ParsedChunk
from .chunk_repository import PostgresKnowledgeRepository, _CURRENT_ATTEMPT, _json, _source, locator_records
from .chunk_tasks import (
    IMAGE_QUEUE,
    IMAGE_TASK_TYPE,
    KnowledgePostProcessPayload,
    PostgresTaskQueue,
    QueuedTask,
    _context,
    _encode,
    build_image_multimodal_payloads,
)


# ---------------------------------------------------------------------------
# 1. 文档入库所需知识库查询协议
# ---------------------------------------------------------------------------
class DocumentKnowledgeBaseRepository(Protocol):
    """文档导入与消费者所需的最小知识库只读协议。"""

    async def get_knowledge_base_by_id(self, kb_id: str) -> KnowledgeBase | None: ...


# ---------------------------------------------------------------------------
# 2. PostgreSQL 文档事务性仓储实现
# ---------------------------------------------------------------------------
class PostgresDocumentRepository:
    """承载文献登记去重、直链原件绑定与原子收尾发件箱派发的 PostgreSQL 仓储。"""

    def __init__(self, repo: PostgresKnowledgeRepository):
        self.repo = repo
        self.database = repo.database

    async def register(
        self, knowledge: Knowledge, task: QueuedTask, queue: PostgresTaskQueue,
    ) -> str:
        """在事务级咨询锁保护下按库内原件去重并原子写入文献记录与文档处理任务。

        本地文件按 ``file_hash`` 去重，尚未下载的直链文献按原始 ``source`` URL 去重；
        若同库已存在未删除的相同文献，直接返回既有文献 ID 而不重复入队。
        """
        kb, digest, url = knowledge.knowledge_base_id, knowledge.file_hash, knowledge.source
        async with self.database.acquire() as conn, conn.transaction():
            await conn.execute("SELECT pg_advisory_xact_lock(hashtextextended($1,0))", f"{kb}:{digest or url}")
            existing = await conn.fetchval("""
                SELECT id FROM knowledges
                 WHERE knowledge_base_id=$1 AND deleted_at IS NULL AND parse_status <> 'deleting'
                   AND (($2::text <> '' AND file_hash=$2) OR ($3::text <> '' AND type='file_url' AND source=$3))
                 ORDER BY created_at LIMIT 1
            """, kb, digest, url)
            if existing:
                return existing
            await self.repo.insert_knowledge(conn, knowledge)
            await queue.enqueue_in_transaction(conn, [task])
            return knowledge.id

    async def attach_original(self, before: Knowledge, downloaded: Knowledge) -> bool:
        """按来源 URL 与当前解析代次原子回写已下载直链文件的本地路径、哈希与尺寸。

        确保同一轮解析在重试时直接复用首次落盘的本地原件字节，无需重复拉取远端文件。
        """
        return bool(await self.database.fetchval(
            """UPDATE knowledges SET file_path=$6, file_hash=$7, file_name=$8, file_type=$9, file_size=$10,
                      updated_at=now() WHERE """ + _CURRENT_ATTEMPT + """
               AND source=$11 AND COALESCE(file_path,'')='' AND parse_status='processing' RETURNING 1""",
            *_source(before), before.parse_attempt, str(downloaded.file_path), downloaded.file_hash,
            downloaded.file_name, downloaded.file_type, downloaded.file_size, before.source,
        ))

    async def dispatched(self, knowledge_id: str, attempt: int) -> bool:
        """判断指定文献与解析代次是否已通过发件箱完成下游任务移交，避免重投消息重复切块。"""
        return bool(await self.database.fetchval("""
            SELECT 1 FROM knowledges WHERE id=$1 AND document_dispatched_attempt=$2 AND $2>0
        """, knowledge_id, attempt))

    async def finalize_and_dispatch(
        self, knowledge: Knowledge, kb: KnowledgeBase, queue: PostgresTaskQueue, payload: DocumentProcessPayload,
        chunks: Sequence[ParsedChunk], images: Sequence[StoredImage], metadata: Mapping[str, str],
        assets: Sequence[StoredImage],
    ) -> bool:
        """在单一 PostgreSQL 事务内原子提交索引完成状态、原图资产记录、批次计数与下游任务。

        有待处理图表时派发整批 ``image:multimodal`` 任务并初始化屏障计数器；无待处理图表时
        清空残留计数器并直接派发 ``knowledge:post_process`` 任务。
        """
        batch = str(uuid4())
        if images:
            tasks = [
                QueuedTask(IMAGE_TASK_TYPE, IMAGE_QUEUE, _encode(data))
                for data in build_image_multimodal_payloads(
                    knowledge, kb, images, chunks, metadata, payload, counter_batch=batch,
                )
            ]
        else:
            data = KnowledgePostProcessPayload(**_context(knowledge, payload))
            tasks = [QueuedTask("knowledge:post_process", "postprocess", _encode(data))]
        async with self.database.acquire() as conn, conn.transaction():
            if not await self.repo.finalize_on(conn, knowledge):
                return False
            await conn.execute("UPDATE knowledges SET document_dispatched_attempt=$2 WHERE id=$1",
                               knowledge.id, knowledge.parse_attempt)
            await conn.execute("DELETE FROM rag_document_images WHERE knowledge_id=$1", knowledge.id)
            if assets:
                await conn.executemany("""
                    INSERT INTO rag_document_images(knowledge_id,image_index,serving_url,mime_type,source_locators)
                    VALUES ($1,$2,$3,$4,$5)
                """, [(knowledge.id, i, img.serving_url, img.mime_type, _json(locator_records(img.source_locators)))
                      for i, img in enumerate(assets)])
            if images:
                await queue.seed_on(conn, knowledge.id, batch, len(images))
            else:
                await conn.execute("DELETE FROM rag_multimodal_pending WHERE knowledge_id=$1", knowledge.id)
            await queue.enqueue_in_transaction(conn, tasks)
            return True
