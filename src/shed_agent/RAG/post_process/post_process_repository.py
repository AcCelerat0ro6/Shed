"""入库与检索共用的 PostgreSQL 知识库目录及文献后处理事务仓储。

本模块包含两大面向 PostgreSQL 的生产级仓储：
1. **知识库配置与画像目录**（``PostgresKnowledgeBaseRepository``）：
   - 统一兼容 Shed 扁平配置与上游 WeKnora 嵌套 ``indexing_strategy`` / ``storage_provider_config``；
   - 持久化时显式剥离 ``vlm_config.api_key`` 等敏感运行时凭据，防止密钥写入数据库；
   - 独立存储 ``generated_profile``，确保知识库常规配置更新不覆盖已生成的知识库画像；
   - 批量读取（``get_knowledge_bases_by_ids``）单次查询返回未软删除记录（含临时库），供多库检索扇出复用；
2. **后处理状态与槽位仓储**（``PostgresPostProcessRepository``）：
   - 通过 ``set_finalizing`` CAS 原子登记所有增强子任务槽位并可选绑定同库事务发件箱；
   - 通过 ``finalize_subtask`` 行锁保证每个 ``(knowledge_id, attempt, slot)`` 精确扣减一次，
     末个槽位归零自动推进文献为 ``completed``；
   - 在写事务内严格校验正文修订号、启用状态与自定义元数据一致性，防止覆盖用户手工编辑。
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING

from pydantic import TypeAdapter

from ..indexing.chunk_models import Knowledge, StoredChunk
from ..indexing.chunk_repository import PostgresKnowledgeRepository, _chunk_values, _INSERT, _json
from ..indexing.chunk_tasks import PostgresTaskQueue, QueuedTask
from ..ingest.knowledge_process_config import KnowledgeBase
from ..retrieval.image_evidence import collect_scoped_image_info
from ..retrieval.knowledgebase_search_storegroup import KnowledgeBaseNotFoundError
from ..retrieval.postgres_search_result_repository import PostgresSearchResultRepository
from .post_process_models import (
    PostProcessKnowledgeBase,
    QuestionGenerationPayload,
    Subtask,
    SummaryGenerationPayload,
)

if TYPE_CHECKING:
    from asyncpg import Pool


# ---------------------------------------------------------------------------
# 1. 入库与检索共享的 PostgreSQL 知识库目录仓储
# ---------------------------------------------------------------------------
class PostgresKnowledgeBaseRepository:
    """持久化宿主注册的知识库配置；生成的描述单独存列，配置更新不覆盖已有画像。"""

    def __init__(self, database: Pool) -> None:
        self.database = database

    async def save_knowledge_base(self, kb: KnowledgeBase) -> None:
        """写入或更新未软删除知识库的白名单配置快照（显式剔除 ``vlm_config.api_key``）。"""
        # 文档、图片和后处理共用同一目录。运行时凭据由模型服务提供。
        adapter = _KB if isinstance(kb, PostProcessKnowledgeBase) else _BASE
        config = adapter.dump_json(kb, include={
            "id", "name", "is_temporary", "knowledge_base_type", "vector_enabled", "keyword_enabled",
            "embedding_model_id", "summary_model_id", "question_generation_enabled", "question_generation_config",
            "vector_store_id", "storage_provider", "storage_backend_id", "additional_capabilities",
            "auto_tag_config", "faq_config", "profile_config", "chunking_config", "image_processing_config",
            "image_vector_enabled", "vlm_config",
        }, exclude={"vlm_config": {"api_key"}}).decode()
        saved_id = await self.database.fetchval("""
            INSERT INTO rag_knowledge_bases(id, config) VALUES ($1,$2)
            ON CONFLICT(id) DO UPDATE SET config=EXCLUDED.config
            WHERE rag_knowledge_bases.deleted_at IS NULL
            RETURNING id
        """, kb.id, config)
        if saved_id is None:
            raise KnowledgeBaseNotFoundError(f"cannot save deleted knowledge base {kb.id!r}")

    async def get_knowledge_base_by_id(self, kb_id: str) -> PostProcessKnowledgeBase | None:
        """按主键查询单个未软删除的知识库并统一映射为 ``PostProcessKnowledgeBase``。"""
        raw = await self.database.fetchval(_KB_SELECT + " AND id=$1", kb_id)
        return _read_knowledge_base(raw) if raw is not None else None

    async def get_knowledge_bases_by_ids(self, kb_ids: Sequence[str]) -> list[PostProcessKnowledgeBase]:
        """单次批量查询未软删除的知识库（含临时库）；缺失项跳过、重复 ID 去重，顺序由数据库决定。"""
        if not kb_ids:
            return []
        rows = await self.database.fetch(_KB_SELECT + " AND id = ANY($1::varchar[])", list(kb_ids))
        return [_read_knowledge_base(row["config"]) for row in rows]

    async def get_generated_profile(self, kb_id: str) -> dict | None:
        """读取知识库最近一次生成的结构化画像字典。"""
        return _decode(await self.database.fetchval(
            "SELECT generated_profile FROM rag_knowledge_bases WHERE id=$1 AND deleted_at IS NULL", kb_id,
        ))

    async def update_generated_profile(self, kb_id: str, profile: dict) -> None:
        """独立更新未软删除知识库的 ``generated_profile`` JSONB 列。"""
        await self.database.execute(
            "UPDATE rag_knowledge_bases SET generated_profile=$2 WHERE id=$1 AND deleted_at IS NULL", kb_id, _json(profile),
        )


# ---------------------------------------------------------------------------
# 2. PostgreSQL 文献后处理状态机、槽位与生成结果仓储
# ---------------------------------------------------------------------------
class PostgresPostProcessRepository(PostgresKnowledgeRepository):
    """继承文献写入仓储，扩展后处理槽位计数、摘要/问题条件落库与库画像行查询能力。"""

    async def list_chunks_by_knowledge_id_and_types(
        self, knowledge_id: str, types: Sequence[str], ids: Sequence[str] | None = None,
    ) -> list[StoredChunk]:
        """按文献 ID、分块类型集合及可选分块 ID 子集查询未软删除分块。"""
        rows = await self.database.fetch("""
            SELECT id, knowledge_id, knowledge_base_id, content, chunk_index, start_at, end_at, chunk_type,
                   is_enabled, content_revision, metadata
              FROM chunks WHERE knowledge_id=$1 AND deleted_at IS NULL AND chunk_type=ANY($2::varchar[])
               AND ($3::varchar[] IS NULL OR id=ANY($3::varchar[]))
             ORDER BY chunk_index, id
        """, knowledge_id, types, ids)
        return [StoredChunk(**{**row, "metadata": _decode(row["metadata"])}) for row in rows]

    async def image_info_by_parent(self, knowledge: Knowledge, ids: Sequence[str]) -> dict[str, str]:
        """复用检索侧多模态图片聚合函数，按父正文分块 ID 批量收集挂接图表信息。"""
        targets = {(knowledge.knowledge_base_id, knowledge.id, cid): None for cid in ids if cid}
        result = await collect_scoped_image_info(PostgresSearchResultRepository(self.database), targets)
        return {key[2]: raw for key, raw in result.items()}

    async def complete_processing_without_subtasks(self, knowledge: Knowledge) -> bool:
        """当无需执行任何后处理增强子任务时，按当前代次原子将文献从 ``processing`` 推进至 ``completed``。"""
        return bool(await self.database.fetchval("""
            UPDATE knowledges SET parse_status='completed', summary_status='none', pending_subtasks_count=0,
                   error_message='', processed_at=now(), updated_at=now()
        """ + _PROCESSING + " RETURNING 1", knowledge.id, knowledge.knowledge_base_id, knowledge.parse_attempt))

    async def set_finalizing(
        self, knowledge: Knowledge, tasks: Mapping[str, QueuedTask], outbox: PostgresTaskQueue | None = None,
    ) -> bool:
        """CAS 胜者将文献置为 ``finalizing``、登记全部子任务槽位并可选随事务提交发件箱消息。"""
        if not tasks:
            raise ValueError("finalizing requires at least one subtask")
        if outbox is not None and not outbox.uses_pool(self.database):
            raise ValueError("transactional outbox must share the knowledge database")
        async with self.database.acquire() as conn, conn.transaction():
            if not await conn.fetchval("""
                UPDATE knowledges SET parse_status='finalizing', pending_subtasks_count=$4,
                       summary_status=$5, error_message='', updated_at=now()
            """ + _PROCESSING + " RETURNING 1", knowledge.id, knowledge.knowledge_base_id, knowledge.parse_attempt,
                    len(tasks), "pending" if "summary" in tasks else "none"):
                return False
            await conn.execute("DELETE FROM rag_post_process_slots WHERE knowledge_id=$1", knowledge.id)
            await conn.execute("""
                INSERT INTO rag_post_process_slots(knowledge_id, attempt, slot)
                SELECT $1, $2, unnest($3::text[])
            """, knowledge.id, knowledge.parse_attempt, list(tasks))
            if outbox is not None:
                await outbox.enqueue_in_transaction(conn, list(tasks.values()))
            return True

    async def subtask_pending(self, payload: Subtask) -> bool:
        """核验指定代次与槽位的后处理子任务是否仍处于待结算状态。"""
        return bool(await self.database.fetchval(_PENDING, *_key(payload)))

    async def finalize_subtask(self, payload: Subtask, *, failed: bool = False) -> None:
        """行锁保护下按 ``(knowledge_id, attempt, slot)`` 精确消费一次槽位。

        即使提交后丢失队列确认导致重投，也不会重复扣减其他批次计数；当剩余计数由 1 归 0 时
        自动将 ``finalizing`` 状态的文献推进至 ``completed``。
        """
        async with self.database.acquire() as conn, conn.transaction():
            if not await conn.fetchval("""
                SELECT 1 FROM knowledges WHERE id=$1 AND knowledge_base_id=$2 AND parse_attempt=$3
                  AND deleted_at IS NULL FOR UPDATE
            """, payload.knowledge_id, payload.knowledge_base_id, payload.attempt):
                return
            if not await conn.fetchval("""
                DELETE FROM rag_post_process_slots WHERE knowledge_id=$1 AND attempt=$2 AND slot=$3 RETURNING 1
            """, payload.knowledge_id, payload.attempt, payload.slot):
                return
            await conn.execute("""
                UPDATE knowledges SET pending_subtasks_count=pending_subtasks_count-1, updated_at=now(),
                    summary_status=CASE WHEN parse_status='finalizing' AND $2 AND summary_status IN ('processing','pending') THEN 'failed'
                                        ELSE summary_status END,
                    parse_status=CASE WHEN pending_subtasks_count=1 AND parse_status='finalizing' THEN 'completed' ELSE parse_status END,
                    processed_at=CASE WHEN pending_subtasks_count=1 AND parse_status='finalizing' THEN now() ELSE processed_at END,
                    error_message=CASE WHEN pending_subtasks_count=1 AND parse_status='finalizing' THEN '' ELSE error_message END
                 WHERE id=$1 AND pending_subtasks_count>0
            """, payload.knowledge_id, failed and payload.slot == "summary")

    async def set_summary_status(self, payload: SummaryGenerationPayload, status: str) -> None:
        """在摘要槽位仍有效时条件更新文献 ``summary_status`` 状态。"""
        await self.database.execute("""
            UPDATE knowledges SET summary_status=$5, updated_at=now()
             WHERE id=$1 AND knowledge_base_id=$2 AND parse_attempt=$3 AND parse_status='finalizing'
               AND ($5::varchar <> 'pending' OR summary_status='processing')
               AND deleted_at IS NULL AND EXISTS (SELECT 1 FROM rag_post_process_slots
                    WHERE knowledge_id=$1 AND attempt=$3 AND slot=$4)
        """, *_key(payload), status)

    async def save_summary(
        self, payload: SummaryGenerationPayload, knowledge: Knowledge, texts: Sequence[StoredChunk],
        description: str, profile: dict | None, chunk: StoredChunk | None, *, failed: bool = False,
    ) -> bool:
        """在写事务内锁定文献并核验正文集合、修订号与自定义元数据未漂移后写回摘要与摘要分块。"""
        async with self.database.acquire() as conn, conn.transaction():
            if not await conn.fetchval(_PENDING + " FOR UPDATE OF k", *_key(payload)):
                return False
            meta = await conn.fetchval("SELECT custom_metadata FROM knowledges WHERE id=$1", knowledge.id)
            rows = await conn.fetch("""
                SELECT id, content_revision, is_enabled FROM chunks WHERE knowledge_id=$1
                 AND knowledge_base_id=$2 AND chunk_type='text' AND deleted_at IS NULL FOR SHARE
            """, knowledge.id, knowledge.knowledge_base_id)
            if (_decode(meta) != (_decode(knowledge.custom_metadata) or {})
                    or {tuple(row) for row in rows} != {(c.id, c.content_revision, c.is_enabled) for c in texts}):
                return False
            await conn.execute("""
                UPDATE knowledges SET description=$2, profile=$3, summary_status=$4, updated_at=now() WHERE id=$1
            """, knowledge.id, description, _json(profile), "failed" if failed else "completed")
            if chunk is not None:
                await conn.execute(_INSERT + """
                    ON CONFLICT (id) DO UPDATE SET content=EXCLUDED.content, parent_chunk_id=EXCLUDED.parent_chunk_id,
                        updated_at=now(), deleted_at=NULL
                """, *_chunk_values(chunk))
            return True

    async def save_questions(
        self, payload: QuestionGenerationPayload, chunk: StoredChunk, questions: Sequence[dict],
    ) -> bool:
        """按当前槽位与分块 ``content_revision`` 条件合并派生问题至分块 ``metadata`` JSONB。"""
        meta = {"generated_questions": questions, "generated_questions_revision": chunk.content_revision}
        async with self.database.acquire() as conn, conn.transaction():
            if not await conn.fetchval(_PENDING + " FOR SHARE OF k", *_key(payload)):
                return False
            return bool(await conn.fetchval("""
                UPDATE chunks SET metadata=COALESCE(metadata,'{}'::jsonb) || $5::jsonb, updated_at=now()
                 WHERE id=$1 AND knowledge_id=$2 AND knowledge_base_id=$3 AND content_revision=$4
                   AND chunk_type='text' AND deleted_at IS NULL RETURNING 1
            """, chunk.id, payload.knowledge_id, payload.knowledge_base_id, chunk.content_revision, _json(meta)))

    async def list_knowledge_profile_rows(self, kb_id: str) -> list[dict]:
        """仅查询库内已启用文献的元数据与单篇画像摘要列（含文件夹与标签），不读取正文。"""
        # Shed 已有文献自定义元数据提供文件夹和手动标签，不读取正文。
        rows = await self.database.fetch("""
            SELECT id, title, file_name, file_type, created_at, profile, custom_metadata->'tags' AS tags,
                   custom_metadata->>'folder_path' AS folder_path FROM knowledges
             WHERE knowledge_base_id=$1 AND deleted_at IS NULL AND enable_status='enabled'
               AND parse_status IN ('finalizing','completed') ORDER BY created_at, id
        """, kb_id)
        return [{**r, "tags": _decode(r["tags"]), "profile": _decode(r["profile"])} for r in rows]


# ---------------------------------------------------------------------------
# 3. 内部知识库配置规范化解析、SQL 常量与类型适配器
# ---------------------------------------------------------------------------
def _read_knowledge_base(raw: str) -> PostProcessKnowledgeBase:
    """将 Shed 扁平 JSON 与 WeKnora 嵌套配置统一清洗映射为 ``PostProcessKnowledgeBase``。"""
    data = _decode(raw)
    if not isinstance(data, dict):
        raise ValueError("knowledge base config must be a JSON object")
    config = {key: value for key, value in data.items() if value is not None}
    # Go 的 nil 切片（如 separators）和未配置的指针（如 skip_if_tagged）采用字段默认值。
    for key in ("chunking_config", "auto_tag_config"):
        nested = config.get(key)
        if isinstance(nested, dict):
            config[key] = {k: v for k, v in nested.items() if v is not None}

    kind = config.get("knowledge_base_type") or config.get("type") or "document"
    config["knowledge_base_type"] = kind
    if kind != "document":
        config.pop("auto_tag_config", None)
        config.pop("profile_config", None)
    if kind != "faq":
        config.pop("faq_config", None)
    elif isinstance(faq := config.get("faq_config", {}), dict):
        config["faq_config"] = {k: v for k, v in faq.items() if v not in (None, "")}

    _apply_indexing_strategy(config)
    if "storage_provider" not in config:
        config["storage_provider"] = _storage_provider(config)
    if config.get("vector_store_id") == "":
        config["vector_store_id"] = None
    return _KB.validate_python(config)


def _apply_indexing_strategy(config: dict) -> None:
    """对齐上游 ``IndexingStrategy.Scan`` 语义，将有效嵌套通道开关投影至顶层布尔字段。"""
    strategy = config.get("indexing_strategy")
    if not isinstance(strategy, dict):
        return
    flags = ("vector_enabled", "keyword_enabled", "wiki_enabled")
    # 缺少开关的老配置沿用扁平字段或模型默认值。显式 false 不能当成缺省。
    if all(strategy.get(k) is None for k in flags):
        return
    if any(strategy.get(k) is not None and not isinstance(strategy[k], bool) for k in flags):
        return
    # 策略对象内未设置的布尔字段为 false，原始开关供入库和召回使用。
    config["vector_enabled"] = strategy.get("vector_enabled") is True
    config["keyword_enabled"] = strategy.get("keyword_enabled") is True
    if strategy.get("wiki_enabled"):
        config["additional_capabilities"] = [*config.get("additional_capabilities", ()), "wiki"]


def _storage_provider(config: dict) -> str:
    """兼容 WeKnora 新旧对象存储配置键，仅提取非占位符 ``provider`` 名称，不复制任何凭据。"""
    for key in ("storage_provider_config", "storage_config", "cos_config"):
        storage = config.get(key)
        if isinstance(storage, dict):
            provider = (storage.get("provider") or "").strip().lower()
            if provider and provider != "__pending_env__":
                return provider
    return ""


def _decode(raw):
    """兼容 ``asyncpg`` 默认文本 JSON 与自定义 JSON 编解码器的返回格式。"""
    return json.loads(raw) if isinstance(raw, (bytes, str)) else raw


def _key(payload: Subtask) -> tuple[str, str, int, str]:
    """提取槽位查询与状态更新使用的四元组主键 ``(knowledge_id, kb_id, attempt, slot)``。"""
    return payload.knowledge_id, payload.knowledge_base_id, payload.attempt, payload.slot


_KB = TypeAdapter(PostProcessKnowledgeBase)
_BASE = TypeAdapter(KnowledgeBase)

# 单查与批查均以表主键为准，兼容配置中没有 id 或副本已过期的旧记录。
_KB_SELECT = """
    SELECT jsonb_set(config, '{id}', to_jsonb(id))::text AS config
      FROM rag_knowledge_bases
     WHERE deleted_at IS NULL
"""
_PROCESSING = " WHERE id=$1 AND knowledge_base_id=$2 AND parse_attempt=$3 AND parse_status='processing' AND deleted_at IS NULL"
_PENDING = """
    SELECT 1 FROM knowledges k JOIN rag_post_process_slots s ON s.knowledge_id=k.id AND s.attempt=k.parse_attempt
    WHERE k.id=$1 AND k.knowledge_base_id=$2 AND k.parse_attempt=$3 AND s.slot=$4
      AND k.deleted_at IS NULL AND k.parse_status='finalizing'
"""
