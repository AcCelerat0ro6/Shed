"""PostgreSQL 文献与分块检索只读回查仓储实现。

本模块基于 ``asyncpg`` 连接池实现 ``SearchResultRepository``、``ChunkChildrenRepository``
以及知识库全量文献列举接口，支撑文献深度调研检索后段的权威数据回填：
- 每次批量回查独立执行查询，确保重排之后的二次回查能够即时观察到最新提交的内容修订号；
- 严格反序列化 ``chunks.source_locators`` JSON 数组为标准 ``SourceLocator`` 坐标集合，
  为 PDF 阅读器点击引用跳页与字符级高亮提供强类型保障。
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import fields
from typing import TYPE_CHECKING

from ..chat_pipeline.qa_resolution import ListedKnowledge
from .search import CitationSource, SourceLocator, SourceLocators
from .search_result_repository import SearchChunk, SearchKnowledge

if TYPE_CHECKING:
    from asyncpg import Pool


# ---------------------------------------------------------------------------
# PostgreSQL 检索回查仓储实现
# ---------------------------------------------------------------------------


class PostgresSearchResultRepository:
    """面向 PostgreSQL ``knowledges`` / ``chunks`` 表的批量只读回查仓储。

    连接池生命周期由宿主应用托管；表名依据当前连接的 ``search_path`` 解析。
    分块自身的可选 ``source_url`` 与 ``section`` 直接从 ``chunks.metadata`` 提取，
    避免与文献级 ``knowledges.source`` 来源混用。
    """

    def __init__(self, database: Pool) -> None:
        self._database = database

    async def get_knowledge_by_ids(self, ids: Sequence[str]) -> list[SearchKnowledge]:
        """按文献 ID 列表单次批量读取所有未软删除的文献记录。"""
        if not ids:
            return []
        rows = await self._database.fetch(_KNOWLEDGE_BATCH, list(ids))
        return [SearchKnowledge(**row) for row in rows]

    async def list_knowledge_by_knowledge_base_id(self, kb_id: str) -> list[ListedKnowledge]:
        """按知识库 ID 枚举全部未软删除文献元数据，满足 ``QAKnowledgeRepository`` 协议以支持标签与年份前置筛选。"""
        if not kb_id or not kb_id.strip():
            return []
        rows = await self._database.fetch(_KNOWLEDGE_BY_BASE, kb_id)
        return [ListedKnowledge(**row) for row in rows]

    async def list_chunks_by_ids(self, ids: Sequence[str]) -> list[SearchChunk]:
        """按分块 ID 列表单次批量读取未软删除的权威分块快照。"""
        return await self._read_chunks(_CHUNK_BATCH, ids)

    async def list_chunks_by_parent_ids(self, parent_ids: Sequence[str]) -> list[SearchChunk]:
        """按父分块 ID 列表单次批量读取归属其下的全部未软删除子分块（含图表 OCR/Caption 子块）。"""
        return await self._read_chunks(_CHILD_BATCH, parent_ids)

    async def _read_chunks(self, query: str, ids: Sequence[str]) -> list[SearchChunk]:
        """执行分块查询 SQL 并将每行映射为带完整 ``CitationSource`` 定位信息的 ``SearchChunk``。"""
        if not ids:
            return []
        rows = await self._database.fetch(query, list(ids))
        return [
            SearchChunk(
                source=CitationSource(
                    chunk_id=row["id"], knowledge_id=row["knowledge_id"], knowledge_base_id=row["knowledge_base_id"],
                    text=row["content"], chunk_index=row["chunk_index"], chunk_type=row["chunk_type"],
                    parent_chunk_id=row["parent_chunk_id"], start_at=row["start_at"], end_at=row["end_at"],
                    content_revision=row["content_revision"], context_header=row["context_header"],
                    image_info=row["image_info"],
                    chunk_metadata=row["metadata"], source_locators=_read_locators(row["source_locators"]),
                    source_url=row["source_url"] or "", section=row["section"] or "",
                ),
                is_enabled=row["is_enabled"], index_status=row["index_status"] or "",
                previous_chunk_id=row["pre_chunk_id"] or "", next_chunk_id=row["next_chunk_id"] or "",
            )
            for row in rows
        ]


# ---------------------------------------------------------------------------
# 内部 SQL 查询模板与 SourceLocator 反序列化辅助函数
# ---------------------------------------------------------------------------

_KNOWLEDGE_BATCH = """
    SELECT id, knowledge_base_id, COALESCE(title, '') AS title, COALESCE(source, '') AS source,
           COALESCE(parse_status, '') AS parse_status, metadata::text AS metadata,
           COALESCE(file_name, '') AS file_name, COALESCE(channel, '') AS channel, COALESCE(description, '') AS description,
           custom_metadata::text AS custom_metadata
      FROM knowledges
     WHERE id = ANY($1::varchar[]) AND deleted_at IS NULL
"""

_KNOWLEDGE_BY_BASE = """
    SELECT id, knowledge_base_id, COALESCE(title, '') AS title, COALESCE(source, '') AS source,
           COALESCE(parse_status, '') AS parse_status, metadata::text AS metadata,
           COALESCE(file_name, '') AS file_name, COALESCE(channel, '') AS channel, COALESCE(description, '') AS description,
           custom_metadata::text AS custom_metadata,
           COALESCE(enable_status, '') AS enable_status, COALESCE(file_type, '') AS file_type
      FROM knowledges
     WHERE knowledge_base_id = $1 AND deleted_at IS NULL
"""

_CHUNK_SELECT = """
    SELECT id, knowledge_id, knowledge_base_id, COALESCE(content, '') AS content, COALESCE(chunk_index, 0) AS chunk_index,
           COALESCE(chunk_type, '') AS chunk_type, parent_chunk_id, pre_chunk_id, next_chunk_id, start_at, end_at,
           COALESCE(content_revision, 0) AS content_revision, COALESCE(is_enabled, false) AS is_enabled, index_status,
           COALESCE(context_header, '') AS context_header, metadata::text AS metadata, source_locators::text AS source_locators,
           metadata ->> 'source_url' AS source_url, metadata ->> 'section' AS section,
           COALESCE(image_info, '') AS image_info
      FROM chunks
     WHERE deleted_at IS NULL
"""
_CHUNK_BATCH = _CHUNK_SELECT + " AND id = ANY($1::varchar[])"
_CHILD_BATCH = _CHUNK_SELECT + " AND parent_chunk_id = ANY($1::varchar[])"

# 预建 SourceLocator 字段查找表，加速反序列化时的键名匹配与类型校验。
_LOCATOR_FIELDS = {f.name: f for f in fields(SourceLocator)}


def _read_locators(raw: str | None) -> SourceLocators | None:
    """将数据库 ``source_locators`` JSON 文本反序列化为不可变 ``SourceLocators`` 元组。"""
    if not raw:
        return None
    value = json.loads(raw)
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError("source_locators must be a JSON array")
    return tuple(_read_locator(item) for item in value)


def _read_locator(raw: object) -> SourceLocator:
    """将单个定位 JSON 对象严格反序列化为 ``SourceLocator``。

    对齐前向兼容解码语义：JSON ``null`` 标量保持零值、忽略新版本写入方附加的未知字段，
    同时严格拦截非有限坐标、类型错误及超出有符号 64 位整数范围的值。
    """
    if raw is None:
        return SourceLocator()
    if not isinstance(raw, dict):
        raise ValueError("source_locators entries must be objects")
    values = {}
    for key, value in raw.items():
        field = _LOCATOR_FIELDS.get(key.lower())
        if field is None or value is None:
            continue
        if field.name == "bbox":
            if not isinstance(value, list) or any(v is not None and type(v) not in (int, float) for v in value):
                raise ValueError("source locator bbox must be an array of numbers")
            coords = tuple(0.0 if v is None else float(v) for v in value)
            if not all(math.isfinite(v) for v in coords):
                raise ValueError("source locator bbox contains a non-finite coordinate")
            values[field.name] = coords
        elif type(value) is not type(field.default):
            raise ValueError(f"invalid source locator field {field.name}")
        elif type(value) is int and not -(2**63) <= value < 2**63:
            raise ValueError(f"source locator {field.name} is outside int64 range")
        else:
            values[field.name] = value
    return SourceLocator(**values)
