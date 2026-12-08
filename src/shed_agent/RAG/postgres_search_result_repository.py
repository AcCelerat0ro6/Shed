"""WeKnora PostgreSQL 表上的文本检索回查。一次调用读取一个批次的当前行。"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from dataclasses import fields
from typing import TYPE_CHECKING

from .qa_resolution import ListedKnowledge
from .search import CitationSource, SourceLocator, SourceLocators
from .search_result_repository import SearchChunk, SearchKnowledge

if TYPE_CHECKING:
    from asyncpg import Pool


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

_LOCATOR_FIELDS = {f.name: f for f in fields(SourceLocator)}


def _read_locator(raw: object) -> SourceLocator:
    # encoding/json leaves scalar fields at their zero values for JSON null
    # and ignores unknown fields when reading a struct from a newer writer.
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


def _read_locators(raw: str | None) -> SourceLocators | None:
    if not raw:
        return None
    value = json.loads(raw)
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError("source_locators must be a JSON array")
    return tuple(_read_locator(item) for item in value)


class PostgresSearchResultRepository:
    """宿主拥有连接池；每批回查独立读取，使重排后的读取可见已经提交的新修订。

    表按 PostgreSQL search_path 解析。库和版本以 ID 标识。分块自身的可选 URL
    与章节名取自 chunks.metadata 的 source_url 和 section，不与版本来源混用。
    """

    def __init__(self, database: Pool) -> None:
        self._database = database

    async def get_knowledge_by_ids(self, ids: Sequence[str]) -> list[SearchKnowledge]:
        if not ids:
            return []
        rows = await self._database.fetch(_KNOWLEDGE_BATCH, list(ids))
        return [SearchKnowledge(**row) for row in rows]

    async def list_knowledge_by_knowledge_base_id(self, kb_id: str) -> list[ListedKnowledge]:
        """按知识库 ID 枚举全部未软删除文档元数据，满足 `QAKnowledgeRepository` 协议以支持全库标签与年份前置筛选。"""
        if not kb_id or not kb_id.strip():
            return []
        rows = await self._database.fetch(_KNOWLEDGE_BY_BASE, kb_id)
        return [ListedKnowledge(**row) for row in rows]

    async def list_chunks_by_ids(self, ids: Sequence[str]) -> list[SearchChunk]:
        return await self._read_chunks(_CHUNK_BATCH, ids)

    async def list_chunks_by_parent_ids(self, parent_ids: Sequence[str]) -> list[SearchChunk]:
        return await self._read_chunks(_CHILD_BATCH, parent_ids)

    async def _read_chunks(self, query: str, ids: Sequence[str]) -> list[SearchChunk]:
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
