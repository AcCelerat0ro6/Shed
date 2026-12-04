"""检索回查使用的只读仓储投影。每个版本是一份 Knowledge，分块 ID 指向权威原文。"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol, TypeAlias, runtime_checkable

from .retriever import JsonValue
from .search import CitationSource

_KnowledgeJSON: TypeAlias = Mapping[str, JsonValue] | str | bytes | None
_SEARCHABLE_TYPES = frozenset({
    "text", "summary", "table_column", "table_summary", "faq", "image_ocr", "image_caption", "image_vector",
})


def _json_number(value: str | int | float) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite JSON number")
    return number


def _json_object(value: _KnowledgeJSON) -> Mapping[str, JsonValue] | None:
    if value is None or value == "" or value == b"":
        return {}
    if isinstance(value, Mapping):
        return value
    try:
        obj = json.loads(value, parse_int=_json_number, parse_float=_json_number, parse_constant=_json_number)
    except ValueError:
        return None
    if obj is None:
        return {}
    return obj if isinstance(obj, dict) else None


def _metadata_value(value: JsonValue) -> str:
    """fmt.Sprint on JSON decoded into Go interface{}, including nested arrays and maps."""
    if value is None:
        return "<nil>"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        number = _json_number(value)
        # Go's %v uses FormatFloat('g', -1, 64): switch at 1e-4 and 1e6.
        decimal = Decimal(repr(number))
        if number and (abs(number) < 1e-4 or abs(number) >= 1e6):
            mantissa, exponent = format(decimal.normalize(), "e").split("e")
            return f"{mantissa}e{int(exponent):+03d}"
        digits = format(decimal, "f")
        return digits.rstrip("0").rstrip(".") if "." in digits else digits
    if isinstance(value, list):
        return "[" + " ".join(_metadata_value(item) for item in value) + "]"
    if isinstance(value, dict):
        return "map[" + " ".join(f"{k}:{_metadata_value(value[k])}" for k in sorted(value)) + "]"
    return value


@dataclass(frozen=True, slots=True, kw_only=True)
class SearchKnowledge:
    id: str
    knowledge_base_id: str
    title: str = ""
    source: str = ""
    parse_status: str = ""
    metadata: _KnowledgeJSON = None
    file_name: str = ""
    channel: str = "web"
    description: str = ""
    custom_metadata: _KnowledgeJSON = None

    def get_metadata(self) -> dict[str, str] | None:
        obj = _json_object(self.metadata)
        if obj is None:
            return None
        try:
            return {key: _metadata_value(item) for key, item in obj.items()}
        except (OverflowError, ValueError):
            return None

    def custom_metadata_text(self) -> str:
        obj = _json_object(self.custom_metadata)
        if not obj:
            return ""
        try:
            # Sort raw keys before trimming, as Knowledge.CustomMetadataText does.
            lines = []
            for key in sorted(obj):
                if obj[key] is not None and key.strip():
                    text = _metadata_value(obj[key]).strip()
                    if text:
                        lines.append(f"{key.strip()}: {text}")
            return "\n".join(lines)
        except (OverflowError, ValueError):
            return ""


@dataclass(frozen=True, slots=True, kw_only=True)
class SearchChunk:
    source: CitationSource
    is_enabled: bool = True
    index_status: str = "ready"
    next_chunk_id: str = ""
    previous_chunk_id: str = ""

    @property
    def chunk_type(self) -> str:
        return self.source.chunk_type

    @property
    def searchable(self) -> bool:
        # An empty index_status is valid for rows predating synchronization tracking.
        return (self.is_enabled and self.index_status not in {"processing", "failed"}
                and self.chunk_type in _SEARCHABLE_TYPES)


class SearchKnowledgeRepository(Protocol):
    """按 ID 在一次读取中返回当前存在、未软删除的版本记录。缺失的 ID 不返回。"""

    async def get_knowledge_by_ids(self, ids: Sequence[str]) -> Sequence[SearchKnowledge]: ...


class SearchChunkRepository(Protocol):
    """每次批量读取当前未软删除的分块，包括启用状态、索引状态和同一行的正文修订号。"""

    async def list_chunks_by_ids(self, ids: Sequence[str]) -> Sequence[SearchChunk]: ...


class SearchResultRepository(SearchKnowledgeRepository, SearchChunkRepository, Protocol):
    """宿主注入的组合只读接口。查询返回顺序任意，读取失败须抛出异常。"""


@runtime_checkable
class ChunkChildrenRepository(Protocol):
    """Read current children by parent ID for sibling citations and image enrichment."""

    async def list_chunks_by_parent_ids(self, parent_ids: Sequence[str]) -> Sequence[SearchChunk]: ...


ImageChildRepository = ChunkChildrenRepository
