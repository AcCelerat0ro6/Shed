"""检索结果回查使用的只读仓储协议与文献/分块投影模型。

当 Elasticsearch 召回并融合出候选分块 ID 后，检索流水线需要向权威元数据存储
（如 PostgreSQL）批量回查文献记录与分块原文，以完成软删除过滤、启用状态核验、
正文修订号校验以及多模态图表子块富化。本模块定义这一只读边界的投影类型与 Protocol。
"""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Protocol, TypeAlias, runtime_checkable

from .retriever import JsonValue
from .search import CitationSource

# 文献元数据列允许接受的输入形态（已解析映射、JSON 字符串/字节或空值）。
_KnowledgeJSON: TypeAlias = Mapping[str, JsonValue] | str | bytes | None

# 允许进入文献检索候选集的分块类型白名单，涵盖正文、摘要、表格、FAQ 及多模态图表子块。
_SEARCHABLE_TYPES = frozenset({
    "text", "summary", "table_column", "table_summary", "faq", "image_ocr", "image_caption", "image_vector",
})


# ---------------------------------------------------------------------------
# 对外只读回查仓储协议
# ---------------------------------------------------------------------------


class SearchKnowledgeRepository(Protocol):
    """文献/文档级只读回查协议。

    单次批量查询返回当前存在且未软删除的文献记录，缺失的 ID 静默忽略。
    """

    async def get_knowledge_by_ids(self, ids: Sequence[str]) -> Sequence[SearchKnowledge]:
        """按文献 ID 列表批量读取当前有效的文献元数据投影。"""
        ...


class SearchChunkRepository(Protocol):
    """分块级只读回查协议。

    每次批量读取未软删除分块的最新快照，包含启用状态、索引同步状态、前后邻块指针
    以及与正文同行的内容修订号（``content_revision``）。
    """

    async def list_chunks_by_ids(self, ids: Sequence[str]) -> Sequence[SearchChunk]:
        """按分块 ID 列表批量读取当前有效的权威分块投影。"""
        ...


class SearchResultRepository(SearchKnowledgeRepository, SearchChunkRepository, Protocol):
    """宿主注入的组合只读回查接口，同时提供文献元数据与分块原文批量读取能力。

    返回顺序不做要求；底层存储读取失败时必须抛出异常，由调用方决定终止或降级。
    """


@runtime_checkable
class ChunkChildrenRepository(Protocol):
    """按父分块 ID 批量读取子分块的可选仓储协议。

    用于检索后回查同一父块下的兄弟引文以及关联的 ``image_ocr`` / ``image_caption`` 图表子块。
    """

    async def list_chunks_by_parent_ids(self, parent_ids: Sequence[str]) -> Sequence[SearchChunk]:
        """批量查询属于给定父分块 ID 集合的全部当前未软删除子分块。"""
        ...


# 历史兼容别名，保留以供多模态图片富化路径复用。
ImageChildRepository = ChunkChildrenRepository


# ---------------------------------------------------------------------------
# 文献与分块只读投影模型
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class SearchKnowledge:
    """检索回查所需的文献级只读元数据投影（一篇论文或文档版本对应一条记录）。"""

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
        """将文献 ``metadata`` JSON 字段展平为字符串键值对字典；无法解析时返回 ``None``。"""
        obj = _json_object(self.metadata)
        if obj is None:
            return None
        try:
            return {key: _metadata_value(item) for key, item in obj.items()}
        except (OverflowError, ValueError):
            return None

    def custom_metadata_text(self) -> str:
        """将文献自定义元数据按原始键名排序并格式化为多行 ``key: value`` 文本供上下文注入。"""
        obj = _json_object(self.custom_metadata)
        if not obj:
            return ""
        try:
            # 按原始键名字典序排列后再裁剪空白，保持格式化输出完全确定。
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
    """检索回查所需的分块只读投影，包装权威 ``CitationSource`` 与同步/邻接状态。"""

    source: CitationSource
    is_enabled: bool = True
    index_status: str = "ready"
    next_chunk_id: str = ""
    previous_chunk_id: str = ""

    @property
    def chunk_type(self) -> str:
        """透传底层权威分块的类型标识（如 ``text``、``image_vector``、``faq`` 等）。"""
        return self.source.chunk_type

    @property
    def searchable(self) -> bool:
        """判断当前分块是否具备参与检索输出的有效资格。

        要求分块已启用、索引未处于 ``processing`` / ``failed`` 状态（空字符串视为历史有效行），
        且分块类型位于 ``_SEARCHABLE_TYPES`` 白名单内。
        """
        # 空 index_status 兼容早于索引同步追踪机制入库的历史记录。
        return (self.is_enabled and self.index_status not in {"processing", "failed"}
                and self.chunk_type in _SEARCHABLE_TYPES)


# ---------------------------------------------------------------------------
# 内部 JSON 解码与值格式化辅助函数
# ---------------------------------------------------------------------------


def _json_number(value: str | int | float) -> float:
    """将 JSON 数值解析为有限浮点数，拒绝 NaN 与无穷大。"""
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("non-finite JSON number")
    return number


def _json_object(value: _KnowledgeJSON) -> Mapping[str, JsonValue] | None:
    """将元数据字段解析为映射对象；空值返回 ``{}``，损坏 JSON 或非对象返回 ``None``。"""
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
    """以确定性文本格式渲染嵌套 JSON 元数据值（对齐 Go ``fmt.Sprint`` 对标量、数组与映射的格式化规则）。"""
    if value is None:
        return "<nil>"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        number = _json_number(value)
        # 对齐 Go %v 的 FormatFloat('g', -1, 64) 规则：绝对值 < 1e-4 或 >= 1e6 时切换科学计数法。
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
