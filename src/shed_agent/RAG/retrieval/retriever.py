"""文献深度调研多模态 RAG 的底层检索核心契约。

本模块定义了检索引擎层最基础的数据模型、枚举类型与抽象协议，作为存储适配器
（如 Elasticsearch）、并发扇出调度器以及上层混合检索服务的共同契约：

- 领域映射：一个专题文献库对应一个 ``knowledge_base_id``，单篇文献（或特定版本）
  对应一个 ``knowledge_id``，文献内的正文片段、派生问题、摘要与图表均通过
  ``chunk_id`` 与 ``source_id`` 关联并可独立溯源。
- 职责边界：本模块仅声明数据结构与 Protocol 接口，不绑定任何具体数据库或向量后端，
  所有业务 ID 均由调用方或入库管线分配。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import IntEnum, StrEnum
from typing import Protocol, TypeAlias, runtime_checkable

from .embedder import Embedder as Embedder

# 通用 JSON 兼容值类型别名，用于分块元数据等半结构化字段。
JsonValue: TypeAlias = str | int | float | bool | None | list["JsonValue"] | dict[str, "JsonValue"]


# ---------------------------------------------------------------------------
# 核心检索枚举
# ---------------------------------------------------------------------------


class RetrieverType(StrEnum):
    """检索召回通道类型。

    具体的检索引擎通过 ``RetrieveEngine.support()`` 声明自身支持的通道子集。
    """

    KEYWORDS = "keywords"
    VECTOR = "vector"
    WEB_SEARCH = "websearch"


class RetrieverEngineType(StrEnum):
    """底层检索引擎后端标识，记录于配置及召回结果中用于路由与分数归一化。"""

    ELASTICSEARCH = "elasticsearch"


class SourceType(IntEnum):
    """索引条目的内容来源类型。

    用于在召回与过滤阶段区分文献正文分块、段落、摘要以及多模态图像向量条目。
    """

    CHUNK = 0
    PASSAGE = 1
    SUMMARY = 2
    IMAGE = 3


class MatchType(IntEnum):
    """单条候选证据的命中来源类型。

    涵盖初始多路召回（向量、关键词、联网检索）以及后续上下文扩展阶段
    （父块回填、前后邻块扩展、对话历史等）产生的证据归属标记。
    """

    EMBEDDING = 0
    KEYWORDS = 1
    NEARBY_CHUNK = 2
    HISTORY = 3
    PARENT_CHUNK = 4
    RELATION_CHUNK = 5  # 保留与既有存储协议对齐的枚举编号，用于兼容读取历史结果。
    GRAPH = 6
    WEB_SEARCH = 7
    DIRECT_LOAD = 8
    DATA_ANALYSIS = 9


# ---------------------------------------------------------------------------
# 核心检索引擎与索引维护协议
# ---------------------------------------------------------------------------


class RetrieveEngine(Protocol):
    """底层检索仓储与检索服务共享的统一只读召回入口。

    错误语义：
        - 整体不可用或参数非法时直接抛出异常；
        - 多通道并发下的部分失败记录在对应 ``RetrieveResult.error`` 中，
          同时保留其余成功通道已取得的命中结果。
    """

    async def retrieve(self, params: RetrieveParams) -> list[RetrieveResult]:
        """按单路检索参数执行召回并返回按引擎/通道组织的结果批次列表。"""
        ...

    def support(self) -> Sequence[RetrieverType]:
        """声明当前引擎实例支持的检索通道列表。"""
        ...


class _IndexMaintenance(Protocol):
    """检索仓储与检索服务共同遵循的底层索引维护内部协议。"""

    async def delete_by_chunk_id_list(
        self, chunk_ids: Sequence[str], dimension: int, knowledge_type: str
    ) -> None:
        """按分块 ID 列表批量删除对应维度的索引条目。"""
        ...

    async def delete_by_source_id_list(
        self, source_ids: Sequence[str], dimension: int, knowledge_type: str
    ) -> None:
        """按来源 ID 列表批量删除索引条目（例如单独清理派生问题索引）。"""
        ...

    async def delete_by_knowledge_id_list(
        self, knowledge_ids: Sequence[str], dimension: int, knowledge_type: str
    ) -> None:
        """按文献/文档 ID 列表批量删除整篇文献的全部索引条目。"""
        ...

    async def copy_indices(
        self,
        source_knowledge_base_id: str,
        source_to_target_knowledge_ids: Mapping[str, str],
        source_to_target_chunk_ids: Mapping[str, str],
        target_knowledge_base_id: str,
        dimension: int,
        knowledge_type: str,
    ) -> None:
        """在两个知识库之间复制索引并复用已有向量，按映射重写文献 ID 与分块 ID。"""
        ...

    async def batch_update_chunk_enabled_status(self, chunk_status_map: Mapping[str, bool]) -> None:
        """批量更新指定分块的启用状态，控制其是否参与检索召回。"""
        ...


class RetrieveEngineRepository(RetrieveEngine, _IndexMaintenance, Protocol):
    """底层存储引擎仓储协议（直接面向 ES / 向量库执行读写）。

    写入时的 ``params`` 可携带按 ``source_id`` 组织的预计算向量以及按 ``chunk_id``
    组织的启用状态映射。
    """

    async def save(self, index_info: IndexInfo, params: Mapping[str, object] | None = None) -> None:
        """写入或更新单条索引记录。"""
        ...

    async def batch_save(
        self, index_info_list: Sequence[IndexInfo], params: Mapping[str, object] | None = None
    ) -> None:
        """批量写入或更新多条索引记录。"""
        ...


class RetrieveEngineService(RetrieveEngine, _IndexMaintenance, Protocol):
    """带向量化编排能力的检索引擎服务协议。

    服务层依据 ``retriever_types`` 决定构建关键词索引、向量索引或两者兼建，
    并使用调用方传入的 ``embedder`` 完成文本向量编码。
    """

    async def index(
        self, embedder: Embedder, index_info: IndexInfo, retriever_types: Sequence[RetrieverType]
    ) -> None:
        """对单条内容按指定通道完成编码并建索引。"""
        ...

    async def batch_index(
        self, embedder: Embedder, index_info_list: Sequence[IndexInfo], retriever_types: Sequence[RetrieverType]
    ) -> None:
        """对多条内容按指定通道批量完成编码并建索引。"""
        ...


# ---------------------------------------------------------------------------
# 查询参数、召回结果与作用域模型
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class RetrievalScope:
    """业务检索和存储召回共用的知识库、文献 ID 范围。

    两组 ID 同时指定时取交集。空文献列表表示不附加文献过滤，
    因此已知交集为空时，调用方应直接返回空结果。
    """

    knowledge_base_ids: tuple[str, ...] | None = None
    knowledge_ids: tuple[str, ...] | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class RetrieveParams(RetrievalScope):
    """单通道召回参数。在库、文献和排除集过滤后截取 top_k。"""

    # 存储层沿用空元组默认值，便于各通道直接迭代。
    knowledge_base_ids: tuple[str, ...] = ()
    knowledge_ids: tuple[str, ...] = ()
    retriever_type: RetrieverType
    query: str = ""
    embedding: Sequence[float] = ()
    tag_ids: Sequence[str] = ()  # 下推至存储层的物理标签过滤条件。
    # 仅排除指定文档型知识库的派生问题索引，不影响 FAQ 相似问命中。
    exclude_generated_question_kb_ids: Sequence[str] = ()
    exclude_knowledge_ids: Sequence[str] = ()
    exclude_chunk_ids: Sequence[str] = ()
    top_k: int = 0
    threshold: float = 0.0
    knowledge_type: str = ""
    additional_params: Mapping[str, object] = field(default_factory=dict)


@dataclass(slots=True, kw_only=True)
class IndexWithScore:
    """存储引擎返回的单条带分候选命中。

    后续 RRF 融合阶段会原地或拷贝更新 ``score``、``keyword_rank`` 与 ``vector_rank``；
    ``vector_score`` 始终保留底层引擎返回的原始向量相似度，供多模态图表保底策略核验。
    """

    id: str
    content: str
    source_id: str
    source_type: SourceType
    chunk_id: str
    knowledge_id: str
    knowledge_base_id: str
    score: float
    match_type: MatchType
    is_enabled: bool
    vector_score: float = 0.0  # 关键词通道命中保持 0.0；向量通道的真实相似度也可能为 0.0。
    chunk: DocumentChunk | None = None
    keyword_rank: int | None = None  # 多路融合时记录关键词通道最优名次（从 1 开始）。
    vector_rank: int | None = None  # 多路融合时记录向量通道最优名次（从 1 开始）。

    def get_score(self) -> float:
        """返回当前参与排序的综合或单路得分（对齐 ScoreComparable 契约）。"""
        return self.score


@dataclass(slots=True, kw_only=True)
class RetrieveResult:
    """单个后端在单一检索通道上的一批召回结果。

    当通道执行发生部分失败时，允许同时保留已取得的 ``results`` 与异常对象 ``error``；
    正常检索但零命中时 ``results`` 为空列表且 ``error`` 为 ``None``。
    """

    retriever_engine_type: RetrieverEngineType = RetrieverEngineType.ELASTICSEARCH
    retriever_type: RetrieverType
    results: list[IndexWithScore] = field(default_factory=list)
    error: Exception | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class RetrieverEngineParams:
    """后端引擎类型与其承担的检索通道之间的路由绑定项。"""

    retriever_engine_type: RetrieverEngineType = RetrieverEngineType.ELASTICSEARCH
    retriever_type: RetrieverType


# ---------------------------------------------------------------------------
# 索引写入与原文片段模型
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class IndexInfo:
    """待写入检索引擎的单条索引文档。

    ``source_id`` 标识具体索引内容来源，允许派生研究问题、摘要与正文分块共享同一
    ``chunk_id``，并在召回后统一回溯至权威正文分块。
    """

    id: str = ""  # 留空时由存储后端自动生成文档主键。
    content: str
    source_id: str
    source_type: SourceType
    chunk_id: str
    knowledge_id: str
    knowledge_base_id: str
    knowledge_type: str
    is_enabled: bool
    is_recommended: bool = False
    chunk: DocumentChunk | None = None  # 可选附带的原文片段与出处元数据。


@dataclass(frozen=True, slots=True)
class DocumentChunk:
    """可独立溯源引用的原文片段投影。

    索引中实际命中的 ``content`` 可能是由该片段派生的研究问题或摘要，
    而 ``text`` 始终保留未改写的权威原文。
    """

    chunk_id: str
    package: str
    version: str
    doc_type: str
    source_url: str
    text: str
    section: str = field(default="", kw_only=True)
    # 学术章节标题路径，供向量化与重排阶段补充上下文，不污染原始 text。
    context_header: str = field(default="", kw_only=True)
    # 分块级 JSON 元数据（例如离线生成的派生问题列表）。
    chunk_metadata: JsonValue = field(default_factory=dict, kw_only=True, hash=False)


@dataclass(frozen=True, slots=True)
class IndexedChunk:
    """文献分块入库时已配对的原文片段与稠密向量。"""

    chunk: DocumentChunk
    embedding: tuple[float, ...]


# ---------------------------------------------------------------------------
# 可选扩展协议与轻量直查接口
# ---------------------------------------------------------------------------


@runtime_checkable
class KnowledgeIndexMover(Protocol):
    """可选的跨知识库索引迁移能力协议。

    按源知识库与文献 ID 定位索引，迁移时完整保留分块 ID 与向量，支持失败重试。
    """

    async def move_knowledge_indices(
        self,
        source_kb: str,
        target_kb: str,
        knowledge_id: str,
        chunk_ids: Sequence[str],
        dimension: int,
        knowledge_type: str,
    ) -> None:
        """将指定文献的分块索引从源知识库迁移至目标知识库。"""
        ...


@runtime_checkable
class KnowledgeIndexMoveValidator(Protocol):
    """可选的索引迁移前置校验协议，用于在首次写入前探测后端限制。"""

    async def validate_knowledge_index_move(self) -> None:
        """校验当前存储后端是否具备索引迁移能力，不满足时抛出异常。"""
        ...


@runtime_checkable
class MigrationDocumentSearch(Protocol):
    """轻量原文直查协议。

    仅返回按相关度排序的原文片段；若需获取得分、命中通道、多模态图片证据或部分错误状态，
    应使用 ``RetrieveEngine.retrieve`` 或上层 ``DocumentSearch``。
    """

    async def search_keywords(
        self, query: str, scope: RetrievalScope, *, limit: int
    ) -> list[DocumentChunk]:
        """按关键词相关度降序返回限定范围内的原文片段。"""
        ...

    async def search_vector(
        self, embedding: Sequence[float], scope: RetrievalScope, *, limit: int
    ) -> list[DocumentChunk]:
        """按向量相似度降序返回限定范围内的原文片段。"""
        ...
