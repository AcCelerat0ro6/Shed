"""文献检索请求契约、权威引文原文、坐标定位及上下文合并协议。

本模块位于多模态 RAG 检索子系统的对外契约层，面向文献深度调研 Agent 工具与流水线编排层：
- 请求侧：定义文本检索 ``SearchParams``、以图搜图/图文混合检索 ``ImageSearchParams`` 及模式枚举；
- 结果侧：定义 ``SearchResult`` / ``ImageSearchResult``，通过 ``CitationSource`` 与
  ``SourceLocator`` 实现 PDF 页码、归一化边界框（bbox）与原文字符级高亮溯源；
- 协议侧：定义 ``DocumentSearch`` 检索入口与 ``ContextMerger`` 上下文去重叠合并契约。
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field, fields, replace
from enum import StrEnum
from typing import Protocol, TypeAlias

from ..type.rerank import RerankOptions, is_rerank_enabled
from .imageprep import validate_query_image
from .retriever import IndexWithScore, JsonValue, MatchType, RetrievalScope
from .retriever_config import DEFAULT_RETRIEVAL_TOP_K

# 单次混合检索候选池的最大容量上限，防止极端大 top_k 拖垮存储与重排阶段。
_MAX_RETRIEVAL_POOL_SIZE = 500


# ---------------------------------------------------------------------------
# 对外核心检索与合并协议
# ---------------------------------------------------------------------------


class DocumentSearch(Protocol):
    """面向文献深度调研 Agent 与编排层的统一检索服务协议。

    实现方在执行召回前须先调用 ``params.validate()`` 校验参数组合，
    并使用 ``params.effective_match_count`` 作为实际候选深度；
    当 ``skip_context_enrichment`` 为 ``False`` 时，默认允许回查父块与相邻块。
    """

    async def search(self, params: SearchParams) -> list[SearchResult]:
        """执行文献检索并返回有序的多模态证据列表。"""
        ...


class ContextMerger(Protocol):
    """检索命中结果的上下文扩展与去重叠合并协议。

    仅允许对同一篇文献、同一内容修订内的父块或相邻分块执行合并，
    确保长方法论与多步推导公式的完整性同时不破坏引文溯源准确性。
    """

    async def merge(self, results: Sequence[SearchResult]) -> list[SearchResult]:
        """按原文物理顺序拼接上下文，并严格保留每段证据的原始 ID、修订号与坐标定位。

        合并约束：
            - 按字符区间去除重叠前必须确认坐标与正文属于同一修订号；坐标失效时退回已核实的原文；
            - 对已经合并过的结果二次处理时保留原始 ``citation_sources``，防止重复拼接或错误归属。
        """
        ...


# ---------------------------------------------------------------------------
# 检索模式与请求参数模型
# ---------------------------------------------------------------------------


class SearchMode(StrEnum):
    """根据向量与关键词通道开关推导出的实际检索模式。"""

    HYBRID = "hybrid"
    KEYWORD = "keyword"
    SEMANTIC = "semantic"
    DISABLED = "disabled"


@dataclass(frozen=True, slots=True, kw_only=True)
class SearchParams(RetrievalScope):
    """单次文献检索请求的完整参数对象。

    封装查询文本、可选预计算查询向量、通道开关与阈值、目标知识库/文献过滤范围、
    上下文扩展开关以及可选的重排覆盖项。
    """

    query_text: str = ""
    query_embedding: Sequence[float] | None = None  # 可由调用方预先计算并复用的查询向量。
    vector_threshold: float = 0.0  # 向量相似度过滤下限；0.0 表示保留全部向量命中。
    keyword_threshold: float = 0.0  # 关键词得分过滤下限；0.0 表示保留全部关键词命中。
    match_count: int = 0
    disable_keywords_match: bool = False
    disable_vector_match: bool = False
    tag_ids: tuple[str, ...] | None = None  # 下推至存储索引层的物理标签过滤条件。
    scope_tag_ids: tuple[str, ...] | None = None  # 前端/用户选定的逻辑专题标签作用域，供检索追踪记录。
    skip_context_enrichment: bool = False
    rerank: RerankOptions | None = None  # 为 None 时跳过重排，直接返回融合召回结果。

    def primary_knowledge_base_id(self, default_id: str | None = None) -> str:
        """优先使用首个显式知识库，其次使用宿主默认库。均未提供时返回空字符串。"""
        if self.knowledge_base_ids:
            return self.knowledge_base_ids[0]
        return default_id or ""

    @property
    def effective_match_count(self) -> int:
        """计算生效的候选返回上限，不修改请求对象上的原始 ``match_count``。

        非正值回退至 ``DEFAULT_RETRIEVAL_TOP_K``，并受 ``_MAX_RETRIEVAL_POOL_SIZE`` 截断保护。
        """
        if self.match_count <= 0:
            return DEFAULT_RETRIEVAL_TOP_K
        return min(self.match_count, _MAX_RETRIEVAL_POOL_SIZE)

    @property
    def mode(self) -> SearchMode:
        """依据关键词与向量通道开关推导当前检索模式。"""
        if self.disable_keywords_match:
            return SearchMode.DISABLED if self.disable_vector_match else SearchMode.SEMANTIC
        return SearchMode.KEYWORD if self.disable_vector_match else SearchMode.HYBRID

    def validate(self) -> None:
        """校验查询文本、预计算向量与重排选项之间的合法组合。

        规则：
            - 当 ``query_text`` 为空白时，仅允许在纯语义模式下携带非空 ``query_embedding``；
            - 若启用了文本重排，则 ``query_text`` 必填。

        Raises:
            ValueError: 重排配置非法，或缺少必需的查询文本/查询向量。
        """
        RerankOptions.validate(self.rerank)
        if self.query_text.strip():
            return
        if self.mode != SearchMode.SEMANTIC or self.query_embedding is None or len(self.query_embedding) == 0:
            raise ValueError("query_text is required unless semantic search has a precomputed query_embedding")
        if is_rerank_enabled(self.rerank):
            raise ValueError("query_text is required when rerank is enabled")


@dataclass(frozen=True, slots=True, kw_only=True)
class ImageSearchParams(SearchParams):
    """支持以图搜图与图文联合检索的参数对象。

    当附带 ``query_image`` 时，向量通道基于查询图片生成多模态向量；
    若同时提供 ``query_text``，文本可用于关键词召回及重排打分。
    """

    query_image: bytes = field(default=b"", repr=False)
    query_image_media_type: str = ""

    def validate(self) -> None:
        """校验图文检索参数组合；未传图片时退化为标准 ``SearchParams.validate()``。

        Raises:
            ValueError: 图片格式/体积不合法、纯图检索关闭了向量召回，或开启重排却缺失查询文本。
        """
        if not self.query_image:
            return SearchParams.validate(self)
        RerankOptions.validate(self.rerank)
        validate_query_image(self.query_image, self.query_image_media_type)
        if not self.query_text.strip():
            if self.disable_vector_match:
                raise ValueError("an image-only search requires vector recall")
            if is_rerank_enabled(self.rerank):
                raise ValueError("query_text is required when rerank is enabled")


# ---------------------------------------------------------------------------
# 检索证据与多模态结果模型
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class SearchResult:
    """文献检索命中的单条证据（原始分块或上下文合并后的段落）及其完整出处。

    不变量：
        - 当结果经上下文合并改写正文后（``content_rewritten=True``），
          ``citation_sources`` 中每一条元素均保有各自未改写的权威原文与原始定位；
        - 当 ``citation_sources`` 就绪时，顶层 ``source_locators`` 会自动去重汇集各原文定位。
    """

    citation_sources: tuple[SearchResult, ...] | None = None
    id: str = ""  # 主命中的原始分块 ID。
    content: str = ""
    knowledge_id: str = ""
    chunk_index: int = 0
    knowledge_title: str = ""
    start_at: int = 0
    end_at: int = 0
    seq: int = 0
    score: float = 0.0
    vector_score: float = 0.0
    match_type: MatchType = MatchType.EMBEDDING  # 默认对应枚举零值。
    sub_chunk_id: tuple[str, ...] | None = None  # 与当前结果关联的子/邻分块 ID 序列（沿用既有单数命名）。
    # 文档级字符串元数据（如文献元数据键值，或包名/版本/文档类型）。
    metadata: dict[str, str] | None = None
    chunk_type: str = ""
    parent_chunk_id: str = ""
    knowledge_source: str = ""  # 文献级来源标识（如本地导入、web_search），与原文定位 URL 独立。
    chunk_metadata: JsonValue | bytes = None
    context_header: str = ""
    matched_content: str = ""  # 实际命中的索引文本（可能是派生问题或摘要）。
    knowledge_base_id: str = ""
    source_locators: SourceLocators | None = None
    content_revision: int = 0
    content_rewritten: bool = False
    primary_source: CitationSource | None = None  # 扩展前的主命中权威分块快照。
    sub_chunk_ids_are_matches: bool = field(default=False, repr=False)  # True 表示父块槽位仅记录命中 ID，未拼接正文。

    def __post_init__(self) -> None:
        source = self.primary_source
        if source is not None and not self.id:
            # 直接由原始 CitationSource 构造命中结果；若调用方已显式重建扩展结果则沿用传入字段。
            original_fields = {
                "id": source.chunk_id, "content": source.text, "knowledge_id": source.knowledge_id,
                "knowledge_base_id": source.knowledge_base_id, "chunk_index": source.chunk_index,
                "seq": source.chunk_index, "start_at": source.start_at or 0, "end_at": source.end_at or 0,
                "chunk_type": source.chunk_type, "parent_chunk_id": source.parent_chunk_id or "",
                "chunk_metadata": source.chunk_metadata, "context_header": source.context_header,
                "content_revision": source.content_revision, "source_locators": source.source_locators,
            }
            for name, value in original_fields.items():
                object.__setattr__(self, name, value)
        inferred_rewrite = bool(self.sub_chunk_id) and not self.sub_chunk_ids_are_matches and not self.content_rewritten
        if inferred_rewrite:
            object.__setattr__(self, "content_rewritten", True)
        if inferred_rewrite or (self.content_rewritten and self.citation_sources is not None):
            # 引文列表就绪时统一从各权威原文汇集定位；允许在引文回查前暂存显式传入的合并定位。
            object.__setattr__(self, "source_locators", _citation_locators(self.citation_sources))

    @classmethod
    def from_hit(
        cls, hit: IndexWithScore, *, primary_source: CitationSource, knowledge_title: str,
        metadata: dict[str, str] | None = None, knowledge_source: str = "",
    ) -> SearchResult:
        """将存储层单条命中行与其指向的权威原始分块配对为检索结果。

        即使命中索引行是派生研究问题，也会通过 ``chunk_id`` 严格校验并回指权威原文；
        当原始分块携带 ``image_info`` 且以 ``SearchResult`` 调用时，自动提升为 ``ImageSearchResult``。

        Raises:
            ValueError: ``hit`` 与 ``primary_source`` 的 ``(knowledge_base_id, knowledge_id, chunk_id)`` 不一致。
        """
        if (hit.knowledge_base_id, hit.knowledge_id, hit.chunk_id) != (
            primary_source.knowledge_base_id, primary_source.knowledge_id, primary_source.chunk_id
        ):
            raise ValueError("primary_source must identify the original chunk of the search hit")
        result_type = ImageSearchResult if cls is SearchResult and primary_source.image_info else cls
        return result_type(
            primary_source=primary_source,
            knowledge_title=knowledge_title,
            knowledge_source=knowledge_source,
            score=hit.score,
            vector_score=hit.vector_score,
            match_type=hit.match_type,
            matched_content=hit.content,
            metadata=None if metadata is None else metadata.copy(),
        )

    @property
    def image_info(self) -> str:
        """返回关联的图片元数据 JSON 字符串；未提升为图像结果时读取主分块快照。"""
        return self.primary_source.image_info if self.primary_source else ""

    @property
    def matched_images(self) -> tuple[MatchedImage, ...]:
        """返回该结果携带的已命中图表身份列表；纯文本结果为空元组。"""
        return ()

    @property
    def citable_sources(self) -> tuple[SearchResult, ...]:
        """返回允许对外核验和渲染引用的权威原文来源列表。

        未改写正文的结果可直接引用自身；正文经过合并改写后，仅返回已核实的
        ``citation_sources``，杜绝将拼接正文直接作为单块引文。
        """
        if self.citation_sources:
            return self.citation_sources
        if self.content_rewritten or not self.id:
            return ()
        return (self,)

    def with_context(
        self, content: str, *, sub_chunk_id: tuple[str, ...] | None = None,
        citation_sources: tuple[SearchResult, ...] | None = None,
    ) -> SearchResult:
        """基于当前结果组装上下文扩展后的新实例，自动从 ``citation_sources`` 汇集并去重定位坐标。"""
        return replace(
            self, content=content, content_rewritten=True, sub_chunk_id=sub_chunk_id,
            sub_chunk_ids_are_matches=False, citation_sources=citation_sources, source_locators=None,
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class ImageSearchResult(SearchResult):
    """携带多模态图表元数据与命中图片引用句柄的检索结果子类。"""

    image_info: str = ""
    matched_images: tuple[MatchedImage, ...] = ()
    # 合并正文按可见图片剪裁后，仍由原始引文正文暴露出的底层存储引用句柄集合。
    evidence_handles: tuple[str, ...] = ()

    @classmethod
    def from_result(cls, result: SearchResult) -> ImageSearchResult:
        """仅在需要持久化写入图片字段时，将纯文本 ``SearchResult`` 提升为 ``ImageSearchResult``。"""
        if isinstance(result, ImageSearchResult):
            return result
        values = {f.name: getattr(result, f.name) for f in fields(SearchResult)}
        return cls(**values, image_info=result.image_info, matched_images=result.matched_images)

    def __post_init__(self) -> None:
        if self.primary_source is not None and not self.id:
            object.__setattr__(self, "image_info", self.primary_source.image_info)
        SearchResult.__post_init__(self)


# 流水线各阶段可能收到来自宿主插件的稀疏候选列表（含 None 占位）；同时保持普通结果列表可变。
SearchResultList: TypeAlias = list[SearchResult] | list[SearchResult | None]


# ---------------------------------------------------------------------------
# 权威引文源与原文精确定位模型
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class CitationSource:
    """一条可独立引用与防幻觉校验的原始文献分块快照。

    - ``text`` 始终保留该分块的权威原文；
    - ``start_at`` / ``end_at`` 为解析后 Markdown 正文中的 Unicode 码点偏移区间；
    - ``content_revision`` 记录内容编辑修订号（0 表示从未编辑），供重排后回查检测版本漂移；
    - ``source_locators`` 指向原始 PDF/文档物理坐标系，供前端双层阅读器精准跳页高亮。
    """

    chunk_id: str
    knowledge_id: str
    knowledge_base_id: str
    text: str
    chunk_index: int
    chunk_type: str = ""
    parent_chunk_id: str | None = None
    source_url: str = ""
    section: str = ""
    start_at: int | None = None
    end_at: int | None = None
    content_revision: int = 0
    source_locators: SourceLocators | None = None
    # 从该原始分块直接读取；相邻块各自保留独立的学术章节路径与分块元数据。
    context_header: str = ""
    chunk_metadata: JsonValue | bytes = field(default=None, hash=False)
    image_info: str = ""


@dataclass(frozen=True, slots=True, kw_only=True)
class SourceLocator:
    """原始文献中的物理位置坐标，用于点击引用跳转与字符级高亮。

    坐标系约定：
        - 页码（``page``）、段落、幻灯片、表格行及章节编号均从 1 开始计数；
        - 文本区间 ``start`` / ``end`` 为 Unicode 码点的左闭右开区间；
        - ``bbox`` 以页面左上角为原点，按页面宽高归一化至 ``[0, 1]``（常规矩形为 4 元组）；
        - 仅填写当前 ``type`` 对应的坐标字段，其余字段保持零值。
    """

    type: str = ""  # 支持 pdf、docx、slide、sheet、text、time、section 或 html。
    source_id: str = ""  # 上游解析产出的原始版面块 ID。
    source_hash: str = ""
    mapping: str = ""
    partial: bool = False
    page: int = 0
    bbox: tuple[float, ...] | None = None  # 归一化边界框坐标序列，常规矩形含 4 个浮点数。
    block: int = 0
    slide: int = 0
    sheet: str = ""
    row_start: int = 0
    row_end: int = 0
    start: int = 0
    end: int = 0
    start_ms: int = 0
    end_ms: int = 0
    section: int = 0
    anchor: str = ""
    title: str = ""
    quote: str = ""


# 不可变的原文定位序列别名，可直接作为 dataclass 字段与缓存键组件。
SourceLocators: TypeAlias = tuple[SourceLocator, ...]


@dataclass(frozen=True, slots=True, kw_only=True)
class MatchedImage:
    """被图像向量通道命中（或在去重/合并中继承保留）的图表身份标识。"""

    chunk_id: str
    knowledge_base_id: str
    url: str


# ---------------------------------------------------------------------------
# 元数据解码与定位合并辅助函数
# ---------------------------------------------------------------------------


def merge_source_locators(a: SourceLocators | None, b: SourceLocators | None) -> SourceLocators | None:
    """按首次出现顺序合并两组原文定位并去重。

    判重规则忽略展示用 ``title`` 与 ``anchor`` 字段，且将 ``None`` 与空 ``bbox`` 视为等价。
    """
    if not b:
        return a
    if not a:
        return b

    # 定位等价性排除展示标题和锚点，并将 None 与空 bbox 视为一致。
    def key(locator: SourceLocator) -> SourceLocator:
        return replace(locator, title="", anchor="", bbox=locator.bbox or None)

    seen = {key(locator) for locator in a}
    merged = list(a)
    for locator in b:
        identity = key(locator)
        if identity not in seen:
            seen.add(identity)
            merged.append(locator)
    return tuple(merged)


def decode_chunk_metadata(value: JsonValue | bytes) -> dict[str, JsonValue]:
    """将仓储返回的分块元数据解码为标准 JSON 对象字典。

    空字符串、空字节或 JSON ``null`` 均视为空元数据 ``{}``；损坏 JSON 或非对象类型抛出 ``ValueError``。
    """
    if value == "" or value == b"":
        return {}
    if isinstance(value, (str, bytes)):
        value = json.loads(value)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("chunk metadata must be a JSON object")
    return value


def _citation_locators(sources: tuple[SearchResult, ...] | None) -> SourceLocators | None:
    """依次归并一组已核实引文来源的 ``source_locators``。"""
    locators = None
    for source in sources or ():
        locators = merge_source_locators(locators, source.source_locators)
    return locators
