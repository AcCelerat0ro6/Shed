"""文献深度调研多模态检索与 QA 流水线的请求配置、阶段状态与编排定义。

本模块定义事件驱动流水线的核心编排模型，为 ``search_papers`` 工具与 ``KnowledgeQAService``
提供统一的数据载体：
- 编排与阶段定义：声明全部 13 个流水线阶段枚举 ``EventType``、预设流水线组合 ``PIPELINES``、
  流式构造器 ``PipelineBuilder`` 及纯检索管线工厂 ``build_retrieval_pipeline``；
- 请求与状态模型：``PipelineRequest`` 承载不可变单轮配置与多模态图片输入；``PipelineState``
  承载各阶段流转产出的中间证据、重排诊断与截断审计信息；``ChatManage`` 将三者绑定并支持
  通过 ``clone()`` 为并行召回分支分配相互隔离的状态副本。
"""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field, fields, replace
from enum import StrEnum
from types import MappingProxyType
from typing import Self

from ..retrieval.retriever_config import MAX_REQUESTED_RESULTS, RetrievalConfig
from ..retrieval.search import ImageSearchParams, SearchParams, SearchResultList
from .intent import QueryIntent, normalize_query_intent
from .qa import Attachments, ChatResponse, History, PipelineContext, SearchTarget, SummaryConfig
from .rerank import ImageKnowledgeSearchOptions, KnowledgeSearchOptions, PipelineRerankOptions, RerankDiagnostics


# ---------------------------------------------------------------------------
# 流水线阶段枚举、预设管线与构建器
# ---------------------------------------------------------------------------


class EventType(StrEnum):
    """检索与 QA 流水线各执行阶段的标准事件标识。"""

    LOAD_HISTORY = "load_history"
    MEMORY_RECALL = "memory_recall"
    QUERY_UNDERSTAND = "query_understand"
    CHUNK_SEARCH = "chunk_search"
    CHUNK_SEARCH_PARALLEL = "chunk_search_parallel"
    ENTITY_SEARCH = "entity_search"
    CHUNK_RERANK = "chunk_rerank"
    WEB_FETCH = "web_fetch"
    CHUNK_MERGE = "chunk_merge"
    FILTER_TOP_K = "filter_top_k"
    INTO_CHAT_MESSAGE = "into_chat_message"
    CHAT_COMPLETION = "chat_completion"
    CHAT_COMPLETION_STREAM = "chat_completion_stream"


# 常见对话与检索场景的只读预设阶段序列。
PIPELINES: Mapping[str, tuple[EventType, ...]] = MappingProxyType({
    "chat": (EventType.CHAT_COMPLETION,),
    "chat_stream": (EventType.CHAT_COMPLETION_STREAM,),
    "chat_history_stream": (EventType.LOAD_HISTORY, EventType.CHAT_COMPLETION_STREAM),
    "rag": (
        EventType.CHUNK_SEARCH, EventType.CHUNK_RERANK, EventType.CHUNK_MERGE,
        EventType.INTO_CHAT_MESSAGE, EventType.CHAT_COMPLETION,
    ),
    "rag_stream": (
        EventType.LOAD_HISTORY, EventType.QUERY_UNDERSTAND, EventType.CHUNK_SEARCH_PARALLEL,
        EventType.CHUNK_RERANK, EventType.CHUNK_MERGE, EventType.FILTER_TOP_K,
        EventType.INTO_CHAT_MESSAGE, EventType.CHAT_COMPLETION_STREAM,
    ),
})


class PipelineBuilder:
    """支持条件分支的声明式流水线阶段序列构建器。"""

    def __init__(self) -> None:
        self._stages: list[EventType] = []

    def add(self, *stages: EventType) -> Self:
        """无条件追加一个或多个流水线阶段。"""
        self._stages.extend(stages)
        return self

    def add_if(self, condition: bool, *stages: EventType) -> Self:
        """仅当 ``condition`` 为真时追加指定阶段。"""
        return self.add(*stages) if condition else self

    def build(self) -> list[EventType]:
        """返回构建完成的有序阶段事件列表副本。"""
        return self._stages.copy()


def build_retrieval_pipeline(request: PipelineRequest, *, parallel: bool = False) -> list[EventType]:
    """构建面向文献深度调研工具的纯检索阶段序列（不耦合对话生成）。

    执行方在 ``QUERY_UNDERSTAND`` 之后可通过 ``chat.needs_retrieval()`` 决定是否继续召回；
    按知识库检索语义，当 ``request.search.rerank`` 省略时默认保留租户级重排阶段。
    """
    rerank = request.search.rerank
    return (
        PipelineBuilder()
        .add(EventType.QUERY_UNDERSTAND, EventType.CHUNK_SEARCH_PARALLEL if parallel else EventType.CHUNK_SEARCH)
        .add_if(rerank is None or rerank.is_enabled, EventType.CHUNK_RERANK)
        .add_if(request.web_search_enabled and request.web_fetch_enabled, EventType.WEB_FETCH)
        .add(EventType.CHUNK_MERGE, EventType.FILTER_TOP_K)
        .build()
    )


class RetrievalStage(StrEnum):
    """可能触发候选证据截断的检索后处理阶段标识，用于白盒可观测性审计。"""

    RERANK = "rerank"
    MERGE = "merge"
    FILTER_TOP_K = "filter_top_k"


@dataclass(frozen=True, slots=True, kw_only=True)
class RetrievalTruncation:
    """记录单次检索中首次发生候选截断的阶段及截断前的输入候选规模。"""

    stage: RetrievalStage
    candidates: int


# ---------------------------------------------------------------------------
# 不可变单轮请求、阶段状态与流水线会话上下文
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class PipelineRequest:
    """单轮文献检索或 QA 流水线的不可变请求配置。

    ``search`` 字段保存底层检索参数、文献范围过滤与重排选项；初始化时会自动归一化
    查询图片（若与原查询不同则清空陈旧预计算向量）并将 ``query_embedding`` 固定为不可变元组，
    确保并行召回分支安全共享。
    """

    search: SearchParams = field(default_factory=SearchParams)
    # None 表示沿用 search 中的查询图片；显式传入 b"" 表示清除图片。
    query_image: bytes | None = field(default=None, repr=False)
    query_image_media_type: str = ""
    images: tuple[str, ...] | None = field(default=None, repr=False)
    vlm_model_id: str = ""
    chat_model_supports_vision: bool = False
    session_id: str = ""
    user_id: str = ""
    max_rounds: int = 0
    search_targets: tuple[SearchTarget, ...] = ()
    chat_model_id: str = ""
    summary_config: SummaryConfig = field(default_factory=SummaryConfig)
    fallback_strategy: str = ""
    fallback_response: str = ""
    fallback_prompt: str = ""
    attachments: Attachments | None = None
    faq_priority_enabled: bool = False
    faq_direct_answer_threshold: float = 0.0
    faq_score_boost: float = 0.0
    intent_prompt_overrides: dict[str, str] = field(default_factory=dict)
    intent_system_prompts: dict[str, str] = field(default_factory=dict)
    enable_rerank: bool = True
    rerank_top_k: int | None = None  # 已解析的最终证据条数预算，与 search.match_count 初始召回深度独立。
    parent_slot_aggregation: bool = False
    citation_enabled: bool | None = None
    enable_rewrite: bool = False
    enable_query_expansion: bool = False
    rewrite_prompt_system: str = ""
    rewrite_prompt_user: str = ""
    query_understand_model_id: str = ""
    web_search_enabled: bool = False
    web_search_provider_id: str = ""
    web_search_max_results: int = 0
    web_search_include_date: bool = False
    web_fetch_enabled: bool = False
    web_fetch_top_n: int = 0
    language: str = ""

    def __post_init__(self) -> None:
        base = self.search
        embedded = base if isinstance(base, ImageSearchParams) else None
        image = self.query_image
        if image is None and embedded is not None:
            image = embedded.query_image
        image = bytes(image or b"")
        media_type = self.query_image_media_type if image else ""
        if image:
            if embedded is not None and embedded.query_image == image:
                media_type = media_type or embedded.query_image_media_type
                base = replace(embedded, query_image=image, query_image_media_type=media_type)
            else:
                values = {f.name: getattr(base, f.name) for f in fields(SearchParams)}
                # 旧向量可能对应文本或另一张图片，更换查询图片时必须清空避免错配。
                values["query_embedding"] = None
                base = ImageSearchParams(**values, query_image=image, query_image_media_type=media_type)
        elif embedded is not None:
            base = replace(embedded, query_image=b"", query_image_media_type="",
                           query_embedding=None if embedded.query_image else embedded.query_embedding)
        object.__setattr__(self, "query_image", image)
        object.__setattr__(self, "query_image_media_type", media_type)
        if self.images is not None:
            object.__setattr__(self, "images", tuple(self.images))
        # 嵌入模型可能返回可变列表或数组；在请求构建期冻结为不可变元组以便并行召回安全复用。
        embedding = base.query_embedding
        if embedding is not None and not isinstance(embedding, tuple):
            base = replace(base, query_embedding=tuple(embedding))
        object.__setattr__(self, "search", base)

    @classmethod
    def from_knowledge_search_options(cls, search: SearchParams, options: KnowledgeSearchOptions) -> Self:
        """将外部 ``KnowledgeSearchOptions`` 覆盖项校验并合并到已定范围的 ``SearchParams`` 上。"""
        if options.match_count < 0 or options.match_count > MAX_REQUESTED_RESULTS:
            raise ValueError(f"match_count must be between 0 and {MAX_REQUESTED_RESULTS}")
        if options.disable_vector_match and options.disable_keywords_match:
            raise ValueError("disable_vector_match and disable_keywords_match cannot both be true")
        overrides = {name: value for name in ("vector_threshold", "keyword_threshold")
                     if (value := getattr(options, name)) is not None}
        defaults = RetrievalConfig()
        inherited_top_k = search.rerank.top_k if search.rerank is not None else 0
        requested_top_k = options.rerank.top_k if options.rerank is not None else 0
        top_k = requested_top_k or options.match_count
        if top_k == 0 and not isinstance(options.rerank, PipelineRerankOptions):
            top_k = inherited_top_k or defaults.get_effective_rerank_top_k()
        embedding_top_k = search.match_count if search.match_count > 0 else defaults.get_effective_embedding_top_k()
        rerank = search.rerank if options.rerank is None else options.rerank
        search = replace(search, **overrides, match_count=max(embedding_top_k, top_k), rerank=rerank,
                         disable_keywords_match=options.disable_keywords_match, disable_vector_match=options.disable_vector_match)
        image = options if isinstance(options, ImageKnowledgeSearchOptions) else None
        return cls(search=search, rerank_top_k=top_k, parent_slot_aggregation=options.parent_slot_aggregation,
                   query_image=image.query_image or None if image else None,
                   query_image_media_type=image.query_image_media_type if image else "")

    @property
    def effective_rerank_top_k(self) -> int:
        """返回生效的最终证据条数上限；各上层入口按自身语义设置缺省值。"""
        if self.rerank_top_k is not None:
            return self.rerank_top_k
        options = self.search.rerank
        if options is not None and (options.top_k > 0 or isinstance(options, PipelineRerankOptions)):
            return options.top_k
        return max(0, self.search.match_count)

    @property
    def effective_web_fetch_top_n(self) -> int:
        """返回生效的联网正文抓取条数上限，非正值时默认抓取前 3 条。"""
        return self.web_fetch_top_n if self.web_fetch_top_n > 0 else 3

    def citations_enabled(self) -> bool:
        """返回是否启用面向模型输出的引用标注（底层检索证据始终保留权威原文定位）。"""
        return self.citation_enabled is not False

    def has_knowledge_scope(self) -> bool:
        """判断当前请求是否配置了任意有效的本地文献库或具体文献检索范围。"""
        return bool(any(self.search.knowledge_base_ids or ()) or any(self.search.knowledge_ids or ())
                    or any(t.knowledge_base_id and (t.type == "knowledge_base" or t.knowledge_ids)
                           for t in self.search_targets))


@dataclass(slots=True, kw_only=True)
class PipelineState:
    """单轮流水线运行期可变状态板，记录各阶段产出的中间结果、重排诊断与截断轨迹。"""

    rewrite_query: str = ""
    history: list[History] = field(default_factory=list)
    history_loaded: bool = False
    quoted_context: str = ""
    user_content: str = ""
    chat_response: ChatResponse | None = None
    memory_prompt: str = ""
    used_memories: list[object] = field(default_factory=list)
    system_prompt_override: str = ""
    context_images: list[str] | None = field(default=None, repr=False)
    context_image_chunk_ids: list[str] | None = None
    image_description: str = ""
    intent: QueryIntent = QueryIntent.UNKNOWN
    # None 表示对应阶段尚未执行；空列表 [] 表示阶段已执行但未产生有效命中。
    search_result: SearchResultList | None = None
    rerank_result: SearchResultList | None = None
    merge_result: SearchResultList | None = None
    rendered_contexts: str = ""
    # 当直接触发召回阶段时，动态解析出的检索目标缓存于此供后续重排阶段核对阈值覆盖。
    resolved_search_targets: tuple[SearchTarget, ...] = ()
    truncation: RetrievalTruncation | None = None
    rerank_diagnostics: RerankDiagnostics | None = None
    entity: list[str] = field(default_factory=list)
    entity_kb_ids: list[str] = field(default_factory=list)
    graph_result: object | None = None
    # 供第三方/扩展插件存放请求局部、可深拷贝自定义状态的键值字典。
    extra_state: dict[str, object] = field(default_factory=dict)

    @property
    def effective_results(self) -> SearchResultList:
        """读取最后一个产出结果的阶段。空列表表示已过滤完，只有 None 才回退。"""
        if self.merge_result is not None:
            return self.merge_result
        if self.rerank_result is not None:
            return self.rerank_result
        return self.search_result if self.search_result is not None else []


@dataclass(slots=True, kw_only=True)
class ChatManage:
    """单次流水线执行的顶层上下文聚合体（请求配置 + 阶段状态 + 传输执行句柄）。

    在并行召回阶段通过 ``clone()`` 为各并发分支分配彼此隔离的状态板，避免结果相互覆盖。
    """

    request: PipelineRequest = field(default_factory=PipelineRequest)
    state: PipelineState = field(default_factory=PipelineState)
    context: PipelineContext = field(default_factory=PipelineContext)

    def needs_retrieval(self) -> bool:
        """根据当前归一化意图与联网开关，判断是否需要执行后续检索、重排、合并与 Top-K 阶段。"""
        intent = normalize_query_intent(self.state.intent)
        if intent == QueryIntent.WEB_SEARCH:
            return self.request.web_search_enabled
        return intent.needs_kb_retrieval()

    def recall_params(self) -> SearchParams:
        """构造原始召回阶段使用的 ``SearchParams``（改写后查询若变化则自动失效旧文本向量，且跳过重排与上下文富化）。"""
        base = self.request.search
        query = self.state.rewrite_query if self.state.rewrite_query.strip() else base.query_text
        return replace(
            base, query_text=query,
            query_embedding=base.query_embedding if self.request.query_image or query == base.query_text else None,
            rerank=None, skip_context_enrichment=True,
        )

    def record_retrieval_cut(self, stage: RetrievalStage, candidates: int) -> None:
        """在某阶段实际裁剪候选时记录首次截断来源与截断前规模，后续二次裁剪不覆盖首次记录。"""
        if candidates > 0 and self.state.truncation is None:
            self.state.truncation = RetrievalTruncation(stage=stage, candidates=candidates)

    def clone(self) -> ChatManage:
        """深拷贝请求与前置查询理解状态，为并行召回子分支创建独立的结果、诊断与截断记录容器。"""
        # Attachments 由宿主管理生命周期，并发分支共享该只读接口及底层资源而不执行深拷贝。
        attachments = self.request.attachments
        return ChatManage(
            request=deepcopy(self.request, {id(attachments): attachments}),
            state=PipelineState(
                rewrite_query=self.state.rewrite_query,
                intent=self.state.intent,
                rendered_contexts=self.state.rendered_contexts,
                context_images=deepcopy(self.state.context_images),
                context_image_chunk_ids=deepcopy(self.state.context_image_chunk_ids),
                image_description=self.state.image_description,
                quoted_context=self.state.quoted_context,
                memory_prompt=self.state.memory_prompt,
                used_memories=deepcopy(self.state.used_memories),
                system_prompt_override=self.state.system_prompt_override,
                entity=self.state.entity.copy(),
                entity_kb_ids=self.state.entity_kb_ids.copy(),
                graph_result=deepcopy(self.state.graph_result),
                extra_state=deepcopy(self.state.extra_state),
            ),
        )
