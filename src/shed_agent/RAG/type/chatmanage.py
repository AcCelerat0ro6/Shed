"""文本检索流水线的请求配置、阶段状态与编排。输出证据交给 coding agent 使用。"""

from __future__ import annotations

from copy import deepcopy
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from enum import StrEnum
from types import MappingProxyType
from typing import Self

from ..retriever_config import MAX_REQUESTED_RESULTS, RetrievalConfig
from ..search import ImageSearchParams, SearchParams, SearchResultList
from .intent import QueryIntent, normalize_query_intent
from .qa import Attachments, ChatResponse, History, PipelineContext, SearchTarget, SummaryConfig
from .rerank import ImageKnowledgeSearchOptions, KnowledgeSearchOptions, PipelineRerankOptions, RerankDiagnostics


@dataclass(frozen=True, slots=True, kw_only=True)
class PipelineRequest:
    """一次 RAG 请求。search 保存原始查询、包/版本范围、文档过滤和重排覆盖项。"""

    search: SearchParams = field(default_factory=SearchParams)
    # None 表示从 search 继承。显式传 b"" 会清除图片。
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
    rerank_top_k: int | None = None  # 已解析的最终证据条数，与 search.match_count 的召回深度独立。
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
                # The old vector may describe the text or a different picture.
                values["query_embedding"] = None
                base = ImageSearchParams(**values, query_image=image, query_image_media_type=media_type)
        elif embedded is not None:
            base = replace(embedded, query_image=b"", query_image_media_type="",
                           query_embedding=None if embedded.query_image else embedded.query_embedding)
        object.__setattr__(self, "query_image", image)
        object.__setattr__(self, "query_image_media_type", media_type)
        if self.images is not None:
            object.__setattr__(self, "images", tuple(self.images))
        # Embedder 也可返回可变列表或缓冲区。请求接收时固定向量，供并行召回复用。
        embedding = base.query_embedding
        if embedding is not None and not isinstance(embedding, tuple):
            base = replace(base, query_embedding=tuple(embedding))
        object.__setattr__(self, "search", base)

    @classmethod
    def from_knowledge_search_options(cls, search: SearchParams, options: KnowledgeSearchOptions) -> Self:
        """Apply the knowledge-search overrides to a scoped host search."""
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
        """读取已有的结果上限。知识检索和对话入口各自提供默认值。"""
        if self.rerank_top_k is not None:
            return self.rerank_top_k
        options = self.search.rerank
        if options is not None and (options.top_k > 0 or isinstance(options, PipelineRerankOptions)):
            return options.top_k
        return max(0, self.search.match_count)

    def citations_enabled(self) -> bool:
        """控制向模型展示的引用标注。各阶段结果始终可保留原文出处。"""
        return self.citation_enabled is not False

    def has_knowledge_scope(self) -> bool:
        return bool(any(self.search.knowledge_base_ids or ()) or any(self.search.knowledge_ids or ())
                    or any(t.knowledge_base_id and (t.type == "knowledge_base" or t.knowledge_ids)
                           for t in self.search_targets))

    @property
    def effective_web_fetch_top_n(self) -> int:
        return self.web_fetch_top_n if self.web_fetch_top_n > 0 else 3


class RetrievalStage(StrEnum):
    RERANK = "rerank"
    MERGE = "merge"
    FILTER_TOP_K = "filter_top_k"


@dataclass(frozen=True, slots=True, kw_only=True)
class RetrievalTruncation:
    """首次截断的阶段及其截断前的候选数量。"""

    stage: RetrievalStage
    candidates: int


@dataclass(slots=True, kw_only=True)
class PipelineState:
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
    # None 表示阶段尚未产出结果，空列表表示已经执行但没有命中。
    search_result: SearchResultList | None = None
    rerank_result: SearchResultList | None = None
    merge_result: SearchResultList | None = None
    rendered_contexts: str = ""
    # 直接调用召回阶段时，运行中解析的目标供后续阶段使用。
    resolved_search_targets: tuple[SearchTarget, ...] = ()
    truncation: RetrievalTruncation | None = None
    rerank_diagnostics: RerankDiagnostics | None = None
    entity: list[str] = field(default_factory=list)
    entity_kb_ids: list[str] = field(default_factory=list)
    graph_result: object | None = None
    # Plugins use their own keys and store request-local, deep-copyable state.
    extra_state: dict[str, object] = field(default_factory=dict)


@dataclass(slots=True, kw_only=True)
class ChatManage:
    """一次流水线执行。并行召回使用 clone() 分配独立的分支状态。"""

    request: PipelineRequest = field(default_factory=PipelineRequest)
    state: PipelineState = field(default_factory=PipelineState)
    context: PipelineContext = field(default_factory=PipelineContext)

    def needs_retrieval(self) -> bool:
        intent = normalize_query_intent(self.state.intent)
        if intent == QueryIntent.WEB_SEARCH:
            return self.request.web_search_enabled
        return intent.needs_kb_retrieval()

    def recall_params(self) -> SearchParams:
        """生成原始召回阶段的参数。重排和上下文合并由后续独立阶段执行。"""
        base = self.request.search
        query = self.state.rewrite_query if self.state.rewrite_query.strip() else base.query_text
        return replace(
            base, query_text=query,
            query_embedding=base.query_embedding if self.request.query_image or query == base.query_text else None,
            rerank=None, skip_context_enrichment=True,
        )

    def record_retrieval_cut(self, stage: RetrievalStage, candidates: int) -> None:
        """阶段实际丢弃候选时调用。多次截断只记录第一次的输入规模。"""
        if candidates > 0 and self.state.truncation is None:
            self.state.truncation = RetrievalTruncation(stage=stage, candidates=candidates)

    def clone(self) -> ChatManage:
        """保留请求、查询理解和已渲染文本。每个分支独立产生结果、诊断和截断记录。"""
        # Attachments 由宿主管理，分支共享这个只读接口及其底层资源。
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


class EventType(StrEnum):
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
    def __init__(self) -> None:
        self._stages: list[EventType] = []

    def add(self, *stages: EventType) -> Self:
        self._stages.extend(stages)
        return self

    def add_if(self, condition: bool, *stages: EventType) -> Self:
        return self.add(*stages) if condition else self

    def build(self) -> list[EventType]:
        return self._stages.copy()


def build_retrieval_pipeline(request: PipelineRequest, *, parallel: bool = False) -> list[EventType]:
    """构建知识检索阶段。执行方在查询理解后调用 needs_retrieval() 决定是否继续。

    按 knowledge-search 语义，省略重排覆盖项时保留租户配置的重排阶段。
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
