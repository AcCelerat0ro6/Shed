"""文献深度调研助手的检索编排与会话 QA 流水线子包。

本子包将流水线事件调度、各检索/重排/合并/Top-K 阶段插件以及会话级 QA 编排逻辑统一收口：
1. 事件调度与插件框架：``events``、``plugins``、``progress``；
2. 会话 QA 编排、配置、作用域解析与零命中兜底：``session_knowledge_qa``、``qa_config``、
   ``qa_request``、``qa_resolution``、``qa_fallback``；
3. 目标召回、本地查询扩展与联网搜索阶段：``search``、``query_expansion``、``web_search``；
4. 多模态重排、上下文合并、权威引文回查与 Top-K 预算：``rerank``、``merge``、
   ``merge_expand``、``merge_overlap``、``citation_sources``、``filter_top_k``。
"""

# 1. 事件分发与阶段插件框架
from .events import (
    ERR_GET_CHAT_MODEL,
    ERR_GET_HISTORY,
    ERR_MODEL_CALL,
    ERR_RERANK,
    ERR_SEARCH,
    ERR_SEARCH_NOTHING,
    ERR_TEMPLATE_EXECUTE,
    ERR_TEMPLATE_PARSE,
    EventManager,
    Handler,
    Next,
    Plugin,
    PluginError,
    StagePlugin,
)
from .plugins import (
    PipelinePlugins,
    PluginChatCompletion,
    PluginChatCompletionStream,
    PluginExtractEntity,
    PluginFilterTopK,
    PluginIntoChatMessage,
    PluginLoadHistory,
    PluginMemoryAffinity,
    PluginMemoryRecall,
    PluginMerge,
    PluginQueryUnderstand,
    PluginRerank,
    PluginSearch,
    PluginSearchEntity,
    PluginSearchParallel,
    PluginWebFetch,
    PluginWikiBoost,
)
from .progress import StageProgress, emit, is_retrieval_stage, search_source

# 2. 检索、重排、合并与引文阶段契约及工具
from .search import ImageQueryEmbedder, TargetSearchService, remove_duplicate_results
from .query_expansion import expand_queries
from .web_search import (
    DEFAULT_WEB_SEARCH_MAX_RESULTS,
    WebSearchClient,
    WebSearchRequest,
    WebSearchResult,
    WebSearchService,
    convert_web_search_results,
)
from .rerank import ChunkImageReader, RerankKnowledgeBaseService
from .citation_sources import attach_citation_sources, expand_citation_sources, record_citation_source_evidence

# 3. 会话级 QA 配置、作用域解析、兜底回复与主编排服务
from .qa_config import (
    ConversationConfig,
    apply_agent_overrides,
    default_summary,
    language_name,
    qa_templates,
    reasoning_level,
    template_group,
)
from .qa_request import ImageAttachment, QARequestContext
from .qa_resolution import (
    CHAT_MODEL,
    ListedKnowledge,
    QAKnowledgeBase,
    QAKnowledgeBaseRepository,
    QAKnowledgeRepository,
    QAModel,
    QAModelService,
    agent_libraries,
    build_search_targets,
    lookup_model,
    required_capabilities,
    resolve_chat_model_id,
    resolve_knowledge_bases,
    unique_ids,
)
from .qa_fallback import (
    EMPTY_TRUNCATED_ANSWER,
    FallbackModelService,
    StreamResponse,
    consume_stream,
    document_listing,
    emit_fixed_answer,
    event_id,
    fallback_messages,
    fixed_fallback,
    handle_fallback,
)
from .session_knowledge_qa import KnowledgeQAService, TurnGuard, build_qa_pipeline

__all__ = [
    # 事件驱动与插件注册
    "EventManager",
    "Handler",
    "Next",
    "PipelinePlugins",
    "Plugin",
    "PluginError",
    "StagePlugin",
    "StageProgress",
    "emit",
    "is_retrieval_stage",
    "search_source",
    "PluginChatCompletion",
    "PluginChatCompletionStream",
    "PluginExtractEntity",
    "PluginFilterTopK",
    "PluginIntoChatMessage",
    "PluginLoadHistory",
    "PluginMemoryAffinity",
    "PluginMemoryRecall",
    "PluginMerge",
    "PluginQueryUnderstand",
    "PluginRerank",
    "PluginSearch",
    "PluginSearchEntity",
    "PluginSearchParallel",
    "PluginWebFetch",
    "PluginWikiBoost",
    "ERR_GET_CHAT_MODEL",
    "ERR_GET_HISTORY",
    "ERR_MODEL_CALL",
    "ERR_RERANK",
    "ERR_SEARCH",
    "ERR_SEARCH_NOTHING",
    "ERR_TEMPLATE_EXECUTE",
    "ERR_TEMPLATE_PARSE",
    # 阶段后端协议与引文/扩展工具
    "ChunkImageReader",
    "RerankKnowledgeBaseService",
    "ImageQueryEmbedder",
    "TargetSearchService",
    "remove_duplicate_results",
    "expand_queries",
    "DEFAULT_WEB_SEARCH_MAX_RESULTS",
    "WebSearchClient",
    "WebSearchRequest",
    "WebSearchResult",
    "WebSearchService",
    "convert_web_search_results",
    "attach_citation_sources",
    "expand_citation_sources",
    "record_citation_source_evidence",
    # 会话级 QA 编排、配置、解析与兜底
    "ConversationConfig",
    "apply_agent_overrides",
    "default_summary",
    "language_name",
    "qa_templates",
    "reasoning_level",
    "template_group",
    "ImageAttachment",
    "QARequestContext",
    "CHAT_MODEL",
    "ListedKnowledge",
    "QAKnowledgeBase",
    "QAKnowledgeBaseRepository",
    "QAKnowledgeRepository",
    "QAModel",
    "QAModelService",
    "agent_libraries",
    "build_search_targets",
    "lookup_model",
    "required_capabilities",
    "resolve_chat_model_id",
    "resolve_knowledge_bases",
    "unique_ids",
    "EMPTY_TRUNCATED_ANSWER",
    "FallbackModelService",
    "StreamResponse",
    "consume_stream",
    "document_listing",
    "emit_fixed_answer",
    "event_id",
    "fallback_messages",
    "fixed_fallback",
    "handle_fallback",
    "KnowledgeQAService",
    "TurnGuard",
    "build_qa_pipeline",
]
