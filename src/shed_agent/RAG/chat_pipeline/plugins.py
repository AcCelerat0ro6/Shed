"""文献检索与 QA 流水线的插件注册清单及各可选阶段契约声明。

本模块按标准容器注册顺序汇聚全部内置与扩展阶段插件：
- ``PipelinePlugins`` 作为统一装配入口，将非空阶段插件及宿主 ``extra_plugins`` 依次注册到
  ``EventManager``（默认启用 ``PluginFilterTopK`` 以保证证据预算约束）；
- 除已完整落地的检索、并行检索、重排、合并与 Top-K 阶段外，其余依赖宿主外部服务的阶段
  （如网页正文抓取、对话流式生成、历史加载、长期记忆与知识图谱等）在此声明为抽象 ``StagePlugin``
  子类，供宿主按需继承实现并注入。
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING

from ..type.chatmanage import EventType
from .events import EventManager, Plugin, StagePlugin
from .filter_top_k import PluginFilterTopK as PluginFilterTopK
from .merge import PluginMerge as PluginMerge
from .rerank import PluginRerank as PluginRerank
from .search import PluginSearch as PluginSearch, PluginSearchParallel as PluginSearchParallel

if TYPE_CHECKING:
    from ..retrieval.search_result_repository import SearchChunkRepository, SearchKnowledgeRepository
    from .qa_config import ConversationConfig
    from .qa_resolution import QAKnowledgeBaseRepository, QAModelService


# ---------------------------------------------------------------------------
# 统一流水线插件装配容器
# ---------------------------------------------------------------------------


@dataclass(slots=True, kw_only=True)
class PipelinePlugins:
    """流水线阶段插件装配清单，按字段声明顺序注册所有已提供插件及最终 Top-K 过滤器。"""

    search: PluginSearch | None = None
    rerank: PluginRerank | None = None
    web_fetch: PluginWebFetch | None = None
    merge: PluginMerge | None = None
    into_chat_message: PluginIntoChatMessage | None = None
    chat_completion: PluginChatCompletion | None = None
    chat_completion_stream: PluginChatCompletionStream | None = None
    filter_top_k: PluginFilterTopK | None = field(default_factory=PluginFilterTopK)
    query_understand: PluginQueryUnderstand | None = None
    load_history: PluginLoadHistory | None = None
    memory_recall: PluginMemoryRecall | None = None
    extract_entity: PluginExtractEntity | None = None
    search_entity: PluginSearchEntity | None = None
    search_parallel: PluginSearchParallel | None = None
    wiki_boost: PluginWikiBoost | None = None
    memory_affinity: PluginMemoryAffinity | None = None
    extra_plugins: tuple[Plugin, ...] = ()

    def register(self, manager: EventManager) -> None:
        """按既定顺序将全部非空内置插件与 ``extra_plugins`` 注册到目标 ``EventManager``。"""
        for binding in fields(self):
            if binding.name == "extra_plugins":
                continue
            plugin = getattr(self, binding.name)
            if plugin is not None:
                manager.register(plugin)
        for plugin in self.extra_plugins:
            manager.register(plugin)


# ---------------------------------------------------------------------------
# 宿主可扩展阶段插件抽象契约（按容器注册顺序声明）
# ---------------------------------------------------------------------------
# 归属于 RAG 子系统外部的宿主服务依赖以 object 占位保持不透明；事件分发本身不探测这些外部依赖。


@dataclass(kw_only=True)
class PluginWebFetch(StagePlugin):
    """联网结果正文抓取阶段契约（``WEB_FETCH``），用于在开启联网模式时拉取命中网页正文。"""

    web_search: object

    events = (EventType.WEB_FETCH,)


@dataclass(kw_only=True)
class PluginIntoChatMessage(StagePlugin):
    """检索证据拼装为对话消息阶段契约（``INTO_CHAT_MESSAGE``）。"""

    message_service: object
    kb_service: QAKnowledgeBaseRepository

    events = (EventType.INTO_CHAT_MESSAGE,)


@dataclass(kw_only=True)
class PluginChatCompletion(StagePlugin):
    """非流式单轮回答生成阶段契约（``CHAT_COMPLETION``）。"""

    model_service: QAModelService

    events = (EventType.CHAT_COMPLETION,)


@dataclass(kw_only=True)
class PluginChatCompletionStream(StagePlugin):
    """流式回答生成阶段契约（``CHAT_COMPLETION_STREAM``）。"""

    model_service: QAModelService

    events = (EventType.CHAT_COMPLETION_STREAM,)


@dataclass(kw_only=True)
class PluginQueryUnderstand(StagePlugin):
    """查询理解、意图识别与指代消解改写阶段契约（``QUERY_UNDERSTAND``）。"""

    model_service: QAModelService
    message_service: object
    memory_service: object
    config: ConversationConfig

    events = (EventType.QUERY_UNDERSTAND,)


@dataclass(kw_only=True)
class PluginLoadHistory(StagePlugin):
    """多轮历史记录加载阶段契约（``LOAD_HISTORY``）。"""

    message_service: object
    config: ConversationConfig

    events = (EventType.LOAD_HISTORY,)


@dataclass(kw_only=True)
class PluginMemoryRecall(StagePlugin):
    """长期阅读记忆召回阶段契约（``MEMORY_RECALL``）。"""

    memory_service: object

    events = (EventType.MEMORY_RECALL,)


@dataclass(kw_only=True)
class PluginExtractEntity(StagePlugin):
    """学术术语/实体提取子插件契约（挂载于 ``QUERY_UNDERSTAND`` 阶段）。"""

    model_service: QAModelService
    template: object
    knowledge_base_repo: QAKnowledgeBaseRepository

    events = (EventType.QUERY_UNDERSTAND,)


@dataclass(kw_only=True)
class PluginSearchEntity(StagePlugin):
    """知识图谱实体召回阶段契约（``ENTITY_SEARCH``）。"""

    graph_repo: object
    chunk_repo: SearchChunkRepository
    knowledge_repo: SearchKnowledgeRepository

    events = (EventType.ENTITY_SEARCH,)


@dataclass(kw_only=True)
class PluginWikiBoost(StagePlugin):
    """Wiki 文档提权扩展契约（挂载于 ``CHUNK_RERANK`` 阶段）。"""

    kb_service: QAKnowledgeBaseRepository

    events = (EventType.CHUNK_RERANK,)


@dataclass(kw_only=True)
class PluginMemoryAffinity(StagePlugin):
    """记忆亲和度重排提权扩展契约（挂载于 ``CHUNK_RERANK`` 阶段）。"""

    memory_service: object

    events = (EventType.CHUNK_RERANK,)
