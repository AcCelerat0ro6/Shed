"""Plugin contracts and optional bindings, in WeKnora container registration order."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, ClassVar

from ..type.chatmanage import ChatManage, EventType
from ..type.qa import ExecutionContext
from .events import EventManager, Next, Plugin, PluginError

if TYPE_CHECKING:
    from ..knowledgebase_search_rerank import RerankModelService
    from ..qa_config import ConversationConfig
    from ..qa_resolution import QAKnowledgeBaseRepository, QAModelService
    from ..search import ContextMerger, DocumentSearch
    from ..search_result_repository import SearchChunkRepository, SearchKnowledgeRepository
    from ..session_knowledge_qa import KnowledgeQAService

# Host services whose contracts are outside this RAG package remain opaque until
# their plugin is implemented. Event dispatch never inspects these dependencies.


class StagePlugin(ABC):
    events: ClassVar[tuple[EventType, ...]]

    def activation_events(self) -> tuple[EventType, ...]:
        return self.events

    @abstractmethod
    async def on_event(self, ctx: ExecutionContext, event: EventType, chat: ChatManage, next: Next) -> PluginError | None:
        """Dispatch or short-circuit the next handler. Implemented by the supplied plugin."""


@dataclass(kw_only=True)
class PluginSearch(StagePlugin):
    knowledge_base_service: DocumentSearch
    knowledge_service: SearchKnowledgeRepository
    chunk_service: ContextMerger
    config: ConversationConfig
    web_search_service: object
    session_service: KnowledgeQAService
    web_search_state_service: object
    web_search_provider_repo: object

    events = (EventType.CHUNK_SEARCH,)


@dataclass(kw_only=True)
class PluginRerank(StagePlugin):
    model_service: RerankModelService
    kb_service: QAKnowledgeBaseRepository

    events = (EventType.CHUNK_RERANK,)


@dataclass(kw_only=True)
class PluginWebFetch(StagePlugin):
    web_search: object

    events = (EventType.WEB_FETCH,)


@dataclass(kw_only=True)
class PluginMerge(StagePlugin):
    chunk_repo: SearchChunkRepository
    chunk_service: ContextMerger

    events = (EventType.CHUNK_MERGE,)


@dataclass(kw_only=True)
class PluginIntoChatMessage(StagePlugin):
    message_service: object
    kb_service: QAKnowledgeBaseRepository

    events = (EventType.INTO_CHAT_MESSAGE,)


@dataclass(kw_only=True)
class PluginChatCompletion(StagePlugin):
    model_service: QAModelService

    events = (EventType.CHAT_COMPLETION,)


@dataclass(kw_only=True)
class PluginChatCompletionStream(StagePlugin):
    model_service: QAModelService

    events = (EventType.CHAT_COMPLETION_STREAM,)


class PluginFilterTopK(StagePlugin):
    events = (EventType.FILTER_TOP_K,)


@dataclass(kw_only=True)
class PluginQueryUnderstand(StagePlugin):
    model_service: QAModelService
    message_service: object
    memory_service: object
    config: ConversationConfig

    events = (EventType.QUERY_UNDERSTAND,)


@dataclass(kw_only=True)
class PluginLoadHistory(StagePlugin):
    message_service: object
    config: ConversationConfig

    events = (EventType.LOAD_HISTORY,)


@dataclass(kw_only=True)
class PluginMemoryRecall(StagePlugin):
    memory_service: object

    events = (EventType.MEMORY_RECALL,)


@dataclass(kw_only=True)
class PluginExtractEntity(StagePlugin):
    model_service: QAModelService
    template: object
    knowledge_base_repo: QAKnowledgeBaseRepository

    events = (EventType.QUERY_UNDERSTAND,)


@dataclass(kw_only=True)
class PluginSearchEntity(StagePlugin):
    graph_repo: object
    chunk_repo: SearchChunkRepository
    knowledge_repo: SearchKnowledgeRepository

    events = (EventType.ENTITY_SEARCH,)


@dataclass(kw_only=True)
class PluginSearchParallel(StagePlugin):
    knowledge_base_service: DocumentSearch
    knowledge_service: SearchKnowledgeRepository
    config: ConversationConfig
    web_search_service: object
    session_service: KnowledgeQAService
    chunk_repo: SearchChunkRepository
    knowledge_repo: SearchKnowledgeRepository
    search_plugin: PluginSearch
    graph_repo: object | None = None
    search_entity_plugin: PluginSearchEntity | None = None
    additional_recall_plugins: tuple[Plugin, ...] = ()

    events = (EventType.CHUNK_SEARCH_PARALLEL,)


@dataclass(kw_only=True)
class PluginWikiBoost(StagePlugin):
    kb_service: QAKnowledgeBaseRepository

    events = (EventType.CHUNK_RERANK,)


@dataclass(kw_only=True)
class PluginMemoryAffinity(StagePlugin):
    memory_service: object

    events = (EventType.CHUNK_RERANK,)


@dataclass(slots=True, kw_only=True)
class PipelinePlugins:
    """Only supplied implementations are registered; graph bindings are opt-in."""

    search: PluginSearch | None = None
    rerank: PluginRerank | None = None
    web_fetch: PluginWebFetch | None = None
    merge: PluginMerge | None = None
    into_chat_message: PluginIntoChatMessage | None = None
    chat_completion: PluginChatCompletion | None = None
    chat_completion_stream: PluginChatCompletionStream | None = None
    filter_top_k: PluginFilterTopK | None = None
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
        for binding in fields(self):
            if binding.name == "extra_plugins":
                continue
            plugin = getattr(self, binding.name)
            if plugin is not None:
                manager.register(plugin)
        for plugin in self.extra_plugins:
            manager.register(plugin)
