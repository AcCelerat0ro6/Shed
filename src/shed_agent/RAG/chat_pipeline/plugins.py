"""Plugin contracts and optional bindings, in WeKnora container registration order."""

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
    from ..qa_config import ConversationConfig
    from ..qa_resolution import QAKnowledgeBaseRepository, QAModelService
    from ..search_result_repository import SearchChunkRepository, SearchKnowledgeRepository

# Host services whose contracts are outside this RAG package remain opaque until
# their plugin is implemented. Event dispatch never inspects these dependencies.


@dataclass(kw_only=True)
class PluginWebFetch(StagePlugin):
    web_search: object

    events = (EventType.WEB_FETCH,)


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
class PluginWikiBoost(StagePlugin):
    kb_service: QAKnowledgeBaseRepository

    events = (EventType.CHUNK_RERANK,)


@dataclass(kw_only=True)
class PluginMemoryAffinity(StagePlugin):
    memory_service: object

    events = (EventType.CHUNK_RERANK,)


@dataclass(slots=True, kw_only=True)
class PipelinePlugins:
    """Register the final filter and any supplied stage implementations."""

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
        for binding in fields(self):
            if binding.name == "extra_plugins":
                continue
            plugin = getattr(self, binding.name)
            if plugin is not None:
                manager.register(plugin)
        for plugin in self.extra_plugins:
            manager.register(plugin)
