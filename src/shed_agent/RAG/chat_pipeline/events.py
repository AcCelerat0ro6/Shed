"""EventManager dispatches one event through its ordered onion of plugins."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from typing import ClassVar, Protocol

from ..type.chatmanage import ChatManage, EventType
from ..type.qa import ExecutionContext


@dataclass(frozen=True, slots=True, eq=False)
class PluginError:
    description: str
    error_type: str
    err: Exception | None = None

    def with_error(self, error: Exception) -> PluginError:
        return replace(self, err=error)


ERR_SEARCH_NOTHING = PluginError("No relevant content found", "search_nothing")
ERR_SEARCH = PluginError("Failed to search knowledge base", "search_failed")
ERR_RERANK = PluginError("Reranking failed", "rerank_failed")
ERR_GET_CHAT_MODEL = PluginError("Failed to get chat model", "get_chat_model_failed")
ERR_TEMPLATE_PARSE = PluginError("Failed to parse context template", "template_parse_failed")
ERR_TEMPLATE_EXECUTE = PluginError("Failed to generate search content", "template_execution_failed")
ERR_MODEL_CALL = PluginError("Failed to call model", "model_call_failed")
ERR_GET_HISTORY = PluginError("Failed to get conversation history", "get_history_failed")

Next = Callable[[], Awaitable[PluginError | None]]
Handler = Callable[[ExecutionContext, EventType, ChatManage], Awaitable[PluginError | None]]


class Plugin(Protocol):
    def activation_events(self) -> Sequence[EventType]: ...

    async def on_event(
        self, ctx: ExecutionContext, event: EventType, chat: ChatManage, next: Next,
    ) -> PluginError | None: ...


class StagePlugin(ABC):
    events: ClassVar[tuple[EventType, ...]]

    def activation_events(self) -> tuple[EventType, ...]:
        return self.events

    @abstractmethod
    async def on_event(self, ctx: ExecutionContext, event: EventType, chat: ChatManage, next: Next) -> PluginError | None:
        """Dispatch or short-circuit the next handler. Implemented by the supplied plugin."""


async def _terminal(ctx: ExecutionContext, event: EventType, chat: ChatManage) -> None:
    return None


def _wrap(plugin: Plugin, following: Handler) -> Handler:
    async def handle(ctx: ExecutionContext, event: EventType, chat: ChatManage) -> PluginError | None:
        return await plugin.on_event(ctx, event, chat, lambda: following(ctx, event, chat))
    return handle


class EventManager:
    def __init__(self) -> None:
        self._listeners: dict[EventType, list[Plugin]] = {}
        self._handlers: dict[EventType, Handler] = {}

    def register(self, plugin: Plugin) -> None:
        for event in plugin.activation_events():
            listeners = self._listeners.setdefault(event, [])
            listeners.append(plugin)
            self._handlers[event] = self._build_handler(listeners)

    @staticmethod
    def _build_handler(plugins: Sequence[Plugin]) -> Handler:
        handler: Handler = _terminal
        for plugin in reversed(plugins):
            handler = _wrap(plugin, handler)
        return handler

    async def trigger(self, ctx: ExecutionContext, event: EventType, chat: ChatManage) -> PluginError | None:
        handler = self._handlers.get(event)
        return await handler(ctx, event, chat) if handler is not None else None
