"""文献调研 RAG 流水线的洋葱模型事件调度引擎与插件协议。

本模块实现检索与会话 QA 流水线的核心事件分发机制：
- ``EventManager`` 维护每个 ``EventType`` 对应的有序插件链表，按注册先后组装成洋葱调用链；
- 插件通过调用 ``await next()`` 向下游传递控制权，也可返回预定义的 ``PluginError`` 哨兵
  （例如 ``ERR_SEARCH_NOTHING`` 触发零命中兜底策略）来显式短路当前阶段。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from typing import ClassVar, Protocol

from ..type.chatmanage import ChatManage, EventType
from ..type.qa import ExecutionContext


# ---------------------------------------------------------------------------
# 核心事件调度管理器
# ---------------------------------------------------------------------------


class EventManager:
    """按注册顺序将单个流水线事件分发至对应插件洋葱链的事件管理器。"""

    def __init__(self) -> None:
        self._listeners: dict[EventType, list[Plugin]] = {}
        self._handlers: dict[EventType, Handler] = {}

    def register(self, plugin: Plugin) -> None:
        """将插件注册到其声明的全部激活事件中，并重建受影响事件的洋葱调用链。"""
        for event in plugin.activation_events():
            listeners = self._listeners.setdefault(event, [])
            listeners.append(plugin)
            self._handlers[event] = self._build_handler(listeners)

    async def trigger(self, ctx: ExecutionContext, event: EventType, chat: ChatManage) -> PluginError | None:
        """触发指定流水线事件，依次执行已注册插件链；无监听插件时直接返回 ``None``。"""
        handler = self._handlers.get(event)
        return await handler(ctx, event, chat) if handler is not None else None

    @staticmethod
    def _build_handler(plugins: Sequence[Plugin]) -> Handler:
        """自尾向头折叠插件序列，生成洋葱嵌套结构的统一事件处理闭包。"""
        handler: Handler = _terminal
        for plugin in reversed(plugins):
            handler = _wrap(plugin, handler)
        return handler


# ---------------------------------------------------------------------------
# 插件错误模型、哨兵常量与回调类型别名
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, eq=False)
class PluginError:
    """阶段插件返回的结构化错误对象，采用对象身份语义（``eq=False``）以支持哨兵精确比对。"""

    description: str
    error_type: str
    err: Exception | None = None

    def with_error(self, error: Exception) -> PluginError:
        """派生携带底层原始异常实例的新错误副本，不污染全局错误哨兵。"""
        return replace(self, err=error)


# 标准流水线阶段错误哨兵：供编排服务区分“检索无命中触发兜底”与“致命阶段异常”。
ERR_SEARCH_NOTHING = PluginError("No relevant content found", "search_nothing")
ERR_SEARCH = PluginError("Failed to search knowledge base", "search_failed")
ERR_RERANK = PluginError("Reranking failed", "rerank_failed")
ERR_GET_CHAT_MODEL = PluginError("Failed to get chat model", "get_chat_model_failed")
ERR_TEMPLATE_PARSE = PluginError("Failed to parse context template", "template_parse_failed")
ERR_TEMPLATE_EXECUTE = PluginError("Failed to generate search content", "template_execution_failed")
ERR_MODEL_CALL = PluginError("Failed to call model", "model_call_failed")
ERR_GET_HISTORY = PluginError("Failed to get conversation history", "get_history_failed")

# 洋葱链中继续调用后续插件的无参异步回调签名。
Next = Callable[[], Awaitable[PluginError | None]]
# 单个流水线事件完整处理链的统一签名。
Handler = Callable[[ExecutionContext, EventType, ChatManage], Awaitable[PluginError | None]]


# ---------------------------------------------------------------------------
# 插件接口协议与阶段插件抽象基类
# ---------------------------------------------------------------------------


class Plugin(Protocol):
    """流水线插件最小结构协议，允许宿主以鸭子类型扩展任意自定义阶段拦截器。"""

    def activation_events(self) -> Sequence[EventType]:
        """返回当前插件订阅的流水线事件列表。"""
        ...

    async def on_event(
        self, ctx: ExecutionContext, event: EventType, chat: ChatManage, next: Next,
    ) -> PluginError | None:
        """处理单个流水线事件，通过 ``await next()`` 放行或返回 ``PluginError`` 短路。"""
        ...


class StagePlugin(ABC):
    """基于类属性 ``events`` 声明绑定事件的阶段插件抽象基类。"""

    events: ClassVar[tuple[EventType, ...]]

    def activation_events(self) -> tuple[EventType, ...]:
        """返回类级别声明的监听事件元组。"""
        return self.events

    @abstractmethod
    async def on_event(self, ctx: ExecutionContext, event: EventType, chat: ChatManage, next: Next) -> PluginError | None:
        """执行当前阶段业务逻辑，并决定继续派发 ``next`` 或返回错误短路。"""


# ---------------------------------------------------------------------------
# 内部洋葱链折叠辅助函数
# ---------------------------------------------------------------------------


async def _terminal(ctx: ExecutionContext, event: EventType, chat: ChatManage) -> None:
    """洋葱调用链最内层的空终止节点，表示所有插件均已成功放行。"""
    return None


def _wrap(plugin: Plugin, following: Handler) -> Handler:
    """将单个插件包装在后续处理器外层，形成标准洋葱调用闭包。"""
    async def handle(ctx: ExecutionContext, event: EventType, chat: ChatManage) -> PluginError | None:
        return await plugin.on_event(ctx, event, chat, lambda: following(ctx, event, chat))
    return handle
