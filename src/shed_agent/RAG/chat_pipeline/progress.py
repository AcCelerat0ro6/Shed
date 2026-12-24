"""QA 流水线前端进度窗口与统一事件发送器。

为前端阅读工作台提供简洁、聚合的过程可观测性，而不是暴露琐碎的底层阶段细节：
- 单轮对话至多发射一个查询理解窗口（``query_understand``）和一个合并后的文献检索窗口
  （``knowledge_search``，覆盖并发召回、重排、网页抓取、上下文合并与 Top-K 过滤全过程）；
- 在检索窗口收尾时，准确区分“命中有效文献证据”、“命中候选但相关性不足（``ERR_SEARCH_NOTHING``）”
  与“未检索到相关内容”，并汇总本地文献库与联网来源计数推送给前端。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from time import monotonic
from uuid import uuid4

from ..type.chatmanage import ChatManage, EventType
from ..type.qa import ExecutionContext, QAEvent
from .events import ERR_SEARCH_NOTHING, PluginError

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 阶段进度窗口句柄
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class StageProgress:
    """表示前端展示的一个活跃工具调用进度窗口（``tool_call`` -> ``tool_result`` 配对生命周期）。"""

    id: str
    name: str
    started: float

    @classmethod
    async def begin(cls, ctx: ExecutionContext, chat: ChatManage, name: str, started: float) -> StageProgress | None:
        """开启一个命名进度窗口并推送 ``tool_call`` 事件；未挂载 ``event_bus`` 时返回 ``None``。"""
        if chat.context.event_bus is None:
            return None
        args: dict[str, object] = {}
        query = chat.request.search.query_text
        if name == "knowledge_search":
            args["search_source"] = search_source(chat)
            query = chat.state.rewrite_query or query
        elif chat.request.images:
            args["has_images"] = True
        if query:
            args["query"] = query
        progress = cls(str(uuid4()), name, started)
        await emit(ctx, chat, "tool_call", {"tool_call_id": progress.id, "tool_name": name, "arguments": args})
        return progress

    async def end(self, ctx: ExecutionContext, chat: ChatManage, error: PluginError | None) -> None:
        """关闭当前进度窗口并推送携带耗时、来源统计及结果文案的 ``tool_result`` 事件。

        当检索窗口遇到 ``ERR_SEARCH_NOTHING`` 时，视为检索过程正常完成（``success=True``）
        并区分报告“候选相关性不足”或“无命中”，不渲染为系统报错。
        """
        success = error is None
        output = "已完成问题理解" if success else ""
        data: dict[str, object] = {}
        if self.name == "knowledge_search":
            results = chat.state.effective_results
            rows = [r for r in results if r is not None]
            count = len(rows)
            web = sum(r.chunk_type.lower() == "web_search" or r.knowledge_source.lower() == "web_search" for r in rows)
            candidates = 0
            if error is ERR_SEARCH_NOTHING:
                candidates, count, web, success = count, 0, 0, True
            source = search_source(chat)
            if count:
                source = "knowledge" if not web else "web" if web == count else "mixed"
            data["data"] = {"count": count, "doc_count": count - web, "web_count": web, "search_source": source,
                            "candidate_count": candidates}
            if success:
                if count:
                    output = f"检索到 {count} 条相关内容"
                elif candidates:
                    output = f"命中 {candidates} 条候选，相关性不足，未用于回答"
                else:
                    output = "未检索到相关内容"
        error_message = ""
        if error is not None and not success:
            error_message = (str(error.err) if error.err is not None else "") or error.description
        await emit(ctx, chat, "tool_result", {
            "tool_call_id": self.id, "tool_name": self.name, "output": output, "success": success,
            "error": error_message,
            "duration": int((monotonic() - self.started) * 1000),
            **data,
        })


# ---------------------------------------------------------------------------
# 事件发射与检索阶段判定辅助函数
# ---------------------------------------------------------------------------


async def emit(ctx: ExecutionContext, chat: ChatManage, kind: str, data: dict[str, object], event_id: str = "") -> None:
    """安全向会话 ``event_bus`` 推送一条 ``QAEvent``；推送异常仅记告警而不中断主检索流水线。"""
    bus = chat.context.event_bus
    if bus is not None:
        try:
            await bus.emit(ctx, QAEvent(
                type=kind, session_id=chat.request.session_id, data=data, id=event_id, request_id=chat.context.request_id,
            ))
        except Exception:
            logger.warning("Could not emit %s for session %s", kind, chat.request.session_id, exc_info=True)


def is_retrieval_stage(stage: EventType, chat: ChatManage) -> bool:
    """判断给定事件阶段是否应归入聚合的 ``knowledge_search`` 检索进度窗口。"""
    if stage == EventType.WEB_FETCH:
        return chat.request.web_search_enabled and chat.needs_retrieval()
    return stage in (EventType.CHUNK_SEARCH_PARALLEL, EventType.CHUNK_RERANK, EventType.CHUNK_MERGE,
                     EventType.FILTER_TOP_K) and chat.needs_retrieval()


def search_source(chat: ChatManage) -> str:
    """依据当前请求配置返回检索来源类别标签（``knowledge`` / ``web`` / ``mixed``）。"""
    if chat.request.web_search_enabled:
        return "mixed" if chat.request.has_knowledge_scope() else "web"
    return "knowledge"
