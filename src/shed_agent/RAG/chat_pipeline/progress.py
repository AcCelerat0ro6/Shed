"""One query-understanding window and one consolidated retrieval window per turn."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from time import monotonic
from uuid import uuid4

from ..type.chatmanage import ChatManage, EventType
from ..type.qa import ExecutionContext, QAEvent
from .events import ERR_SEARCH_NOTHING, PluginError

logger = logging.getLogger(__name__)


async def emit(ctx: ExecutionContext, chat: ChatManage, kind: str, data: dict[str, object], event_id: str = "") -> None:
    bus = chat.context.event_bus
    if bus is not None:
        try:
            await bus.emit(ctx, QAEvent(
                type=kind, session_id=chat.request.session_id, data=data, id=event_id, request_id=chat.context.request_id,
            ))
        except Exception:
            logger.warning("Could not emit %s for session %s", kind, chat.request.session_id, exc_info=True)


def is_retrieval_stage(stage: EventType, chat: ChatManage) -> bool:
    if stage == EventType.WEB_FETCH:
        return chat.request.web_search_enabled and chat.needs_retrieval()
    return stage in (EventType.CHUNK_SEARCH_PARALLEL, EventType.CHUNK_RERANK, EventType.CHUNK_MERGE,
                     EventType.FILTER_TOP_K) and chat.needs_retrieval()


def search_source(chat: ChatManage) -> str:
    if chat.request.web_search_enabled:
        return "mixed" if chat.request.has_knowledge_scope() else "web"
    return "knowledge"


@dataclass(frozen=True, slots=True)
class StageProgress:
    id: str
    name: str
    started: float

    @classmethod
    async def begin(cls, ctx: ExecutionContext, chat: ChatManage, name: str, started: float) -> StageProgress | None:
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
        success = error is None
        output = "已完成问题理解" if success else ""
        data: dict[str, object] = {}
        if self.name == "knowledge_search":
            results = chat.state.merge_result or chat.state.rerank_result or chat.state.search_result or ()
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
