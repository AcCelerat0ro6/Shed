"""引文侧信道注册表（CitationRegistry）、ToolResultHook 接入与流式/终态确定性渲染器。

职责边界（对应方案接合点 ②）：
1. 工具执行层仅向模型输出极简短句柄（如 `[c1]`、`[c2]`），把完整的 `chunk_id`、
   `knowledge_id`（paper_id）与 `SourceLocator`（页码/bbox/区间坐标）放入 `ToolResult.meta["citations"]`。
2. `CitationRegistry` 在会话生命周期内**单调递增**分配句柄号（跨轮 `reset()` 清空本轮活跃条目、
   将旧句柄归入过期集合，但绝不回退计数器），彻底杜绝上一轮 `[c1]` 在下一轮错绑到新论文；
   同时提供 `sync_from_messages()` 在会话恢复时自动跨过历史消息中已出现的旧句柄。
3. 流式渲染器（`StreamingCitationRenderer`）与终态校验器（`validate_and_render()`）共用严格规则：
   - 仅允许**本轮活跃且 `verified=True`** 的句柄按首次出现顺序渲染为 `[1]`、`[2]`；
   - 未登记、已过期（跨轮旧句柄）或 `verified=False` 的句柄一律拒绝编号、记入诊断列表并按需剥离。
"""

from __future__ import annotations

import logging
import re
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from shed_core.hooks import ToolResultHook, UserInputHook

from shed_agent.RAG.retrieval.search import SearchResult, SourceLocator, SourceLocators

logger = logging.getLogger(__name__)

# 匹配模型行内输出的短引文句柄，例如 [c1]、[c12]
_INLINE_CITATION_RE = re.compile(r"\[c(\d+)\]")
# 匹配流式分片末尾可能尚未闭合的句柄前缀（仅在流式未结束时暂存，避免跨分片截断 [cN]）
_INCOMPLETE_HANDLE_TAIL_RE = re.compile(r"\[(?:c\d*)?$")
# 无损切分不含未闭合句柄前缀的文本：完整句柄 / 水平空白 / 普通非空白文本 / 独立 '['
_STREAM_TOKEN_RE = re.compile(r"\[c(\d+)\]|[ \t]+|[^ \t\[]+|\[")
# 无效句柄剥离后，若其右侧紧跟标点或换行，则一并吃掉剥离处残留的左侧水平空白
_STRIP_ABSORB_RIGHT_CHARS = frozenset(",.;:!?，。；：！？\n\r")


def serialize_source_locator(locator: SourceLocator) -> dict[str, Any]:
    """将单个 SourceLocator 序列化为紧凑的 JSON 友好字典，省略零值字段以节省侧信道载荷。"""
    raw = asdict(locator)
    compact: dict[str, Any] = {}
    for key, value in raw.items():
        if value is None or value == "" or value is False:
            continue
        if isinstance(value, int) and value == 0:
            continue
        if isinstance(value, tuple):
            if not value:
                continue
            value = list(value)
        compact[key] = value
    return compact


def serialize_source_locators(locators: SourceLocators | None) -> tuple[dict[str, Any], ...]:
    """批量序列化定位坐标列表，过滤全空项。"""
    if not locators:
        return ()
    serialized = [item for loc in locators if (item := serialize_source_locator(loc))]
    return tuple(serialized)


@dataclass(frozen=True, slots=True, kw_only=True)
class CitationEntry:
    """单条可验证的原始引文记录（严格对应单个原文分块，供前端定位高亮使用）。"""

    handle: str
    chunk_id: str
    knowledge_id: str
    knowledge_base_id: str
    title: str = ""
    chunk_index: int = 0
    chunk_type: str = ""
    knowledge_source: str = ""
    source_url: str = ""
    context_header: str = ""
    text: str = ""
    source_locators: tuple[dict[str, Any], ...] = ()
    score: float = 0.0
    verified: bool = False

    def to_dict(self) -> dict[str, Any]:
        """转换为可放入 `ToolResult.meta` 与前端事件推送的纯字典。"""
        return {
            "handle": self.handle,
            "chunk_id": self.chunk_id,
            "paper_id": self.knowledge_id,
            "knowledge_id": self.knowledge_id,
            "knowledge_base_id": self.knowledge_base_id,
            "title": self.title,
            "chunk_index": self.chunk_index,
            "chunk_type": self.chunk_type,
            "knowledge_source": self.knowledge_source,
            "source_url": self.source_url,
            "context_header": self.context_header,
            "text": self.text,
            "source_locators": [dict(loc) for loc in self.source_locators],
            "score": self.score,
            "verified": self.verified,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> CitationEntry:
        """从 `ToolResult.meta["citations"]` 条目反序列化。"""
        raw_locators = data.get("source_locators") or ()
        locators = tuple(dict(item) for item in raw_locators if isinstance(item, Mapping))
        return cls(
            handle=str(data.get("handle", "")),
            chunk_id=str(data.get("chunk_id", "")),
            knowledge_id=str(data.get("knowledge_id") or data.get("paper_id") or ""),
            knowledge_base_id=str(data.get("knowledge_base_id", "")),
            title=str(data.get("title", "")),
            chunk_index=int(data.get("chunk_index", 0) or 0),
            chunk_type=str(data.get("chunk_type", "")),
            knowledge_source=str(data.get("knowledge_source", "")),
            source_url=str(data.get("source_url", "")),
            context_header=str(data.get("context_header", "")),
            text=str(data.get("text", "")),
            source_locators=locators,
            score=float(data.get("score", 0.0) or 0.0),
            verified=data.get("verified") is True,
        )

    @classmethod
    def from_search_result(
        cls,
        handle: str,
        source: SearchResult,
        *,
        verified: bool = False,
    ) -> CitationEntry:
        """直接复用已有 `SearchResult` / `CitationSource` 构造引文条目。"""
        primary = source.primary_source
        source_url = primary.source_url if primary is not None else ""
        return cls(
            handle=handle,
            chunk_id=source.id,
            knowledge_id=source.knowledge_id,
            knowledge_base_id=source.knowledge_base_id,
            title=source.knowledge_title,
            chunk_index=source.chunk_index,
            chunk_type=source.chunk_type,
            knowledge_source=source.knowledge_source,
            source_url=source_url,
            context_header=source.context_header,
            text=source.content,
            source_locators=serialize_source_locators(source.source_locators),
            score=source.score,
            verified=verified,
        )


@dataclass(frozen=True, slots=True)
class RenderedCitation:
    """回答文本中实际被引用的单条展示映射（如 `[c3]` -> `[1]`）。"""

    display_index: int
    handle: str
    entry: CitationEntry

    def to_dict(self) -> dict[str, Any]:
        return {
            "display_index": self.display_index,
            "handle": self.handle,
            **self.entry.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class RenderedCitations:
    """确定性引文校验与重编号结果。"""

    text: str
    citations: tuple[RenderedCitation, ...]
    invalid_handles: tuple[str, ...]
    unverified_handles: tuple[str, ...] = ()
    expired_handles: tuple[str, ...] = ()


class StreamingCitationRenderer:
    """面向流式输出的增量确定性引文渲染器（任意分片切分与终态严格字节级一致）。

    分片不变性保证：
    - 始终暂存末尾未闭合的 `[` / `[c` / `[c12` 前缀与待结算的水平空白；
    - 仅在真正剥离无效句柄的边界上折叠相邻空格（或在标点/换行/行首/文末吃掉孤立空白），
      不误伤正文中原本合法的多空格；
    - `finalize()` 直接返回已冲刷拼接的文本，不做二次改写，从而保证任意分片下流式增量拼接
      与 `finalize().text` 及 `validate_and_render().text` 逐字节完全一致。
    """

    def __init__(self, registry: CitationRegistry, *, strip_invalid: bool = True) -> None:
        self._registry = registry
        self._strip_invalid = strip_invalid
        self._pending_tail = ""
        self._pending_ws = ""
        self._pending_stripped = False
        self._at_line_start = True
        self._assigned: dict[str, int] = {}
        self._used: list[RenderedCitation] = []
        self._invalid: list[str] = []
        self._invalid_seen: set[str] = set()
        self._unverified: list[str] = []
        self._unverified_seen: set[str] = set()
        self._expired: list[str] = []
        self._expired_seen: set[str] = set()
        self._emitted_chunks: list[str] = []

    def _replace_handle(
        self,
        num_str: str,
        raw_token: str,
        entries: Mapping[str, CitationEntry],
        expired_set: set[str],
    ) -> tuple[str, bool]:
        """解析单个 `[cN]` 句柄，返回 `(replacement_text, was_stripped)`。"""
        handle = f"c{num_str}"
        entry = entries.get(handle)
        if entry is None:
            if handle not in self._invalid_seen:
                self._invalid_seen.add(handle)
                self._invalid.append(handle)
            if handle in expired_set and handle not in self._expired_seen:
                self._expired_seen.add(handle)
                self._expired.append(handle)
            if self._strip_invalid:
                return "", True
            return raw_token, False
        if entry.verified is not True:
            if handle not in self._invalid_seen:
                self._invalid_seen.add(handle)
                self._invalid.append(handle)
            if handle not in self._unverified_seen:
                self._unverified_seen.add(handle)
                self._unverified.append(handle)
            if self._strip_invalid:
                return "", True
            return raw_token, False
        display_index = self._assigned.get(handle)
        if display_index is None:
            display_index = len(self._used) + 1
            self._assigned[handle] = display_index
            self._used.append(RenderedCitation(display_index=display_index, handle=handle, entry=entry))
        return f"[{display_index}]", False

    def _emit_non_ws_token(self, token: str, out: list[str]) -> None:
        """在遇到确定的非空白 token 时结算待决水平空白并输出。"""
        if self._pending_stripped:
            if token[0] in _STRIP_ABSORB_RIGHT_CHARS or self._at_line_start:
                pass
            elif self._pending_ws:
                out.append(" ")
        elif self._pending_ws:
            out.append(self._pending_ws)
        self._pending_ws = ""
        self._pending_stripped = False
        out.append(token)
        self._at_line_start = token[-1] in ("\n", "\r")

    def _consume_ready(self, ready: str) -> str:
        if not ready:
            return ""
        entries, expired_set = self._registry._snapshot_state()
        out: list[str] = []
        for match in _STREAM_TOKEN_RE.finditer(ready):
            num_str = match.group(1)
            raw_tok = match.group(0)
            if num_str is not None:
                replacement, was_stripped = self._replace_handle(num_str, raw_tok, entries, expired_set)
                if was_stripped:
                    self._pending_stripped = True
                elif replacement:
                    self._emit_non_ws_token(replacement, out)
            elif raw_tok[0] in (" ", "\t"):
                self._pending_ws += raw_tok
            else:
                self._emit_non_ws_token(raw_tok, out)
        return "".join(out)

    def feed(self, delta: str) -> str:
        """输入单个增量文本片，返回可安全展示的渲染后增量（暂存末尾未闭合前缀与待决空白）。"""
        if not delta:
            return ""
        combined = self._pending_tail + delta
        self._pending_tail = ""
        tail = _INCOMPLETE_HANDLE_TAIL_RE.search(combined)
        if tail:
            self._pending_tail = tail.group(0)
            ready = combined[: tail.start()]
        else:
            ready = combined
        out = self._consume_ready(ready)
        if out:
            self._emitted_chunks.append(out)
        return out

    def flush(self) -> str:
        """流式结束时冲刷所有未闭合前缀与待决空白。"""
        out_parts: list[str] = []
        if self._pending_tail:
            rem = self._pending_tail
            self._pending_tail = ""
            chunk = self._consume_ready(rem)
            if chunk:
                out_parts.append(chunk)
        if self._pending_ws:
            if not self._pending_stripped:
                out_parts.append(self._pending_ws)
            self._pending_ws = ""
        self._pending_stripped = False
        out = "".join(out_parts)
        if out:
            self._emitted_chunks.append(out)
        return out

    def finalize(self) -> RenderedCitations:
        """冲刷缓存并返回完整的终态渲染结果与已校验引文列表（与流式拼接严格逐字节一致）。"""
        self.flush()
        full_text = "".join(self._emitted_chunks)
        return RenderedCitations(
            text=full_text,
            citations=tuple(self._used),
            invalid_handles=tuple(self._invalid),
            unverified_handles=tuple(self._unverified),
            expired_handles=tuple(self._expired),
        )


class CitationRegistry:
    """会话级单调句柄 + 回合级活跃引文侧信道注册表（线程安全）。

    核心安全不变量：
    - 每轮调用 `reset()` / `begin_turn()` 清空当前回合的活跃引文映射并将旧句柄归入过期集合，
      但**计数器 `_counter` 在会话内严格单调递增，永不回退到 0**；
    - 因此上一轮指向论文 A 的 `[c1]` 在下一轮绝不会撞号并错绑为论文 B 的 `[1]`；
    - 校验渲染时拒绝所有未登记、已过期或 `verified=False` 的条目。
    """

    def __init__(
        self,
        *,
        on_citations: Callable[[tuple[CitationEntry, ...], str], Any] | None = None,
    ) -> None:
        self._lock = threading.Lock()
        self._counter = 0
        self._previous_turn_max = 0
        self._expired_handles: set[str] = set()
        self._chunk_to_handle: dict[tuple[str, str, str], str] = {}
        self._entries: dict[str, CitationEntry] = {}
        self._on_citations = on_citations

    def begin_turn(self) -> None:
        """开启新回合：使上一轮句柄失效进入过期集，但不回退计数器以防跨轮复用错绑。"""
        with self._lock:
            self._expired_handles.update(self._entries.keys())
            # 尚未登记的预留号也不能通过迟到的工具结果跨轮生效。
            self._previous_turn_max = self._counter
            self._chunk_to_handle.clear()
            self._entries.clear()

    def reset(self) -> None:
        """`begin_turn()` 的兼容别名：清理本轮活跃引文并保持跨轮句柄单调不复用。"""
        self.begin_turn()

    def hard_reset(self) -> None:
        """仅在创建全新独立会话时清空全部历史计数器与过期集。"""
        with self._lock:
            self._counter = 0
            self._previous_turn_max = 0
            self._expired_handles.clear()
            self._chunk_to_handle.clear()
            self._entries.clear()

    def sync_from_messages(self, messages: Sequence[Any]) -> None:
        """扫描已恢复的历史消息，将其中出现过的 `[cN]` 标记为过期并推进计数器，防止重启后撞号。"""
        max_seen = 0
        historical: set[str] = set()
        for msg in messages:
            # 跳过 system / developer 提示词（其中常含 "(e.g. [c1])" 协议示例，并非历史轮次已分配句柄）
            role = getattr(msg, "role", None) if not isinstance(msg, Mapping) else msg.get("role")
            if role in ("system", "developer"):
                continue
            text = ""
            if hasattr(msg, "text_content"):
                text = str(msg.text_content or "")
            elif isinstance(msg, Mapping):
                raw = msg.get("content", "")
                if isinstance(raw, str):
                    text = raw
                elif isinstance(raw, list):
                    text = "".join(str(p.get("text", "")) for p in raw if isinstance(p, Mapping) and p.get("type") == "text")
            elif isinstance(msg, str):
                text = msg
            for match in _INLINE_CITATION_RE.finditer(text):
                num = int(match.group(1))
                max_seen = max(max_seen, num)
                historical.add(f"c{num}")
            # 同步扫描已持久化的结构化引文元数据（即使助手正文已渲染为 [1] 且旧工具消息已被压缩，仍记住旧句柄）
            meta = getattr(msg, "metadata", None) if not isinstance(msg, Mapping) else msg.get("metadata")
            if isinstance(meta, Mapping):
                for key in ("citations", "invalid_citations", "expired_citations", "unverified_citations"):
                    raw_items = meta.get(key)
                    if isinstance(raw_items, Sequence) and not isinstance(raw_items, (str, bytes)):
                        for item in raw_items:
                            handle = (
                                item.get("handle")
                                if isinstance(item, Mapping)
                                else (item if isinstance(item, str) else None)
                            )
                            if isinstance(handle, str) and handle.startswith("c") and handle[1:].isdigit():
                                num = int(handle[1:])
                                max_seen = max(max_seen, num)
                                historical.add(handle)
        if historical:
            with self._lock:
                self._counter = max(self._counter, max_seen)
                self._expired_handles.update(historical - set(self._entries.keys()))

    def reserve_handle(self, source: SearchResult) -> str:
        """仅复用本轮已登记的句柄。其余预留只推进计数器，截断或取消时自然作废。"""
        chunk_key = (source.knowledge_base_id, source.knowledge_id, source.id)
        with self._lock:
            if source.id and chunk_key in self._chunk_to_handle:
                return self._chunk_to_handle[chunk_key]
            self._counter += 1
            return f"c{self._counter}"

    def register_entries(
        self,
        entries: Mapping[str, CitationEntry] | tuple[CitationEntry, ...] | list[CitationEntry],
        *,
        tool_call_id: str = "",
    ) -> tuple[CitationEntry, ...]:
        """将引文条目写入当前回合注册表并同步更新去重索引与前端通知回调。"""
        items = list(entries.values()) if isinstance(entries, Mapping) else list(entries)
        registered: list[CitationEntry] = []
        with self._lock:
            for entry in items:
                if not entry.handle:
                    continue
                number = int(entry.handle[1:]) if entry.handle.startswith("c") and entry.handle[1:].isdecimal() else None
                if entry.handle in self._expired_handles or (number is not None and number <= self._previous_turn_max):
                    logger.warning(
                        "CitationRegistry refused to bind expired handle %s to chunk %s",
                        entry.handle,
                        entry.chunk_id,
                    )
                    continue
                self._entries[entry.handle] = entry
                if entry.chunk_id and entry.verified is True:
                    chunk_key = (entry.knowledge_base_id, entry.knowledge_id, entry.chunk_id)
                    self._chunk_to_handle.setdefault(chunk_key, entry.handle)
                if number is not None:
                    self._counter = max(self._counter, number)
                registered.append(entry)
        result = tuple(registered)
        if result and self._on_citations is not None:
            try:
                self._on_citations(result, tool_call_id)
            except Exception:
                logger.warning("CitationRegistry on_citations callback failed", exc_info=True)
        return result

    def register_from_meta(
        self,
        meta: Mapping[str, Any] | None,
        *,
        tool_call_id: str = "",
    ) -> tuple[CitationEntry, ...]:
        """从 `ToolResult.meta` 提取 `citations` 字段并登记到当前回合。"""
        if not meta:
            return ()
        raw = meta.get("citations")
        if not isinstance(raw, Mapping) or not raw:
            return ()
        entries: list[CitationEntry] = []
        for handle, payload in raw.items():
            if not isinstance(payload, Mapping):
                continue
            normalized = dict(payload)
            normalized.setdefault("handle", str(handle))
            entries.append(CitationEntry.from_dict(normalized))
        return self.register_entries(entries, tool_call_id=tool_call_id)

    def get(self, handle: str) -> CitationEntry | None:
        """按短句柄查询当前回合活跃的引文条目（过期句柄返回 None）。"""
        with self._lock:
            return self._entries.get(handle)

    def snapshot(self) -> dict[str, CitationEntry]:
        """返回当前回合已登记的全部活跃引文映射副本。"""
        with self._lock:
            return dict(self._entries)

    def _snapshot_state(self) -> tuple[dict[str, CitationEntry], set[str]]:
        with self._lock:
            return dict(self._entries), set(self._expired_handles)

    @property
    def expired_handles(self) -> frozenset[str]:
        """返回会话历史上已过期的旧回合句柄集合（只读）。"""
        with self._lock:
            return frozenset(self._expired_handles)

    def as_tool_result_hook(self) -> Callable[[ToolResultHook], None]:
        """返回可直接注册到 `agent.hooks.register(ToolResultHook, ...)` 的侧信道钩子。"""

        def _on_tool_result(hook: ToolResultHook) -> None:
            if hook.is_error or not hook.meta:
                return
            self.register_from_meta(hook.meta, tool_call_id=hook.tool_call_id)

        return _on_tool_result

    def as_turn_reset_hook(self) -> Callable[[UserInputHook], None]:
        """返回可注册到 `UserInputHook` 的每轮切换钩子：失效旧句柄且不回退计数器。"""

        def _on_user_input(_hook: UserInputHook) -> None:
            self.begin_turn()

        return _on_user_input

    def create_stream_renderer(self, *, strip_invalid: bool = True) -> StreamingCitationRenderer:
        """创建绑定至当前注册表的流式增量渲染器。"""
        return StreamingCitationRenderer(self, strip_invalid=strip_invalid)

    def validate_and_render(
        self,
        text: str,
        *,
        strip_invalid: bool = True,
    ) -> RenderedCitations:
        """校验模型输出的 `[cN]` 句柄，并按首次出现顺序渲染为 `[1]`、`[2]`。

        - 本轮活跃且 `verified=True` 的句柄：替换为稳定的顺序编号 `[1]`、`[2]`；
        - 未登记、跨轮过期或 `verified=False` 的句柄：拒绝编号并记入 `invalid_handles`
          （同时细分记入 `expired_handles` / `unverified_handles`），默认直接剥离。
        """
        renderer = self.create_stream_renderer(strip_invalid=strip_invalid)
        renderer.feed(text)
        return renderer.finalize()
