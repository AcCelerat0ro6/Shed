"""QA request configuration, per-turn execution handles and events."""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Protocol

from ..search import SearchResult


@dataclass(frozen=True, slots=True, kw_only=True)
class SummaryConfig:
    max_input_chars: int = 8192
    repeat_penalty: float = 1.0
    max_tokens: int = 0
    top_k: int = 0
    top_p: float = 0.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    seed: int = 0
    prompt: str = ""
    context_template: str = ""
    temperature: float = 0.3
    max_completion_tokens: int = 1024
    no_match_prefix: str = "<think>\n</think>\nNO_MATCH"
    thinking: bool | None = None
    reasoning_effort: str = ""


@dataclass(frozen=True, slots=True, kw_only=True)
class AgentConfig:
    """Persisted agent settings. Zero-valued fields use WeKnora's EnsureDefaults in QA setup."""

    model_id: str = ""
    kb_selection_mode: str = ""
    knowledge_bases: tuple[str, ...] = ()
    retrieve_kb_only_when_mentioned: bool = False
    use_workspace_model_fallback: bool = False
    system_prompt: str = ""
    context_template: str = ""
    system_prompt_id: str = ""
    context_template_id: str = ""
    temperature: float = 0.0
    max_completion_tokens: int = 0
    thinking: bool | None = None
    reasoning_effort: str = ""
    citation_enabled: bool | None = None
    embedding_top_k: int = 0
    keyword_threshold: float = 0.0
    vector_threshold: float = 0.0
    rerank_top_k: int = 0
    rerank_threshold: float = 0.0
    rerank_model_id: str = ""
    enable_rewrite: bool = False
    enable_query_expansion: bool = False
    rewrite_prompt_system: str = ""
    rewrite_prompt_user: str = ""
    query_understand_model_id: str = ""
    fallback_strategy: str = ""
    fallback_response: str = ""
    fallback_prompt: str = ""
    history_turns: int = 0
    multi_turn_enabled: bool = False
    agent_mode: str = ""
    allowed_tools: tuple[str, ...] = ()
    memory_enabled: bool | None = None
    faq_priority_enabled: bool = False
    faq_direct_answer_threshold: float = 0.0
    faq_score_boost: float = 0.0
    intent_prompts: dict[str, str] = field(default_factory=dict)
    vlm_model_id: str = ""
    web_search_enabled: bool = False
    web_search_provider_id: str = ""
    web_search_max_results: int = 0
    web_fetch_enabled: bool = False
    web_fetch_top_n: int = 0


@dataclass(frozen=True, slots=True)
class SearchTarget:
    type: Literal["knowledge_base", "knowledge"]
    knowledge_base_id: str
    knowledge_ids: tuple[str, ...] = ()
    disable_recall_thresholds: bool = False

    def recall_thresholds(self, vector_threshold: float, keyword_threshold: float) -> tuple[float, float]:
        if self.disable_recall_thresholds:
            return 0.0, 0.0
        return vector_threshold, keyword_threshold


def has_recall_threshold_override(targets: Sequence[SearchTarget | None]) -> bool:
    """判断是否存在显式禁用召回阈值的目标范围（对应 WeKnora SearchTargets.HasRecallThresholdOverride）。"""
    return any(target is not None and target.disable_recall_thresholds for target in targets)


class Attachments(Protocol):
    """Host's already-resolved attachments, with the same rendering boundary as BuildPrompt."""

    def build_prompt(self) -> str: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class QAInput:
    session_id: str
    query: str
    assistant_message_id: str
    user_message_id: str = ""
    summary_model_id: str = ""
    reasoning_effort: str = ""
    custom_agent: AgentConfig | None = None
    knowledge_base_ids: tuple[str, ...] = ()
    knowledge_ids: tuple[str, ...] = ()
    question_origin_kb_id: str = ""
    web_search_enabled: bool = False
    attachments: Attachments | None = None
    quoted_context: str = ""
    turn_lease_held: bool = False
    request_id: str = ""


@dataclass(frozen=True, slots=True, kw_only=True)
class QARequest(QAInput):
    image_urls: tuple[str, ...] = ()
    image_description: str = ""
    suspendable: bool = True
    mode: Literal["attended", "unattended"] = "attended"


@dataclass(frozen=True, slots=True, kw_only=True)
class ExecutionContext:
    session_id: str = ""
    user_id: str = ""
    language: str = ""
    memory_enabled: bool | None = None
    cancelled: asyncio.Event | None = None

    def check_cancelled(self) -> None:
        task = asyncio.current_task()
        if (task and task.cancelling()) or (self.cancelled and self.cancelled.is_set()):
            raise asyncio.CancelledError()


@dataclass(frozen=True, slots=True, kw_only=True)
class QAEvent:
    type: str
    session_id: str
    data: Mapping[str, object]
    id: str = ""
    request_id: str = ""
    metadata: Mapping[str, object] = field(default_factory=dict)


EventHandler = Callable[[ExecutionContext, QAEvent], Awaitable[None]]


class EventEmitter(Protocol):
    async def emit(self, ctx: ExecutionContext, event: QAEvent) -> None: ...


class EventBus(EventEmitter, Protocol):
    def on(self, event_type: str, handler: EventHandler) -> None: ...


@dataclass(slots=True, kw_only=True)
class PipelineContext:
    event_bus: EventEmitter | None = None
    message_id: str = ""
    user_message_id: str = ""
    request_id: str = ""
    # A stream can outlive dispatch. Hosts may await/cancel it on session teardown.
    stream_task: asyncio.Task[None] | None = None


@dataclass(frozen=True, slots=True)
class History:
    query: str
    answer: str
    created_at: datetime | None = None
    knowledge_references: tuple[SearchResult, ...] = ()


@dataclass(frozen=True, slots=True)
class ChatMessage:
    role: str
    content: str
    images: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ChatResponse:
    content: str
    reasoning_content: str = ""
    finish_reason: str = ""
    usage: Mapping[str, object] | None = None
