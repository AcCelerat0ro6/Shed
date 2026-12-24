"""会话 QA 请求模型、单轮执行上下文、事件总线协议及 Agent 配置契约。

本模块集中声明会话级文献问答与流水线编排共享的基础值对象与异步回调协议：
- 请求与执行控制：``QAInput``、``QARequest``、``ExecutionContext``（含统一协程取消检查点）
  以及承载流式任务句柄与事件总线的 ``PipelineContext``；
- 检索目标与事件流：``SearchTarget``、``QAEvent``、``EventEmitter`` 与 ``EventBus``；
- 对话载体与策略配置：``History``、``ChatMessage``、``ChatResponse``、``SummaryConfig`` 与 ``AgentConfig``。
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from typing import Literal, Protocol

from ..retrieval.search import SearchResult


# ---------------------------------------------------------------------------
# 问答请求、附件与单轮执行上下文
# ---------------------------------------------------------------------------


class Attachments(Protocol):
    """宿主已解析完毕的本轮文档附件只读协议，用于按统一边界拼装提示词片段。"""

    def build_prompt(self) -> str:
        """将当前附件列表渲染为可直接拼接到用户消息中的文本片段。"""
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class QAInput:
    """传输层与业务层共享的单轮文献问答核心输入字段。"""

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
    """完整的会话问答请求，扩展多模态图片引用与值守/非值守运行模式标志。"""

    image_urls: tuple[str, ...] = ()
    image_description: str = ""
    suspendable: bool = True
    mode: Literal["attended", "unattended"] = "attended"


@dataclass(frozen=True, slots=True, kw_only=True)
class ExecutionContext:
    """单次流水线调用的异步执行上下文，携带会话身份、语言偏好、记忆开关及协同取消事件。"""

    session_id: str = ""
    user_id: str = ""
    language: str = ""
    memory_enabled: bool | None = None
    cancelled: asyncio.Event | None = None

    def check_cancelled(self) -> None:
        """检查当前协程是否收到取消请求或协同取消信号已置位，若是则立即抛出 ``asyncio.CancelledError``。"""
        task = asyncio.current_task()
        if (task and task.cancelling()) or (self.cancelled and self.cancelled.is_set()):
            raise asyncio.CancelledError()


@dataclass(slots=True, kw_only=True)
class PipelineContext:
    """单轮流水线的可变传输句柄容器（事件总线、消息关联 ID 与后台响应流任务）。"""

    event_bus: EventEmitter | None = None
    message_id: str = ""
    user_message_id: str = ""
    request_id: str = ""
    # 流式生成任务生命周期可超出调度调用本身；宿主可在会话关闭或用户中断时等待或取消该任务。
    stream_task: asyncio.Task[None] | None = None


# ---------------------------------------------------------------------------
# 检索目标与事件总线协议
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class SearchTarget:
    """解析后的单个文献检索目标（整库范围或限定特定文献 ID 集合）。"""

    type: Literal["knowledge_base", "knowledge"]
    knowledge_base_id: str
    knowledge_ids: tuple[str, ...] = ()
    disable_recall_thresholds: bool = False

    def recall_thresholds(self, vector_threshold: float, keyword_threshold: float) -> tuple[float, float]:
        """返回该目标实际生效的 ``(向量阈值, 关键词阈值)``；启用阈值覆写时清零以保障指定论文精读召回。"""
        if self.disable_recall_thresholds:
            return 0.0, 0.0
        return vector_threshold, keyword_threshold


def has_recall_threshold_override(targets: Sequence[SearchTarget | None]) -> bool:
    """判断检索目标列表中是否存在显式禁用召回阈值的精读目标范围。"""
    return any(target is not None and target.disable_recall_thresholds for target in targets)


@dataclass(frozen=True, slots=True, kw_only=True)
class QAEvent:
    """面向前端阅读工作台或上层监听者推送的单条结构化 QA 过程/结果事件。"""

    type: str
    session_id: str
    data: Mapping[str, object]
    id: str = ""
    request_id: str = ""
    metadata: Mapping[str, object] = field(default_factory=dict)


# 单个 QA 事件的异步订阅处理函数签名。
EventHandler = Callable[[ExecutionContext, QAEvent], Awaitable[None]]


class EventEmitter(Protocol):
    """只写事件推送协议，供流水线各阶段上报进度窗口、引用来源与流式答案帧。"""

    async def emit(self, ctx: ExecutionContext, event: QAEvent) -> None:
        """向订阅方异步推送一条 ``QAEvent``。"""
        ...


class EventBus(EventEmitter, Protocol):
    """同时支持事件发布与按类型注册监听器的完整事件总线协议。"""

    def on(self, event_type: str, handler: EventHandler) -> None:
        """为指定 ``event_type`` 绑定异步事件处理器。"""
        ...


# ---------------------------------------------------------------------------
# 对话历史、消息与回答载体模型
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class History:
    """单轮历史问答记录（含问题、回答、时间戳及关联文献引用列表）。"""

    query: str
    answer: str
    created_at: datetime | None = None
    knowledge_references: tuple[SearchResult, ...] = ()


@dataclass(frozen=True, slots=True)
class ChatMessage:
    """送入大语言模型或 VLM 的标准化单条消息（支持附带图片引用）。"""

    role: str
    content: str
    images: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class ChatResponse:
    """模型完整生成后的回答载荷，记录正文、可选思考链、结束原因与 Token 用量统计。"""

    content: str
    reasoning_content: str = ""
    finish_reason: str = ""
    usage: Mapping[str, object] | None = None


# ---------------------------------------------------------------------------
# 摘要生成与自定义 Agent 持久化配置模型
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class SummaryConfig:
    """回答生成与摘要阶段使用的采样参数、提示词模板及深度思考控制配置。"""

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
    """持久化的专题/自定义助手配置；零值字段在 QA 准备阶段按既定回退规则补齐默认值。"""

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
