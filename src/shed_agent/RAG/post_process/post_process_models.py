"""文献后处理消息契约、路由常量、知识库扩展配置与 Shed 对话模型适配器。

本模块集中定义后处理子包与其他层交互的数据契约与协议边界：
1. **队列路由与批处理常量**（``ROUTES`` / ``QUESTION_GEN_CHUNK_BATCH_SIZE`` / ``PROFILE_DEBOUNCE``）：
   明确 ``knowledge:post_process``、``summary:generation``、``question:generation`` 与
   ``kb:profile`` 四类消息对应的隔离队列名；
2. **知识库扩展模型**（``PostProcessKnowledgeBase`` / ``KnowledgeBaseProfileConfig`` /
   ``AutoTagConfig`` / ``FAQConfig``）：兼容原有 ``KnowledgeBase``，按需扩展知识库画像刷新、
   自动标签上限与 FAQ 索引元数据；
3. **子任务载荷与协议**（``SummaryGenerationPayload`` / ``QuestionGenerationPayload`` /
   ``KnowledgeBaseProfilePayload`` / ``PostProcessRepository`` / ``PostProcessModelService``）：
   严格绑定文献解析代次 ``attempt``，确保队列重试不会改变解析代次；
4. **Shed LLM 适配**（``ShedPostProcessModels`` / ``_ShedChat``）：将知识库模型 ID 映射至宿主
   注入的 ``shed_llm.LLM`` 实例，并按 Anthropic / DeepSeek / Antigravity 供应商差异精准关闭思考模式。
"""

from __future__ import annotations

import asyncio
from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Protocol

from ..chat_pipeline.qa_resolution import QAModel
from ..indexing.chunk_models import Knowledge, StoredChunk
from ..indexing.chunk_tasks import KnowledgePostProcessPayload, PostgresTaskQueue, QueuedTask
from ..ingest.knowledge_process_config import KnowledgeBase
from ..retrieval.embedder import Embedder
from ..retrieval.knowledgebase_search import EmbeddingModelService
from ..type.qa import ChatMessage, ChatResponse

if TYPE_CHECKING:
    from shed_llm import LLM

# 后处理四类任务类型、队列路由映射、单批问题生成块数及知识库画像防抖窗口（秒）。
POST_PROCESS = "knowledge:post_process"
SUMMARY = "summary:generation"
QUESTION = "question:generation"
KB_PROFILE = "kb:profile"
ROUTES = {POST_PROCESS: "postprocess", SUMMARY: "summary", QUESTION: "question", KB_PROFILE: "summary"}
QUESTION_GEN_CHUNK_BATCH_SIZE = 20
PROFILE_DEBOUNCE = 30


# ---------------------------------------------------------------------------
# 1. 知识库后处理扩展配置模型
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True, kw_only=True)
class KnowledgeBaseProfileConfig:
    """知识库整体描述自动刷新开关、指定模型与自定义业务提示词（上限 4000 字符）。"""

    enabled: bool = False
    model_id: str = ""
    custom_instructions: str = ""

    def __post_init__(self) -> None:
        if len(self.custom_instructions) > 4000:
            raise ValueError("knowledge base description instructions exceeds 4000 characters")


@dataclass(frozen=True, slots=True, kw_only=True)
class AutoTagConfig:
    """文档库自动打标签配置快照，沿用 WeKnora 的数量边界（1..10）与已有标签保护策略。"""

    enabled: bool = False
    model_id: str = ""
    max_tags: int = 3
    skip_if_tagged: bool = True

    def __post_init__(self) -> None:
        if not 1 <= self.max_tags <= 10:
            object.__setattr__(self, "max_tags", 3 if self.max_tags <= 0 else 10)


@dataclass(frozen=True, slots=True, kw_only=True)
class FAQConfig:
    """保留 FAQ 知识库既有的问答索引方式元数据。"""

    index_mode: str = "question_answer"
    question_index_mode: str = "combined"


@dataclass(frozen=True, slots=True, kw_only=True)
class PostProcessKnowledgeBase(KnowledgeBase):
    """兼容原有 ``KnowledgeBase`` 的扩展知识库模型，按需支持知识库画像刷新与标签/FAQ 元数据。"""

    name: str = ""
    is_temporary: bool = False
    profile_config: KnowledgeBaseProfileConfig = KnowledgeBaseProfileConfig()
    auto_tag_config: AutoTagConfig | None = None
    faq_config: FAQConfig | None = None


# ---------------------------------------------------------------------------
# 2. 后处理增强子任务载荷契约
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True, kw_only=True)
class SummaryGenerationPayload(KnowledgePostProcessPayload):
    """单篇文献摘要与结构化画像生成子任务载荷（对应固定槽位 ``"summary"``）。"""

    @property
    def slot(self) -> str:
        return "summary"


@dataclass(frozen=True, slots=True, kw_only=True)
class QuestionGenerationPayload(KnowledgePostProcessPayload):
    """按批派生问题生成子任务载荷，携带目标分块 UUID 列表与前后边界分块 ID。"""

    question_count: int = 3
    chunk_ids: tuple[str, ...]
    batch_index: int = 0
    prev_chunk_id: str = ""
    next_chunk_id: str = ""

    @property
    def slot(self) -> str:
        return f"question:{self.batch_index}"


@dataclass(frozen=True, slots=True, kw_only=True)
class KnowledgeBaseProfilePayload:
    """知识库整体描述与统计画像刷新任务载荷。"""

    knowledge_base_id: str
    language: str = ""
    force: bool = False


# 计入文献 pending_subtasks_count 屏障的后处理增强子任务联合类型。
Subtask = SummaryGenerationPayload | QuestionGenerationPayload


# ---------------------------------------------------------------------------
# 3. 后处理模型服务与持久化仓储协议
# ---------------------------------------------------------------------------
class ChatModel(Protocol):
    """后处理纯文本对话补全最小协议（支持显式采样温度、输出预算与思考模式开关）。"""

    async def chat(
        self, messages: Sequence[ChatMessage], *, temperature: float, max_tokens: int, thinking: bool,
    ) -> ChatResponse: ...


class PostProcessModelService(EmbeddingModelService, Protocol):
    """后处理复合模型目录协议：同时提供对话模型解析、模型元信息查询与向量模型解析。"""

    async def get_chat_model(self, model_id: str) -> ChatModel: ...
    async def get_model_by_id(self, model_id: str) -> QAModel | None: ...


class PostProcessKnowledgeBaseRepository(Protocol):
    """后处理阶段读取知识库配置与读写知识库生成画像的仓储协议。"""

    async def get_knowledge_base_by_id(self, kb_id: str) -> KnowledgeBase | None: ...
    async def get_generated_profile(self, kb_id: str) -> dict | None: ...
    async def update_generated_profile(self, kb_id: str, profile: dict) -> None: ...


class PostProcessRepository(Protocol):
    """后处理文献状态机、增强槽位计数、摘要/问题条件持久化与库画像汇总仓储协议。"""

    async def get_knowledge_by_id(self, knowledge_id: str) -> Knowledge | None: ...
    async def list_chunks_by_knowledge_id_and_types(
        self, knowledge_id: str, types: Sequence[str], ids: Sequence[str] | None = None,
    ) -> list[StoredChunk]: ...
    async def complete_processing_without_subtasks(self, knowledge: Knowledge) -> bool: ...
    async def set_finalizing(
        self, knowledge: Knowledge, tasks: Mapping[str, QueuedTask], outbox: PostgresTaskQueue | None,
    ) -> bool: ...
    async def subtask_pending(self, payload: Subtask) -> bool: ...
    async def finalize_subtask(self, payload: Subtask, *, failed: bool = False) -> None: ...
    async def set_summary_status(self, payload: SummaryGenerationPayload, status: str) -> None: ...
    async def save_summary(
        self, payload: SummaryGenerationPayload, knowledge: Knowledge, texts: Sequence[StoredChunk],
        description: str, profile: dict | None, chunk: StoredChunk | None, *, failed: bool = False,
    ) -> bool: ...
    async def save_questions(
        self, payload: QuestionGenerationPayload, chunk: StoredChunk, questions: Sequence[dict],
    ) -> bool: ...
    async def image_info_by_parent(self, knowledge: Knowledge, ids: Sequence[str]) -> dict[str, str]: ...
    async def list_knowledge_profile_rows(self, kb_id: str) -> list[dict]: ...


# ---------------------------------------------------------------------------
# 4. Shed LLM 宿主模型服务适配器
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class ShedPostProcessModels:
    """将知识库配置的模型 ID 映射至宿主已启用的 ``shed_llm.LLM`` 客户端与向量编码目录。"""

    chats: Mapping[str, LLM] = field(repr=False)
    embeddings: EmbeddingModelService | None = field(default=None, repr=False)
    chat_limiter: asyncio.Semaphore | None = field(default=None, repr=False, compare=False)

    async def get_chat_model(self, model_id: str) -> ChatModel:
        """按模型 ID 获取带并发信号量包装的对话模型客户端。"""
        return _ShedChat(self.chats[model_id], self.chat_limiter)

    async def get_model_by_id(self, model_id: str) -> QAModel | None:
        """查询指定对话模型 ID 是否已在宿主注册激活。"""
        return QAModel(id=model_id) if model_id in self.chats else None

    async def get_embedding_model(self, model_id: str) -> Embedder:
        """透传解析向量模型，供摘要与派生问题索引写入复用。"""
        if self.embeddings is None:
            raise LookupError("embedding model service is not configured")
        return await self.embeddings.get_embedding_model(model_id)


@dataclass(frozen=True, slots=True)
class _ShedChat:
    """内部 ``shed_llm.LLM`` 适配器：拒绝图像输入并按供应商协议精准透传关闭思考参数。"""

    client: LLM = field(repr=False)
    limiter: asyncio.Semaphore | None = field(default=None, repr=False, compare=False)

    async def chat(
        self, messages: Sequence[ChatMessage], *, temperature: float, max_tokens: int, thinking: bool,
    ) -> ChatResponse:
        from shed_llm import Message

        if any(m.images or m.role not in ("system", "user") for m in messages):
            raise ValueError("post-processing only accepts system and user text")
        options: dict[str, Any] = {"temperature": temperature, "max_tokens": max_tokens}
        # 客户端直接将采样参数传给 SDK，不能向通用 OpenAI 接口透传布尔 thinking。
        if not thinking:
            provider = self.client.config.provider
            if provider == "anthropic":
                options["thinking"] = {"type": "disabled"}
            elif provider == "deepseek" and self.client.model != "deepseek-reasoner":
                options["extra_body"] = {"thinking": {"type": "disabled"}}
            elif provider == "antigravity":
                options["thinking_level"] = "off"
        async with self.limiter or nullcontext():
            result = await self.client.achat(
                [Message.model_validate({"role": m.role, "content": m.content}) for m in messages], **options,
            )
        return ChatResponse(content=result.content, finish_reason=result.finish_reason or "", usage=result.usage)
