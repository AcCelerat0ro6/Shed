"""文献后处理任务总消费服务：协调摘要、派生问题批次与可选的知识库画像刷新。

本模块负责承接 ``knowledge:post_process``、``summary:generation``、``question:generation`` 与
``kb:profile`` 四类异步消息，串联从 ``processing`` 到 ``finalizing`` 再到 ``completed`` 的
状态机闭环：
1. **队列驱动与分发**（``KnowledgePostProcessService.consume_one`` / ``handle``）：
   - 按注册路由领取任务并在协程取消时限时原次数归还租约；
   - 核验文献归属、解析代次与槽位状态，确保旧代次或已取消/删除文献的迟到消息安全退出；
2. **子任务规划与事务发件箱**（``plan_subtasks`` / ``_post_process``）：
   - 正文、OCR 与图注均能触发摘要，仅含有效文本的正文参与按 20 块切批的派生问题生成；
   - 同库 PostgreSQL 队列随 ``set_finalizing`` 原子提交；非事务队列逐个派发并在失败或取消时
     自动释放未发送槽位，防止文献永久滞留 ``finalizing``；
3. **槽位可靠回收**（``release_subtask_slot``）：带退避重试与取消屏蔽地释放单条增强槽位，
   最后一个槽位归零时数据库自动将文献推进至 ``completed``，并在摘要完成后防抖触发知识库画像刷新。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace

from pydantic import TypeAdapter, ValidationError

from ..indexing.chunk_index import IndexEngineResolver, IndexWriter
from ..indexing.chunk_models import Knowledge, StoredChunk
from ..indexing.chunk_tasks import (
    KnowledgePostProcessPayload,
    PostgresTaskQueue,
    QueuedTask,
    TaskDelivery,
    WorkerQueue,
    wait_image_cleanup as wait_for_cleanup,
)
from ..ingest.knowledge import ParseStatus
from ..ingest.knowledge_process import _process_overrides
from ..ingest.knowledge_process_config import KnowledgeBase, resolve_process_config
from ..prompts import RagPrompts
from .knowledgebase_profile import process_knowledge_base_profile, request_knowledge_base_profile_refresh
from .post_process_content import chunk_has_extractable_text, question_count
from .post_process_generation import GenerationService, SkipPostProcessRetry, check_binding
from .post_process_models import (
    KB_PROFILE,
    POST_PROCESS,
    QUESTION,
    QUESTION_GEN_CHUNK_BATCH_SIZE,
    ROUTES,
    SUMMARY,
    KnowledgeBaseProfilePayload,
    PostProcessKnowledgeBaseRepository,
    PostProcessModelService,
    PostProcessRepository,
    QuestionGenerationPayload,
    Subtask,
    SummaryGenerationPayload,
)
from .post_process_repository import PostgresPostProcessRepository

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. 文献后处理总消费与协调服务
# ---------------------------------------------------------------------------
@dataclass(slots=True, kw_only=True)
class KnowledgePostProcessService:
    """文献后处理统一消费者。

    ``handle`` 可直接接入外部调度器；内置 ``consume_one`` 按 ``ROUTES`` 严格限定领取范围，
    并支持通过 ``queue`` 参数按队列隔离独立协程池（如 ``postprocess`` / ``summary`` / ``question``）。
    """

    repo: PostProcessRepository
    kb_repo: PostProcessKnowledgeBaseRepository
    task_queue: WorkerQueue | None
    models: PostProcessModelService | None = None
    prompts: RagPrompts = field(default_factory=RagPrompts.load)
    index_engine: IndexWriter | None = None
    resolve_index_engine: IndexEngineResolver | None = None
    summary_max_input_chars: int = 8192
    summary_max_tokens: int = 1024

    async def consume_one(self, queue: str | None = None) -> bool:
        """非阻塞领取并执行一条已注册的后处理队列任务；无到期任务时返回 ``False``。"""
        worker = self.task_queue
        if worker is None:
            raise ValueError("task_queue is required for consumption")
        routes = {k: v for k, v in ROUTES.items() if queue is None or queue == v}
        if not routes:
            raise ValueError("unknown post-process queue")
        task = await worker.claim_task(routes)
        if task is None:
            return False
        try:
            try:
                await self.handle(task)
            except Exception as exc:
                if isinstance(exc, SkipPostProcessRetry) or task.retry_count >= task.max_retry:
                    await worker.settle_task(task, failure=type(exc).__name__)
                else:
                    await worker.settle_task(task, next_retry=task.retry_count + 1)
                logger.warning("%s failed on delivery %d (%s)", task.task_type, task.retry_count, type(exc).__name__)
            else:
                await worker.settle_task(task)
        except asyncio.CancelledError:
            async def give_back() -> None:
                async with asyncio.timeout(10):
                    await worker.settle_task(task, next_retry=task.retry_count)
            await wait_for_cleanup(asyncio.create_task(give_back()), cancelling=True)
            raise
        return True

    async def handle(self, task: QueuedTask, *, retry_count: int | None = None) -> None:
        """解码并路由单条后处理消息（总协调、摘要生成、问题批次生成或知识库画像刷新）。"""
        payload = decode_task(task)
        if retry_count is None:
            retry_count = task.retry_count if isinstance(task, TaskDelivery) else 0
        final = retry_count >= task.max_retry
        subtask = payload if isinstance(payload, (SummaryGenerationPayload, QuestionGenerationPayload)) else None
        try:
            async with asyncio.timeout(task.timeout_seconds if task.timeout_seconds > 0 else None):
                if retry_count > task.max_retry:
                    raise SkipPostProcessRetry("task lease expired after final delivery")
                if isinstance(payload, KnowledgeBaseProfilePayload):
                    kb = await self._load_kb(payload.knowledge_base_id)
                    if kb:
                        await process_knowledge_base_profile(payload, kb, self.repo, self.kb_repo, self.models)
                    return
                knowledge = await self.repo.get_knowledge_by_id(payload.knowledge_id)
                if knowledge is None:
                    return
                if knowledge.id != payload.knowledge_id or knowledge.knowledge_base_id != payload.knowledge_base_id:
                    raise SkipPostProcessRetry("knowledge binding changed")
                if payload.attempt > 0 and payload.attempt != knowledge.parse_attempt:
                    return
                if subtask is None:
                    if knowledge.parse_status != ParseStatus.PROCESSING:
                        return
                    kb = await self._load_kb(payload.knowledge_base_id)
                    if kb is None:
                        raise LookupError("knowledge base not found")
                    await self._post_process(payload, knowledge, kb)
                    return
                if knowledge.parse_status in (ParseStatus.CANCELLED, ParseStatus.DELETING):
                    await release_subtask_slot(self.repo, subtask)
                    return
                if knowledge.parse_status != ParseStatus.FINALIZING or not await self.repo.subtask_pending(subtask):
                    return
                kb = await self._load_kb(payload.knowledge_base_id)
                if kb is None:
                    raise SkipPostProcessRetry("knowledge base removed")
                generation = GenerationService(
                    repo=self.repo, prompts=self.prompts, models=self.models, index_engine=self.index_engine,
                    resolve_index_engine=self.resolve_index_engine,
                    summary_max_input_chars=self.summary_max_input_chars if self.summary_max_input_chars > 0 else 8192,
                    summary_max_tokens=self.summary_max_tokens if self.summary_max_tokens > 0 else 1024,
                )
                if isinstance(subtask, SummaryGenerationPayload):
                    await generation.process_summary_generation(subtask, knowledge, kb, final=final)
                else:
                    await generation.process_question_generation(subtask, knowledge, kb, retry=retry_count > 0)
        except Exception as exc:
            if subtask is not None:
                if final or isinstance(exc, SkipPostProcessRetry):
                    await release_subtask_slot(self.repo, subtask, failed=True)
                elif isinstance(subtask, SummaryGenerationPayload):
                    await self.repo.set_summary_status(subtask, "pending")
            raise
        # 只有成功执行的增强任务走到这里。取消协程时归还投递，由重投继续消费。
        assert subtask is not None and kb is not None
        await release_subtask_slot(self.repo, subtask)
        if isinstance(subtask, SummaryGenerationPayload):
            await self._refresh(kb, payload.language)

    async def _load_kb(self, kb_id: str) -> KnowledgeBase | None:
        """读取知识库并核验返回主键与请求 ID 一致，防止异常仓储实现导致跨库污染。"""
        kb = await self.kb_repo.get_knowledge_base_by_id(kb_id)
        if kb is not None and kb.id != kb_id:
            raise SkipPostProcessRetry("knowledge base binding changed")
        return kb

    async def _post_process(
        self, payload: KnowledgePostProcessPayload, knowledge: Knowledge, kb: KnowledgeBase,
    ) -> None:
        """规划增强子任务：无子任务则直接完结文献；有子任务则 CAS 进入 ``finalizing`` 并派发。"""
        chunks = await self.repo.list_chunks_by_knowledge_id_and_types(knowledge.id, _TEXT_TYPES)
        planned = plan_subtasks(payload, knowledge, kb, chunks)
        if not planned:
            if not await self.repo.complete_processing_without_subtasks(knowledge):
                return
        else:
            tasks = {item.slot: _task(item) for item in planned}
            queue = self.task_queue
            outbox = (queue if isinstance(queue, PostgresTaskQueue)
                      and isinstance(self.repo, PostgresPostProcessRepository)
                      and queue.uses_pool(self.repo.database) else None)
            if not await self.repo.set_finalizing(knowledge, tasks, outbox):
                return
            if outbox is None:
                await self._enqueue_subtasks(planned, tasks)
        await self._refresh(kb, payload.language)

    async def _enqueue_subtasks(self, planned: list[Subtask], tasks: dict[str, QueuedTask]) -> None:
        """非事务队列逐个派发子任务；即使中途异常或被取消，仍强制结算全部未发出的槽位。"""
        unsent = {item.slot: item for item in planned}

        async def cleanup() -> None:
            for item in unsent.values():
                try:
                    await release_subtask_slot(self.repo, item, failed=True)
                except Exception as exc:
                    logger.error("Failed to release %s (%s)", item.slot, type(exc).__name__)

        try:
            if self.task_queue is not None:
                for slot, task in tasks.items():
                    try:
                        await self.task_queue.enqueue(task)
                        del unsent[slot]
                    except Exception as exc:
                        logger.warning("Failed to enqueue %s (%s)", slot, type(exc).__name__)
        finally:
            if unsent:
                await wait_for_cleanup(asyncio.create_task(cleanup()))

    async def _refresh(self, kb: KnowledgeBase, language: str) -> None:
        """尽力触发防抖的知识库描述刷新；刷新调度失败仅告警，不影响单篇文献完成。"""
        try:
            await request_knowledge_base_profile_refresh(self.task_queue, kb, language)
        except Exception as exc:
            logger.warning("Could not request profile refresh for %s (%s)", kb.id, type(exc).__name__)


# ---------------------------------------------------------------------------
# 2. 公开任务解码、增强子任务规划与槽位释放工具
# ---------------------------------------------------------------------------
def plan_subtasks(
    payload: KnowledgePostProcessPayload, knowledge: Knowledge, kb: KnowledgeBase, chunks: Sequence[StoredChunk],
) -> list[Subtask]:
    """根据文献有效分块与生效配置规划摘要及派生问题批次子任务列表。

    正文、OCR 与图注分块均可触发摘要生成；仅含实质可读文本的正文分块按 ``start_at`` 升序
    切批参与派生问题生成，并为每批附带前后相邻边界分块 ID 以提供上下文连贯性。
    """
    check_binding(knowledge, chunks)
    if not any(c.chunk_type in _TEXT_TYPES for c in chunks):
        return []
    config = resolve_process_config(kb, _process_overrides(knowledge))
    context = asdict(payload)
    context["attempt"] = knowledge.parse_attempt
    tasks: list[Subtask] = []
    if config.summary_enabled:
        tasks.append(SummaryGenerationPayload(**context))
    questions = config.question_generation_config
    if not (kb.vector_enabled or kb.keyword_enabled) or not questions.enabled:
        return tasks
    eligible = sorted((c for c in chunks if c.chunk_type == "text" and chunk_has_extractable_text(c.content)),
                      key=lambda c: c.start_at)
    size = QUESTION_GEN_CHUNK_BATCH_SIZE
    for i, start in enumerate(range(0, len(eligible), size)):
        end = start + size
        tasks.append(QuestionGenerationPayload(
            **context, batch_index=i, question_count=question_count(questions.question_count),
            chunk_ids=tuple(c.id for c in eligible[start:end]),
            prev_chunk_id=eligible[start - 1].id if start else "",
            next_chunk_id=eligible[end].id if end < len(eligible) else "",
        ))
    return tasks


def decode_task(task: QueuedTask) -> KnowledgePostProcessPayload | KnowledgeBaseProfilePayload:
    """校验路由映射并以严格 JSON 模式反序列化后处理载荷，缺省语言自动回退至环境变量或 ``zh-CN``。"""
    if ROUTES.get(task.task_type) != task.queue:
        raise SkipPostProcessRetry("unexpected task type or queue")
    try:
        data = _PAYLOADS[task.task_type].validate_json(task.payload, strict=True)
    except ValidationError as exc:
        raise SkipPostProcessRetry("invalid post-process payload") from exc
    if not data.knowledge_base_id.strip():
        raise SkipPostProcessRetry("missing knowledge base id")
    if isinstance(data, KnowledgePostProcessPayload):
        if not data.knowledge_id.strip() or data.attempt >= 2**31:
            raise SkipPostProcessRetry("invalid knowledge id or attempt")
    if isinstance(data, QuestionGenerationPayload):
        if data.batch_index < 0 or not data.chunk_ids or not all(cid.strip() for cid in data.chunk_ids):
            raise SkipPostProcessRetry("invalid question batch")
    if not data.language.strip():
        data = replace(data, language=os.getenv("WEKNORA_LANGUAGE", "").strip() or "zh-CN")
    return data


async def release_subtask_slot(repo: PostProcessRepository, payload: Subtask, *, failed: bool = False) -> None:
    """在 10 秒超时预算与 200/400ms 退避重试下原子释放单条后处理槽位并屏蔽外部取消。"""
    async def release() -> None:
        async with asyncio.timeout(10):
            for attempt in range(1, 4):
                try:
                    await repo.finalize_subtask(payload, failed=failed)
                    return
                except Exception:
                    if attempt == 3:
                        raise
                    await asyncio.sleep(0.2 * attempt)

    await wait_for_cleanup(asyncio.create_task(release()))


# ---------------------------------------------------------------------------
# 3. 内部子任务信封构造与严格载荷适配器
# ---------------------------------------------------------------------------
def _task(payload: Subtask) -> QueuedTask:
    """将摘要或问题批次子任务载荷编码为带默认 30 分钟超时和 3 次重试预算的 ``QueuedTask``。"""
    kind = SUMMARY if isinstance(payload, SummaryGenerationPayload) else QUESTION
    body = json.dumps(payload.to_dict(), ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode()
    return QueuedTask(kind, ROUTES[kind], body, max_retry=3, timeout_seconds=30 * 60)


_TEXT_TYPES = ("text", "image_ocr", "image_caption")
_PAYLOADS = {
    POST_PROCESS: TypeAdapter(KnowledgePostProcessPayload),
    SUMMARY: TypeAdapter(SummaryGenerationPayload),
    QUESTION: TypeAdapter(QuestionGenerationPayload),
    KB_PROFILE: TypeAdapter(KnowledgeBaseProfilePayload),
}
