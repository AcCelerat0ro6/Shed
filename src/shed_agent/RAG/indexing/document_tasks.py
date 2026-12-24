"""WeKnora ``document:process`` 异步文档解析任务协议、时长解析与消费驱动模块。

本模块定义文献异步入库队列 ``default`` 中 ``document:process`` 消息的编解码与消费约定：
1. **消息构建与严格解码**（``build_document_task`` / ``decode_document_task`` /
   ``enqueue_document_process_task``）：新任务在入队时分配首轮解析代次（至少为 1）并规范化
   文件路径；解码失败或归属非法时抛出 ``SkipDocumentRetry`` 指示队列直接归档且不污染文献状态；
2. **Go Duration 环境变量兼容**（``timeout_seconds``）：兼容 ``WEKNORA_DOCUMENT_PROCESS_TIMEOUT``、
   ``WEKNORA_DOCREADER_CALL_TIMEOUT`` 等 Go 风格复合时长字符串（如 ``1h30m``、``500ms``）；
3. **非阻塞消费循环单元**（``consume_document_task``）：单次领取、执行、重试/归档结算，并在
   宿主停机取消时限时原次数归还租约，防止在途任务丢失。
"""

from __future__ import annotations

import asyncio
import logging
import os
import re
from dataclasses import replace
from typing import TYPE_CHECKING

from pydantic import TypeAdapter, ValidationError

from ..ingest.knowledge import DocumentProcessPayload, _normalize_file_path
from .chunk_tasks import QueuedTask, TaskDelivery, TaskQueue, WorkerQueue, wait_image_cleanup

if TYPE_CHECKING:
    from .knowledge_process import KnowledgeService

logger = logging.getLogger(__name__)

# 文档入库任务路由标识、默认总超时（2 小时）与最大队列重试次数。
DOCUMENT_TASK_TYPE = "document:process"
DOCUMENT_QUEUE = "default"
DOCUMENT_PROCESS_TIMEOUT = 2 * 60 * 60
DOCUMENT_MAX_RETRY = 3


# ---------------------------------------------------------------------------
# 1. 不可重试任务异常
# ---------------------------------------------------------------------------
class SkipDocumentRetry(ValueError):
    """消息格式损坏、路由不匹配或文献归属已变更，队列应直接归档且不得修改文献或重试。"""


# ---------------------------------------------------------------------------
# 2. 公开任务构建、入队、解码与单次消费驱动
# ---------------------------------------------------------------------------
def build_document_task(payload: DocumentProcessPayload, *, timeout: int | None = None) -> QueuedTask:
    """校验并封装 ``document:process`` 入队信封，为首轮任务分配正解析代次并规范化路径。"""
    validate_document_payload(payload)
    if not timeout or timeout < 0:
        timeout = max(1, int(timeout_seconds("WEKNORA_DOCUMENT_PROCESS_TIMEOUT", DOCUMENT_PROCESS_TIMEOUT)))
    # 新生产者在入队时分配首轮代次，后续投递沿用原消息。
    payload = replace(payload, attempt=payload.attempt or 1, file_path=_normalize_file_path(payload.file_path))
    return QueuedTask(DOCUMENT_TASK_TYPE, DOCUMENT_QUEUE, _PAYLOAD.dump_json(payload), DOCUMENT_MAX_RETRY, timeout)


async def enqueue_document_process_task(
    queue: TaskQueue, payload: DocumentProcessPayload, *, timeout: int | None = None,
) -> None:
    """构建并将单篇文献的 ``document:process`` 任务投递至指定队列。"""
    await queue.enqueue(build_document_task(payload, timeout=timeout))


def decode_document_task(task: QueuedTask) -> DocumentProcessPayload:
    """校验任务类型/队列路由并以严格 JSON 模式反序列化 ``DocumentProcessPayload``。"""
    if task.task_type != DOCUMENT_TASK_TYPE or task.queue != DOCUMENT_QUEUE:
        raise SkipDocumentRetry("unexpected document task type or queue")
    try:
        payload = _PAYLOAD.validate_json(task.payload, strict=True)
    except ValidationError:
        raise SkipDocumentRetry("invalid document process payload") from None
    validate_document_payload(payload)
    return payload


async def consume_document_task(service: KnowledgeService, worker: WorkerQueue) -> bool:
    """从 ``default`` 队列领取并处理一条 ``document:process`` 任务；无到期任务时返回 ``False``。"""
    task = await worker.claim_task({DOCUMENT_TASK_TYPE: DOCUMENT_QUEUE})
    if task is None:
        return False
    try:
        try:
            await service.handle(task)
        except Exception as exc:
            if isinstance(exc, SkipDocumentRetry) or task.retry_count >= task.max_retry:
                await worker.settle_task(task, failure=type(exc).__name__)
            else:
                await worker.settle_task(task, next_retry=task.retry_count + 1)
            logger.warning("document:process delivery %d failed (%s)", task.retry_count, type(exc).__name__)
        else:
            await worker.settle_task(task)
    except asyncio.CancelledError:
        async def give_back(delivery: TaskDelivery) -> None:
            async with asyncio.timeout(10):
                await worker.settle_task(delivery, next_retry=delivery.retry_count)
        await wait_image_cleanup(asyncio.create_task(give_back(task)), cancelling=True)
        raise
    return True


def validate_document_payload(payload: DocumentProcessPayload) -> None:
    """校验文档任务载荷中必需的文献 ID、知识库 ID 与合法非负 32 位解析代次。"""
    if not payload.knowledge_id.strip() or not payload.knowledge_base_id.strip():
        raise SkipDocumentRetry("missing knowledge or knowledge base id")
    if not 0 <= payload.attempt < 2**31:
        raise SkipDocumentRetry("invalid document attempt")


def timeout_seconds(key: str, default: int) -> float:
    """解析兼容 Go ``time.ParseDuration`` 语法（如 ``1h30m``、``500ms``）的超时环境变量。"""
    raw = os.getenv(key, "").strip()
    units = {"h": 3600, "m": 60, "s": 1, "ms": 1e-3, "us": 1e-6, "µs": 1e-6, "ns": 1e-9}
    total = 0.0
    pos = 0
    for part in re.finditer(r"(\d+(?:\.\d*)?|\.\d+)(ms|us|µs|ns|h|m|s)", raw):
        if part.start() != pos:
            return default
        pos = part.end()
        total += float(part[1]) * units[part[2]]
    return total if pos == len(raw) and 0 < total <= (2**63 - 1) / 1e9 else default


# ---------------------------------------------------------------------------
# 3. 内部严格载荷校验器
# ---------------------------------------------------------------------------
_PAYLOAD = TypeAdapter(DocumentProcessPayload)
