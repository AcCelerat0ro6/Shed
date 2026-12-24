"""按业务队列隔离的固定协程池调度器。

本模块将文档解析（``default``）、多模态图表理解（``multimodal``）及后处理队列
（``postprocess`` / ``summary`` / ``question``）的消费者隔离至独立协程槽位，避免慢速
PDF 解析或长尾 VLM 调用饿死其余队列：
1. **配置与并发上限**（``WorkerOptions`` / ``DEFAULT_CONCURRENCY``）：同时校验各队列并发度、
   模型级信号量预算与轮询/停机/巡检周期合法性；
2. **常驻消费与优雅停机**（``RagWorker.run``）：配合 PostgreSQL ``LISTEN`` 唤醒事件缩短空闲
   轮询延迟（通知仅唤醒，任务表仍是唯一投递事实来源）；收到停机事件后在宽限期内等待在途
   消费者完成结算，超时后强制取消触发各消费者归还租约；
3. **测试与单步排空**（``RagWorker.drain_ready``）：轮询各队列直到整轮无新任务被领取，便于
   集成测试与离线批处理脚本确定性排空队列。
"""

from __future__ import annotations

import asyncio
import logging
import math
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import TYPE_CHECKING

from ..indexing.chunk_tasks import IMAGE_QUEUE
from ..indexing.document_tasks import DOCUMENT_QUEUE
from ..post_process.post_process_models import POST_PROCESS, QUESTION, ROUTES, SUMMARY
from .postgres import is_transient, listen, monitor

if TYPE_CHECKING:
    from asyncpg import Pool

logger = logging.getLogger(__name__)

# 单次队列消费回调函数协议：返回 True 表示成功领取并处理了一条任务。
Consumer = Callable[[], Awaitable[bool]]

# 默认各隔离队列的协程并发度映射（只读代理，防止运行期意外篡改）。
DEFAULT_CONCURRENCY = MappingProxyType({
    DOCUMENT_QUEUE: 1, IMAGE_QUEUE: 2, ROUTES[POST_PROCESS]: 1, ROUTES[SUMMARY]: 1, ROUTES[QUESTION]: 1,
})


# ---------------------------------------------------------------------------
# 1. Worker 运行选项与强校验契约
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True, kw_only=True)
class WorkerOptions:
    """后台文献入库 Worker 的并发度、时间间隔与四路模型信号量上限配置。"""

    concurrency: Mapping[str, int] = field(default_factory=lambda: DEFAULT_CONCURRENCY)
    poll_seconds: float = 5
    shutdown_seconds: float = 60
    check_seconds: float = 300
    embedding_limit: int = 4
    caption_limit: int = 2
    ocr_limit: int = 2
    chat_limit: int = 3

    def __post_init__(self) -> None:
        if not self.concurrency or set(self.concurrency) - DEFAULT_CONCURRENCY.keys():
            raise ValueError("select at least one known queue")
        limits = (*self.concurrency.values(), self.embedding_limit, self.caption_limit, self.ocr_limit, self.chat_limit)
        if any(type(n) is not int or n < 1 for n in limits):
            raise ValueError("concurrency and model limits must be positive integers")
        if any(not math.isfinite(n) or n <= 0 for n in (self.poll_seconds, self.shutdown_seconds, self.check_seconds)):
            raise ValueError("worker intervals must be finite and positive")
        object.__setattr__(self, "concurrency", MappingProxyType(dict(self.concurrency)))


# ---------------------------------------------------------------------------
# 2. 固定协程池常驻调度器
# ---------------------------------------------------------------------------
class RagWorker:
    """按队列隔离的异步协程池调度器，结合数据库唤醒、指数退避与优雅停机保护。"""

    def __init__(
        self, consumers: Mapping[str, Consumer], *, options: WorkerOptions, database: Pool | None = None,
    ) -> None:
        if consumers.keys() != options.concurrency.keys():
            raise ValueError("consumer queues must match configured queues")
        self.consumers = dict(consumers)
        self.options = options
        self.database = database

    async def run(self, stop: asyncio.Event) -> None:
        """启动全部队列消费协程、可选 PG 监听器与巡检协程，直到收到 ``stop`` 信号后优雅退出。"""
        if stop.is_set():
            return
        events = {name: [asyncio.Event() for _ in range(n)] for name, n in self.options.concurrency.items()}

        def wake(queue: str | None = None) -> None:
            for name, slots in events.items():
                if queue is None or name == queue:
                    for event in slots:
                        event.set()

        async with asyncio.TaskGroup() as group:
            helpers = []
            if self.database is not None:
                helpers.append(group.create_task(listen(self.database, wake), name="rag:listen"))
                helpers.append(group.create_task(monitor(self.database, self.options.check_seconds), name="rag:monitor"))
            workers = [
                group.create_task(self._consume(name, event, stop), name=f"rag:{name}:{i}")
                for name, slots in events.items() for i, event in enumerate(slots)
            ]
            await stop.wait()
            wake()
            for task in helpers:
                task.cancel()
            _, pending = await asyncio.wait(workers, timeout=self.options.shutdown_seconds)
            if pending:
                logger.warning("Cancelling %d consumers after shutdown grace period", len(pending))
                for task in pending:
                    task.cancel()

    async def drain_ready(self, stop: asyncio.Event | None = None) -> dict[str, int]:
        """轮询各注册队列直到整轮均无就绪任务可领，返回各队列累计领取次数（含重试与失败）。"""
        counts = dict.fromkeys(self.consumers, 0)
        while True:
            progress = False
            for name, consume in self.consumers.items():
                if stop is not None and stop.is_set():
                    return counts
                if await consume():
                    counts[name] += 1
                    progress = True
            if not progress:
                return counts
            await asyncio.sleep(0)

    async def _consume(self, name: str, wake: asyncio.Event, stop: asyncio.Event) -> None:
        """单个消费者协程主循环：瞬态数据库/网络异常指数退避（1s..30s），空闲时等待唤醒或轮询超时。"""
        consume = self.consumers[name]
        backoff = 1
        while not stop.is_set():
            # 在查询前清零。查询期间提交的通知必须留给下一次等待。
            wake.clear()
            try:
                claimed = await consume()
            except Exception as exc:
                if not is_transient(exc):
                    raise
                logger.warning("Queue %s temporarily unavailable (%s), retry in %ss", name, type(exc).__name__, backoff)
                try:
                    await asyncio.wait_for(stop.wait(), backoff)
                except TimeoutError:
                    pass
                backoff = min(30, backoff * 2)
                continue
            backoff = 1
            if claimed:
                await asyncio.sleep(0)
            elif not stop.is_set():
                try:
                    await asyncio.wait_for(wake.wait(), self.options.poll_seconds)
                except TimeoutError:
                    pass
