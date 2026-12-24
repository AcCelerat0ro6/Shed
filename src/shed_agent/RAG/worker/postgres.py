"""PostgreSQL 异步唤醒监听通道、表结构自检与只读队列健康巡检模块。

本模块为后台 ``RagWorker`` 提供与 PostgreSQL 强耦合的运维与低延迟调度支撑，严守两大原则：
- **任务表是唯一投递依据**：``LISTEN/NOTIFY`` 仅作为可选加速路径缩短空闲轮询延迟，连接断开
  或代理不支持时自动退避重连并由轮询保底，重连成功后广播唤醒补扫防止丢通知；
- **巡检严格只读且脱敏**：``read_status`` 与 ``monitor`` 仅输出聚合计数，绝不自动重置业务状态、
  重放可能产生模型计费的任务，也不向日志泄露任务载荷、凭据或正文。
"""

from __future__ import annotations

import asyncio
import errno
import logging
import socket
from collections.abc import Callable
from contextlib import suppress
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from asyncpg import Pool

logger = logging.getLogger(__name__)

# PostgreSQL NOTIFY 触发器使用的固定频道名（定义于 chunk_schema.sql）。
CHANNEL = "shed_rag_tasks"


# ---------------------------------------------------------------------------
# 1. 公开唤醒监听、Schema 启动自检与只读状态观测入口
# ---------------------------------------------------------------------------
async def listen(database: Pool, wake: Callable[[str | None], None]) -> None:
    """独占一条会话连接监听 ``CHANNEL``，收到队列通知立即唤醒对应协程池。

    若连接池最大连接数不足 2，自动降级为纯轮询避免占满全部连接；断连后按 1s..30s 指数退避
    重连，并在重新注册 ``LISTEN`` 成功后调用 ``wake(None)`` 补扫断连期间已提交的新任务。
    """
    if database.get_max_size() < 2:
        logger.warning("Single-connection pool, using polling only")
        return

    def notified(_conn: object, _pid: int, _channel: str, queue: str) -> None:
        wake(queue)

    delay = 1
    while True:
        disconnected = asyncio.Event()

        def terminated(_conn: object) -> None:
            disconnected.set()

        try:
            # asyncpg 将获取连接的超时复用于归还连接时的 reset。
            async with database.acquire(timeout=_LISTENER_TIMEOUT) as conn:
                conn.add_termination_listener(terminated)
                listening = False
                try:
                    async with asyncio.timeout(_LISTENER_TIMEOUT):
                        await conn.add_listener(CHANNEL, notified)
                    listening = True
                    wake(None)
                    delay = 1
                    await disconnected.wait()
                    logger.warning("PostgreSQL listener disconnected, polling continues")
                finally:
                    try:
                        if not conn.is_closed():
                            conn.remove_termination_listener(terminated)
                            if listening:
                                async with asyncio.timeout(_LISTENER_TIMEOUT):
                                    await conn.remove_listener(CHANNEL, notified)
                            else:
                                # 注册被中断时，服务端可能已经执行了 LISTEN。
                                conn.terminate()
                    except (Exception, asyncio.CancelledError) as exc:
                        with suppress(Exception):
                            conn.terminate()
                        if isinstance(exc, asyncio.CancelledError):
                            raise
                        logger.warning("LISTEN cleanup failed (%s), discarded connection", type(exc).__name__)
        except Exception as exc:
            # __aexit__ 的 reset 异常可能替换正在传播的 CancelledError。
            task = asyncio.current_task()
            if task is not None and task.cancelling():
                raise asyncio.CancelledError from None
            # LISTEN 是可选加速路径。代理不支持或失联时仍可走正常领取路径。
            logger.warning("LISTEN unavailable (%s), polling continues", type(exc).__name__)
        await asyncio.sleep(delay)
        delay = min(delay * 2, 30)


async def check_schema(database: Pool) -> bool:
    """校验 Worker 消费所依赖的核心表列是否存在，并检查 ``shed_rag_task_ready`` 通知触发器状态。

    返回 ``True`` 表示触发器已启用；旧库缺少触发器时记录告警返回 ``False``（Worker 仍可通过轮询工作）。
    """
    await database.execute("""
        SELECT t.id, t.queue, t.task_type, t.payload, t.max_retry, t.timeout_seconds,
               t.retry_count, t.lease_id, t.available_at, t.dedup_key, t.failure, t.created_at,
               k.parse_attempt, k.document_dispatched_attempt, k.pending_subtasks_count,
               b.config, b.deleted_at, p.completed_images, s.attempt, s.slot
          FROM rag_tasks t, knowledges k, rag_knowledge_bases b,
               rag_multimodal_pending p, rag_post_process_slots s
         LIMIT 0
    """)
    enabled = await database.fetchval("""
        SELECT EXISTS (SELECT 1 FROM pg_trigger WHERE tgrelid='rag_tasks'::regclass
                       AND tgname='shed_rag_task_ready' AND tgenabled IN ('O','A'))
    """)
    if not enabled:
        logger.warning("Missing notification trigger, apply chunk_schema.sql to enable wake-ups")
    return enabled


async def read_status(database: Pool) -> dict[str, Any]:
    """只读查询各队列聚合指标（就绪/延迟/租用/过期/失败/重试与最老积压秒数）及疑似停滞文献数。"""
    rows = await database.fetch("""
        SELECT queue,
               count(*) FILTER (WHERE failure IS NULL AND lease_id IS NULL AND available_at<=now()) AS ready,
               count(*) FILTER (WHERE failure IS NULL AND lease_id IS NULL AND available_at>now()) AS delayed,
               count(*) FILTER (WHERE failure IS NULL AND lease_id IS NOT NULL AND available_at>now()) AS leased,
               count(*) FILTER (WHERE failure IS NULL AND lease_id IS NOT NULL AND available_at<=now()) AS expired,
               count(*) FILTER (WHERE failure IS NOT NULL) AS failed,
               count(*) FILTER (WHERE failure IS NULL AND retry_count>0) AS retried,
               EXTRACT(epoch FROM now() - min(available_at) FILTER (
                   WHERE failure IS NULL AND available_at<=now()))::bigint AS oldest_due_seconds
          FROM rag_tasks GROUP BY queue ORDER BY queue
    """)
    stalled = await database.fetchval("""
        SELECT count(*) FROM knowledges k
         WHERE k.deleted_at IS NULL AND k.parse_status IN ('pending', 'processing', 'finalizing')
           AND k.updated_at < now() - interval '2 hours'
           AND NOT EXISTS (
               SELECT 1 FROM rag_tasks t WHERE t.failure IS NULL AND t.payload->>'knowledge_id'=k.id
                 AND (coalesce(t.payload->>'attempt','0') IN ('0', k.parse_attempt::text)
                      OR (k.parse_status='pending' AND t.task_type='document:process'
                          AND t.payload->>'attempt'=(k.parse_attempt+1)::text))
           )
    """)
    return {"queues": [dict(row) for row in rows], "possibly_stalled_documents": stalled}


async def monitor(database: Pool, seconds: float) -> None:
    """周期性读取队列状态并输出健康日志（存在失败、过期租约或停滞文献时升级为 WARNING）。"""
    while True:
        await asyncio.sleep(seconds)
        try:
            status = await read_status(database)
        except Exception as exc:
            if not is_transient(exc):
                raise
            logger.warning("Queue inspection failed (%s)", type(exc).__name__)
            continue
        alert = status["possibly_stalled_documents"] or any(
            row["failed"] or row["expired"] for row in status["queues"]
        )
        logger.log(logging.WARNING if alert else logging.INFO, "RAG queues %s", status)


def is_transient(exc: Exception) -> bool:
    """判定异常是否属于瞬态网络/数据库故障（允许 Worker 退避重试，编程错误与连接池关闭则直接上抛）。"""
    if isinstance(exc, (ConnectionError, TimeoutError, socket.gaierror)):
        return True
    if isinstance(exc, OSError):
        return exc.errno in _NETWORK_ERRORS or getattr(exc, "winerror", None) in _NETWORK_ERRORS
    state = getattr(exc, "sqlstate", "") or ""
    if state.startswith("08") or state in {"40001", "40P01", "53200", "53300", "57014", "57P01", "57P02", "57P03"}:
        return True
    # asyncpg 是可选依赖。连接池已关闭、并发使用同一连接等编程错误必须上抛。
    if type(exc).__module__.startswith("asyncpg."):
        from asyncpg import InterfaceError

        return isinstance(exc, InterfaceError) and any(
            text in str(exc).lower() for text in ("connection is closed", "connection was closed", "connection has been closed")
        )
    return False


# ---------------------------------------------------------------------------
# 2. 内部监听器超时与跨平台（POSIX + Winsock）瞬态网络错误码表
# ---------------------------------------------------------------------------
_LISTENER_TIMEOUT = 10
_NETWORK_ERRORS = {
    errno.ENETDOWN, errno.ENETUNREACH, errno.ENETRESET, errno.EHOSTUNREACH, errno.ENOTCONN,
    getattr(errno, "EHOSTDOWN", 10064),
    # Winsock 会将同一错误暴露为 winerror 或 errno。
    10050, 10051, 10052, 10053, 10054, 10057, 10060, 10061, 10064, 10065,
}
