"""多存储并发扇出召回、组合检索引擎与跨引擎分数归一化。

本模块负责将按存储实例分好组的 ``StoreGroup`` 并发派发至底层检索引擎执行只读召回，
核心工程保障包括：
- 并发度控制与单组超时：多存储场景下最多并发 ``STORE_FANOUT_LIMIT``（4）组，
  每组从实际获得执行名额起独立计时（环境变量 ``MULTI_STORE_RETRIEVE_TIMEOUT_SEC``，默认 30s）；
- 精确取消传播（``_RecallCancellation``）：复刻 Go ``context.Done()`` 语义，任一存储组失败
  或父任务取消时广播中断所有活跃分支，同时等待各分支完成清理并返回已取得的结果；
- 部分失败容错与跨引擎对齐：单组内多路并发时保留先完成的通道结果并记录告警；
  结果来自多种异构引擎时统一将向量相似度归一化至 ``[0, 1]``。
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
import re
from collections.abc import AsyncIterator, Callable, Mapping, Sequence
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass

from .knowledgebase_search_image import group_params, observed_pool, refill_and_filter
from .retrieval_trace import RetrieveTracer
from .retriever import RetrieveEngine, RetrieveParams, RetrieveResult, RetrieverEngineType, RetrieverType

logger = logging.getLogger(__name__)

# 多向量存储并发扇出的最大工作协程数。
STORE_FANOUT_LIMIT = 4
# 多存储扇出时单个存储组的默认超时时间（秒），可通过环境变量 MULTI_STORE_RETRIEVE_TIMEOUT_SEC 覆盖。
DEFAULT_STORE_TIMEOUT = 30

# 已知具备标准分数语义的引擎类型白名单；跨引擎归一化遇到未知引擎时将输出告警并按 [0, 1] 截断兜底。
_KNOWN_SCORE_ENGINES = frozenset({
    "elasticsearch", "elasticfaiss", "milvus", "postgres", "qdrant", "weaviate",
    "sqlite", "infinity", "tencent_vectordb", "doris",
})

# 跨引擎向量分数归一化回调函数类型签名。
ScoreNormalizer = Callable[[float, RetrieverType, RetrieverEngineType], float]


# ---------------------------------------------------------------------------
# 向量存储故障领域异常
# ---------------------------------------------------------------------------


class VectorStoreUnavailableError(RuntimeError):
    """绑定的向量存储当前不可达、超时或召回失败时抛出（错误码 2201）。"""

    code = 2201


class VectorStoreBindingInvalidError(RuntimeError):
    """知识库绑定的向量存储凭据无效或权限被拒时抛出（错误码 2200）。"""

    code = 2200


# ---------------------------------------------------------------------------
# 核心组合引擎、存储分组与公开召回入口
# ---------------------------------------------------------------------------


class CompositeRetrieveEngine:
    """多通道组合检索引擎：为每个已注册通道绑定对应底层引擎并并发执行全部请求。

    同一底层引擎实例（如 Elasticsearch）可同时承担 ``VECTOR`` 与 ``KEYWORDS`` 多条通道。
    """

    def __init__(self, routes: Mapping[RetrieverType, RetrieveEngine]) -> None:
        self._routes = dict(routes)
        for channel, engine in self._routes.items():
            if channel not in engine.support():
                raise ValueError(f"retrieval engine does not support retriever type: {channel}")

    @classmethod
    def from_engine(cls, engine: RetrieveEngine) -> CompositeRetrieveEngine:
        """基于单一底层引擎声明的全部支持通道构建组合引擎。"""
        return cls(dict.fromkeys(engine.support(), engine))

    def supports(self, channel: RetrieverType) -> bool:
        """判断当前组合引擎是否路由了指定检索通道。"""
        return channel in self._routes

    async def retrieve(
        self, params: Sequence[RetrieveParams], *, deadline: float | None = None,
    ) -> tuple[list[RetrieveResult], Exception | asyncio.CancelledError | None]:
        """并发执行所有通道的 ``RetrieveParams`` 请求，按完成顺序收集结果并汇总首个异常。

        单个通道超时或报错不会丢弃同组已先返回的其余通道结果集；若存在通道级 ``batch.error``
        且无整体异常，则聚合为 ``ExceptionGroup`` 返回给调用方。
        """
        results: list[RetrieveResult] = []
        failures: list[Exception | asyncio.CancelledError] = []
        partial_errors: list[Exception] = []
        scope = _store_cancellation.get() or _RecallCancellation()

        async def run_leg(request: RetrieveParams) -> None:
            try:
                engine = self._routes.get(request.retriever_type)
                if engine is None:
                    raise ValueError(f"retriever type {request.retriever_type} not found")
                # 同组所有通道共享同一个绝对截止时间；某一路超时不丢弃同组先到的结果集。
                async with scope.leg(deadline):
                    batch = await engine.retrieve(request)
                # 两条 extend 之间没有 await 切换点，保证结果收集顺序与完成顺序严格一致且无交错。
                partial_errors.extend(row.error for row in batch if row.error is not None)
                results.extend(batch)
            except (asyncio.CancelledError, Exception) as error:
                failures.append(error)

        tasks = [asyncio.create_task(run_leg(p)) for p in params]
        await _join_retrieval(tasks, scope, parent_deadline=deadline)
        if failures:
            return results, failures[0]
        if partial_errors:
            return results, ExceptionGroup("retrieve returned partial results", partial_errors)
        return results, None


@dataclass(frozen=True, slots=True)
class StoreGroup:
    """绑定到同一向量存储实例的一组知识库及其待执行召回上下文。"""

    store_id: str
    kb_ids: tuple[str, ...]
    engine: CompositeRetrieveEngine
    base_params: tuple[RetrieveParams, ...]
    top_k: int
    image_kb_ids: frozenset[str] = frozenset()
    vector_threshold: float = 0.0
    tracer: RetrieveTracer | None = None


def normalize_score(score: float, channel: RetrieverType, engine: RetrieverEngineType) -> float:
    """默认跨引擎分数归一化器：将向量通道得分截断至 ``[0.0, 1.0]``（NaN 归零），非向量通道保持原值。"""
    if channel != RetrieverType.VECTOR:
        return score
    return 0.0 if math.isnan(score) else min(1.0, max(0.0, score))


async def retrieve_from_stores(
    groups: Sequence[StoreGroup], normalizer: ScoreNormalizer = normalize_score, *, deadline: float | None = None,
) -> list[RetrieveResult]:
    """跨多个存储分组并发执行召回并在异构引擎并存时执行向量分数归一化。

    单组优化：当仅存在一个 ``StoreGroup`` 时直接透传至 ``retrieve_group``，
    不额外叠加多组超时也不二次包装底层异常。

    Args:
        groups: 按存储分桶后的 ``StoreGroup`` 序列。
        normalizer: 异构引擎并存时使用的分数归一化器。
        deadline: 事件循环时钟下的全局绝对截止时间。

    Returns:
        汇聚全部存储分组与检索通道的 ``RetrieveResult`` 列表。

    Raises:
        VectorStoreUnavailableError: 多存储扇出中任一存储组失败且非父任务主动取消。
        asyncio.CancelledError: 父任务在扇出期间主动取消。
    """
    if not groups:
        return []
    if len(groups) == 1:
        # 单组直通路径：不施加多组专用超时，原样透传底层异常。
        return await retrieve_group(groups[0], deadline=deadline)

    timeout = _store_timeout()
    loop = asyncio.get_running_loop()
    scope = _RecallCancellation()
    queue = iter(groups)
    results: list[RetrieveResult] = []
    first_failure: Exception | asyncio.CancelledError | None = None

    async def worker() -> None:
        nonlocal first_failure
        for group in queue:
            try:
                # 从真正获得并发执行名额开始计算单组超时，队列等待时间不挤占本组配额。
                group_deadline = loop.time() + timeout
                if deadline is not None:
                    group_deadline = min(group_deadline, deadline)
                batch = await retrieve_group(group, deadline=group_deadline)
            except (Exception, asyncio.CancelledError) as error:
                logger.warning(
                    "multi-store retrieve failed: %s (kb_count=%d store_kind=%s)",
                    error, len(group.kb_ids), "bound" if group.store_id else "env",
                )
                if first_failure is None:
                    first_failure = error
                    scope.cancel(asyncio.CancelledError())
            else:
                results.extend(batch)

    token = _store_cancellation.set(scope)
    try:
        tasks = [asyncio.create_task(worker()) for _ in range(min(len(groups), STORE_FANOUT_LIMIT))]
        parent_cancel = await _join_retrieval(tasks, scope, parent_deadline=deadline)
    finally:
        _store_cancellation.reset(token)
    if first_failure is not None:
        if parent_cancel is not None:
            raise parent_cancel
        raise VectorStoreUnavailableError("vector retrieval failed for one or more bound stores") from first_failure

    engine_types = {batch.retriever_engine_type for batch in results}
    if len(engine_types) > 1:
        for batch in results:
            for hit in batch.results:
                hit.score = normalizer(hit.score, batch.retriever_type, batch.retriever_engine_type)
        for engine_type in engine_types.difference(_KNOWN_SCORE_ENGINES):
            logger.warning("score normalizer: unknown engine type %s, applying clamp01 fallback",
                           sanitize_for_log(str(engine_type)))
    return results


async def retrieve_group(group: StoreGroup, *, deadline: float | None = None) -> list[RetrieveResult]:
    """对单个 ``StoreGroup`` 执行首轮召回、部分失败容错、图像池补抽与过滤。

    每次调用均基于 ``group.top_k`` 派生新参数副本，支持 FAQ 迭代加深等场景重复复用同一存储组。
    """
    params = group_params(group)
    results, error = await observed_pool(group, params, "initial", deadline)
    if error is not None:
        if not results:
            raise error
        # 按返回的结果集数量判定部分成功：一次成功的零命中同样是一个有效结果集，并保留各结果集上的 error。
        logger.warning(
            "retrieve returned partial results: %s (kb_count=%d store_kind=%s result_sets=%d)",
            error, len(group.kb_ids), "bound" if group.store_id else "env", len(results), exc_info=error,
        )
    return await refill_and_filter(group, params, results, deadline)


def sanitize_for_log(value: str) -> str:
    """清除日志字符串中的换行、制表与不可见控制字符，防止日志注入破坏结构化输出。"""
    return "".join(" " if c in "\r\n\t" else c for c in value if c in "\r\n\t" or ord(c) >= 32)


# ---------------------------------------------------------------------------
# 内部并发取消作用域与超时配置辅助函数
# ---------------------------------------------------------------------------


class _RecallCancellation:
    """类 Go ``context.Done()`` 广播取消作用域。

    支持一次取消同步通知所有在途与后续进入的召回分支，并允许外层独立等待各分支完成清理。
    """

    def __init__(self) -> None:
        self._legs: dict[asyncio.Task, asyncio.Timeout] = {}
        self._reason: asyncio.CancelledError | None = None

    @asynccontextmanager
    async def leg(self, deadline: float | None) -> AsyncIterator[None]:
        task = asyncio.current_task()
        assert task is not None
        async with asyncio.timeout_at(deadline) as timer:
            self._legs[task] = timer
            try:
                if self._reason is not None:
                    self._notify(task, timer, self._reason)
                yield
            finally:
                del self._legs[task]

    @staticmethod
    def _notify(task: asyncio.Task, timer: asyncio.Timeout, reason: asyncio.CancelledError) -> None:
        # 子 context 只触发一次终止：超时与主动取消互不打断对方已启动的清理流程。
        if timer.expired():
            return
        timer.reschedule(None)
        # 刚获得并发名额的分支可能接收到已取消作用域；通过 call_soon 延迟至首次挂起点触发取消，
        # 使其既可快速响应中断，也能收集同步完成的结果并正常执行 finally 清理。
        msg = reason.args[0] if reason.args else None
        asyncio.get_running_loop().call_soon(task.cancel, msg)

    def cancel(self, reason: asyncio.CancelledError) -> None:
        if self._reason is None:
            self._reason = reason
            for task, timer in self._legs.items():
                self._notify(task, timer, reason)


# 在多存储并发扇出期间传递共享的取消作用域给内层 CompositeRetrieveEngine。
_store_cancellation: ContextVar[_RecallCancellation | None] = ContextVar("store_cancellation", default=None)


async def _join_retrieval(
    tasks: Sequence[asyncio.Task[None]], scope: _RecallCancellation, *, parent_deadline: float | None,
) -> asyncio.CancelledError | None:
    """等待所有子召回任务结束；若等待期间父任务被取消，则转发取消信号并仍等待子任务清理完成。"""
    owner = asyncio.current_task()
    assert owner is not None
    loop = asyncio.get_running_loop()
    initial_requests = owner.cancelling()
    cancellation = None
    pending = set(tasks)
    while pending:
        try:
            # 当等待者被取消时，不丢弃正在清理中的子任务，以确保已获得的结果与资源释放完整回收。
            _, pending = await asyncio.wait(pending)
        except asyncio.CancelledError as error:
            # 若父截止时间已先到达，则交由各分支自身的截止计时器收敛为 TimeoutError，
            # 防止随后到达的主动取消将超时错误改写为 CancelledError。
            if cancellation is None and (parent_deadline is None or loop.time() < parent_deadline):
                cancellation = error
                scope.cancel(error)
            # 本等待点已接管取消信号；恢复进入前的取消计数，避免破坏外层 timeout 上下文状态。
            while owner.cancelling() > initial_requests:
                owner.uncancel()
    for task in tasks:
        task.result()
    return cancellation


def _store_timeout() -> int:
    """读取环境变量 ``MULTI_STORE_RETRIEVE_TIMEOUT_SEC``，非法或越界时回退至 ``DEFAULT_STORE_TIMEOUT``。"""
    raw = os.getenv("MULTI_STORE_RETRIEVE_TIMEOUT_SEC", "")
    if not re.fullmatch(r"[+]?[0-9]+", raw):
        return DEFAULT_STORE_TIMEOUT
    try:
        seconds = int(raw)
    except ValueError:
        return DEFAULT_STORE_TIMEOUT
    return seconds if 0 < seconds <= 2**63 - 1 else DEFAULT_STORE_TIMEOUT
