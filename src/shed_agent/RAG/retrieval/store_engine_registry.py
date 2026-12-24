"""单事件循环内共享的检索引擎注册表与懒加载重建管理器。

本模块负责管理“默认环境引擎路由”与“按向量存储实例 ID 绑定的外部引擎缓存”，
可直接作为 ``StoreEngineResolver`` 传入 ``HybridSearchRecall``：
- 并发去重（Singleflight）：同一未缓存 ``store_id`` 的并发重建请求共享同一个后台构建任务，
  并使用 ``asyncio.shield`` 避免单个等待者取消中断其余调用方；
- 超时与冷却熔断：单次构建受 ``ENGINE_BUILD_TIMEOUT`` 约束，构建失败后进入
  ``REBUILD_COOLDOWN`` 冷却期，防止不可用存储引发连接风暴；
- 代际防竞态（Generation Guard）：注册或注销存储时递增版本号，防止陈旧后台构建覆盖新绑定。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import Generic, TypeVar

from .knowledgebase_search_fanout import CompositeRetrieveEngine, VectorStoreUnavailableError
from .retriever import RetrieveEngine, RetrieverEngineParams, RetrieverEngineType, RetrieverType

logger = logging.getLogger(__name__)

Store = TypeVar("Store")

# 单次按需加载存储配置并构建底层检索引擎的总超时预算（秒）。
ENGINE_BUILD_TIMEOUT = 10
# 引擎构建失败后的快速失败冷却窗口（秒），避免高频重复探测故障节点。
REBUILD_COOLDOWN = 30


# ---------------------------------------------------------------------------
# 核心检索引擎注册表
# ---------------------------------------------------------------------------


class StoreEngineRegistry(Generic[Store]):
    """应用级检索引擎注册与解析器（单事件循环内共享，服务于整个应用生命周期）。

    路由规则：
        - 未绑定独立存储的文献库（``store_id`` 为空）：按 ``effective_engines`` 顺序
          将各检索通道映射到已通过 ``register`` 注册的默认引擎；
        - 绑定了独立向量存储的文献库（``store_id`` 非空）：优先命中本地缓存，未命中时
          通过宿主注入的 ``load_store`` 与 ``build_engine`` 回调按需构建，并返回其全部能力。
    """

    def __init__(
        self, effective_engines: Sequence[RetrieverEngineParams], *,
        load_store: Callable[[str], Awaitable[Store | None]] | None = None,
        build_engine: Callable[[Store], Awaitable[RetrieveEngine]] | None = None,
    ) -> None:
        self._effective = tuple(effective_engines)
        self._load_store = load_store
        self._build_engine = build_engine
        self._by_type: dict[RetrieverEngineType, RetrieveEngine] = {}
        self._by_store: dict[str, RetrieveEngine] = {}
        self._inflight: dict[str, asyncio.Task[RetrieveEngine]] = {}
        self._generation: dict[str, int] = {}
        self._failed_until: dict[str, float] = {}

    async def __call__(self, store_id: str | None) -> CompositeRetrieveEngine:
        """按可选的 ``store_id`` 解析对应的组合检索引擎实例。

        Args:
            store_id: 文献库绑定的向量存储 ID；为空或 ``None`` 时使用默认引擎路由表。

        Returns:
            封装好各通道映射关系的 ``CompositeRetrieveEngine``。

        Raises:
            LookupError: 默认路由引用的后端引擎类型尚未注册。
            ValueError: 已注册的默认引擎不支持配置中声明的检索通道。
            FileNotFoundError: 指定的绑定存储不存在或未配置动态加载回调。
            VectorStoreUnavailableError: 绑定存储处于失败冷却期、加载/构建超时或发生代际冲突。
        """
        if not store_id:
            routes: dict[RetrieverType, RetrieveEngine] = {}
            for entry in self._effective:
                engine = self._by_type.get(entry.retriever_engine_type)
                if engine is None:
                    raise LookupError(f"repository of type {entry.retriever_engine_type} not found")
                if entry.retriever_type not in engine.support():
                    raise ValueError(f"{entry.retriever_engine_type} does not support {entry.retriever_type}")
                routes.setdefault(entry.retriever_type, engine)
            return CompositeRetrieveEngine(routes)
        return CompositeRetrieveEngine.from_engine(await self._get_or_load(store_id))

    def register(self, engine_type: RetrieverEngineType, engine: RetrieveEngine) -> None:
        """注册一种默认后端类型的检索引擎；同一类型重复注册会抛出 ``ValueError``。"""
        if engine_type in self._by_type:
            raise ValueError(f"repository type {engine_type} already registered")
        self._by_type[engine_type] = engine

    def register_store(self, store_id: str, engine: RetrieveEngine) -> None:
        """显式注册或热替换指定绑定存储 ID 的引擎实例，并递增其代际号以作废在途重建。"""
        self._by_store[store_id] = engine
        self._generation[store_id] = self._generation.get(store_id, 0) + 1

    def unregister_store(self, store_id: str) -> None:
        """移除指定绑定存储的引擎缓存与冷却记录，并递增代际号防止并发重建回写。"""
        self._by_store.pop(store_id, None)
        self._generation[store_id] = self._generation.get(store_id, 0) + 1
        self._failed_until.pop(store_id, None)

    # -----------------------------------------------------------------------
    # 内部按需加载、Singleflight 去重与冷却控制
    # -----------------------------------------------------------------------

    async def _get_or_load(self, store_id: str) -> RetrieveEngine:
        """优先读取缓存，未命中时检查冷却窗口并复用或创建单飞后台构建任务。"""
        cached = self._by_store.get(store_id)
        if cached is not None:
            return cached
        if self._load_store is None or self._build_engine is None:
            raise FileNotFoundError("vector store not available")
        loop = asyncio.get_running_loop()
        if self._failed_until.get(store_id, 0) > loop.time():
            raise VectorStoreUnavailableError("vector store is currently unavailable")
        task = self._inflight.get(store_id)
        if task is None:
            task = loop.create_task(self._rebuild(store_id, self._generation.get(store_id, 0),
                                                  self._load_store, self._build_engine))
            self._inflight[store_id] = task
            # 绑定完成回调以消费后台任务可能抛出的异常，防止所有等待者取消后触发未检索异常告警。
            task.add_done_callback(self._observe_build)
        return await asyncio.shield(task)

    async def _rebuild(
        self, store_id: str, generation: int, load: Callable[[str], Awaitable[Store | None]],
        build: Callable[[Store], Awaitable[RetrieveEngine]],
    ) -> RetrieveEngine:
        """在统一超时预算内加载存储配置并构建引擎，校验代际一致后写入缓存。"""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + ENGINE_BUILD_TIMEOUT
        try:
            cached = self._by_store.get(store_id)
            if cached is not None:
                return cached
            try:
                async with asyncio.timeout_at(deadline):
                    store = await load(store_id)
            except Exception:
                logger.exception("failed to read bound store %r", store_id)
                raise VectorStoreUnavailableError("vector store is currently unavailable") from None
            if store is None:
                raise FileNotFoundError("vector store not available")
            try:
                async with asyncio.timeout_at(deadline):
                    engine = await build(store)
                if engine is None:
                    raise ValueError("engine factory returned no engine")
            except Exception:
                self._failed_until[store_id] = loop.time() + REBUILD_COOLDOWN
                logger.exception("failed to rebuild bound store %r", store_id)
                raise VectorStoreUnavailableError("vector store is currently unavailable") from None
            if self._generation.get(store_id, 0) != generation:
                raise VectorStoreUnavailableError("vector store is currently unavailable")
            self._by_store[store_id] = engine
            self._failed_until.pop(store_id, None)
            return engine
        finally:
            self._inflight.pop(store_id, None)

    @staticmethod
    def _observe_build(task: asyncio.Task[RetrieveEngine]) -> None:
        """静默消费已结束后台任务的异常，避免事件循环记录 Task exception was never retrieved。"""
        if not task.cancelled():
            task.exception()
