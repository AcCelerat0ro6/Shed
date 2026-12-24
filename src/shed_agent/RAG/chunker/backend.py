"""可替换的分块执行后端协议与协程级作用域注入器。

上层自适应分块策略（``strategy``）与旧版递归入口（``splitter``）均只依赖
``SplitterBackend`` 声明的两个执行接口，并通过 ``ContextVar`` 在单次调用或并发协程内
共享同一执行后端，既支持生产环境默认走内置三级切分器，也便于单测或宿主局部替换某一策略层。
"""

from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Protocol

from .models import Chunk, SplitterConfig
from .profiler import DocProfile, StrategyTier


# ---------------------------------------------------------------------------
# 分块后端协议与默认实现
# ---------------------------------------------------------------------------


class SplitterBackend(Protocol):
    """分块策略层依赖的最小底层执行协议（所有返回分块偏移量均相对于本次传入的 ``text``）。"""

    def run_tier(
        self, tier: StrategyTier, text: str, cfg: SplitterConfig, profile: DocProfile | None
    ) -> list[Chunk] | None:
        """执行指定策略层切分；返回 ``None`` 表示未产出切片，语义区别于已分配的空列表 ``[]``。"""
        ...

    def split_text(self, text: str, cfg: SplitterConfig) -> list[Chunk] | None:
        """调用底层递归保护切分实现；允许返回 ``None`` 表示无输出。"""
        ...


class WeKnoraSplitterBackend:
    """内置默认分块执行后端，按策略层分发至标题、启发式或递归保护切分器。"""

    def run_tier(self, tier: StrategyTier, text: str, cfg: SplitterConfig, profile: DocProfile | None) -> list[Chunk]:
        """按 ``tier`` 惰性加载并执行对应切分实现（未知层级统一兜底至递归保护切分）。"""
        # 延迟导入各具体切分器，避免包初始化注册期与 strategy/splitter 形成循环依赖。
        if tier == StrategyTier.HEADING:
            from .heading_splitter import split_by_headings

            return split_by_headings(text, cfg, profile)
        if tier == StrategyTier.HEURISTIC:
            from .heuristic_splitter import split_by_heuristics

            return split_by_heuristics(text, cfg, profile)
        # LEGACY 层级及未识别层级均统一委托至底层递归保护切分器。
        return self.split_text(text, cfg)

    def split_text(self, text: str, cfg: SplitterConfig) -> list[Chunk]:
        """执行内置递归保护与跨块表头续接切分实现。"""
        from .splitter import split_text_impl

        return split_text_impl(text, cfg)


# ---------------------------------------------------------------------------
# 作用域后端注入与读取接口
# ---------------------------------------------------------------------------

# 协程/线程局部活跃的分块后端上下文变量，默认绑定内置实现。
_backend: ContextVar[SplitterBackend] = ContextVar("splitter_backend", default=WeKnoraSplitterBackend())


@contextmanager
def use_splitter_backend(backend: SplitterBackend) -> Iterator[None]:
    """在 ``with`` 作用域内临时替换当前执行上下文的分块后端，嵌套与并发调用互不干扰。"""
    token = _backend.set(backend)
    try:
        yield
    finally:
        _backend.reset(token)


def current_splitter_backend() -> SplitterBackend:
    """获取当前上下文中生效的 ``SplitterBackend`` 实例。"""
    return _backend.get()
