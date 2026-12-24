"""文献检索的宿主资源和会话装配。RAG 模块不依赖 Agent。"""

from __future__ import annotations

import asyncio
import json
import math
import os
from collections.abc import Callable, Iterator
from contextlib import AbstractAsyncContextManager, AsyncExitStack, contextmanager
from pathlib import Path
from typing import TYPE_CHECKING

import httpx

from .paths import AgentPaths
from .RAG.container import RagContainer, open_rag_container
from .RAG.retrieval.elasticsearch_repository import IndexNotReadyError
from .RAG.retrieval.postgres_search_result_repository import PostgresSearchResultRepository
from .RAG.retrieval.retrieval_trace import LogTracer, RetrieveTracer
from .RAG.settings import RagSettings

if TYPE_CHECKING:
    from .citations import CitationRegistry
    from .tools.search_papers import SearchPapersConfig, SearchPapersRuntime


def build_search_papers_runtime(
    container: RagContainer,
    *,
    config: SearchPapersConfig,
    citation_registry: CitationRegistry | None = None,
    tracer: RetrieveTracer | None = None,
) -> SearchPapersRuntime:
    """借用已打开的容器。每个会话独立创建事件管线，三个回查入口共享同一个仓储。"""
    from .tools.search_papers import SearchPapersRuntime

    records = PostgresSearchResultRepository(container.database)
    trace = tracer if tracer is not None else LogTracer()
    search = container.create_document_search(results=records, tracer=trace)
    return SearchPapersRuntime(
        search_service=search,
        knowledge_repo=records,
        chunk_repo=records,
        config=config,
        citation_registry=citation_registry,
        tracer=trace,
    )


class ResearchError(RuntimeError):
    """可直接展示给工具调用者的错误，不携带驱动响应或连接信息。"""

    def __init__(self, code: str, message: str, *, retryable: bool = False):
        super().__init__(message)
        self.code = code
        self.retryable = retryable

    @classmethod
    def from_exception(cls, error: Exception) -> ResearchError:
        if isinstance(error, cls):
            return error
        status = error.response.status_code if isinstance(error, httpx.HTTPStatusError) else None
        sqlstate = getattr(error, "sqlstate", None)
        if isinstance(error, IndexNotReadyError) or status == 404 or sqlstate in {"42P01", "42703"}:
            return cls("index_not_ready", "Check the ES index mapping and PostgreSQL schema before searching.")
        if isinstance(error, ImportError) or (
            isinstance(error, RuntimeError) and isinstance(error.__cause__, ModuleNotFoundError)
        ):
            return cls("configuration_error", "Install the retrieval dependencies with uv sync --extra rag.")
        if (isinstance(error, (ValueError, LookupError, PermissionError))
                or status in {400, 401, 403} or sqlstate in {"28P01", "28000", "42501", "3D000"}):
            return cls("configuration_error", "Check the research database, index permissions and model settings.")
        return cls("backend_unavailable", "Paper retrieval is unavailable. Check PostgreSQL and ES, then retry.",
                   retryable=True)


def _trusted(workspace: Path, paths: AgentPaths, policy: str) -> bool:
    """遵循 trust_set 的绝对路径格式，最近的目录优先。"""
    if policy == "never":
        return False
    try:
        data = json.loads((paths.home / "trust.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        data = {}
    except (OSError, ValueError):
        return False
    if not isinstance(data, dict):
        return False
    for directory in (workspace, *workspace.parents):
        if str(directory) in data:
            return data[str(directory)] is True
    return policy == "always"


class ResearchBackend:
    """一个宿主工作区持有一个连接栈。使用它的会话和检索调用不持有连接所有权。"""

    def __init__(
        self,
        workspace: str | Path | None = None,
        *,
        settings: RagSettings | None = None,
        paths: AgentPaths | None = None,
        project_trust: str = "ask",
        open_container: Callable[[], AbstractAsyncContextManager[RagContainer]] | None = None,
        open_timeout: float = 30.0,
    ) -> None:
        if not math.isfinite(open_timeout) or open_timeout <= 0:
            raise ValueError("open_timeout must be positive and finite")
        self._workspace = Path(workspace or ".").resolve()
        self._paths = paths or AgentPaths()
        self._trust = project_trust
        self._settings = settings
        self._open = open_container or self._open_default
        self._timeout = open_timeout
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock = asyncio.Lock()
        self._container: RagContainer | None = None
        self._stack = AsyncExitStack()
        self._close_task: asyncio.Task[None] | None = None
        self._active = 0
        self._idle = asyncio.Event()
        self._idle.set()

    def _open_default(self) -> AbstractAsyncContextManager[RagContainer]:
        settings = self._settings
        if settings is None:
            path = self._workspace / ".env"
            use_file = _trusted(self._workspace, self._paths, self._trust) and path.is_file()
            # 显式 environ 禁用从进程 cwd 或安装目录向上扫描 .env。
            settings = RagSettings.from_env(environ=os.environ, env_file=path if use_file else None)
        return open_rag_container(settings, read_only=True)

    def _check_loop(self) -> None:
        loop = asyncio.get_running_loop()
        if self._loop is None:
            self._loop = loop
        elif self._loop is not loop:
            raise ResearchError("configuration_error", "Create a separate research backend for this event loop.")

    def _check_open(self) -> None:
        self._check_loop()
        if self._close_task is not None:
            raise ResearchError("runtime_closed", "The research backend has closed.")

    @contextmanager
    def use(self) -> Iterator[None]:
        """缓存的运行时也要登记在途调用，避免关闭时中断其他会话的查询。"""
        self._check_open()
        self._active += 1
        self._idle.clear()
        try:
            yield
        finally:
            self._active -= 1
            if not self._active:
                self._idle.set()

    async def runtime_for(
        self, *, config: SearchPapersConfig, citation_registry: CitationRegistry | None = None,
    ) -> SearchPapersRuntime:
        self._check_open()
        async with self._lock:
            self._check_open()
            if self._container is not None:
                return build_search_papers_runtime(self._container, config=config, citation_registry=citation_registry)
            async with AsyncExitStack() as pending:
                async with asyncio.timeout(self._timeout):
                    container = await pending.enter_async_context(self._open())
                    runtime = build_search_papers_runtime(container, config=config, citation_registry=citation_registry)
                self._check_open()
                self._stack = pending.pop_all()
                self._container = container
                return runtime

    async def _close(self) -> None:
        await self._idle.wait()
        async with self._lock:
            self._container = None
            stack = self._stack.pop_all()
        await stack.aclose()

    async def aclose(self) -> None:
        self._check_loop()
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close())
        await asyncio.shield(self._close_task)
