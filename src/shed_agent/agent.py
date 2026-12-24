"""ShedAgent 编码智能体门面（装配文件工具、权限门禁、引用解析与 MCP 集成）。"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator, Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import Any, Literal

from shed_core import Agent  # pyright: ignore[reportMissingImports]
from shed_core.context import ContextManager
from shed_core.events import AgentEnd, Event, MessageEnd, MessageStart, MessageUpdate, TurnEnd  # pyright: ignore[reportMissingImports]
from shed_core.hooks import HookResult, ToolCallHook, ToolResultHook, UserInputHook  # pyright: ignore[reportMissingImports]
from shed_core.message_queue import MessageType, QueuedMessage  # pyright: ignore[reportMissingImports]
from shed_core.session import MessageEntry, Session  # pyright: ignore[reportMissingImports]
from shed_core.tools import Tool  # pyright: ignore[reportMissingImports]
from shed_llm import Message, MessageContent, StreamChunk

from shed_agent.citations import CitationRegistry, RenderedCitations, StreamingCitationRenderer
from shed_agent.file_reference import FileReferenceParser
from shed_agent.mcp import MCPClientManager
from shed_agent.model_catalog import resolve_model_context_window
from shed_agent.mutation_queue import FileMutationQueue
from shed_agent.paper_reference import PaperScopeHook, ReaderContext
from shed_agent.paths import AgentPaths
from shed_agent.permissions import PermissionGate
from shed_agent.prompt import build_default_coding_prompt, build_research_prompt
from shed_agent.tools import (
    LazySearchPapersRuntime,
    SearchPapersRuntime,
    build_coding_tools,
    create_default_research_runtime,
    make_search_papers_tool,
)

logger = logging.getLogger(__name__)


class ShedAgent:
    """智能体统一门面，支持编码（coding）与文献阅读（research）双模式装配及流式/终态引用渲染。"""

    thinking_level: str = "off"

    def __init__(
        self,
        *,
        workspace: str | Path,
        llm,
        session: Session,
        system_prompt: str | None = None,
        extra_tools: list[Tool] | tuple[Tool, ...] = (),
        permission_gate: PermissionGate | None = None,
        auto_load_mcp: bool = True,
        agent_profile: Literal["coding", "research"] = "coding",
        search_papers_runtime: SearchPapersRuntime | LazySearchPapersRuntime | None = None,
        owns_search_runtime: bool = False,
        citation_registry: CitationRegistry | None = None,
        paper_scope_hook: PaperScopeHook | None = None,
        reader_context: ReaderContext | Callable[[], ReaderContext | None] | None = None,
        on_reader_context_change: Callable[[ReaderContext | None], None] | None = None,
        paper_aliases: Mapping[str, str] | None = None,
        tag_aliases: Mapping[str, str] | None = None,
        research_language: str = "zh-CN",
        citations_enabled: bool = True,
        include_coding_tools: bool | None = None,
        **agent_options,
    ):
        self.workspace = Path(workspace).resolve()
        self.agent_profile: Literal["coding", "research"] = agent_profile
        self.citations_enabled = citations_enabled
        self.mutation_queue = FileMutationQueue()
        self._permission_gate = permission_gate
        self.auto_load_mcp = auto_load_mcp
        self._mcp_manager: MCPClientManager | None = None
        self._mcp_loaded: bool = False
        self._loop: asyncio.AbstractEventLoop | None = None
        self.thinking_level = "off"
        self.last_rendered_citations: RenderedCitations | None = None

        if isinstance(session, (str, Path)):
            session = Session(path=Path(session), cwd=str(self.workspace))

        is_research = agent_profile == "research"
        has_research_wiring = (
            is_research
            or search_papers_runtime is not None
            or citation_registry is not None
            or any(t.name == "search_papers" for t in extra_tools)
        )
        self.citation_registry: CitationRegistry | None = (
            citation_registry if citation_registry is not None else (CitationRegistry() if has_research_wiring else None)
        )

        # 1. 先准备轮次隔离的阅读器上下文与作用域钩子，以便将本轮固定 defaultKbIds 注入检索运行时
        self._reader_context_source: ReaderContext | Callable[[], ReaderContext | None] | None = reader_context
        self._on_reader_context_change = on_reader_context_change
        self._pinned_reader_context: ReaderContext | None = None
        self._has_pinned_reader_context: bool = False

        if paper_scope_hook is not None:
            self.paper_scope_hook: PaperScopeHook | None = paper_scope_hook
            if self._reader_context_source is None:
                self._reader_context_source = paper_scope_hook._reader_context
            paper_scope_hook._reader_context = self._effective_reader_context
        elif is_research or reader_context is not None or paper_aliases or tag_aliases:
            self.paper_scope_hook = PaperScopeHook(
                paper_aliases=paper_aliases,
                tag_aliases=tag_aliases,
                reader_context=self._effective_reader_context,
            )
        else:
            self.paper_scope_hook = None

        def _active_reader_kb_ids() -> tuple[str, ...]:
            ctx = self._effective_reader_context()
            if ctx is not None:
                return ctx.default_kb_ids
            if self.paper_scope_hook is not None:
                return self.paper_scope_hook.last_scope.kb_ids
            return ()

        _active_reader_kb_ids._shed_agent_managed = True  # type: ignore[attr-defined]

        # 2. 按模式装配工具：编码模式保留文件/命令工具；文献模式默认自动装配 search_papers（未显式注入时启用懒加载运行时）
        effective_include_coding = (not is_research) if include_coding_tools is None else include_coding_tools
        all_tools: list[Tool] = list(extra_tools)
        active_runtime: SearchPapersRuntime | LazySearchPapersRuntime | None = search_papers_runtime
        if active_runtime is None and is_research and not any(t.name == "search_papers" for t in all_tools):
            owns_search_runtime = True
            active_runtime = create_default_research_runtime(
                self.workspace,
                language=research_language,
                citations_enabled=citations_enabled,
                citation_registry=self.citation_registry,
                default_kb_ids_provider=_active_reader_kb_ids if self.paper_scope_hook is not None else None,
            )
        self.search_papers_runtime: SearchPapersRuntime | LazySearchPapersRuntime | None = active_runtime
        self._owned_search_runtime = active_runtime if owns_search_runtime and isinstance(
            active_runtime, LazySearchPapersRuntime
        ) else None
        self._close_task: asyncio.Task[None] | None = None

        if active_runtime is not None and not any(t.name == "search_papers" for t in all_tools):
            if self.citation_registry is not None and active_runtime.citation_registry is None:
                active_runtime.citation_registry = self.citation_registry
            if self.paper_scope_hook is not None and (
                active_runtime.default_kb_ids_provider is None
                or getattr(active_runtime.default_kb_ids_provider, "_shed_agent_managed", False)
            ):
                active_runtime.default_kb_ids_provider = _active_reader_kb_ids
            all_tools.insert(0, make_search_papers_tool(runtime=active_runtime))
        if effective_include_coding:
            coding_tools = build_coding_tools(
                self.workspace,
                mutation_queue=self.mutation_queue,
                background_runner=lambda: getattr(self.agent, "background_runner", None),
            )
            all_tools.extend(coding_tools)

        # 2. 自动生成或应用系统提示词（按模式自动切换研究提示词或编码提示词）
        global_instructions_path = (
            (Path.home() / ".my-pi-agent" / "AGENTS.md")
            if (Path.home() / ".my-pi-agent" / "AGENTS.md").is_file()
            else (
                (Path.home() / ".agents" / "AGENTS.md") if (Path.home() / ".agents" / "AGENTS.md").is_file() else None
            )
        )
        if system_prompt is not None:
            effective_prompt = system_prompt
        elif is_research:
            effective_prompt = build_research_prompt(
                self.workspace,
                tools=all_tools,
                language=research_language,
                citations_enabled=citations_enabled,
                global_instructions_path=global_instructions_path,
            )
        else:
            effective_prompt = build_default_coding_prompt(
                self.workspace,
                tools=all_tools,
                global_instructions_path=global_instructions_path,
            )

        # 3. 构造底层 Agent（压缩预算默认等于当前模型上下文窗口，阈值 80%）
        agent_options.setdefault(
            "context_budget",
            resolve_model_context_window(getattr(getattr(llm, "config", None), "model", None) or ""),
        )
        if "memory_dir" not in agent_options:
            project_memory_dir = self.workspace / ".my-pi-agent" / "memory"
            if project_memory_dir.is_dir():
                agent_options["memory_dir"] = project_memory_dir
            else:
                paths = AgentPaths()
                paths.memory_dir.mkdir(parents=True, exist_ok=True)
                agent_options["memory_dir"] = paths.memory_dir

        self.agent = Agent(
            llm=llm,
            session=session,
            tools=all_tools,
            system_prompt=effective_prompt,
            **agent_options,
        )

        # 4. 若注入了权限门禁，注册到 ToolCallHook
        if self._permission_gate is not None:
            self.agent.hooks.register(ToolCallHook, self._permission_gate)

        # 5. 文献模式自动接入侧信道 CitationRegistry（含会话恢复旧句柄同步、每轮切换与工具结果登记）
        if self.citation_registry is not None:
            self.citation_registry.sync_from_messages(self.agent.messages)
            self.agent.hooks.register(UserInputHook, self.citation_registry.as_turn_reset_hook())
            self.agent.hooks.register(ToolResultHook, self.citation_registry.as_tool_result_hook())

        # 6. 注册阅读器作用域钩子（PaperScopeHook）、排队消息出队作用域切换与编码文件引用解析器
        if self.paper_scope_hook is not None:
            self.agent.hooks.register(UserInputHook, self.paper_scope_hook)
        self.agent.on_dequeue_message = self._on_dequeue_queued_message

        self.file_reference_parser: FileReferenceParser | None = None
        if effective_include_coding:
            self.file_reference_parser = FileReferenceParser(self.workspace)
            self.agent.hooks.register(
                UserInputHook,
                lambda hook: self._expand_refs(self.file_reference_parser, hook)
                if self.file_reference_parser is not None
                else None,
            )

    @classmethod
    def create_research_agent(
        cls,
        *,
        workspace: str | Path,
        llm,
        session: Session,
        search_papers_runtime: SearchPapersRuntime | LazySearchPapersRuntime | None = None,
        citation_registry: CitationRegistry | None = None,
        paper_scope_hook: PaperScopeHook | None = None,
        reader_context: ReaderContext | Callable[[], ReaderContext | None] | None = None,
        on_reader_context_change: Callable[[ReaderContext | None], None] | None = None,
        paper_aliases: Mapping[str, str] | None = None,
        tag_aliases: Mapping[str, str] | None = None,
        research_language: str = "zh-CN",
        citations_enabled: bool = True,
        **kwargs: Any,
    ) -> ShedAgent:
        """一键构建已装配 `search_papers`、研究提示词、`CitationRegistry` 与 `PaperScopeHook` 的文献助手。"""
        return cls(
            workspace=workspace,
            llm=llm,
            session=session,
            agent_profile="research",
            search_papers_runtime=search_papers_runtime,
            citation_registry=citation_registry,
            paper_scope_hook=paper_scope_hook,
            reader_context=reader_context,
            paper_aliases=paper_aliases,
            tag_aliases=tag_aliases,
            research_language=research_language,
            citations_enabled=citations_enabled,
            **kwargs,
        )

    @staticmethod
    def _expand_refs(parser: FileReferenceParser, hook: UserInputHook) -> HookResult | None:
        expanded = parser.expand_references(hook.input_text)
        if expanded != hook.input_text:
            return HookResult(updated_input=expanded)
        return None

    @property
    def permission_gate(self) -> PermissionGate | None:
        """底层安全权限门禁。"""
        return self._permission_gate

    @property
    def task_store(self):
        """底层的任务看板仓库。"""
        return self.agent.task_store

    @property
    def background_runner(self):
        """底层的后台作业执行器。"""
        return self.agent.background_runner

    @property
    def session(self) -> Session:
        """底层会话对象。"""
        return self.agent.session

    @property
    def mcp_manager(self) -> MCPClientManager | None:
        """底层 MCP 客户端管理器。"""
        return self._mcp_manager

    @property
    def context_manager(self) -> ContextManager:
        """共享压缩核心：工具输出落盘、结构化摘要及会话快照恢复。"""
        return self.agent.context_manager

    @property
    def llm(self) -> Any:
        """底层语言模型客户端。"""
        return self.agent.llm

    @llm.setter
    def llm(self, value: Any) -> None:
        self.agent.llm = value

    @property
    def model(self) -> str | None:
        """底层模型名称标识。"""
        return self.agent.model

    @model.setter
    def model(self, value: str | None) -> None:
        self.agent.model = value

    @property
    def messages(self) -> list[Any]:
        """底层上下文对话消息实体列表。"""
        return self.agent.messages

    @messages.setter
    def messages(self, value: list[Any]) -> None:
        self.agent.messages = value

    @property
    def registry(self) -> Any:
        """底层工具注册中心。"""
        return self.agent.registry

    @property
    def skill_manager(self) -> Any:
        """底层技能管理器。"""
        return self.agent.skill_manager

    @skill_manager.setter
    def skill_manager(self, value: Any) -> None:
        self.agent.skill_manager = value

    @property
    def subagent_manager(self) -> Any:
        """底层子代理管理器。"""
        return self.agent.subagent_manager

    @subagent_manager.setter
    def subagent_manager(self, value: Any) -> None:
        self.agent.subagent_manager = value

    @property
    def plugin_manager(self) -> Any:
        """底层插件管理器。"""
        return self.agent.plugin_manager

    @property
    def memory_store(self) -> Any:
        """底层记忆存储仓储。"""
        return self.agent.memory_store

    @property
    def message_queue(self) -> Any:
        """底层干预消息队列。"""
        return self.agent.message_queue

    @property
    def system_prompt(self) -> str | None:
        """底层系统提示词。"""
        return self.agent.system_prompt

    @system_prompt.setter
    def system_prompt(self, value: str | None) -> None:
        self.agent._system_prompt = value

    async def ensure_mcp_loaded(self) -> None:
        """按需自动扫描并加载工作区 .mcp.json 配置的 MCP 服务与工具。"""
        if not self.auto_load_mcp or self._mcp_loaded:
            return
        self._mcp_loaded = True

        mcp_file = self.workspace / ".mcp.json"
        if not mcp_file.is_file():
            return

        try:
            if self._mcp_manager is None:
                self._mcp_manager = MCPClientManager.from_config_file(mcp_file)
            await self._mcp_manager.connect_all()
            tools = self._mcp_manager.get_all_tools()
            for tool in tools:
                self.agent.registry.register(tool)
        except Exception as exc:
            logger.warning("加载工作区 .mcp.json 失败: %s", exc)

    async def close_mcp(self) -> None:
        """异步关闭并回收已挂载的 MCP 连接与子进程资源。"""
        if self._mcp_manager is not None:
            await self._mcp_manager.close_all()
            self._mcp_manager = None
        # 反注册已挂载的 MCP 工具，防止向大模型下发失效的外部工具 Schema
        registry = getattr(self.agent, "registry", None)
        if registry and hasattr(registry, "_tools"):
            mcp_tool_names = [name for name, t in registry._tools.items() if getattr(t, "is_mcp", False)]
            for name in mcp_tool_names:
                if hasattr(registry, "unregister") and callable(registry.unregister):
                    registry.unregister(name)
        self._mcp_loaded = False

    async def __aenter__(self) -> ShedAgent:
        """异步上下文管理器入口：自动确保 MCP 工具完成挂载。"""
        await self.ensure_mcp_loaded()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        """只释放门面创建或宿主移交的资源，调用方借出的运行时保持可用。"""
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close_resources())
        await asyncio.shield(self._close_task)

    async def _close_resources(self) -> None:
        try:
            await self.close_mcp()
        finally:
            if self._owned_search_runtime is not None:
                await self._owned_search_runtime.aclose()

    async def compact(self, instructions: str | None = None) -> None:
        """手动压缩并持久化快照；结果通过 context_manager 和订阅事件读取。"""
        return await self.agent.compact(instructions=instructions)

    def _persist_rendered_to_session(self, raw_message: Message, rendered_message: Message) -> None:
        """将渲染后的助手正文（如 `[1]`）及结构化引文坐标同步写回持久化 Session 并原子落盘。"""
        tree = self.session.tree
        path_entries = tree.get_current_path()
        for entry in reversed(path_entries):
            if isinstance(entry, MessageEntry) and entry.message.role == "assistant":
                if entry.message.content == raw_message.content:
                    updated_entry = entry.model_copy(update={"message": rendered_message})
                    tree.entries[entry.id] = updated_entry
                    self.session.save()
                break

    def _sync_rendered_to_memory(self, pending_pairs: list[tuple[Message, Message]]) -> None:
        """将待同步的渲染后助手消息回填到 `self.agent.messages`（loop 在 yield MessageEnd 后才 append）。"""
        remaining: list[tuple[Message, Message]] = []
        for raw_msg, rendered_msg in pending_pairs:
            replaced = False
            for idx in range(len(self.agent.messages) - 1, -1, -1):
                candidate = self.agent.messages[idx]
                if candidate is raw_msg or (
                    candidate.role == "assistant" and candidate.content == raw_msg.content
                ):
                    self.agent.messages[idx] = rendered_msg
                    replaced = True
                    break
            if not replaced:
                remaining.append((raw_msg, rendered_msg))
        pending_pairs[:] = remaining

    def _resolve_external_reader_context(self) -> ReaderContext | None:
        src = self._reader_context_source
        return src() if callable(src) else src

    def _effective_reader_context(self) -> ReaderContext | None:
        """返回当前轮次锁定的阅读器上下文；非运行态回落至外部动态来源。"""
        if self._has_pinned_reader_context:
            return self._pinned_reader_context
        return self._resolve_external_reader_context()

    def _on_dequeue_queued_message(self, queued: QueuedMessage) -> MessageContent:
        """在排队 steering / followUp 真正出队执行时，原子激活其保存的阅读器作用域并注入 `<reader_scope>`。"""
        if queued.metadata.get("has_reader_context"):
            new_ctx = queued.metadata.get("reader_context")
            self._pinned_reader_context = new_ctx
            self._has_pinned_reader_context = True
            if self._on_reader_context_change is not None:
                self._on_reader_context_change(new_ctx)

        if queued.type == MessageType.FOLLOWUP and self.citation_registry is not None:
            self.citation_registry.begin_turn()

        content = queued.content
        if self.paper_scope_hook is not None:
            if isinstance(content, str):
                decision = self.paper_scope_hook(UserInputHook(input_text=content))
                if decision is not None and decision.updated_input is not None:
                    content = decision.updated_input
            elif isinstance(content, list):
                copied = [dict(part) if isinstance(part, dict) else part for part in content]
                applied = False
                for part in copied:
                    if isinstance(part, dict) and part.get("type") == "text":
                        decision = self.paper_scope_hook(UserInputHook(input_text=str(part.get("text", ""))))
                        if decision is not None and decision.updated_input is not None:
                            part["text"] = decision.updated_input
                        applied = True
                        break
                if not applied:
                    decision = self.paper_scope_hook(UserInputHook(input_text=""))
                    if decision is not None and decision.updated_input:
                        copied.insert(0, {"type": "text", "text": decision.updated_input})
                content = copied
        return content

    async def run(
        self,
        user_input: MessageContent,
        *,
        reader_context: ReaderContext | None = None,
        has_reader_context: bool = False,
    ) -> str:
        """批处理入口：复用 `run_stream()` 执行对话，确保引用渲染、作用域锁定与 Session 持久化完全一致。"""
        final_text = ""
        async for event in self.run_stream(
            user_input,
            reader_context=reader_context,
            has_reader_context=has_reader_context,
        ):
            if isinstance(event, AgentEnd):
                if event.stop_reason == "cancelled":
                    return "(cancelled)"
                if event.stop_reason == "blocked":
                    return event.final_text or "(blocked)"
                if event.stop_reason == "error":
                    raise RuntimeError(event.final_text or "Error during model stream")
                final_text = event.final_text or ""
        return final_text

    async def run_stream(
        self,
        user_input: MessageContent,
        *,
        reader_context: ReaderContext | None = None,
        has_reader_context: bool = False,
    ) -> AsyncIterator[Event]:
        """流式入口：固定本轮阅读器作用域，按序异步产出全生命周期事件并实时完成流式/终态引用渲染。"""
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            pass
        await self.ensure_mcp_loaded()
        self.last_rendered_citations = None
        render_citations = self.citation_registry is not None and self.citations_enabled
        stream_renderer: StreamingCitationRenderer | None = None
        stream_saw_text_delta = False
        pending_memory_sync: list[tuple[Message, Message]] = []

        # 在本轮开始时固定阅读器作用域快照，防止运行期间新到达的排队追问或外部变更污染正在执行的检索
        self._pinned_reader_context = (
            reader_context if has_reader_context else self._resolve_external_reader_context()
        )
        self._has_pinned_reader_context = True

        try:
            async for event in self.agent.prompt_stream(user_input):
                if not render_citations or self.citation_registry is None:
                    yield event
                    continue

                if pending_memory_sync:
                    self._sync_rendered_to_memory(pending_memory_sync)

                if isinstance(event, MessageStart) and event.message.role == "assistant":
                    stream_renderer = self.citation_registry.create_stream_renderer()
                    stream_saw_text_delta = False
                    yield event
                    continue

                if isinstance(event, MessageUpdate) and event.message.role == "assistant" and event.chunk is not None:
                    raw_delta = getattr(event.chunk, "content", None) or ""
                    if raw_delta:
                        if stream_renderer is None:
                            stream_renderer = self.citation_registry.create_stream_renderer()
                        stream_saw_text_delta = True
                        rendered_delta = stream_renderer.feed(raw_delta)
                        has_extra = bool(
                            getattr(event.chunk, "tool_calls", None)
                            or getattr(event.chunk, "reasoning_content", None)
                            or (isinstance(event.chunk.metadata, dict) and event.chunk.metadata.get("reasoning_content"))
                        )
                        if not rendered_delta and not has_extra:
                            continue
                        updated_chunk = event.chunk.model_copy(update={"content": rendered_delta})
                        yield replace(event, chunk=updated_chunk)
                        continue
                    yield event
                    continue

                if isinstance(event, MessageEnd) and event.message.role == "assistant":
                    if stream_renderer is not None and stream_saw_text_delta:
                        flushed = stream_renderer.flush()
                        if flushed:
                            yield MessageUpdate(message=event.message, chunk=StreamChunk(content=flushed))
                        rendered = stream_renderer.finalize()
                    else:
                        rendered = self.citation_registry.validate_and_render(event.message.text_content)
                    stream_renderer = None
                    stream_saw_text_delta = False
                    self.last_rendered_citations = rendered

                    msg_meta = dict(event.message.metadata or {})
                    if rendered.citations:
                        msg_meta["citations"] = [c.to_dict() for c in rendered.citations]
                    if rendered.invalid_handles:
                        msg_meta["invalid_citations"] = list(rendered.invalid_handles)
                    if rendered.expired_handles:
                        msg_meta["expired_citations"] = list(rendered.expired_handles)
                    if rendered.unverified_handles:
                        msg_meta["unverified_citations"] = list(rendered.unverified_handles)
                    rendered_msg = event.message.model_copy(update={"content": rendered.text, "metadata": msg_meta})
                    if rendered_msg.content != event.message.content or rendered_msg.metadata != event.message.metadata:
                        self._persist_rendered_to_session(event.message, rendered_msg)
                        pending_memory_sync.append((event.message, rendered_msg))
                        self._sync_rendered_to_memory(pending_memory_sync)
                    yield replace(event, message=rendered_msg)
                    continue

                if isinstance(event, TurnEnd):
                    if pending_memory_sync:
                        self._sync_rendered_to_memory(pending_memory_sync)
                    if event.message is not None and event.message.role == "assistant" and self.agent.messages:
                        latest_assistant = next(
                            (m for m in reversed(self.agent.messages) if m.role == "assistant"), None
                        )
                        if latest_assistant is not None and latest_assistant is not event.message:
                            yield replace(event, message=latest_assistant)
                            continue
                    yield event
                    continue

                if isinstance(event, AgentEnd):
                    if pending_memory_sync:
                        self._sync_rendered_to_memory(pending_memory_sync)
                    updates: dict[str, Any] = {"messages": list(self.agent.messages)}
                    if event.final_text is not None:
                        updates["final_text"] = (
                            self.last_rendered_citations.text
                            if self.last_rendered_citations is not None
                            else self.citation_registry.validate_and_render(event.final_text).text
                        )
                    yield replace(event, **updates)
                    continue

                yield event
        finally:
            if pending_memory_sync:
                self._sync_rendered_to_memory(pending_memory_sync)
            self._has_pinned_reader_context = False
            self._pinned_reader_context = None

    def subscribe(self, listener: Any) -> Any:
        """订阅底层 Agent 的全量不可变生命周期事件。"""
        return self.agent.subscribe(listener)

    def steer(
        self,
        message: MessageContent,
        *,
        reader_context: ReaderContext | None = None,
        has_reader_context: bool = False,
    ) -> None:
        """注入即时转向指令（随队列项保存作用域，待下一个安全检查点才生效）。"""
        meta = (
            {"reader_context": reader_context, "has_reader_context": True}
            if has_reader_context
            else None
        )
        self.agent.steer(message, metadata=meta)

    def follow_up(
        self,
        message: MessageContent,
        *,
        reader_context: ReaderContext | None = None,
        has_reader_context: bool = False,
    ) -> None:
        """追加排队追问指令（随队列项保存新作用域，待当前轮次完成后才生效，绝不污染进行中的检索）。"""
        meta = (
            {"reader_context": reader_context, "has_reader_context": True}
            if has_reader_context
            else None
        )
        self.agent.follow_up(message, metadata=meta)

    def clear_queue(self) -> list[Any]:
        """清空底层 Agent 当前排队的干预消息。"""
        return self.agent.clear_queue()

    def abort(self) -> None:
        """中止当前运行中的任务（取消流式输出，丢弃未完成半截文本并清空干预队列）。"""
        try:
            asyncio.get_running_loop()
            self.agent.abort()
        except Exception as exc:
            if not isinstance(exc, RuntimeError):
                raise
            self.agent._aborted = True
            if self.agent._current_signal is not None:
                self.agent._current_signal.cancel()
            self.agent.message_queue.clear()
            if self._loop is not None and self._loop.is_running():
                self._loop.call_soon_threadsafe(lambda: asyncio.create_task(self.agent.background_runner.cancel_all()))
