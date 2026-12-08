"""shed_agent 公共 API 导出模块（采用 PEP 562 惰性导入，避免子模块如 RAG.ingest 触发全量 Agent/LLM SDK 加载）。"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from shed_agent.agent import ShedAgent
    from shed_agent.citations import (
        CitationEntry,
        CitationRegistry,
        RenderedCitation,
        RenderedCitations,
        StreamingCitationRenderer,
    )
    from shed_agent.file_reference import FileReferenceParser
    from shed_agent.macro import MacroEngine
    from shed_agent.mcp import MCPClientManager, MCPConnection, MCPServerConfig
    from shed_agent.mutation_queue import FileMutationQueue
    from shed_agent.paper_reference import PaperReferenceParser, PaperScopeHook, ReaderContext, ResolvedPaperScope
    from shed_agent.paths import AgentPaths
    from shed_agent.permissions import PermissionGate, PermissionMode, PermissionRequest
    from shed_agent.prompt import (
        CITATION_DISABLED_PROTOCOL,
        CITATION_ENABLED_PROTOCOL,
        RESEARCH_PREAMBLE,
        SEARCH_PAPERS_PARAM_DESCRIPTIONS,
        SEARCH_PAPERS_PROMPT_GUIDELINES,
        SEARCH_PAPERS_TOOL_DESCRIPTION,
        SEARCH_PAPERS_TOOL_SNIPPET,
        build_default_coding_prompt,
        build_research_prompt,
    )
    from shed_agent.settings import CompactionSettings, Settings, load_settings, save_settings
    from shed_agent.tools import (
        EditBlock,
        SearchPapersArgs,
        SearchPapersConfig,
        SearchPapersRuntime,
        build_coding_tools,
        make_bash_tool,
        make_edit_tool,
        make_find_tool,
        make_grep_tool,
        make_ls_tool,
        make_read_tool,
        make_search_papers_tool,
        make_write_tool,
        resolve_path,
    )

_EXPORTS: dict[str, str] = {
    "ShedAgent": "shed_agent.agent",
    "CitationEntry": "shed_agent.citations",
    "CitationRegistry": "shed_agent.citations",
    "RenderedCitation": "shed_agent.citations",
    "RenderedCitations": "shed_agent.citations",
    "StreamingCitationRenderer": "shed_agent.citations",
    "FileReferenceParser": "shed_agent.file_reference",
    "MacroEngine": "shed_agent.macro",
    "MCPClientManager": "shed_agent.mcp",
    "MCPConnection": "shed_agent.mcp",
    "MCPServerConfig": "shed_agent.mcp",
    "FileMutationQueue": "shed_agent.mutation_queue",
    "PaperReferenceParser": "shed_agent.paper_reference",
    "PaperScopeHook": "shed_agent.paper_reference",
    "ReaderContext": "shed_agent.paper_reference",
    "ResolvedPaperScope": "shed_agent.paper_reference",
    "AgentPaths": "shed_agent.paths",
    "PermissionGate": "shed_agent.permissions",
    "PermissionMode": "shed_agent.permissions",
    "PermissionRequest": "shed_agent.permissions",
    "CITATION_DISABLED_PROTOCOL": "shed_agent.prompt",
    "CITATION_ENABLED_PROTOCOL": "shed_agent.prompt",
    "RESEARCH_PREAMBLE": "shed_agent.prompt",
    "SEARCH_PAPERS_PARAM_DESCRIPTIONS": "shed_agent.prompt",
    "SEARCH_PAPERS_PROMPT_GUIDELINES": "shed_agent.prompt",
    "SEARCH_PAPERS_TOOL_DESCRIPTION": "shed_agent.prompt",
    "SEARCH_PAPERS_TOOL_SNIPPET": "shed_agent.prompt",
    "build_default_coding_prompt": "shed_agent.prompt",
    "build_research_prompt": "shed_agent.prompt",
    "CompactionSettings": "shed_agent.settings",
    "Settings": "shed_agent.settings",
    "load_settings": "shed_agent.settings",
    "save_settings": "shed_agent.settings",
    "EditBlock": "shed_agent.tools",
    "SearchPapersArgs": "shed_agent.tools",
    "SearchPapersConfig": "shed_agent.tools",
    "SearchPapersRuntime": "shed_agent.tools",
    "build_coding_tools": "shed_agent.tools",
    "make_bash_tool": "shed_agent.tools",
    "make_edit_tool": "shed_agent.tools",
    "make_find_tool": "shed_agent.tools",
    "make_grep_tool": "shed_agent.tools",
    "make_ls_tool": "shed_agent.tools",
    "make_read_tool": "shed_agent.tools",
    "make_search_papers_tool": "shed_agent.tools",
    "make_write_tool": "shed_agent.tools",
    "resolve_path": "shed_agent.tools",
}

__all__ = [
    "AgentPaths",
    "ShedAgent",
    "CompactionSettings",
    "FileReferenceParser",
    "MacroEngine",
    "Settings",
    "load_settings",
    "save_settings",
    "build_coding_tools",
    "build_default_coding_prompt",
    "build_research_prompt",
    "RESEARCH_PREAMBLE",
    "CITATION_ENABLED_PROTOCOL",
    "CITATION_DISABLED_PROTOCOL",
    "SEARCH_PAPERS_TOOL_SNIPPET",
    "SEARCH_PAPERS_TOOL_DESCRIPTION",
    "SEARCH_PAPERS_PARAM_DESCRIPTIONS",
    "SEARCH_PAPERS_PROMPT_GUIDELINES",
    "CitationEntry",
    "CitationRegistry",
    "RenderedCitation",
    "RenderedCitations",
    "StreamingCitationRenderer",
    "PaperReferenceParser",
    "PaperScopeHook",
    "ReaderContext",
    "ResolvedPaperScope",
    "SearchPapersArgs",
    "SearchPapersConfig",
    "SearchPapersRuntime",
    "make_search_papers_tool",
    "FileMutationQueue",
    "resolve_path",
    "EditBlock",
    "make_read_tool",
    "make_write_tool",
    "make_edit_tool",
    "make_bash_tool",
    "make_grep_tool",
    "make_find_tool",
    "make_ls_tool",
    "MCPServerConfig",
    "MCPConnection",
    "MCPClientManager",
    "PermissionGate",
    "PermissionRequest",
    "PermissionMode",
]


def __getattr__(name: str) -> object:
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(import_module(module_name), name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
