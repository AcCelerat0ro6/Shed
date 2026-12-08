"""shed_agent 公共 API 导出模块。"""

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
