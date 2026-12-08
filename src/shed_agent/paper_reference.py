"""阅读器上下文与 `@论文` / `#专题` 作用域解析钩子（对应方案接合点 ③）。

复用 `shed_agent/agent.py` 中 `UserInputHook` + `FileReferenceParser` 的设计模式：
- 从用户输入提取 `@论文名/ID` 与 `#专题标签` 引用（自动避开邮箱与 `.py/.md` 等代码文件引用）；
- 结合阅读器当前打开的论文、页码与划词文本，生成紧凑的 `<reader_scope>` 上下文提示，
  引导主 Agent 调用 `search_papers` 时精准传入 `paper_ids` / `tags` 限定范围。
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass

from shed_core.hooks import HookResult, UserInputHook

# 匹配 @论文引用：支持 @"带空格标题"、@《标题》 或 @Self-RAG；排除邮箱（前面不能是字母数字）
_PAPER_MENTION_RE = re.compile(
    r"(?<![A-Za-z0-9_.-])@(?:\"([^\"]+)\"|《([^》]+)》|([A-Za-z0-9\u4e00-\u9fff][\w\u4e00-\u9fff.:/-]*))"
)
# 识别代码/本地文件路径后缀，避免与 FileReferenceParser 的 @file.py 冲突
_FILE_EXT_RE = re.compile(r"\.(?:py|ts|tsx|js|jsx|go|rs|java|c|cpp|h|md|txt|json|ya?ml|toml|ini|cfg|sh|ps1|sql|html|css)$", re.I)

# 匹配 #专题标签：支持 #"带空格标签" 或 #ICLR-2024 / #精读；排除 Markdown 标题（# 后紧跟空格）
_TAG_MENTION_RE = re.compile(
    r"(?<![A-Za-z0-9_/#])#(?:\"([^\"]+)\"|([A-Za-z0-9\u4e00-\u9fff][\w\u4e00-\u9fff-]*))"
)


@dataclass(frozen=True, slots=True, kw_only=True)
class ReaderContext:
    """阅读器前端当前状态的只读快照。"""

    active_paper_id: str = ""
    active_paper_title: str = ""
    active_page: int | None = None
    selected_text: str = ""
    default_kb_ids: tuple[str, ...] = ()
    default_tag_ids: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True, kw_only=True)
class ResolvedPaperScope:
    """本轮用户输入解析后的检索作用域。"""

    kb_ids: tuple[str, ...] = ()
    paper_ids: tuple[str, ...] = ()
    tag_ids: tuple[str, ...] = ()
    unresolved_papers: tuple[str, ...] = ()
    unresolved_tags: tuple[str, ...] = ()
    active_paper_title: str = ""
    active_page: int | None = None
    selected_text: str = ""

    @property
    def is_empty(self) -> bool:
        return not (
            self.kb_ids
            or self.paper_ids
            or self.tag_ids
            or self.unresolved_papers
            or self.unresolved_tags
            or self.selected_text
            or self.active_page is not None
        )


def _unique_preserve(items: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return tuple(out)


class PaperReferenceParser:
    """从自然语言提问中提取 `@论文` 与 `#专题` 显式作用域引用。"""

    @staticmethod
    def parse_paper_mentions(text: str) -> tuple[str, ...]:
        """提取 `@论文名` / `@paper_id`，跳过代码文件扩展名与纯邮箱。"""
        found: list[str] = []
        for match in _PAPER_MENTION_RE.finditer(text):
            raw = (match.group(1) or match.group(2) or match.group(3) or "").strip()
            if not raw:
                continue
            # 跳过带常见源码/配置后缀的路径，避免干扰编码模式的 FileReferenceParser
            if match.group(3) and _FILE_EXT_RE.search(raw):
                continue
            found.append(raw)
        return _unique_preserve(found)

    @staticmethod
    def parse_tag_mentions(text: str) -> tuple[str, ...]:
        """提取 `#专题` / `#tag_id`，自动避开 Markdown 标题与 URL 锚点。"""
        found: list[str] = []
        for match in _TAG_MENTION_RE.finditer(text):
            raw = (match.group(1) or match.group(2) or "").strip()
            if raw:
                found.append(raw)
        return _unique_preserve(found)


class PaperScopeHook:
    """可注册到 `UserInputHook` 的阅读器作用域与划词上下文注入器。"""

    def __init__(
        self,
        *,
        paper_aliases: Mapping[str, str] | None = None,
        tag_aliases: Mapping[str, str] | None = None,
        resolve_paper: Callable[[str], str | None] | None = None,
        resolve_tag: Callable[[str], str | None] | None = None,
        reader_context: ReaderContext | Callable[[], ReaderContext | None] | None = None,
        max_selected_chars: int = 1200,
    ) -> None:
        self._paper_aliases = {k.strip().casefold(): v.strip() for k, v in (paper_aliases or {}).items() if k.strip()}
        self._tag_aliases = {k.strip().casefold(): v.strip() for k, v in (tag_aliases or {}).items() if k.strip()}
        self._resolve_paper = resolve_paper
        self._resolve_tag = resolve_tag
        self._reader_context = reader_context
        self._max_selected_chars = max(100, max_selected_chars)
        self.last_scope: ResolvedPaperScope = ResolvedPaperScope()

    def _current_reader_context(self) -> ReaderContext | None:
        if callable(self._reader_context):
            return self._reader_context()
        return self._reader_context

    def _lookup_paper(self, token: str) -> str | None:
        if self._resolve_paper is not None:
            resolved = self._resolve_paper(token)
            if resolved:
                return resolved.strip()
        return self._paper_aliases.get(token.casefold())

    def _lookup_tag(self, token: str) -> str | None:
        if self._resolve_tag is not None:
            resolved = self._resolve_tag(token)
            if resolved:
                return resolved.strip()
        return self._tag_aliases.get(token.casefold())

    def resolve(self, input_text: str) -> ResolvedPaperScope:
        """解析本次输入与当前阅读器状态，返回合并后的检索作用域。"""
        ctx = self._current_reader_context()
        paper_mentions = PaperReferenceParser.parse_paper_mentions(input_text)
        tag_mentions = PaperReferenceParser.parse_tag_mentions(input_text)

        paper_ids: list[str] = []
        unresolved_papers: list[str] = []
        for token in paper_mentions:
            resolved = self._lookup_paper(token)
            if resolved:
                paper_ids.append(resolved)
            else:
                unresolved_papers.append(token)

        tag_ids: list[str] = []
        unresolved_tags: list[str] = []
        for token in tag_mentions:
            resolved = self._lookup_tag(token)
            if resolved:
                tag_ids.append(resolved)
            else:
                unresolved_tags.append(token)

        kb_ids: list[str] = []
        active_paper_title = ""
        active_page: int | None = None
        selected_text = ""

        if ctx is not None:
            kb_ids.extend(ctx.default_kb_ids)
            if not tag_ids and not unresolved_tags:
                tag_ids.extend(ctx.default_tag_ids)
            # 若用户未显式 @ 指定其他论文，继承阅读器当前聚焦的论文
            if ctx.active_paper_id and not paper_ids and not unresolved_papers:
                paper_ids.append(ctx.active_paper_id)
                active_paper_title = ctx.active_paper_title
            elif ctx.active_paper_title and ctx.active_paper_id in paper_ids:
                active_paper_title = ctx.active_paper_title
            active_page = ctx.active_page
            if ctx.selected_text.strip():
                selected = ctx.selected_text.strip()
                if len(selected) > self._max_selected_chars:
                    selected = selected[: self._max_selected_chars].rstrip() + "..."
                selected_text = selected

        scope = ResolvedPaperScope(
            kb_ids=_unique_preserve(kb_ids),
            paper_ids=_unique_preserve(paper_ids),
            tag_ids=_unique_preserve(tag_ids),
            unresolved_papers=_unique_preserve(unresolved_papers),
            unresolved_tags=_unique_preserve(unresolved_tags),
            active_paper_title=active_paper_title,
            active_page=active_page,
            selected_text=selected_text,
        )
        self.last_scope = scope
        return scope

    @staticmethod
    def format_scope_block(scope: ResolvedPaperScope) -> str:
        """将解析后的阅读器作用域格式化为紧凑的 `<reader_scope>` 提示块。"""
        lines = ["<reader_scope>"]
        if scope.kb_ids:
            lines.append(f"default_kb_ids: {', '.join(scope.kb_ids)}")
        if scope.paper_ids:
            title_suffix = f" ({scope.active_paper_title})" if scope.active_paper_title else ""
            lines.append(f"paper_ids: {', '.join(scope.paper_ids)}{title_suffix}")
        if scope.unresolved_papers:
            lines.append(f"mentioned_papers: {', '.join(scope.unresolved_papers)}")
        if scope.tag_ids:
            lines.append(f"tags: {', '.join(scope.tag_ids)}")
        if scope.unresolved_tags:
            lines.append(f"mentioned_tags: {', '.join(scope.unresolved_tags)}")
        if scope.active_page is not None:
            lines.append(f"active_page: {scope.active_page}")
        if scope.selected_text:
            lines.append(f"selected_excerpt:\n{scope.selected_text}")
        lines.append(
            "Hint: pass matching `kb_ids` / `paper_ids` / `tags` to `search_papers` when retrieving from these scoped papers."
        )
        lines.append("</reader_scope>")
        return "\n".join(lines)

    def __call__(self, hook: UserInputHook) -> HookResult | None:
        scope = self.resolve(hook.input_text)
        if scope.is_empty:
            return None
        block = self.format_scope_block(scope)
        return HookResult(updated_input=f"{hook.input_text}\n\n{block}")
