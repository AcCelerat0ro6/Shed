"""`search_papers` 学术文献多模态检索工具（Shed 大脑 + WeKnora 纯检索核的统一接入层）。

设计原则：
1. **100% 复用既有 `shed_agent.RAG` 检索代码**：不修改、不裁剪任何原有检索过程与字段；
   通过 `build_retrieval_pipeline` + `EventManager` + `PipelinePlugins` 串接
   `CHUNK_SEARCH_PARALLEL` -> `CHUNK_RERANK` -> `[WEB_FETCH]` -> `CHUNK_MERGE` -> `FILTER_TOP_K`。
2. **零改动双语混合检索**：当 `query` 含中文时，外层复用 `get_query_embedding(kb_id, query)`
   预先计算中文语义向量，再构造 `SearchParams(query_text=keyword_query_en, query_embedding=vec)`，
   使向量通道吃中文语义、ES BM25 与精排吃忠实英文关键词，完全不改动 `HybridSearch`。
3. **严格作用域与可验证引文不变量**：
   - `kb_ids` 与 `paper_ids` 在召回前严格取交集，绝不越界查询库外论文；
   - `tags` 与 `year_range` 采用失败关闭（fail-closed）策略，明确区分 `applied` / `no_matches` /
     `unsupported`，缺少索引或元数据时绝不降级返回范围外证据；
   - 每个 `[cN]` 句柄下的可见正文严格绑定对应可引用子块原文，与 `CitationEntry.text` /
     `SourceLocator` 坐标 1:1 对齐；未核实合并上下文不分配可引用句柄。
"""

from __future__ import annotations

import asyncio
import base64
import html
import importlib
import inspect
import json
import logging
import os
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from shed_core.tools import Tool, ToolResult
from shed_core.tools.core import DEFAULT_TOOL_MAX_BYTES, DEFAULT_TOOL_MAX_LINES

from shed_agent.citations import CitationEntry, CitationRegistry
from shed_agent.research_runtime import ResearchBackend, ResearchError
from shed_agent.prompt import (
    SEARCH_PAPERS_PARAM_DESCRIPTIONS,
    SEARCH_PAPERS_PROMPT_GUIDELINES,
    SEARCH_PAPERS_TOOL_DESCRIPTION,
    SEARCH_PAPERS_TOOL_SNIPPET,
)
from shed_agent.RAG.chat_pipeline import (
    ERR_SEARCH_NOTHING,
    EventManager,
    PipelinePlugins,
    Plugin,
    PluginFilterTopK,
    PluginMerge,
    PluginRerank,
    PluginSearch,
    PluginSearchParallel,
    PluginWebFetch,
)
from shed_agent.RAG.chat_pipeline.rerank import ChunkImageReader, RerankKnowledgeBaseService
from shed_agent.RAG.chat_pipeline.search import TargetSearchService, embedding_anchor
from shed_agent.RAG.chat_pipeline.web_search import WebSearchService
from shed_agent.RAG.ingest.inline_images import without_code_literals
from shed_agent.RAG.ingest.markdown_image_scanner import (
    HTML_IMAGE_SRC,
    scan_markdown_image_targets,
    split_markdown_image_target,
)
from shed_agent.RAG.retrieval.hybrid_search_service import HybridSearchService
from shed_agent.RAG.retrieval.image_evidence import (
    MAX_CONTEXT_IMAGES,
    VISION_IMAGE_LIMITS,
    capture_image_evidence,
    image_infos,
    is_image_evidence,
)
from shed_agent.RAG.retrieval.imageprep import PreparedImage, prepare_image
from shed_agent.RAG.retrieval.image_rerank import ImageLoader
from shed_agent.RAG.retrieval.knowledge_image_reader import KnowledgeImageReader
from shed_agent.RAG.retrieval.knowledgebase_search import KnowledgeBaseRepository
from shed_agent.RAG.retrieval.knowledgebase_search_rerank import RerankModelService, resolve_rerank_model
from shed_agent.RAG.chat_pipeline.qa_config import ConversationConfig
from shed_agent.RAG.chat_pipeline.qa_resolution import QAKnowledgeRepository, build_search_targets, unique_ids
from shed_agent.RAG.retrieval.query_contract import (
    QueryContractError,
    validate_english_keyword_query,
    validate_retrieval_query,
)
from shed_agent.RAG.retrieval.retrieval_trace import LogTracer, RetrieveTracer
from shed_agent.RAG.retrieval.search import DocumentSearch, ImageSearchResult, SearchParams, SearchResult, SourceLocators
from shed_agent.RAG.retrieval.search_result_repository import (
    SearchChunkRepository,
    SearchKnowledge,
    SearchKnowledgeRepository,
)
from shed_agent.RAG.type.chatmanage import (
    ChatManage,
    EventType,
    PipelineRequest,
    PipelineState,
    build_retrieval_pipeline,
)
from shed_agent.RAG.type.qa import ExecutionContext, SearchTarget
from shed_agent.RAG.type.rerank import (
    PipelineRerankOptions,
    RerankDiagnostics,
    RerankOptions,
    RerankOutcome,
)

logger = logging.getLogger(__name__)

_YEAR_RE = re.compile(r"\b(19\d{2}|20\d{2})\b")
_MAX_NOTICE_CHARS = 256
_DEGRADED_RERANK_OUTCOMES = frozenset(
    {
        RerankOutcome.THRESHOLD_DEGRADED,
        RerankOutcome.ALL_BELOW_THRESHOLD,
        RerankOutcome.FALLBACK_TOP1,
    }
)

FilterStatus = Literal["none", "applied", "no_matches", "unsupported"]


def _retrieval_failure(
    error: Exception, tool_call_id: str | None, kb_ids: Sequence[str], *, configured: bool = True,
) -> ToolResult:
    failure = ResearchError.from_exception(error)
    return ToolResult(
        ok=False, error=str(failure),
        meta={
            "tool_call_id": tool_call_id or "", "citations": {},
            "diagnostics": {
                "configured": configured, "hit_count": 0, "effective_kb_ids": list(kb_ids),
                "error_code": failure.code, "retryable": failure.retryable,
            },
        },
    )


class SearchPapersArgs(BaseModel):
    """`search_papers` 工具的严格入参模型（直接复用 `SEARCH_PAPERS_PARAM_DESCRIPTIONS` 生成 JSON Schema）。"""

    model_config = ConfigDict(extra="forbid")

    query: str = Field(..., description=SEARCH_PAPERS_PARAM_DESCRIPTIONS["query"])
    keyword_query_en: str = Field(
        default="",
        description=SEARCH_PAPERS_PARAM_DESCRIPTIONS["keyword_query_en"],
    )
    kb_ids: list[str] = Field(
        default_factory=list,
        description=SEARCH_PAPERS_PARAM_DESCRIPTIONS["kb_ids"],
    )
    paper_ids: list[str] = Field(
        default_factory=list,
        description=SEARCH_PAPERS_PARAM_DESCRIPTIONS["paper_ids"],
    )
    tags: list[str] = Field(
        default_factory=list,
        description=SEARCH_PAPERS_PARAM_DESCRIPTIONS["tags"],
    )
    year_range: tuple[int, int] | None = Field(
        default=None,
        description=SEARCH_PAPERS_PARAM_DESCRIPTIONS["year_range"],
    )
    use_web: bool = Field(
        default=False,
        description=SEARCH_PAPERS_PARAM_DESCRIPTIONS["use_web"],
    )


@dataclass(frozen=True, slots=True, kw_only=True)
class SearchPapersConfig:
    """`search_papers` 检索核运行配置。"""

    default_kb_ids: tuple[str, ...] = ()
    match_count: int = 20
    rerank_top_k: int = 6
    vector_threshold: float = 0.0
    keyword_threshold: float = 0.0
    rerank_model_id: str = ""
    rerank_threshold: float | None = None
    enable_rerank: bool = True
    parent_slot_aggregation: bool = False
    citations_enabled: bool = True
    use_parallel_search: bool = True
    bilingual_precompute_embedding: bool = True
    max_context_images: int = MAX_CONTEXT_IMAGES
    language: str = "zh-CN"
    web_search_provider_id: str = ""
    web_search_max_results: int = 5
    web_search_include_date: bool = True
    web_fetch_top_n: int = 3
    # 默认关闭管道内字符串扩搜，把低召回语义补搜留给主 Agent
    enable_query_expansion: bool = False
    disable_vector_match: bool = False
    disable_keywords_match: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class _ScopeResolution:
    paper_ids: tuple[str, ...]
    notices: tuple[str, ...]
    filter_status: FilterStatus
    unsupported_filters: tuple[str, ...] = ()
    year_filtered_upfront: bool = False
    out_of_scope_paper_ids: tuple[str, ...] = ()


def _parse_json_mapping(raw: Any) -> Mapping[str, Any]:
    if isinstance(raw, Mapping):
        return raw
    if isinstance(raw, (str, bytes)) and raw:
        try:
            loaded = json.loads(raw)
        except Exception:
            return {}
        if isinstance(loaded, Mapping):
            return loaded
    return {}


def _extract_year_from_mapping(data: Mapping[str, Any]) -> int | None:
    for key in ("year", "publication_year", "pub_year", "published_year", "published", "published_at", "date"):
        val = data.get(key)
        if val is None:
            continue
        if isinstance(val, int) and 1900 <= val <= 2099:
            return val
        match = _YEAR_RE.search(str(val))
        if match:
            return int(match.group(1))
    return None


def _extract_knowledge_year(item: SearchKnowledge) -> int | None:
    for raw in (item.custom_metadata, item.metadata):
        year = _extract_year_from_mapping(_parse_json_mapping(raw))
        if year is not None:
            return year
    return None


def _extract_knowledge_tags(item: SearchKnowledge) -> set[str]:
    tags: set[str] = set()
    for raw in (item.custom_metadata, item.metadata):
        data = _parse_json_mapping(raw)
        for key in ("tags", "tag_ids", "tag", "tag_id", "shelves", "topics"):
            val = data.get(key)
            if isinstance(val, str):
                tags.update(part.strip().casefold() for part in re.split(r"[,;，；\s]+", val) if part.strip())
            elif isinstance(val, Sequence) and not isinstance(val, (bytes, bytearray)):
                tags.update(str(part).strip().casefold() for part in val if str(part).strip())
    return tags


def _extract_result_year(row: SearchResult) -> int | None:
    if row.metadata:
        year = _extract_year_from_mapping(row.metadata)
        if year is not None:
            return year
    chunk_meta = _parse_json_mapping(row.chunk_metadata)
    return _extract_year_from_mapping(chunk_meta)


def _format_locator_brief(locators: SourceLocators | None) -> str:
    """从 SourceLocator 提取给人/模型阅读的简洁位置提示（不暴露原始 bbox 与本地路径）。"""
    if not locators:
        return ""
    pages = sorted({loc.page for loc in locators if loc.page > 0})
    sections = [loc.title.strip() for loc in locators if loc.title and loc.title.strip()]
    parts: list[str] = []
    if pages:
        parts.append(f"p.{pages[0]}" if len(pages) == 1 else f"pp.{pages[0]}-{pages[-1]}")
    if sections:
        parts.append(sections[0])
    return ", ".join(parts)


@dataclass(frozen=True, slots=True, kw_only=True)
class _ExtractedContextImage:
    """保留原始图块身份（`chunk_id` / `url` / 所在结果行号）的已提取上下文图片。"""

    image: PreparedImage
    row_index: int
    chunk_id: str
    knowledge_base_id: str
    url: str


@dataclass(frozen=True, slots=True, kw_only=True)
class _FormattedImageBinding:
    """单张附图的展示标签与已核实引文句柄列表（标签仅用于显示，句柄直接由图块核实传递）。"""

    label: str
    handles: tuple[str, ...] = ()


class _EvidenceText:
    """按完整块使用工具的字节和行数预算，预留截断提示本身的空间。"""

    _NOTICE = "[Output truncated: oversized passages or notes omitted.]"

    def __init__(self) -> None:
        self.parts: list[str] = []
        self.bytes_left = DEFAULT_TOOL_MAX_BYTES - len(self._NOTICE.encode("utf-8"))
        self.lines_left = DEFAULT_TOOL_MAX_LINES - len(self._NOTICE.splitlines())
        self.truncated = False

    @staticmethod
    def cost(block: str) -> tuple[int, int]:
        part = block + "\n\n"
        return len(part.encode("utf-8", errors="replace")), len(part.splitlines())

    def fits(self, block: str) -> bool:
        size, lines = self.cost(block)
        return size <= self.bytes_left and lines <= self.lines_left

    def append(self, block: str, *, reserve: str = "") -> bool:
        size, lines = self.cost(block)
        extra_size, extra_lines = self.cost(reserve) if reserve else (0, 0)
        if size + extra_size > self.bytes_left or lines + extra_lines > self.lines_left:
            self.truncated = True
            return False
        self.parts.append(block + "\n\n")
        self.bytes_left -= size
        self.lines_left -= lines
        return True

    def render(self) -> str:
        body = "".join(self.parts)
        return body + self._NOTICE if self.truncated else body.removesuffix("\n\n")


def _is_original_source(src: SearchResult, row: SearchResult, *, image_attached: bool) -> bool:
    """仅判断当前工具能否提供原文或原图，不对回答的语义作判断。"""
    if (src.content_rewritten or not src.id.strip() or not src.knowledge_id.strip()
            or not src.knowledge_base_id.strip() or src.knowledge_id != row.knowledge_id
            or src.knowledge_base_id != row.knowledge_base_id):
        return False
    primary = src.primary_source
    if primary is not None and (
        (src.knowledge_base_id, src.knowledge_id, src.id, src.chunk_type, src.content)
        != (primary.knowledge_base_id, primary.knowledge_id, primary.chunk_id, primary.chunk_type, primary.text)
    ):
        return False
    if src.chunk_type == "image_vector":
        return image_attached
    # 兼容旧检索适配器未标类型的纯文本。显式标注的生成块均不能作为原文。
    return src.chunk_type in ("text", "") and bool(src.content.strip())


def _hint(kind: str, text: str) -> str:
    """图片元数据与相应的识别子块使用相同标签，便于去重。"""
    label = {"image_caption": "**Image caption:**", "image_ocr": "**Image text (OCR):**"}
    return f"{label.get(kind, (kind or 'unverified') + ':')} {text.strip()}"


def _image_notes(raw: str) -> list[str]:
    """OCR 与生成图注只放在独立的辅助信息区。"""
    if not raw:
        return []
    try:
        infos = image_infos(raw)
    except ValueError:
        return []
    return [
        _hint(kind, text)
        for info in infos
        for kind, text in (("image_caption", info.caption), ("image_ocr", info.ocr_text))
        if text.strip()
    ]


async def _extract_context_images(
    results: Sequence[SearchResult],
    image_reader: ImageLoader | None,
    *,
    max_images: int = MAX_CONTEXT_IMAGES,
) -> list[_ExtractedContextImage]:
    """按 `image_evidence.context_images` 相同规则提取图片，但完整保留每张图自身的原始 `chunk_id` 与 `url`。"""
    extracted: list[_ExtractedContextImage] = []
    if image_reader is None or max_images <= 0:
        return extracted
    seen: set[tuple[str, str]] = set()
    for row_idx, row in enumerate(results):
        if not is_image_evidence(row):
            continue
        captured = ImageSearchResult.from_result(capture_image_evidence(row))
        for ref in captured.matched_images:
            key = (ref.knowledge_base_id, ref.url)
            if not ref.url or key in seen:
                continue
            seen.add(key)
            original = replace(
                captured,
                id=ref.chunk_id,
                knowledge_base_id=ref.knowledge_base_id,
                image_info=json.dumps([{"url": ref.url}]),
            )
            try:
                prepared = prepare_image(await image_reader(original), VISION_IMAGE_LIMITS)
            except Exception:
                logger.warning("cannot prepare context image for chunk %s", ref.chunk_id, exc_info=True)
                continue
            extracted.append(
                _ExtractedContextImage(
                    image=prepared,
                    row_index=row_idx,
                    chunk_id=ref.chunk_id,
                    knowledge_base_id=ref.knowledge_base_id,
                    url=ref.url,
                )
            )
            if len(extracted) == max_images:
                return extracted
    return extracted


def _extract_image_urls_from_info(raw_image_info: str) -> tuple[str, ...]:
    if not raw_image_info:
        return ()
    try:
        infos = image_infos(raw_image_info)
    except ValueError:
        return ()
    urls: list[str] = []
    for info in infos:
        for candidate in (info.url, info.original_url):
            cleaned = candidate.strip()
            if cleaned and cleaned not in urls:
                urls.append(cleaned)
    return tuple(urls)


_SourceKey = tuple[str, str, str]


def _source_key(src: SearchResult) -> _SourceKey:
    return src.knowledge_base_id, src.knowledge_id, src.id


def _contains_image(content: str, url: str) -> bool:
    """复用入库时的图片语法，排除代码示例、普通超链接和纯文本 URL。"""
    visible = without_code_literals(content)
    if any(html.unescape(m["src"].strip()) == url for m in HTML_IMAGE_SRC.finditer(visible)):
        return True
    for _, start, end in scan_markdown_image_targets(visible):
        if split_markdown_image_target(content[start:end], {url}) is not None:
            return True
    return False


def _figure_source(row: SearchResult, img: _ExtractedContextImage) -> _SourceKey | None:
    """截断前先核对图片地址，再优先匹配原图 ID，或回退到唯一引用该图的正文。"""
    if not img.url.strip() or not img.knowledge_base_id.strip() or img.knowledge_base_id != row.knowledge_base_id:
        return None
    matches: set[_SourceKey] = set()
    for src in row.citable_sources:
        direct = src.id == img.chunk_id
        in_info = img.url in _extract_image_urls_from_info(src.image_info)
        if not _is_original_source(src, row, image_attached=direct and in_info):
            continue
        if not in_info and not _contains_image(src.content, img.url):
            continue
        if direct:
            return _source_key(src)
        matches.add(_source_key(src))
    return next(iter(matches)) if len(matches) == 1 else None


def _retrieval_notes(
    notices: Sequence[str], diagnostics: RerankDiagnostics | None, truncated_before: int | None, count: int,
) -> list[str]:
    notes = list(notices)
    if diagnostics is not None:
        if diagnostics.outcome in _DEGRADED_RERANK_OUTCOMES:
            notes.append(
                f"Relevance degraded ({diagnostics.outcome.value}, top_score={diagnostics.top_score:.3f}); "
                "if evidence is weak or incomplete, run at most 1-2 refined follow-up searches with alternative "
                "terms or check the library catalogue."
            )
        elif diagnostics.outcome in (RerankOutcome.MODEL_UNAVAILABLE, RerankOutcome.MODEL_ERROR):
            notes.append(
                f"Reranker unavailable ({diagnostics.outcome.value}); results are in hybrid retrieval order."
            )
    if truncated_before is not None and truncated_before > count:
        notes.append(f"Showing top {count} of {truncated_before} merged candidates.")
    return notes


def _required_sections(
    figures: Sequence[tuple[str, _SourceKey | None]],
    handles: Mapping[_SourceKey, str],
    notices: Sequence[str],
    *,
    has_hits: bool,
) -> tuple[str, list[_FormattedImageBinding]]:
    """同一份绑定同时生成必需的文本提示和图片标签。"""
    parts: list[str] = []
    if not has_hits:
        parts.append(
            "No matching passages were found in the selected paper library. "
            "An empty search never proves absence; consider retrying once with broader/synonym English terms, "
            "relaxing filters, or inspecting the paper catalogue."
        )
    elif not handles:
        parts.append("No citable passage or figure was retained. Use any clues below only to refine the search.")

    bindings: list[_FormattedImageBinding] = []
    for idx, (title, key) in enumerate(figures, 1):
        handle = handles.get(key) if key else None
        tag = f"[{handle}]" if handle else "未核实来源"
        parts.append(f"- Figure {idx} corresponds to {tag} ({title})")
        bindings.append(_FormattedImageBinding(
            label=f"检索图表，对应 {tag}（{title}）", handles=(handle,) if handle else (),
        ))
    if notices:
        parts.append("Retrieval notices:\n" + "\n".join(f"- {note}" for note in notices))
    return "\n\n".join(parts), bindings


def _is_signal_cancelled(signal: Any | None) -> bool:
    if signal is None:
        return False
    is_canc = getattr(signal, "is_cancelled", None)
    return bool(is_canc() if callable(is_canc) else getattr(signal, "cancelled", False))


class SearchPapersRuntime:
    """`search_papers` 的无状态检索执行器，负责装配并调度 WeKnora 5 阶段纯检索核。"""

    def __init__(
        self,
        *,
        search_service: DocumentSearch | TargetSearchService | None = None,
        chunk_repo: SearchChunkRepository | None = None,
        knowledge_repo: SearchKnowledgeRepository | QAKnowledgeRepository | None = None,
        kb_repo: RerankKnowledgeBaseService | KnowledgeBaseRepository | None = None,
        rerank_models: RerankModelService | None = None,
        web_search_service: WebSearchService | None = None,
        web_fetch_plugin: PluginWebFetch | None = None,
        extra_recall_plugins: Sequence[Plugin] = (),
        event_manager: EventManager | None = None,
        image_reader: ImageLoader | None = None,
        citation_registry: CitationRegistry | None = None,
        default_kb_ids_provider: Callable[[], Sequence[str]] | None = None,
        tag_resolver: Callable[[Sequence[str], Sequence[str]], Awaitable[Sequence[str]]] | None = None,
        config: SearchPapersConfig | None = None,
        tracer: RetrieveTracer | None = None,
        conversation_config: ConversationConfig | None = None,
    ) -> None:
        self.config = config or SearchPapersConfig()
        # 本工具的召回阶段会清空 rerank，由 CHUNK_RERANK 统一执行一次。
        if isinstance(search_service, HybridSearchService):
            if rerank_models is None:
                rerank_models = search_service.rerank_models
            # 分别继承服务、模型和阈值。请求级 0.0 表示用户明确要求保留零分候选。
            self.config = replace(
                self.config,
                rerank_model_id=self.config.rerank_model_id or search_service.rerank_model_id,
                rerank_threshold=(search_service.rerank_threshold if self.config.rerank_threshold is None
                                  else self.config.rerank_threshold),
            )
        self.search_service = search_service
        self.chunk_repo = chunk_repo
        self.knowledge_repo = knowledge_repo
        self.kb_repo = kb_repo
        self.rerank_models = rerank_models
        self.web_search_service = web_search_service
        self.web_fetch_plugin = web_fetch_plugin
        self.citation_registry = citation_registry
        self.default_kb_ids_provider = default_kb_ids_provider
        self.tag_resolver = tag_resolver
        self.tracer = tracer or LogTracer()
        self.image_reader = self._resolve_image_reader(image_reader, search_service, kb_repo)
        self._search_plugin: PluginSearch | None = None

        if event_manager is not None:
            self.event_manager = event_manager
        else:
            if search_service is None:
                raise ValueError("SearchPapersRuntime requires either `event_manager` or `search_service`.")
            self.event_manager = self._build_default_event_manager(
                search_service=search_service,
                chunk_repo=chunk_repo,
                knowledge_repo=knowledge_repo,
                kb_repo=kb_repo,
                rerank_models=rerank_models,
                web_search_service=web_search_service,
                web_fetch_plugin=web_fetch_plugin,
                extra_recall_plugins=tuple(extra_recall_plugins),
                conversation_config=conversation_config or ConversationConfig(),
            )

    @staticmethod
    def _resolve_image_reader(
        explicit: ImageLoader | None,
        search_service: object | None,
        kb_repo: object | None,
    ) -> ImageLoader | None:
        if explicit is not None:
            return explicit
        if search_service is not None and isinstance(search_service, ChunkImageReader):
            return search_service.read_chunk_image
        if kb_repo is not None and callable(getattr(kb_repo, "get_knowledge_base_by_id", None)):
            return KnowledgeImageReader(kb_repo)  # type: ignore[arg-type]
        return None

    def _build_default_event_manager(
        self,
        *,
        search_service: DocumentSearch | TargetSearchService,
        chunk_repo: SearchChunkRepository | None,
        knowledge_repo: SearchKnowledgeRepository | None,
        kb_repo: RerankKnowledgeBaseService | KnowledgeBaseRepository | None,
        rerank_models: RerankModelService | None,
        web_search_service: WebSearchService | None,
        web_fetch_plugin: PluginWebFetch | None,
        extra_recall_plugins: tuple[Plugin, ...],
        conversation_config: ConversationConfig,
    ) -> EventManager:
        """按方案装配 WeKnora 纯 5 阶段检索核，明确不注册对话历史/查询理解/流式生成插件。"""
        search_plugin = PluginSearch(
            knowledge_base_service=search_service,
            knowledge_service=knowledge_repo,
            config=conversation_config,
            web_search_service=web_search_service,
            tracer=self.tracer,
        )
        self._search_plugin = search_plugin
        search_parallel = PluginSearchParallel(
            search_plugin=search_plugin,
            knowledge_base_service=search_service,
            knowledge_service=knowledge_repo,
            config=conversation_config,
            web_search_service=web_search_service,
            chunk_repo=chunk_repo,
            knowledge_repo=knowledge_repo,
            additional_recall_plugins=extra_recall_plugins,
        )
        rerank_kb_service = (
            kb_repo
            if kb_repo is not None
            else (search_service if isinstance(search_service, RerankKnowledgeBaseService) else None)
        )
        rerank_plugin = PluginRerank(
            model_service=rerank_models,
            kb_service=rerank_kb_service,
            load_image=self.image_reader,
            tracer=self.tracer,
        )
        merge_plugin = PluginMerge(chunk_repo=chunk_repo)
        filter_plugin = PluginFilterTopK()

        manager = EventManager()
        PipelinePlugins(
            search=search_plugin,
            search_parallel=search_parallel,
            rerank=rerank_plugin,
            web_fetch=web_fetch_plugin,
            merge=merge_plugin,
            filter_top_k=filter_plugin,
        ).register(manager)
        return manager

    async def _list_kb_knowledge(self, kb_ids: Sequence[str]) -> list[SearchKnowledge]:
        """当仓储支持按库枚举文档时，获取候选论文元数据以支持标签/年份前置收敛。"""
        if self.knowledge_repo is None or not callable(
            getattr(self.knowledge_repo, "list_knowledge_by_knowledge_base_id", None)
        ):
            return []
        collected: list[SearchKnowledge] = []
        for kb_id in kb_ids:
            rows = await self.knowledge_repo.list_knowledge_by_knowledge_base_id(kb_id)  # type: ignore[union-attr]
            collected.extend(row for row in rows if row is not None)
        return collected

    async def _narrow_paper_scope(
        self,
        kb_ids: tuple[str, ...],
        paper_ids: tuple[str, ...],
        tags: tuple[str, ...],
        year_range: tuple[int, int] | None,
    ) -> _ScopeResolution:
        """在召回前对 `kb_ids`、`paper_ids`、`tags` 与 `year_range` 取严格交集。

        策略（fail-closed）：
        - `kb_ids` 与 `paper_ids` 同时给出时，仅保留归属于 `kb_ids` 内的论文，绝不越界查外库；
        - `tags` 缺少 `tag_resolver` 且仓储无任何标签元数据时，返回 `unsupported` 而非回退全库；
        - `year_range` 在仓储有年份元数据时前置严格过滤；若仓储无年份元数据，交由后置检查
          （若命中块同样无年份元数据，同样返回 `unsupported`，绝不泄漏范围外结果）。
        """
        notices: list[str] = []
        narrowed = paper_ids
        out_of_scope: list[str] = []
        unsupported_filters: list[str] = []
        year_filtered_upfront = False
        had_scope_filter = bool(paper_ids or tags or year_range is not None)

        # 1. 显式 kb_ids 与 paper_ids 严格取交集，禁止越界查其他知识库
        if kb_ids and narrowed and self.knowledge_repo is not None:
            allowed_kbs = set(kb_ids)
            docs = await self.knowledge_repo.get_knowledge_by_ids(narrowed)
            by_id = {doc.id: doc for doc in docs if doc is not None}
            in_scope: list[str] = []
            for pid in narrowed:
                doc = by_id.get(pid)
                if doc is not None and doc.knowledge_base_id.strip() in allowed_kbs:
                    in_scope.append(pid)
                else:
                    out_of_scope.append(pid)
            if not in_scope:
                return _ScopeResolution(
                    paper_ids=(),
                    notices=(
                        f"None of the requested paper_ids={list(narrowed)} belong to the selected "
                        f"knowledge bases {list(kb_ids)}.",
                    ),
                    filter_status="no_matches",
                    out_of_scope_paper_ids=tuple(out_of_scope),
                )
            if out_of_scope:
                notices.append(
                    f"Excluded paper_ids outside selected knowledge bases {list(kb_ids)}: {out_of_scope}."
                )
            narrowed = tuple(in_scope)

        # 2. 处理 tags 过滤（严格失败关闭，绝不降级返回未过滤全库结果）
        if tags:
            if self.tag_resolver is not None:
                resolved = unique_ids(await self.tag_resolver(tags, kb_ids))
                if kb_ids and resolved and self.knowledge_repo is not None:
                    # 防止 tag_resolver 返回的 paper_id 越出显式 kb_ids 作用域
                    resolved_docs = await self.knowledge_repo.get_knowledge_by_ids(resolved)
                    allowed_kbs = set(kb_ids)
                    resolved = unique_ids(
                        [d.id for d in resolved_docs if d is not None and d.knowledge_base_id in allowed_kbs]
                    )
                if not resolved:
                    return _ScopeResolution(
                        paper_ids=(),
                        notices=(f"No papers matched tags={list(tags)}.",),
                        filter_status="no_matches",
                        out_of_scope_paper_ids=tuple(out_of_scope),
                    )
                if narrowed:
                    intersected = tuple(pid for pid in narrowed if pid in set(resolved))
                    if not intersected:
                        return _ScopeResolution(
                            paper_ids=(),
                            notices=(f"No papers matched both paper_ids and tags={list(tags)}.",),
                            filter_status="no_matches",
                            out_of_scope_paper_ids=tuple(out_of_scope),
                        )
                    narrowed = intersected
                else:
                    narrowed = resolved
            else:
                docs: list[SearchKnowledge] = []
                if narrowed and self.knowledge_repo is not None:
                    docs = [d for d in await self.knowledge_repo.get_knowledge_by_ids(narrowed) if d is not None]
                elif kb_ids:
                    docs = await self._list_kb_knowledge(kb_ids)

                docs_with_tags = [doc for doc in docs if _extract_knowledge_tags(doc)]
                if docs_with_tags:
                    wanted_tags = {t.casefold() for t in tags}
                    matched = unique_ids(
                        [doc.id for doc in docs_with_tags if _extract_knowledge_tags(doc) & wanted_tags]
                    )
                    if narrowed:
                        matched = tuple(pid for pid in narrowed if pid in set(matched))
                    if not matched:
                        return _ScopeResolution(
                            paper_ids=(),
                            notices=(f"No papers matched tags={list(tags)}.",),
                            filter_status="no_matches",
                            out_of_scope_paper_ids=tuple(out_of_scope),
                        )
                    narrowed = matched
                else:
                    unsupported_filters.append("tags")

        # 3. 处理 year_range 前置过滤（若仓储可读取论文年份元数据）
        if year_range is not None:
            start_year, end_year = year_range
            candidate_docs: list[SearchKnowledge] = []
            if narrowed and self.knowledge_repo is not None:
                candidate_docs = [
                    d for d in await self.knowledge_repo.get_knowledge_by_ids(narrowed) if d is not None
                ]
            elif kb_ids:
                candidate_docs = await self._list_kb_knowledge(kb_ids)

            docs_with_year = [
                (doc, year) for doc in candidate_docs if (year := _extract_knowledge_year(doc)) is not None
            ]
            if docs_with_year:
                year_filtered_upfront = True
                matched_ids = unique_ids([doc.id for doc, year in docs_with_year if start_year <= year <= end_year])
                if narrowed:
                    matched_ids = tuple(pid for pid in narrowed if pid in set(matched_ids))
                if not matched_ids:
                    if unsupported_filters:
                        return _ScopeResolution(
                            paper_ids=(),
                            notices=tuple(notices),
                            filter_status="unsupported",
                            unsupported_filters=tuple(unsupported_filters),
                            year_filtered_upfront=True,
                            out_of_scope_paper_ids=tuple(out_of_scope),
                        )
                    return _ScopeResolution(
                        paper_ids=(),
                        notices=(
                            f"No papers in the selected scope have publication year within [{start_year}, {end_year}].",
                        ),
                        filter_status="no_matches",
                        year_filtered_upfront=True,
                        out_of_scope_paper_ids=tuple(out_of_scope),
                    )
                narrowed = matched_ids
            elif unsupported_filters:
                # tags 已确认无法执行，且仓储也无年份元数据时，一并标注 year_range 无法前置执行
                unsupported_filters.append("year_range")

        if unsupported_filters:
            return _ScopeResolution(
                paper_ids=(),
                notices=tuple(notices),
                filter_status="unsupported",
                unsupported_filters=tuple(dict.fromkeys(unsupported_filters)),
                year_filtered_upfront=year_filtered_upfront,
                out_of_scope_paper_ids=tuple(out_of_scope),
            )

        return _ScopeResolution(
            paper_ids=narrowed,
            notices=tuple(notices),
            filter_status="applied" if had_scope_filter else "none",
            year_filtered_upfront=year_filtered_upfront,
            out_of_scope_paper_ids=tuple(out_of_scope),
        )

    async def _resolve_targets(
        self,
        kb_ids: tuple[str, ...],
        paper_ids: tuple[str, ...],
    ) -> tuple[SearchTarget, ...]:
        """构建检索目标：严格受 `kb_ids` 约束；显式限定 `paper_ids` 时仅按文档级目标检索。"""
        allowed_kbs = set(kb_ids)
        if paper_ids:
            if self.knowledge_repo is not None:
                targets = await build_search_targets((), paper_ids, self.knowledge_repo, strict=True)
                if allowed_kbs:
                    targets = tuple(t for t in targets if t.knowledge_base_id in allowed_kbs)
                if targets:
                    return targets
                # knowledge_repo 存在但没有任何 paper 落入 allowed_kbs 时，禁止回退查外库或猜测库归属
                return ()
            if len(kb_ids) == 1:
                return (SearchTarget("knowledge", kb_ids[0], paper_ids, True),)
            return tuple(SearchTarget("knowledge", kb_id, paper_ids, True) for kb_id in kb_ids)
        return await build_search_targets(kb_ids, (), self.knowledge_repo)

    async def _maybe_precompute_semantic_embedding(
        self,
        targets: Sequence[SearchTarget],
        semantic_query: str,
        keyword_query_en: str,
    ) -> tuple[float, ...] | None:
        """零改动双语检索关键步骤：中文提问时预先用 `query` 算向量，令 `query_text` 专供英文 BM25。"""
        if not self.config.bilingual_precompute_embedding or self.config.disable_vector_match:
            return None
        if not targets or semantic_query == keyword_query_en:
            return None
        if self.search_service is None or not isinstance(self.search_service, TargetSearchService):
            return None
        kb_ids = tuple(target.knowledge_base_id for target in targets)
        try:
            rows = await self.search_service.get_knowledge_bases_by_ids(kb_ids)
            anchor = embedding_anchor(targets, {kb.id: kb for kb in rows if kb is not None})
            if anchor is None:
                return None
            vector = await self.search_service.get_query_embedding(anchor, semantic_query)
            return tuple(vector) if vector else None
        except Exception:
            logger.warning(
                "search_papers bilingual query embedding precompute failed for kbs=%s; delegating to pipeline fallback",
                kb_ids,
                exc_info=True,
            )
            return None

    async def _build_rerank_options(self) -> RerankOptions | None:
        if not self.config.enable_rerank:
            return RerankOptions(enabled=False)
        model_id = self.config.rerank_model_id
        if not model_id and self.rerank_models is not None:
            model_id, _ = await resolve_rerank_model(self.rerank_models, "", "")
        if not model_id:
            return None
        return PipelineRerankOptions(
            enabled=True,
            model_id=model_id,
            threshold=self.config.rerank_threshold,
            top_k=self.config.rerank_top_k,
        )

    def _format_evidence_and_citations(
        self,
        results: Sequence[SearchResult],
        *,
        image_positions: Sequence[int] = (),
        extracted_images: Sequence[_ExtractedContextImage] = (),
        notices: Sequence[str] = (),
        diagnostics: RerankDiagnostics | None = None,
        truncated_before: int | None = None,
    ) -> tuple[str, dict[str, dict[str, Any]], list[str]]:
        """向后兼容封装：返回 `(证据文本, 侧信道引文字典, 展示用图片标签列表)`。"""
        text, citations_meta, bindings = self._format_evidence_bundle(
            results,
            image_positions=image_positions,
            extracted_images=extracted_images,
            notices=notices,
            diagnostics=diagnostics,
            truncated_before=truncated_before,
        )
        return text, citations_meta, [binding.label for binding in bindings]

    def _format_evidence_bundle(
        self,
        results: Sequence[SearchResult],
        *,
        image_positions: Sequence[int] = (),
        extracted_images: Sequence[_ExtractedContextImage] = (),
        notices: Sequence[str] = (),
        diagnostics: RerankDiagnostics | None = None,
        truncated_before: int | None = None,
    ) -> tuple[str, dict[str, dict[str, Any]], list[_FormattedImageBinding]]:
        """以单个原始子块为预算单位。预留句柄只用于排版，完整保留的材料才生成引文。"""
        output = _EvidenceText()
        registry = self.citation_registry or CitationRegistry()
        emitted: dict[_SourceKey, str] = {}
        citations_meta: dict[str, dict[str, Any]] = {}
        notes: list[str] = []

        # 先确定归属，绑定时只查本次成功输出的句柄。兼容的行号参数无法证明单张图片的来源。
        positions = [img.row_index for img in extracted_images] if extracted_images else image_positions
        figures: list[tuple[str, _SourceKey | None]] = []
        figure_by_source: dict[_SourceKey, int] = {}
        for idx, pos in enumerate(positions):
            row = results[pos] if 0 <= pos < len(results) else None
            key = _figure_source(row, extracted_images[idx]) if row is not None and extracted_images else None
            figures.append((row.knowledge_title if row and row.knowledge_title else "Untitled", key))
            if key is not None:
                # 同一原图只随工具返回一次，所有重叠窗口共享已核实的归属。
                figure_by_source.setdefault(key, idx + 1)

        diagnostics_text = _retrieval_notes(notices, diagnostics, truncated_before, len(results))
        for idx, note in enumerate(diagnostics_text):
            if len(note) > _MAX_NOTICE_CHARS:
                diagnostics_text[idx] = note[:_MAX_NOTICE_CHARS - 3] + "..."
                output.truncated = True
        required, bindings = _required_sections(figures, emitted, diagnostics_text, has_hits=bool(results))
        if not output.fits(required):
            # 过长的论文标题或范围列表不能挤掉整条诊断与图片归属。
            output.truncated = True
            figures = [(" ".join(title.split())[:80], key) for title, key in figures]
            diagnostics_text = [" ".join(note.split()) for note in diagnostics_text]
            required, bindings = _required_sections(figures, emitted, diagnostics_text, has_hits=bool(results))

        for row in results:
            title = row.knowledge_title or "Untitled"
            sources = row.citable_sources
            hints = _image_notes(row.image_info)
            if not sources and row.content.strip():
                hints.append(_hint(row.chunk_type, row.content))
            for src in sources:
                key = _source_key(src)
                if key in emitted:
                    continue
                if src.image_info != row.image_info:
                    hints.extend(_image_notes(src.image_info))
                figure = figure_by_source.get(key)
                verified = _is_original_source(src, row, image_attached=figure is not None)
                if not verified:
                    if src.content.strip():
                        hints.append(_hint(src.chunk_type, src.content))
                    continue
                # 检索可能把 OCR 补进弱页定位的 quote。引用使用补全前的原始定位。
                if src.primary_source is not None:
                    src = replace(src, source_locators=src.primary_source.source_locators)
                if src.chunk_type == "image_vector":
                    # 向量子块的 content 来自识别文字。此句柄只指向随工具返回的原图。
                    src = replace(src, content="")
                    body = f"Attached figure {figure}"
                else:
                    body = src.content
                handle = registry.reserve_handle(src)
                header = self._format_chunk_header(
                    handle, src, _format_locator_brief(src.source_locators),
                    title_override=title, score_override=row.score,
                )
                # 首条引文会移除无引文提示，图片归属也可能由未核实变为 [cN]。按实际文案试算。
                trial_required, trial_bindings = required, bindings
                if not emitted or figure is not None:
                    trial_required, trial_bindings = _required_sections(
                        figures, {**emitted, key: handle}, diagnostics_text, has_hits=True,
                    )
                if not output.append(f"{header}\n{body}", reserve=trial_required):
                    continue
                entry = CitationEntry.from_search_result(handle, src, verified=verified)
                citations_meta[handle] = entry.to_dict()
                emitted[key] = handle
                required, bindings = trial_required, trial_bindings

            if hints:
                notes.append(f"[Unverified Context — do not cite] | {title}\n" + "\n".join(dict.fromkeys(hints)))

        if required and not output.append(required):
            # 仅在必要提示本身超限时触发，绝不返回文本中没有的图片句柄。
            bindings = [_FormattedImageBinding(label="检索图表，未核实来源") for _ in figures]
            output.append("No citable passage or figure was retained. Retrieval notices: output budget exceeded.")
        for note in notes:
            output.append(note)
        return output.render(), citations_meta, bindings

    @staticmethod
    def _format_chunk_header(
        handle: str,
        row: SearchResult,
        loc_str: str,
        *,
        include_title: bool = True,
        title_override: str | None = None,
        score_override: float | None = None,
    ) -> str:
        parts = [f"[{handle}]"]
        if include_title:
            parts.append(title_override or row.knowledge_title or "Untitled")
        if row.context_header:
            parts.append(row.context_header.strip())
        if loc_str:
            parts.append(loc_str)
        if row.chunk_type and row.chunk_type != "text":
            parts.append(f"type={row.chunk_type}")
        if include_title:
            score = row.score if score_override is None else score_override
            parts.append(f"score={score:.3f}")
        return " | ".join(parts)

    async def execute(
        self,
        *,
        query: str,
        keyword_query_en: str = "",
        paper_ids: Sequence[str] = (),
        tags: Sequence[str] = (),
        year_range: tuple[int, int] | None = None,
        use_web: bool = False,
        kb_ids: Sequence[str] = (),
        signal: Any | None = None,
        on_update: Callable[[Any], None] | None = None,
        tool_call_id: str | None = None,
    ) -> ToolResult:
        """执行一次完整的 `search_papers` 检索并返回多模态 `ToolResult` 与侧信道 `meta`。"""
        if _is_signal_cancelled(signal):
            return ToolResult(ok=False, error="Tool call interrupted by user")

        # 1. 双语检索查询契约校验（违规时返回软错误引导主 Agent 原地修正重试）
        try:
            normalized_query = validate_retrieval_query(query)
            effective_en = validate_english_keyword_query(normalized_query, keyword_query_en)
        except QueryContractError as exc:
            return ToolResult(
                ok=False,
                error=f"Invalid `search_papers` query contract: {exc} Please fix the query parameters and retry.",
            )

        if year_range is not None and year_range[0] > year_range[1]:
            return ToolResult(
                ok=False,
                error=f"Invalid `year_range`: start year ({year_range[0]}) must be <= end year ({year_range[1]}).",
            )

        provided_kb_ids = (
            unique_ids(self.default_kb_ids_provider()) if self.default_kb_ids_provider is not None else ()
        )
        effective_kb_ids = unique_ids(kb_ids) or provided_kb_ids or unique_ids(self.config.default_kb_ids)
        effective_paper_ids = unique_ids(paper_ids)
        effective_tags = unique_ids(tags)

        notices: list[str] = []
        effective_use_web = bool(use_web and self.web_search_service is not None
                                 and (self._search_plugin is None or self.config.web_search_provider_id.strip()))
        if use_web and not effective_use_web:
            notices.append(
                "Inline web search is not configured inside `search_papers`; returning local paper library results "
                "only (use external web/arXiv MCP tools if online lookup is needed)."
            )

        if not effective_kb_ids and not effective_paper_ids and not effective_use_web:
            return ToolResult(
                ok=False,
                error="No paper library (`default_kb_ids`) or `paper_ids` is configured for `search_papers`.",
            )

        # 2. 作用域交集与失败关闭筛选（严格区分 no_matches 与 unsupported，绝不返回范围外证据）
        try:
            scope = await self._narrow_paper_scope(
                effective_kb_ids, effective_paper_ids, effective_tags, year_range
            )
        except Exception as exc:
            return _retrieval_failure(exc, tool_call_id, effective_kb_ids)
        notices.extend(scope.notices)

        if scope.filter_status == "unsupported":
            unsupported_list = list(scope.unsupported_filters)
            return ToolResult(
                ok=False,
                error=(
                    f"Cannot execute requested scope filter(s) {unsupported_list}: the current paper repository "
                    "lacks the required tag/year metadata or index. Refusing to return unfiltered out-of-scope "
                    "results; retry without unsupported filters or populate paper metadata."
                ),
                meta={
                    "tool_call_id": tool_call_id or "",
                    "query": normalized_query,
                    "keyword_query_en": effective_en,
                    "citations": {},
                    "diagnostics": {
                        "hit_count": 0,
                        "filter_status": "unsupported",
                        "unsupported_filters": unsupported_list,
                        "out_of_scope_paper_ids": list(scope.out_of_scope_paper_ids),
                    },
                },
            )

        # 仅年份筛选耗尽了本地候选时，仍可检索网页。显式文献和标签的空交集继续短路。
        web_only = (
            scope.filter_status == "no_matches" and scope.year_filtered_upfront and effective_use_web
            and not effective_paper_ids and not effective_tags
        )
        if scope.filter_status == "no_matches" and not web_only:
            text, citations_meta, _ = self._format_evidence_and_citations((), notices=notices)
            return ToolResult(
                ok=True,
                data=text,
                meta={
                    "tool_call_id": tool_call_id or "",
                    "query": normalized_query,
                    "keyword_query_en": effective_en,
                    "citations": citations_meta,
                    "diagnostics": {
                        "hit_count": 0,
                        "filtered_empty": True,
                        "filter_status": "no_matches",
                        "out_of_scope_paper_ids": list(scope.out_of_scope_paper_ids),
                    },
                },
            )

        # 3. 复用 qa_resolution.build_search_targets 解析检索目标（并做 kb_ids 二次交集防护）
        # 空 paper_ids 配合非空 kb_ids 会触发整库检索，网页独查时须同时清空本地库范围。
        local_kb_ids = () if web_only else effective_kb_ids
        try:
            targets = await self._resolve_targets(local_kb_ids, scope.paper_ids)
        except Exception as exc:
            return _retrieval_failure(exc, tool_call_id, effective_kb_ids)

        if not targets and not effective_use_web:
            text, citations_meta, _ = self._format_evidence_and_citations(
                (),
                notices=[*notices, "No papers matched the intersection of the selected knowledge bases and paper_ids."],
            )
            return ToolResult(
                ok=True,
                data=text,
                meta={
                    "tool_call_id": tool_call_id or "",
                    "query": normalized_query,
                    "keyword_query_en": effective_en,
                    "citations": citations_meta,
                    "diagnostics": {
                        "hit_count": 0,
                        "filtered_empty": True,
                        "filter_status": "no_matches",
                        "out_of_scope_paper_ids": list(scope.out_of_scope_paper_ids),
                    },
                },
            )

        # 4. 零改动双语混合检索：中文查询预算向量，英文直译走 query_text 供 ES BM25 与精排使用
        precomputed_embedding = await self._maybe_precompute_semantic_embedding(
            targets, normalized_query, effective_en
        )
        search_params = SearchParams(
            query_text=effective_en,
            query_embedding=precomputed_embedding,
            vector_threshold=self.config.vector_threshold,
            keyword_threshold=self.config.keyword_threshold,
            match_count=self.config.match_count,
            disable_keywords_match=self.config.disable_keywords_match,
            disable_vector_match=self.config.disable_vector_match,
            knowledge_base_ids=local_kb_ids or None,
            knowledge_ids=scope.paper_ids or None,
            scope_tag_ids=effective_tags or None,
            skip_context_enrichment=True,
            rerank=await self._build_rerank_options(),
        )

        request = PipelineRequest(
            search=search_params,
            session_id=tool_call_id or "",
            search_targets=targets,
            enable_rerank=self.config.enable_rerank,
            rerank_top_k=self.config.rerank_top_k,
            parent_slot_aggregation=self.config.parent_slot_aggregation,
            citation_enabled=self.config.citations_enabled,
            enable_rewrite=False,
            enable_query_expansion=self.config.enable_query_expansion,
            web_search_enabled=effective_use_web,
            web_search_provider_id=self.config.web_search_provider_id,
            web_search_max_results=self.config.web_search_max_results,
            web_search_include_date=self.config.web_search_include_date,
            web_fetch_enabled=effective_use_web and self.web_fetch_plugin is not None,
            web_fetch_top_n=self.config.web_fetch_top_n,
            language=self.config.language,
        )

        # 5. 通过既有 build_retrieval_pipeline + EventManager 串接 5 阶段纯检索核
        chat = ChatManage(request=request, state=PipelineState())
        cancel_event = asyncio.Event()
        if _is_signal_cancelled(signal):
            cancel_event.set()
        exec_ctx = ExecutionContext(
            session_id=tool_call_id or "",
            language=self.config.language,
            cancelled=cancel_event,
        )

        stages = build_retrieval_pipeline(request, parallel=self.config.use_parallel_search)
        prefiltered_ids = frozenset(scope.paper_ids) if scope.year_filtered_upfront else None
        year_filtered_after_recall = False
        for stage in stages:
            if _is_signal_cancelled(signal):
                cancel_event.set()
                return ToolResult(ok=False, error="Tool call interrupted by user")
            if stage == EventType.QUERY_UNDERSTAND:
                # 意图识别与查询改写已由主 Agent 一步完成，跳过无实体阶段
                continue
            if on_update is not None:
                on_update({"stage": stage.value, "query": normalized_query})
            is_recall = stage in (EventType.CHUNK_SEARCH_PARALLEL, EventType.CHUNK_SEARCH)
            try:
                plugin_err = None
                if not (web_only and is_recall and self._search_plugin is not None):
                    plugin_err = await self.event_manager.trigger(exec_ctx, stage, chat)
                # 通用 CHUNK_SEARCH 只查知识库。内置工具显式启用联网时，在重排前合并网页线索。
                if (is_recall and effective_use_web and self._search_plugin is not None
                        and (plugin_err is None or plugin_err.error_type == ERR_SEARCH_NOTHING.error_type)
                        and not _is_signal_cancelled(signal)):
                    rows = chat.state.search_result or []
                    if not any(r and r.chunk_type == "web_search" for r in rows):
                        web = await self._search_plugin.search_web_if_enabled(exec_ctx, request, effective_en)
                        if web:
                            chat.state.search_result = [*rows, *web]
                            plugin_err = None
            except asyncio.CancelledError:
                return ToolResult(ok=False, error="Tool call interrupted by user")
            except Exception as exc:
                return _retrieval_failure(exc, tool_call_id, effective_kb_ids)

            if plugin_err is not None:
                if plugin_err is ERR_SEARCH_NOTHING or plugin_err.error_type == ERR_SEARCH_NOTHING.error_type:
                    break
                if plugin_err.err is not None:
                    return _retrieval_failure(plugin_err.err, tool_call_id, effective_kb_ids)
                return ToolResult(
                    ok=False,
                    error=f"Paper retrieval error at stage '{stage.value}': {plugin_err.description}",
                )

            # 本地前置筛选不覆盖网页。召回和网页抓取都可能加入新候选，在下一阶段截断前过滤。
            if year_range is not None and (is_recall or stage == EventType.WEB_FETCH):
                candidates = chat.state.effective_results
                if not candidates:
                    continue
                try:
                    filtered_recalled, had_year_meta = await self._filter_results_by_year(
                        [row for row in candidates if row is not None], year_range, prefiltered_ids=prefiltered_ids,
                    )
                except Exception as exc:
                    return _retrieval_failure(exc, tool_call_id, effective_kb_ids)
                if not year_filtered_after_recall and not had_year_meta:
                    return self._year_filter_unsupported_result(
                        year_range=year_range,
                        normalized_query=normalized_query,
                        effective_en=effective_en,
                        tool_call_id=tool_call_id,
                    )
                year_filtered_after_recall = True
                candidates[:] = filtered_recalled
                if not filtered_recalled:
                    break

        # 6. 提取最终结果并校验年份过滤收口（若自定义管线跳过了 search_result 或引入了新结果，仍严格兜底）
        final_results = [row for row in chat.state.effective_results if row is not None]
        filter_status: FilterStatus = scope.filter_status

        if year_range is not None:
            if not year_filtered_after_recall or (final_results and effective_use_web):
                try:
                    final_results, had_year_meta = await self._filter_results_by_year(
                        final_results, year_range, prefiltered_ids=prefiltered_ids,
                    )
                except Exception as exc:
                    return _retrieval_failure(exc, tool_call_id, effective_kb_ids)
                if not year_filtered_after_recall and not had_year_meta:
                    return self._year_filter_unsupported_result(
                        year_range=year_range,
                        normalized_query=normalized_query,
                        effective_en=effective_en,
                        tool_call_id=tool_call_id,
                    )
            filter_status = "applied" if final_results else "no_matches"

        # 7. 提取高相关论文图表原图并完整保留每张图自身的原始 chunk_id 与 url（接合点 ①）
        extracted_images: list[_ExtractedContextImage] = []
        if final_results and self.image_reader is not None and self.config.max_context_images > 0:
            extracted_images = await _extract_context_images(
                final_results,
                self.image_reader,
                max_images=self.config.max_context_images,
            )

        # 8. 组装低 Token 文本证据 + 侧信道 CitationRegistry 元数据 + 按 chunk_id 精准绑定的图表元数据（接合点 ②）
        diag = chat.state.rerank_diagnostics
        rerank_outcome = diag.outcome.value if diag is not None else None
        if not self.config.enable_rerank:
            rerank_outcome = RerankOutcome.DISABLED.value
        truncated_before = chat.state.truncation.candidates if chat.state.truncation is not None else None
        text_output, citations_meta, image_bindings = self._format_evidence_bundle(
            final_results,
            extracted_images=extracted_images,
            notices=notices,
            diagnostics=diag,
            truncated_before=truncated_before,
        )
        image_blocks: list[dict[str, str]] = []
        images_meta: list[dict[str, Any]] = []
        for idx, (img, binding) in enumerate(zip(extracted_images, image_bindings, strict=True), 1):
            image_blocks.append({
                "type": "image",
                "data": base64.b64encode(img.image.data).decode("ascii"),
                "mime_type": img.image.mime_type,
                "label": binding.label,
            })
            images_meta.append({
                "figure_index": idx,
                "chunk_id": img.chunk_id,
                "knowledge_base_id": img.knowledge_base_id,
                "url": img.url,
                "handles": list(binding.handles),
                "verified": bool(binding.handles),
                "label": binding.label,
            })

        meta: dict[str, Any] = {
            "tool_call_id": tool_call_id or "",
            "query": normalized_query,
            "keyword_query_en": effective_en,
            "bilingual_embedding_precomputed": precomputed_embedding is not None,
            "citations": citations_meta,
            "image_count": len(image_blocks),
            "images": images_meta,
            "diagnostics": {
                "hit_count": len(final_results),
                "filter_status": filter_status,
                "out_of_scope_paper_ids": list(scope.out_of_scope_paper_ids),
                "rerank_outcome": rerank_outcome,
                "rerank_threshold": diag.threshold if diag is not None else None,
                "rerank_top_score": diag.top_score if diag is not None else None,
                "rerank_candidate_count": diag.candidate_count if diag is not None else None,
                "truncation_stage": chat.state.truncation.stage.value if chat.state.truncation else None,
                "truncation_candidates": truncated_before,
            },
        }

        if image_blocks:
            return ToolResult(
                ok=True,
                data=[{"type": "text", "text": text_output}, *image_blocks],
                meta=meta,
            )
        return ToolResult(ok=True, data=text_output, meta=meta)

    async def _filter_results_by_year(
        self,
        rows: Sequence[SearchResult],
        year_range: tuple[int, int],
        *,
        prefiltered_ids: frozenset[str] | None = None,
    ) -> tuple[list[SearchResult], bool]:
        """保留已通过文献年份筛选的本地块。网页只能使用自身的发布时间，不能拿 URL 回查文献。"""
        start_year, end_year = year_range
        candidates = [(row, _extract_result_year(row)) for row in rows]
        doc_years: dict[str, int] = {}
        if prefiltered_ids is None and self.knowledge_repo is not None:
            missing_doc_ids = unique_ids(
                [row.knowledge_id for row, year in candidates
                 if row.chunk_type != "web_search" and year is None and row.knowledge_id]
            )
            if missing_doc_ids:
                docs = await self.knowledge_repo.get_knowledge_by_ids(missing_doc_ids)
                doc_years = {
                    doc.id: year
                    for doc in docs
                    if doc is not None and (year := _extract_knowledge_year(doc)) is not None
                }

        matched: list[SearchResult] = []
        # 空集合表示本地文献全部被排除，None 表示仓储不支持前置年份筛选。
        had_year_meta = prefiltered_ids is not None
        for row, year in candidates:
            if row.chunk_type != "web_search":
                if prefiltered_ids is not None:
                    if row.knowledge_id in prefiltered_ids:
                        matched.append(row)
                    continue
                if year is None:
                    year = doc_years.get(row.knowledge_id)
            if year is not None:
                had_year_meta = True
                if start_year <= year <= end_year:
                    matched.append(row)
        return matched, had_year_meta

    @staticmethod
    def _year_filter_unsupported_result(
        *,
        year_range: tuple[int, int],
        normalized_query: str,
        effective_en: str,
        tool_call_id: str | None,
    ) -> ToolResult:
        return ToolResult(
            ok=False,
            error=(
                f"Cannot execute `year_range={list(year_range)}` filter: neither paper metadata nor "
                "retrieved chunks contain publication year information. Refusing to return unfiltered "
                "out-of-scope results."
            ),
            meta={
                "tool_call_id": tool_call_id or "",
                "query": normalized_query,
                "keyword_query_en": effective_en,
                "citations": {},
                "diagnostics": {
                    "hit_count": 0,
                    "filter_status": "unsupported",
                    "unsupported_filters": ["year_range"],
                },
            },
        )


def _import_runtime_factory(spec: str) -> Callable[..., Any]:
    """按 `module.path:callable_name` 动态加载外部研究检索运行时工厂。"""
    if ":" not in spec:
        raise ValueError(f"Invalid SHED_RESEARCH_RUNTIME_FACTORY '{spec}': expected 'module.path:callable'.")
    module_name, attr_path = spec.split(":", 1)
    target: Any = importlib.import_module(module_name.strip())
    for part in attr_path.strip().split("."):
        target = getattr(target, part)
    if not callable(target):
        raise TypeError(f"SHED_RESEARCH_RUNTIME_FACTORY target '{spec}' is not callable.")
    return target


class LazySearchPapersRuntime:
    """按调用解析阅读器范围，首次有效检索时才连接宿主或内置后端。"""

    def __init__(
        self,
        *,
        workspace: Path | str | None = None,
        settings: Any | None = None,
        init_params: Mapping[str, Any] | None = None,
        config: SearchPapersConfig | None = None,
        citation_registry: CitationRegistry | None = None,
        default_kb_ids_provider: Callable[[], Sequence[str]] | None = None,
        loader: Callable[[], SearchPapersRuntime | Awaitable[SearchPapersRuntime] | None] | None = None,
        backend: ResearchBackend | None = None,
        owns_backend: bool = False,
    ) -> None:
        self.workspace = Path(workspace).resolve() if workspace is not None else Path.cwd().resolve()
        self.settings = settings
        self.init_params = dict(init_params or {})
        self.config = config or SearchPapersConfig()
        self.citation_registry = citation_registry
        self.default_kb_ids_provider = default_kb_ids_provider
        self._loader = loader
        self._backend = backend
        self._owns_backend = owns_backend
        self._builtin = False
        self._closed = False
        self._delegate: SearchPapersRuntime | None = None
        self._init_lock: asyncio.Lock | None = None
        self._init_lock_loop: asyncio.AbstractEventLoop | None = None

    def _get_init_lock(self) -> asyncio.Lock:
        """获取绑定到当前运行事件循环的初始化互斥锁，确保首次并发检索共享同一次后端初始化。"""
        loop = asyncio.get_running_loop()
        if self._init_lock is None or self._init_lock_loop is not loop:
            self._init_lock = asyncio.Lock()
            self._init_lock_loop = loop
        return self._init_lock

    async def _external_runtime(self) -> SearchPapersRuntime | None:
        if self._loader is not None:
            loaded = self._loader()
            if inspect.isawaitable(loaded):
                loaded = await loaded
            if loaded is not None:
                return loaded

        spec = os.environ.get("SHED_RESEARCH_RUNTIME_FACTORY", "").strip()
        if not spec:
            return None
        factory = _import_runtime_factory(spec)
        params = inspect.signature(factory).parameters.values()
        count = sum(p.kind in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD) for p in params)
        args = (self.workspace, self.settings, self.init_params)
        loaded = factory(*args[:3 if any(p.kind == p.VAR_POSITIONAL for p in params) else count])
        if inspect.isawaitable(loaded):
            loaded = await loaded
        if loaded is None:
            raise ValueError("empty research factory result")
        return loaded

    async def _resolve_delegate(self, *, has_local_scope: bool) -> SearchPapersRuntime:
        async with self._get_init_lock():
            if self._closed:
                raise ResearchError("runtime_closed", "The research runtime has closed.")
            if self._delegate is None:
                try:
                    external = await self._external_runtime()
                    if external is self or (external is not None and not callable(getattr(external, "execute", None))):
                        raise TypeError("invalid research runtime")
                    self._delegate = external
                except Exception:
                    raise ResearchError(
                        "configuration_error", "Check the research loader or SHED_RESEARCH_RUNTIME_FACTORY.",
                    ) from None
            if self._delegate is None and self._backend is None:
                raise ResearchError(
                    "configuration_error", "Set SHED_RESEARCH_RUNTIME_FACTORY or supply a retrieval runtime.",
                )
            if (self._delegate is None or self._builtin) and not has_local_scope:
                raise ResearchError(
                    "missing_scope", "Choose a library (SHED_RESEARCH_KB_IDS) or provide kb_ids or paper_ids.",
                )
            if self._delegate is None:
                assert self._backend is not None
                self._delegate = await self._backend.runtime_for(
                    config=self.config, citation_registry=self.citation_registry,
                )
                self._builtin = True
            if self._closed:
                raise ResearchError("runtime_closed", "The research runtime has closed.")
            self._sync_delegate(self._delegate)
            return self._delegate

    async def aclose(self) -> None:
        self._closed = True
        if self._owns_backend and self._backend is not None:
            await self._backend.aclose()

    def _sync_delegate(self, delegate: SearchPapersRuntime) -> None:
        if self._builtin:
            # 阅读器快照只取一次，即使空快照也不能在等待连接后重新读取。
            delegate.citation_registry = self.citation_registry
            return
        if self.citation_registry is not None and getattr(delegate, "citation_registry", None) is None:
            delegate.citation_registry = self.citation_registry
        if self.default_kb_ids_provider is not None and (
            getattr(delegate, "default_kb_ids_provider", None) is None
            or getattr(delegate.default_kb_ids_provider, "_shed_agent_managed", False)
        ):
            delegate.default_kb_ids_provider = self.default_kb_ids_provider

    async def execute(
        self,
        *,
        query: str,
        keyword_query_en: str = "",
        paper_ids: Sequence[str] = (),
        tags: Sequence[str] = (),
        year_range: tuple[int, int] | None = None,
        use_web: bool = False,
        kb_ids: Sequence[str] = (),
        signal: Any | None = None,
        on_update: Callable[[Any], None] | None = None,
        tool_call_id: str | None = None,
    ) -> ToolResult:
        if _is_signal_cancelled(signal):
            return ToolResult(ok=False, error="Tool call interrupted by user")

        try:
            normalized_query = validate_retrieval_query(query)
            effective_en = validate_english_keyword_query(normalized_query, keyword_query_en)
        except QueryContractError as exc:
            return ToolResult(
                ok=False,
                error=f"Invalid `search_papers` query contract: {exc} Please fix the query parameters and retry.",
            )

        if year_range is not None and year_range[0] > year_range[1]:
            return ToolResult(
                ok=False,
                error=f"Invalid `year_range`: start year ({year_range[0]}) must be <= end year ({year_range[1]}).",
            )

        provided_kb_ids = (
            unique_ids(self.default_kb_ids_provider()) if self.default_kb_ids_provider is not None else ()
        )
        effective_kb_ids = unique_ids(kb_ids) or provided_kb_ids or unique_ids(self.config.default_kb_ids)

        papers = unique_ids(paper_ids)
        try:
            delegate = await self._resolve_delegate(has_local_scope=bool(effective_kb_ids or papers))
        except Exception as exc:
            return _retrieval_failure(exc, tool_call_id, effective_kb_ids, configured=False)

        if _is_signal_cancelled(signal):
            return ToolResult(ok=False, error="Tool call interrupted by user")
        try:
            with self._backend.use() if self._builtin and self._backend else nullcontext():
                return await delegate.execute(
                    query=normalized_query, keyword_query_en=effective_en,
                    paper_ids=papers, tags=tags, year_range=year_range, use_web=use_web,
                    kb_ids=effective_kb_ids, signal=signal, on_update=on_update, tool_call_id=tool_call_id,
                )
        except Exception as exc:
            if not self._builtin:
                raise
            return _retrieval_failure(exc, tool_call_id, effective_kb_ids)


def create_default_research_runtime(
    workspace: Path | str | None = None,
    settings: Any | None = None,
    params: Mapping[str, Any] | None = None,
    *,
    citation_registry: CitationRegistry | None = None,
    default_kb_ids_provider: Callable[[], Sequence[str]] | None = None,
    language: str | None = None,
    citations_enabled: bool = True,
    backend: ResearchBackend | None = None,
) -> LazySearchPapersRuntime:
    """为 CLI / RPC 默认研究模式构建开箱可用的懒加载检索运行时。"""
    if settings is None:
        from shed_agent.settings import load_settings

        settings = load_settings(cwd=workspace)
    params_map = params or {}
    raw_kbs: list[str] = []
    for key in ("kb_ids", "kbIds", "research_kb_ids", "researchKbIds"):
        val = params_map.get(key)
        if isinstance(val, str) and val.strip():
            raw_kbs.extend(part.strip() for part in val.split(",") if part.strip())
        elif isinstance(val, Sequence) and not isinstance(val, (bytes, bytearray)):
            raw_kbs.extend(str(item).strip() for item in val if str(item).strip())
    if not raw_kbs and settings is not None:
        raw_kbs.extend(str(item).strip() for item in getattr(settings, "research_kb_ids", ()) if str(item).strip())
    if not raw_kbs:
        env_kbs = os.environ.get("SHED_RESEARCH_KB_IDS", "").strip()
        if env_kbs:
            raw_kbs.extend(part.strip() for part in env_kbs.split(",") if part.strip())

    effective_lang = (
        language
        or str(params_map.get("language") or "")
        or str(getattr(settings, "research_language", "") or "")
        or "zh-CN"
    )
    cfg = SearchPapersConfig(
        default_kb_ids=unique_ids(raw_kbs),
        language=effective_lang,
        citations_enabled=citations_enabled,
    )
    return LazySearchPapersRuntime(
        workspace=workspace,
        settings=settings,
        init_params=params_map,
        backend=backend or ResearchBackend(workspace, project_trust=getattr(settings, "project_trust", "ask")),
        owns_backend=backend is None,
        config=cfg,
        citation_registry=citation_registry,
        default_kb_ids_provider=default_kb_ids_provider,
    )


def make_search_papers_tool(
    runtime: SearchPapersRuntime | LazySearchPapersRuntime | None = None,
    *,
    search_service: DocumentSearch | TargetSearchService | None = None,
    chunk_repo: SearchChunkRepository | None = None,
    knowledge_repo: SearchKnowledgeRepository | QAKnowledgeRepository | None = None,
    kb_repo: RerankKnowledgeBaseService | KnowledgeBaseRepository | None = None,
    rerank_models: RerankModelService | None = None,
    web_search_service: WebSearchService | None = None,
    web_fetch_plugin: PluginWebFetch | None = None,
    extra_recall_plugins: Sequence[Plugin] = (),
    event_manager: EventManager | None = None,
    image_reader: ImageLoader | None = None,
    citation_registry: CitationRegistry | None = None,
    default_kb_ids_provider: Callable[[], Sequence[str]] | None = None,
    tag_resolver: Callable[[Sequence[str], Sequence[str]], Awaitable[Sequence[str]]] | None = None,
    config: SearchPapersConfig | None = None,
    tracer: RetrieveTracer | None = None,
    conversation_config: ConversationConfig | None = None,
    timeout: float | None = 60.0,
) -> Tool:
    """构建标准的 Shed `search_papers` 多模态检索工具（支持并行调用、取消、进度回报与侧信道引文）。"""
    effective_runtime: SearchPapersRuntime | LazySearchPapersRuntime = runtime or SearchPapersRuntime(
        search_service=search_service,
        chunk_repo=chunk_repo,
        knowledge_repo=knowledge_repo,
        kb_repo=kb_repo,
        rerank_models=rerank_models,
        web_search_service=web_search_service,
        web_fetch_plugin=web_fetch_plugin,
        extra_recall_plugins=extra_recall_plugins,
        event_manager=event_manager,
        image_reader=image_reader,
        citation_registry=citation_registry,
        default_kb_ids_provider=default_kb_ids_provider,
        tag_resolver=tag_resolver,
        config=config,
        tracer=tracer,
        conversation_config=conversation_config,
    )

    async def search_papers(
        query: str,
        keyword_query_en: str = "",
        kb_ids: list[str] | None = None,
        paper_ids: list[str] | None = None,
        tags: list[str] | None = None,
        year_range: tuple[int, int] | None = None,
        use_web: bool = False,
        signal: Any | None = None,
        on_update: Callable[[Any], None] | None = None,
        tool_call_id: str | None = None,
    ) -> ToolResult:
        return await effective_runtime.execute(
            query=query,
            keyword_query_en=keyword_query_en,
            kb_ids=kb_ids or (),
            paper_ids=paper_ids or (),
            tags=tags or (),
            year_range=year_range,
            use_web=use_web,
            signal=signal,
            on_update=on_update,
            tool_call_id=tool_call_id,
        )

    return Tool(
        search_papers,
        name="search_papers",
        description=SEARCH_PAPERS_TOOL_DESCRIPTION,
        prompt_snippet=SEARCH_PAPERS_TOOL_SNIPPET,
        prompt_guidelines=SEARCH_PAPERS_PROMPT_GUIDELINES,
        params_model=SearchPapersArgs,
        timeout=timeout,
        is_parallel_safe=True,
    )
