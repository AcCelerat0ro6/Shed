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
import importlib
import inspect
import json
import logging
import os
import re
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from shed_core.tools import Tool, ToolResult
from shed_core.tools.core import truncate_tool_output

from shed_agent.citations import CitationEntry, CitationRegistry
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
from shed_agent.RAG.retrieval.hybrid_search_service import HybridSearchService
from shed_agent.RAG.retrieval.image_evidence import (
    MAX_CONTEXT_IMAGES,
    VISION_IMAGE_LIMITS,
    capture_image_evidence,
    enrich_content_with_image_info_for_chat,
    image_infos,
    is_image_evidence,
)
from shed_agent.RAG.retrieval.imageprep import prepare_image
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
_DEGRADED_RERANK_OUTCOMES = frozenset(
    {
        RerankOutcome.THRESHOLD_DEGRADED,
        RerankOutcome.ALL_BELOW_THRESHOLD,
        RerankOutcome.FALLBACK_TOP1,
    }
)

FilterStatus = Literal["none", "applied", "no_matches", "unsupported"]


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
    for key in ("year", "publication_year", "pub_year", "published_year", "published", "date"):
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

    data_uri: str
    row_index: int
    chunk_id: str
    knowledge_base_id: str
    url: str


@dataclass(frozen=True, slots=True, kw_only=True)
class _FormattedImageBinding:
    """单张附图的展示标签与已核实引文句柄列表（标签仅用于显示，句柄直接由图块核实传递）。"""

    label: str
    handles: tuple[str, ...] = ()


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
                    data_uri=prepared.data_uri(),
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


def _data_uri_to_image_block(data_uri: str, *, label: str = "") -> dict[str, str] | None:
    """将 `context_images()` 返回的 `data:<mime>;base64,<data>` 转为 Shed 原生多模态图片块。"""
    if not data_uri.startswith("data:") or ";base64," not in data_uri:
        return None
    header, encoded = data_uri.split(";base64,", 1)
    mime_type = header[len("data:") :].strip().lower() or "image/png"
    if not encoded:
        return None
    block = {"type": "image", "data": encoded, "mime_type": mime_type}
    if label:
        block["label"] = label
    return block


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
                rerank_threshold=(
                    search_service.rerank_threshold
                    if self.config.rerank_threshold is None
                    else self.config.rerank_threshold
                ),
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
            try:
                rows = await self.knowledge_repo.list_knowledge_by_knowledge_base_id(kb_id)  # type: ignore[union-attr]
            except Exception:
                logger.warning("search_papers failed to list knowledge for kb=%s", kb_id, exc_info=True)
                continue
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
            try:
                docs = await self.knowledge_repo.get_knowledge_by_ids(narrowed)
            except Exception:
                logger.warning("search_papers failed to verify paper_ids against kb_ids", exc_info=True)
                docs = ()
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
                    try:
                        resolved_docs = await self.knowledge_repo.get_knowledge_by_ids(resolved)
                        allowed_kbs = set(kb_ids)
                        resolved = unique_ids(
                            [d.id for d in resolved_docs if d is not None and d.knowledge_base_id in allowed_kbs]
                        )
                    except Exception:
                        logger.warning("search_papers failed to scope-check tag_resolver results", exc_info=True)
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
                    try:
                        docs = [d for d in await self.knowledge_repo.get_knowledge_by_ids(narrowed) if d is not None]
                    except Exception:
                        logger.warning("search_papers failed to fetch docs for tag filter", exc_info=True)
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
                try:
                    candidate_docs = [
                        d for d in await self.knowledge_repo.get_knowledge_by_ids(narrowed) if d is not None
                    ]
                except Exception:
                    logger.warning("search_papers failed to fetch knowledge metadata for year filter", exc_info=True)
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
                targets = await build_search_targets((), paper_ids, self.knowledge_repo)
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

    def _allocate_citation(
        self,
        source: SearchResult,
        local_handles: dict[tuple[str, str, str], str],
        local_counter: list[int],
        *,
        verified: bool,
    ) -> CitationEntry:
        """分配短句柄 `[cN]`：存在共享 `CitationRegistry` 时跨并行与跨回合全局单调唯一。"""
        if self.citation_registry is not None:
            handle = self.citation_registry.reserve_handle(source)
        else:
            key = (source.knowledge_base_id, source.knowledge_id, source.id)
            if source.id and key in local_handles:
                handle = local_handles[key]
            else:
                local_counter[0] += 1
                handle = f"c{local_counter[0]}"
                if source.id:
                    local_handles[key] = handle
        return CitationEntry.from_search_result(handle, source, verified=verified)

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
        """将合并后证据格式化为低 Token 文本（仅含 `[cN]`）并组装侧信道 `citations` 与结构化附图绑定。

        严格对齐规则：
        - 每个 `[cN]` 块下只展示对应 `citable_source` 自身核实过的原文 `src.content` 与定位，
          绝不把未覆盖的父块/邻近块外溢文字混进 `[cN]` 块；
        - 同一合并结果包含多张图时，严格按每张图自身的原始 `chunk_id`（次之按唯一子块 `image_info` URL）
          绑定到对应的单个引文句柄，直接传递结构化 `handles`，绝不从展示标签文本反向解析句柄；
        - 当重写结果无法回溯出任何已核实子块时，标注为 `[Unverified Context — do not cite]`，
          不暴露可引用句柄，杜绝未核实条目被错误编号。
        """
        citations_meta: dict[str, dict[str, Any]] = {}
        local_handles: dict[tuple[str, str, str], str] = {}
        local_counter = [0]
        row_handles: list[list[str]] = []
        row_chunk_handle: dict[tuple[int, str, str], str] = {}
        row_chunk_id_handle: dict[tuple[int, str], str] = {}
        row_url_handles: dict[tuple[int, str, str], list[str]] = {}
        row_url_only_handles: dict[tuple[int, str], list[str]] = {}
        blocks: list[str] = []

        for row_idx, row in enumerate(results):
            citable = row.citable_sources
            handles_for_row: list[str] = []

            if citable:
                entries: list[CitationEntry] = []
                for src in citable:
                    entry = self._allocate_citation(src, local_handles, local_counter, verified=True)
                    citations_meta[entry.handle] = entry.to_dict()
                    handles_for_row.append(entry.handle)
                    entries.append(entry)
                    if src.id:
                        row_chunk_handle.setdefault((row_idx, src.knowledge_base_id, src.id), entry.handle)
                        row_chunk_id_handle.setdefault((row_idx, src.id), entry.handle)
                    for img_url in _extract_image_urls_from_info(src.image_info):
                        bucket = row_url_handles.setdefault((row_idx, src.knowledge_base_id, img_url), [])
                        if entry.handle not in bucket:
                            bucket.append(entry.handle)
                        bucket_any = row_url_only_handles.setdefault((row_idx, img_url), [])
                        if entry.handle not in bucket_any:
                            bucket_any.append(entry.handle)

                if len(entries) == 1:
                    src = citable[0]
                    entry = entries[0]
                    loc_str = _format_locator_brief(src.source_locators)
                    header = self._format_chunk_header(
                        entry.handle,
                        src,
                        loc_str,
                        title_override=row.knowledge_title or src.knowledge_title,
                        score_override=row.score,
                    )
                    # 严格使用该句柄对应子块自身正文，避免未覆盖的合并父块文字落入 [c1] 作用域
                    src_img_info = src.image_info or (row.image_info if not row.content_rewritten else "")
                    body = enrich_content_with_image_info_for_chat(src.content, src_img_info).strip()
                    blocks.append(f"{header}\n{body}")
                else:
                    paper_header = f"Paper: {row.knowledge_title or 'Untitled'} | score={row.score:.3f}"
                    sub_lines = [paper_header]
                    for src, entry in zip(citable, entries, strict=True):
                        loc_str = _format_locator_brief(src.source_locators)
                        sub_head = self._format_chunk_header(entry.handle, src, loc_str, include_title=False)
                        sub_body = enrich_content_with_image_info_for_chat(src.content, src.image_info).strip()
                        sub_lines.append(f"{sub_head}\n{sub_body}")
                    blocks.append("\n\n".join(sub_lines))
            else:
                # 重写正文未能核实出原始子块：仅作为不可引用参考背景展示，不分配可引用句柄
                loc_str = _format_locator_brief(row.source_locators)
                parts = ["[Unverified Context — do not cite]", row.knowledge_title or "Untitled"]
                if loc_str:
                    parts.append(loc_str)
                parts.append(f"score={row.score:.3f}")
                body = enrich_content_with_image_info_for_chat(row.content, row.image_info).strip()
                blocks.append(f"{' | '.join(parts)}\n{body}")

            row_handles.append(handles_for_row)

        sections: list[str] = []
        if blocks:
            sections.append(f"Retrieved {len(blocks)} evidence passage(s):\n\n" + "\n\n---\n\n".join(blocks))
        else:
            sections.append(
                "No matching passages were found in the selected paper library. "
                "An empty search never proves absence; consider retrying once with broader/synonym English terms, "
                "relaxing filters, or inspecting the paper catalogue."
            )

        # 建立多模态附图与引文句柄的严格核实映射：
        # 仅当能通过原始 chunk_id 或唯一子块 image_info URL 核实来源时才分配句柄，
        # 结构化 handles 与展示 label 彻底解耦，防止论文标题含 `[c1]` 污染验证状态。
        image_bindings: list[_FormattedImageBinding] = []
        if extracted_images:
            fig_lines: list[str] = []
            for fig_idx, img in enumerate(extracted_images, start=1):
                pos = img.row_index
                if 0 <= pos < len(results):
                    matched_handles: list[str] = []
                    if img.chunk_id:
                        direct = (
                            row_chunk_handle.get((pos, img.knowledge_base_id, img.chunk_id))
                            if img.knowledge_base_id
                            else row_chunk_id_handle.get((pos, img.chunk_id))
                        )
                        if not direct and img.knowledge_base_id:
                            direct = row_chunk_id_handle.get((pos, img.chunk_id))
                        if direct:
                            matched_handles = [direct]
                    if not matched_handles and img.url:
                        url_hits = (
                            row_url_handles.get((pos, img.knowledge_base_id, img.url))
                            if img.knowledge_base_id
                            else row_url_only_handles.get((pos, img.url))
                        )
                        if not url_hits and not img.knowledge_base_id:
                            url_hits = row_url_only_handles.get((pos, img.url))
                        if url_hits and len(url_hits) == 1:
                            matched_handles = [url_hits[0]]

                    handles_tag = (
                        ", ".join(f"[{h}]" for h in matched_handles)
                        if matched_handles
                        else "未核实来源"
                    )
                    title = results[pos].knowledge_title or "Untitled"
                    fig_lines.append(f"- Figure {fig_idx} corresponds to {handles_tag} ({title})")
                    image_bindings.append(
                        _FormattedImageBinding(
                            label=f"检索图表，对应 {handles_tag}（{title}）",
                            handles=tuple(matched_handles),
                        )
                    )
                else:
                    image_bindings.append(_FormattedImageBinding(label=f"检索图表 {fig_idx}"))
            if fig_lines:
                sections.append("Attached figure images:\n" + "\n".join(fig_lines))
        elif image_positions:
            fig_lines = []
            for fig_idx, pos in enumerate(image_positions, start=1):
                if 0 <= pos < len(results):
                    handles_for_pos = tuple(row_handles[pos])
                    handles_tag = ", ".join(f"[{h}]" for h in handles_for_pos) if handles_for_pos else "未核实来源"
                    title = results[pos].knowledge_title or "Untitled"
                    fig_lines.append(f"- Figure {fig_idx} corresponds to {handles_tag} ({title})")
                    image_bindings.append(
                        _FormattedImageBinding(
                            label=f"检索图表，对应 {handles_tag}（{title}）",
                            handles=handles_for_pos,
                        )
                    )
                else:
                    image_bindings.append(_FormattedImageBinding(label=f"检索图表 {fig_idx}"))
            if fig_lines:
                sections.append("Attached figure images:\n" + "\n".join(fig_lines))

        # Reflect 诊断提示：让主 Agent 自然判断是否需要换词补搜或提示局限
        diag_notes = list(notices)
        if diagnostics is not None:
            if diagnostics.outcome in _DEGRADED_RERANK_OUTCOMES:
                diag_notes.append(
                    f"Relevance degraded ({diagnostics.outcome.value}, top_score={diagnostics.top_score:.3f}); "
                    "if evidence is weak or incomplete, run at most 1-2 refined follow-up searches with alternative "
                    "terms or check the library catalogue."
                )
            elif diagnostics.outcome in (RerankOutcome.MODEL_UNAVAILABLE, RerankOutcome.MODEL_ERROR):
                diag_notes.append(
                    f"Reranker unavailable ({diagnostics.outcome.value}); results are in hybrid retrieval order."
                )
        if truncated_before is not None and truncated_before > len(results):
            diag_notes.append(f"Showing top {len(results)} of {truncated_before} merged candidates.")

        if diag_notes:
            sections.append("Retrieval notices:\n" + "\n".join(f"- {note}" for note in diag_notes))

        return "\n\n".join(sections), citations_meta, image_bindings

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
        effective_use_web = bool(use_web and self.web_search_service is not None)
        if use_web and self.web_search_service is None:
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
        scope = await self._narrow_paper_scope(
            effective_kb_ids, effective_paper_ids, effective_tags, year_range
        )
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

        if scope.filter_status == "no_matches":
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
        try:
            targets = await self._resolve_targets(effective_kb_ids, scope.paper_ids)
        except Exception as exc:
            return ToolResult(ok=False, error=f"Failed to resolve paper search targets: {exc}")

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
            knowledge_base_ids=effective_kb_ids or None,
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
            try:
                plugin_err = await self.event_manager.trigger(exec_ctx, stage, chat)
            except asyncio.CancelledError:
                return ToolResult(ok=False, error="Tool call interrupted by user")
            except Exception as exc:
                logger.exception("search_papers stage %s failed", stage.value)
                return ToolResult(ok=False, error=f"Paper retrieval failed at stage '{stage.value}': {exc}")

            if plugin_err is not None:
                if plugin_err is ERR_SEARCH_NOTHING or plugin_err.error_type == ERR_SEARCH_NOTHING.error_type:
                    break
                return ToolResult(
                    ok=False,
                    error=f"Paper retrieval error at stage '{stage.value}': {plugin_err.description}",
                )

            # 关键修正：未能在召回前完成年份收敛时，必须在召回后立刻、重排/合并/Top-K 截断前执行年份过滤，
            # 防止范围外高分候选占据 Top-K 名额把已召回的目标年份候选提前截断。
            if (
                stage in (EventType.CHUNK_SEARCH_PARALLEL, EventType.CHUNK_SEARCH)
                and year_range is not None
                and not scope.year_filtered_upfront
                and chat.state.search_result
            ):
                recalled_rows = [row for row in chat.state.search_result if row is not None]
                filtered_recalled, had_year_meta = await self._filter_results_by_year(recalled_rows, year_range)
                if not had_year_meta:
                    return self._year_filter_unsupported_result(
                        year_range=year_range,
                        normalized_query=normalized_query,
                        effective_en=effective_en,
                        tool_call_id=tool_call_id,
                    )
                year_filtered_after_recall = True
                chat.state.search_result = filtered_recalled
                if not filtered_recalled:
                    break

        # 6. 提取最终结果并校验年份过滤收口（若自定义管线跳过了 search_result 或引入了新结果，仍严格兜底）
        final_results = [row for row in chat.state.effective_results if row is not None]
        filter_status: FilterStatus = scope.filter_status

        if year_range is not None and not scope.year_filtered_upfront:
            if year_filtered_after_recall:
                if final_results and effective_use_web:
                    final_results, _ = await self._filter_results_by_year(final_results, year_range)
                filter_status = "applied" if final_results else "no_matches"
            else:
                filtered_final, had_year_meta = await self._filter_results_by_year(final_results, year_range)
                if had_year_meta:
                    final_results = filtered_final
                    filter_status = "applied" if final_results else "no_matches"
                else:
                    return self._year_filter_unsupported_result(
                        year_range=year_range,
                        normalized_query=normalized_query,
                        effective_en=effective_en,
                        tool_call_id=tool_call_id,
                    )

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
        text_output = truncate_tool_output(text_output)

        image_blocks: list[dict[str, str]] = []
        images_meta: list[dict[str, Any]] = []
        for idx, img in enumerate(extracted_images):
            binding = image_bindings[idx] if idx < len(image_bindings) else _FormattedImageBinding(label="")
            block = _data_uri_to_image_block(img.data_uri, label=binding.label)
            if block is not None:
                image_blocks.append(block)
                # 直接传递核实阶段得到的句柄列表，展示标签仅用于显示，杜绝标题中 `[c1]` 污染验证状态
                verified_handles = list(binding.handles)
                images_meta.append(
                    {
                        "figure_index": idx + 1,
                        "chunk_id": img.chunk_id,
                        "knowledge_base_id": img.knowledge_base_id,
                        "url": img.url,
                        "handles": verified_handles,
                        "verified": bool(verified_handles),
                        "label": binding.label,
                    }
                )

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
    ) -> tuple[list[SearchResult], bool]:
        """在重排与 Top-K 截断前按年份过滤候选；chunk 缺年份时自动回查 `knowledge_repo.get_knowledge_by_ids`。"""
        if not rows:
            return [], False
        start_year, end_year = year_range
        years: list[int | None] = [_extract_result_year(row) for row in rows]

        # 对 chunk 未携带年份的候选，按 knowledge_id 批量回查文档级元数据
        if self.knowledge_repo is not None:
            missing_doc_ids = unique_ids(
                [row.knowledge_id for row, y in zip(rows, years, strict=True) if y is None and row.knowledge_id]
            )
            if missing_doc_ids:
                try:
                    docs = await self.knowledge_repo.get_knowledge_by_ids(missing_doc_ids)
                except Exception:
                    logger.warning("search_papers failed to fetch doc years for recalled chunks", exc_info=True)
                    docs = ()
                doc_years = {
                    doc.id: year
                    for doc in docs
                    if doc is not None and (year := _extract_knowledge_year(doc)) is not None
                }
                if doc_years:
                    years = [
                        y if y is not None else doc_years.get(row.knowledge_id)
                        for row, y in zip(rows, years, strict=True)
                    ]

        if not any(y is not None for y in years):
            return [], False

        matched = [
            row
            for row, year in zip(rows, years, strict=True)
            if year is not None and start_year <= year <= end_year
        ]
        return matched, True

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
    """面向 CLI / RPC 默认研究模式的懒加载检索运行时。

    设计目的：
    - 确保 `--profile research` / `initialize(profile="research")` 无需调用方手动注入运行时即可开箱
      注册真正的 `search_papers` 工具与研究提示词指南；
    - 启动阶段零阻塞（不强制立即连库）；首次执行时先完成双语查询契约校验并解析活跃 `kb_ids`，
      再按需加载宿主配置的工厂（构造入参 `loader` 或环境变量 `SHED_RESEARCH_RUNTIME_FACTORY`）；
    - 若尚未配置后端检索仓储（PG/ES/Embedder），返回清晰可操作的配置指引软错误，绝不崩溃或伪造命中。
    """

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
    ) -> None:
        self.workspace = Path(workspace).resolve() if workspace is not None else Path.cwd().resolve()
        self.settings = settings
        self.init_params = dict(init_params or {})
        self.config = config or SearchPapersConfig()
        self.citation_registry = citation_registry
        self.default_kb_ids_provider = default_kb_ids_provider
        self._loader = loader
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

    async def _resolve_delegate(self) -> tuple[SearchPapersRuntime | None, str | None]:
        if self._delegate is not None:
            self._sync_delegate(self._delegate)
            return self._delegate, None

        async with self._get_init_lock():
            if self._delegate is not None:
                self._sync_delegate(self._delegate)
                return self._delegate, None

            if self._loader is not None:
                try:
                    loaded = self._loader()
                    if inspect.isawaitable(loaded):
                        loaded = await loaded
                    if loaded is not None:
                        self._delegate = loaded
                        self._sync_delegate(loaded)
                        return loaded, None
                except Exception as exc:
                    logger.exception("LazySearchPapersRuntime loader failed")
                    return None, f"Failed to initialize research retrieval runtime: {exc}"

            factory_spec = os.environ.get("SHED_RESEARCH_RUNTIME_FACTORY", "").strip()
            if factory_spec:
                try:
                    factory = _import_runtime_factory(factory_spec)
                    sig = inspect.signature(factory)
                    positional = [
                        p
                        for p in sig.parameters.values()
                        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
                    ]
                    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
                    if has_varargs or len(positional) >= 3:
                        loaded = factory(self.workspace, self.settings, self.init_params)
                    elif len(positional) == 2:
                        loaded = factory(self.workspace, self.settings)
                    elif len(positional) == 1:
                        loaded = factory(self.workspace)
                    else:
                        loaded = factory()
                    if inspect.isawaitable(loaded):
                        loaded = await loaded
                    if loaded is not None:
                        self._delegate = loaded
                        self._sync_delegate(loaded)
                        return loaded, None
                except Exception as exc:
                    logger.exception("Failed to load SHED_RESEARCH_RUNTIME_FACTORY=%s", factory_spec)
                    return None, f"Failed to load SHED_RESEARCH_RUNTIME_FACTORY '{factory_spec}': {exc}"

            return None, None

    def _sync_delegate(self, delegate: SearchPapersRuntime) -> None:
        if self.citation_registry is not None and delegate.citation_registry is None:
            delegate.citation_registry = self.citation_registry
        if self.default_kb_ids_provider is not None and (
            delegate.default_kb_ids_provider is None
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

        delegate, load_err = await self._resolve_delegate()
        if load_err is not None:
            return ToolResult(
                ok=False,
                error=load_err,
                meta={
                    "tool_call_id": tool_call_id or "",
                    "query": normalized_query,
                    "keyword_query_en": effective_en,
                    "citations": {},
                    "diagnostics": {
                        "hit_count": 0,
                        "configured": False,
                        "effective_kb_ids": list(effective_kb_ids),
                    },
                },
            )
        if delegate is not None:
            return await delegate.execute(
                query=query,
                keyword_query_en=keyword_query_en,
                paper_ids=paper_ids,
                tags=tags,
                year_range=year_range,
                use_web=use_web,
                kb_ids=effective_kb_ids,
                signal=signal,
                on_update=on_update,
                tool_call_id=tool_call_id,
            )

        return ToolResult(
            ok=False,
            error=(
                "Paper retrieval backend is not configured yet for `search_papers`. "
                "Inject `search_papers_runtime` / `research_runtime_factory` into RpcServer/ShedAgent, "
                "or set `SHED_RESEARCH_RUNTIME_FACTORY=module:factory` to connect PostgreSQL, Elasticsearch, "
                "and embedding/rerank services."
            ),
            meta={
                "tool_call_id": tool_call_id or "",
                "query": normalized_query,
                "keyword_query_en": effective_en,
                "citations": {},
                "diagnostics": {
                    "hit_count": 0,
                    "configured": False,
                    "effective_kb_ids": list(effective_kb_ids),
                },
            },
        )


def create_default_research_runtime(
    workspace: Path | str | None = None,
    settings: Any | None = None,
    params: Mapping[str, Any] | None = None,
    *,
    citation_registry: CitationRegistry | None = None,
    default_kb_ids_provider: Callable[[], Sequence[str]] | None = None,
    language: str | None = None,
    citations_enabled: bool = True,
) -> LazySearchPapersRuntime:
    """为 CLI / RPC 默认研究模式构建开箱可用的懒加载检索运行时。"""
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
