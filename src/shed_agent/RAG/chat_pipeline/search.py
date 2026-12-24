"""文献检索流水线的目标搜索、本地查询扩展、联网检索与并行召回阶段插件。

本模块实现 ``CHUNK_SEARCH`` 与 ``CHUNK_SEARCH_PARALLEL`` 两个核心编排阶段：
- ``PluginSearch``：负责将请求解析为“整库合并目标”与“精读单文献/覆盖阈值受限目标”，
  在多目标之间共享单次计算的查询文本或查询图片向量（向量编码失败时对支持关键词的库自动降级），
  并提供本地低召回关键词扩展与可选联网检索（含 Span 追踪）；
- ``PluginSearchParallel``：克隆请求分支，使用 ``asyncio.TaskGroup`` 并行驱动主分块检索、
  可选实体图谱检索及宿主扩展召回插件，最后通过 ``remove_duplicate_results`` 去重并完整继承图像证据。
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial
from typing import TYPE_CHECKING, Protocol, runtime_checkable

from ..retrieval.image_evidence import inherit_image_evidence
from ..retrieval.knowledgebase_search_fanout import sanitize_for_log
from ..retrieval.knowledgebase_search_storegroup import SearchKnowledgeBase
from ..retrieval.retrieval_trace import LogTracer, RetrieveTracer, current_retrieve_span
from ..retrieval.search import DocumentSearch, ImageSearchParams, SearchParams, SearchResult
from ..type.chatmanage import ChatManage, EventType, PipelineRequest
from ..type.qa import ExecutionContext, SearchTarget
from .events import ERR_SEARCH, ERR_SEARCH_NOTHING, Next, Plugin, PluginError, StagePlugin
from .qa_config import ConversationConfig
from .qa_resolution import build_search_targets
from .query_expansion import expand_queries
from .web_search import (
    DEFAULT_WEB_SEARCH_MAX_RESULTS, WebSearchRequest, WebSearchResult, WebSearchService, convert_web_search_results,
)

if TYPE_CHECKING:
    from ..retrieval.search import ContextMerger
    from ..retrieval.search_result_repository import SearchChunkRepository, SearchKnowledgeRepository
    from .plugins import PluginSearchEntity
    from .session_knowledge_qa import KnowledgeQAService

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 核心检索与并行召回阶段插件
# ---------------------------------------------------------------------------


@dataclass(kw_only=True)
class PluginSearch(StagePlugin):
    """知识库目标检索阶段插件（``CHUNK_SEARCH``），支持共享查询向量、单目标隔离与本地扩展。"""

    knowledge_base_service: DocumentSearch | TargetSearchService
    knowledge_service: SearchKnowledgeRepository | None = None
    chunk_service: ContextMerger | None = None
    config: ConversationConfig = field(default_factory=ConversationConfig)
    web_search_service: WebSearchService | None = None
    session_service: KnowledgeQAService | None = None
    web_search_state_service: object = None
    web_search_provider_repo: object = None
    tracer: RetrieveTracer = field(default_factory=LogTracer)

    events = (EventType.CHUNK_SEARCH,)

    async def on_event(self, ctx: ExecutionContext, event: EventType, chat: ChatManage, next: Next) -> PluginError | None:
        """执行文献库目标检索，写入 ``chat.state.search_result`` 并在有命中时移交下一阶段。

        若检索完全失败返回 ``ERR_SEARCH``；零命中返回 ``ERR_SEARCH_NOTHING`` 以触发上层兜底。
        """
        ctx.check_cancelled()
        request = chat.request
        if not request.has_knowledge_scope():
            logger.error("Search kb_not_found session_id=%s", request.session_id)
            return None

        params = chat.recall_params()
        logger.info("Search input session_id=%s rewrite_query=%s search_targets=%d",
                    request.session_id, sanitize_for_log(params.query_text), len(request.search_targets))
        try:
            if not request.search_targets:
                targets = await build_search_targets(
                    params.knowledge_base_ids or (), params.knowledge_ids or (), self.knowledge_service,
                )
                chat.state.resolved_search_targets = targets
                chat = replace(chat, request=replace(request, search_targets=targets))
        except ValueError as error:
            results, kb_error = [], error
        else:
            logger.info("Search plan search_targets=%d embedding_top_k=%d vector_threshold=%s keyword_threshold=%s",
                        len(chat.request.search_targets), params.match_count, params.vector_threshold, params.keyword_threshold)
            results, kb_error = await self.search_by_targets(ctx, chat)
        ctx.check_cancelled()

        if kb_error is not None:
            if not results:
                logger.error("Search kb_search_failed error=%s", kb_error)
                return ERR_SEARCH.with_error(kb_error)
            logger.warning("Search kb_search_partial_failure error=%s result_count=%d", kb_error, len(results))

        chat.state.search_result = results
        _log_score_sample("result_score_before_normalize", results)
        _log_score_sample("final_score", results)
        if results:
            logger.info("Search output session_id=%s result_count=%d", request.session_id, len(results))
            return await next()
        logger.warning("Search output session_id=%s result_count=0", request.session_id)
        return ERR_SEARCH_NOTHING

    async def search_by_targets(
        self, ctx: ExecutionContext, chat: ChatManage,
    ) -> tuple[list[SearchResult], Exception | None]:
        """预计算共享查询向量，并发检索整库合并目标与各个受限文献目标。

        降级规则：
            - 以图搜图向量化失败直接报错返回（图像检索无关键词降级路径）；
            - 纯文本向量化失败时，对开启关键词通道的普通文献库自动关闭向量通道降级为 BM25 检索，
              对无关键词兜底的纯向量/FAQ 库记录首个错误。
        """
        ctx.check_cancelled()
        targets = chat.request.search_targets
        if not targets:
            return [], None

        params = chat.recall_params()
        params = replace(params, query_text=params.query_text.strip())
        if params.tag_ids:
            return [], NotImplementedError("tag filters are not supported by target search")

        kbs: dict[str, SearchKnowledgeBase] = {}
        backend = self.knowledge_base_service
        if isinstance(backend, TargetSearchService):
            try:
                rows = await backend.get_knowledge_bases_by_ids(tuple(target.knowledge_base_id for target in targets))
                kbs = {kb.id: kb for kb in rows if kb is not None}
            except Exception:
                logger.warning("Search batch_kb_fetch_error", exc_info=True)

        anchor = embedding_anchor(targets, kbs)
        results: list[SearchResult] = []
        first_error = None
        needs_embedding = not params.disable_vector_match and not params.query_embedding
        image_query = bool(chat.request.query_image)
        if needs_embedding and anchor is not None:
            try:
                params = replace(params, query_embedding=await self.query_vector(anchor, params))
            except Exception as error:
                if image_query:
                    logger.warning("Search image_embed_failed kb_id=%s failed_targets=%d error=%s",
                                   anchor, len(targets), error)
                    return [], _embedding_error(anchor, "cannot embed the query image", error)
                searchable = []
                for target in targets:
                    if _target_reports_embed_failure(kbs.get(target.knowledge_base_id)):
                        if first_error is None:
                            first_error = _embedding_error(target.knowledge_base_id, "has no keyword fallback", error)
                    else:
                        searchable.append(target)
                logger.warning("Search embed_degrade_keyword kb_id=%s fallback_targets=%d failed_targets=%d error=%s",
                               anchor, len(searchable), len(targets) - len(searchable), error)
                targets = tuple(searchable)
                params = replace(params, disable_vector_match=True)

        async def collect(lookup: Callable[[], Awaitable[list[SearchResult]]]) -> None:
            nonlocal first_error
            try:
                results.extend(await lookup())
            except Exception as error:
                if first_error is None:
                    first_error = error

        async with asyncio.TaskGroup() as tasks:
            if needs_embedding and image_query and anchor is None:
                # 无法通过库元数据定位共享模型时，逐目标按需计算图像查询向量。
                for target in targets:
                    kb = kbs.get(target.knowledge_base_id)
                    if kb is not None and not kb.vector_enabled:
                        first_error = first_error or ValueError("image search requires vector retrieval")
                        continue
                    tasks.create_task(collect(partial(self._search_image_target, ctx, target, params)))
            else:
                full_kb_ids: list[str] = []
                restricted: list[SearchTarget] = []
                for target in targets:
                    if target.type == "knowledge_base" and not target.disable_recall_thresholds:
                        full_kb_ids.append(target.knowledge_base_id)
                    else:
                        restricted.append(target)
                logger.info("Search target_plan combined_kb_count=%d individual_targets=%d vector_len=%d",
                            len(full_kb_ids), len(restricted), len(params.query_embedding or ()))
                if full_kb_ids:
                    combined_ids = tuple(full_kb_ids)
                    combined = replace(params, knowledge_base_ids=combined_ids, knowledge_ids=None)
                    tasks.create_task(collect(partial(self._search_combined, ctx, combined_ids, combined)))
                for target in restricted:
                    tasks.create_task(collect(partial(self.search_single_target, ctx, target, params)))
        ctx.check_cancelled()
        logger.info("Search kb_result_summary total_hits=%d", len(results))
        return results, first_error

    async def search_single_target(
        self, ctx: ExecutionContext, target: SearchTarget, params: SearchParams,
    ) -> list[SearchResult]:
        """单独检索受限目标（指定文献列表或禁用召回阈值的目标），并将过滤与阈值覆盖下推至混合检索。"""
        ctx.check_cancelled()
        scoped = _scope_target_params(target, params)
        if scoped is None:
            return []
        if target.disable_recall_thresholds:
            logger.info("Search explicit_scope_threshold_override kb_id=%s knowledge_id_count=%d",
                        target.knowledge_base_id, len(target.knowledge_ids))
        try:
            rows = await self._hybrid_search(target.knowledge_base_id, scoped)
        except Exception as error:
            logger.warning("Search kb_search_error kb_id=%s target_type=%s query=%s error=%s", target.knowledge_base_id,
                           target.type, sanitize_for_log(scoped.query_text), error)
            raise
        logger.info("Search kb_result kb_id=%s target_type=%s hit_count=%d", target.knowledge_base_id, target.type, len(rows))
        return rows

    async def query_vector(self, kb_id: str, params: SearchParams) -> tuple[float, ...]:
        """按请求形态（图片查询或文本查询）通过底层后端计算不可变查询向量元组。"""
        backend = self.knowledge_base_service
        if isinstance(params, ImageSearchParams) and params.query_image:
            if not isinstance(backend, ImageQueryEmbedder):
                raise ValueError("this deployment cannot embed a query image")
            vector = tuple(await backend.get_query_image_embedding(kb_id, params.query_image))
            if not vector:
                raise ValueError("embedding model returned no vector for the query image")
            return vector
        if not isinstance(backend, TargetSearchService):
            raise TypeError("the search backend does not expose query embeddings")
        return tuple(await backend.get_query_embedding(kb_id, params.query_text))

    async def run_query_expansion(self, ctx: ExecutionContext, chat: ChatManage) -> list[SearchResult]:
        """在主召回不足时，基于本地关键词扩展变体以 0.8 倍关键词阈值并发补搜各目标知识库。"""
        params = chat.recall_params()
        targets = chat.request.search_targets
        logger.info("Search recall_low current=%d threshold=%d", len(chat.state.search_result or ()), params.match_count)
        if params.disable_keywords_match:
            logger.info("Search expansion_skip reason=keyword_match_disabled")
            return []
        variants = expand_queries(chat.request.search.query_text, params.query_text)
        logger.info("Search local_expansion_result variants=%d", len(variants))
        if not variants:
            return []

        logger.info("Search expansion_start variants=%d", len(variants))
        expansion = SearchParams(
            match_count=max(params.match_count, chat.request.effective_rerank_top_k) * 2,
            vector_threshold=params.vector_threshold, keyword_threshold=params.keyword_threshold * 0.8,
            disable_vector_match=True, tag_ids=params.tag_ids, scope_tag_ids=params.scope_tag_ids,
        )
        jobs = len(variants) * len(targets)
        cap = max(1, min(16, jobs))
        logger.info("Search expansion_concurrency jobs=%d cap=%d", jobs, cap)
        semaphore = asyncio.Semaphore(cap)
        results = []

        async def lookup(query: str, target: SearchTarget) -> None:
            async with semaphore:
                ctx.check_cancelled()
                scoped = _scope_target_params(target, replace(expansion, query_text=query))
                if scoped is None:
                    return
                try:
                    rows = await self._hybrid_search(target.knowledge_base_id, scoped)
                except Exception as error:
                    logger.warning("Search expansion_error kb_id=%s error=%s", target.knowledge_base_id, error)
                    return
                results.extend(
                    row if row.knowledge_base_id == target.knowledge_base_id else
                    replace(row, knowledge_base_id=target.knowledge_base_id) for row in rows
                )
                if rows:
                    logger.info("Search expansion_hits kb_id=%s query=%s hits=%d",
                                target.knowledge_base_id, sanitize_for_log(query), len(rows))

        async with asyncio.TaskGroup() as tasks:
            for query in variants:
                for target in targets:
                    if target.knowledge_base_id:
                        tasks.create_task(lookup(query, target))
        ctx.check_cancelled()
        if results:
            logger.info("Search expansion_done added=%d", len(results))
        return results

    async def search_web_if_enabled(
        self, ctx: ExecutionContext, request: PipelineRequest, query: str,
    ) -> list[SearchResult]:
        """当开启联网搜索且配置了提供商时，在独立 Span 内发起外部网页检索并转换为标准证据。"""
        ctx.check_cancelled()
        if not request.web_search_enabled or self.web_search_service is None:
            return []
        provider_id = request.web_search_provider_id
        if not provider_id:
            logger.warning("Search web_config_missing")
            return []
        limit = request.web_search_max_results if request.web_search_max_results > 0 else DEFAULT_WEB_SEARCH_MAX_RESULTS
        web_request = WebSearchRequest(query=query, max_results=limit, include_date=request.web_search_include_date)
        span = self.tracer.start_span("web_search", {
            "provider_id": provider_id, "query": query, "max_results": limit, "include_date": web_request.include_date,
        }, {})
        token = current_retrieve_span.set(span)
        rows: Sequence[WebSearchResult | None] = ()
        error: BaseException | None = None
        try:
            client = await self.web_search_service.resolve(provider_id)
            rows = await client.search(web_request)
        except asyncio.CancelledError as exc:
            error = exc
            raise
        except Exception as exc:
            error = exc
            logger.warning("Search web_search_error provider_id=%s error=%s", provider_id, exc)
            return []
        finally:
            current_retrieve_span.reset(token)
            span.finish({"hit_count": len(rows)}, error)
        results = convert_web_search_results(rows)
        logger.info("Search web_hits hit_count=%d", len(results))
        return results

    # -----------------------------------------------------------------------
    # 内部底层检索调用辅助方法
    # -----------------------------------------------------------------------

    async def _search_combined(
        self, ctx: ExecutionContext, kb_ids: tuple[str, ...], params: SearchParams,
    ) -> list[SearchResult]:
        """对未施加特殊阈值覆盖的整库目标集合发起一次合并混合检索。"""
        ctx.check_cancelled()
        try:
            rows = await self._hybrid_search(kb_ids[0], params)
        except Exception as error:
            logger.warning("Search combined_kb_search_error kb_ids=%s error=%s", kb_ids, error)
            raise
        logger.info("Search combined_kb_result kb_ids=%s hit_count=%d", kb_ids, len(rows))
        return rows

    async def _search_image_target(
        self, ctx: ExecutionContext, target: SearchTarget, params: SearchParams,
    ) -> list[SearchResult]:
        """为单个目标独立计算查询图片向量后执行单目标检索。"""
        ctx.check_cancelled()
        try:
            vector = await self.query_vector(target.knowledge_base_id, params)
        except Exception as error:
            raise _embedding_error(target.knowledge_base_id, "cannot embed the query image", error) from error
        return await self.search_single_target(ctx, target, replace(params, query_embedding=vector))

    async def _hybrid_search(self, kb_id: str, params: SearchParams) -> list[SearchResult]:
        """自适应调用 ``TargetSearchService.hybrid_search`` 或通用 ``DocumentSearch.search``。"""
        backend = self.knowledge_base_service
        if isinstance(backend, TargetSearchService):
            return await backend.hybrid_search(kb_id, params)
        return await backend.search(replace(params, knowledge_base_ids=params.knowledge_base_ids or (kb_id,)))


@dataclass(kw_only=True)
class PluginSearchParallel(StagePlugin):
    """多路并行召回阶段插件（``CHUNK_SEARCH_PARALLEL``），隔离各分支状态并在汇聚时内容去重。"""

    search_plugin: PluginSearch
    knowledge_base_service: DocumentSearch | TargetSearchService | None = None
    knowledge_service: SearchKnowledgeRepository | None = None
    config: ConversationConfig | None = None
    web_search_service: WebSearchService | None = None
    session_service: KnowledgeQAService | None = None
    chunk_repo: SearchChunkRepository | None = None
    knowledge_repo: SearchKnowledgeRepository | None = None
    graph_repo: object | None = None
    search_entity_plugin: PluginSearchEntity | None = None
    # 宿主扩展召回插件各自声明激活事件，通过 clone() 获得独立状态并按注册顺序合并结果。
    additional_recall_plugins: tuple[Plugin, ...] = ()

    events = (EventType.CHUNK_SEARCH_PARALLEL,)

    async def on_event(self, ctx: ExecutionContext, event: EventType, chat: ChatManage, next: Next) -> PluginError | None:
        """并行驱动主文献检索、可选实体检索及额外召回分支，汇总去重结果并写回 ``chat.state``。"""
        ctx.check_cancelled()
        if not chat.needs_retrieval():
            logger.info("SearchParallel skip session_id=%s reason=intent_no_search", chat.request.session_id)
            return await next()
        logger.info("SearchParallel start session_id=%s has_entities=%s", chat.request.session_id, bool(chat.state.entity))

        legs: list[tuple[Plugin, EventType]] = [(self.search_plugin, EventType.CHUNK_SEARCH)]
        if self.search_entity_plugin is not None and chat.state.entity:
            legs.append((self.search_entity_plugin, EventType.ENTITY_SEARCH))
        for plugin in self.additional_recall_plugins:
            legs.extend((plugin, activation) for activation in plugin.activation_events())

        async def run(plugin: Plugin, stage: EventType, branch: ChatManage) -> PluginError | None:
            try:
                error = await plugin.on_event(ctx, stage, branch, _noop)
            except Exception as exc:
                error = ERR_SEARCH.with_error(exc)
            logger.info("SearchParallel branch_done stage=%s result_count=%d has_error=%s",
                        stage, len(branch.state.search_result or ()), error is not None and error is not ERR_SEARCH_NOTHING)
            return None if error is ERR_SEARCH_NOTHING else error

        branches = [chat.clone() for _ in legs]
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(run(plugin, stage, branch)) for (plugin, stage), branch in zip(legs, branches)]
        ctx.check_cancelled()
        errors = [task.result() for task in tasks]
        chat.state.resolved_search_targets = branches[0].state.resolved_search_targets
        chat.state.search_result = remove_duplicate_results(
            [row for branch in branches for row in branch.state.search_result or ()]
        )
        for (_, stage), error in zip(legs, errors):
            if error is not None:
                logger.warning("SearchParallel branch_error stage=%s error=%s", stage, error.err)
        logger.info("SearchParallel complete session_id=%s chunk_results=%d total_results=%d error_count=%d",
                    chat.request.session_id, len(branches[0].state.search_result or ()), len(chat.state.search_result),
                    sum(error is not None for error in errors))
        if not chat.state.search_result:
            return errors[0] or ERR_SEARCH_NOTHING
        return await next()


# ---------------------------------------------------------------------------
# 底层搜索后端能力协议与公开去重函数
# ---------------------------------------------------------------------------


@runtime_checkable
class TargetSearchService(Protocol):
    """支持多目标共享查询向量的原始混合检索后端协议。"""

    async def get_knowledge_bases_by_ids(self, kb_ids: Sequence[str]) -> Sequence[SearchKnowledgeBase]:
        """批量查询知识库元数据以定位共享向量模型及关键词降级资格。"""
        ...

    async def get_query_embedding(self, kb_id: str, query_text: str) -> Sequence[float]:
        """为共享向量空间的检索目标计算查询文本向量。"""
        ...

    async def hybrid_search(self, kb_id: str, params: SearchParams) -> list[SearchResult]:
        """对指定主知识库执行不带重排的混合召回与水合。"""
        ...


@runtime_checkable
class ImageQueryEmbedder(Protocol):
    """可选的查询图片向量化能力协议，供以图搜图检索目标调用。"""

    async def get_query_image_embedding(self, kb_id: str, image: bytes) -> Sequence[float]:
        """使用目标知识库的多模态模型编码查询图片。"""
        ...


def embedding_anchor(targets: Sequence[SearchTarget], kbs: Mapping[str, SearchKnowledgeBase]) -> str | None:
    """按请求顺序选择首个允许向量检索且绑定了模型的库。"""
    for target in targets:
        kb = kbs.get(target.knowledge_base_id)
        if kb is not None and kb.has_embedding_model:
            return kb.id
    return None


def remove_duplicate_results(results: Sequence[SearchResult | None]) -> list[SearchResult]:
    """按分块 ID 与归一化正文 MD5 签名双重去重，去重时将被丢弃项的多模态图像证据继承至保留项。"""
    seen = set()
    signatures: dict[str, int] = {}
    unique: list[SearchResult] = []
    for row in results:
        if row is None or row.id in seen:
            continue
        content = " ".join(row.content.lower().split())
        if content:
            signature = hashlib.md5(content.encode("utf-8"), usedforsecurity=False).hexdigest()
            if signature in signatures:
                index = signatures[signature]
                unique[index] = inherit_image_evidence(unique[index], row)
                continue
            signatures[signature] = len(unique)
        seen.add(row.id)
        unique.append(row)
    return unique


# ---------------------------------------------------------------------------
# 内部目标参数构造、日志采样与错误包装辅助函数
# ---------------------------------------------------------------------------


def _target_reports_embed_failure(kb: SearchKnowledgeBase | None) -> bool:
    """判断知识库在向量化失败时是否无法降级至关键词召回（FAQ 库或仅开启向量通道的库）。"""
    return kb is not None and (kb.knowledge_base_type == "faq" or (kb.vector_enabled and not kb.keyword_enabled))


def _scope_target_params(target: SearchTarget, params: SearchParams) -> SearchParams | None:
    """为单个 ``SearchTarget`` 派生限定文献范围与生效召回阈值的 ``SearchParams`` 副本。"""
    if target.type == "knowledge" and not target.knowledge_ids:
        return None
    vector, keyword = target.recall_thresholds(params.vector_threshold, params.keyword_threshold)
    return replace(
        params, knowledge_base_ids=None, knowledge_ids=target.knowledge_ids if target.type == "knowledge" else None,
        vector_threshold=vector, keyword_threshold=keyword, skip_context_enrichment=True, rerank=None,
    )


def _log_score_sample(action: str, results: Sequence[SearchResult]) -> None:
    """输出前 8 条检索命中的得分与匹配类型日志采样。"""
    limit = 8
    for index, row in enumerate(results[:limit]):
        logger.info("Search %s index=%d chunk_id=%s score=%.4f match_type=%s",
                    action, index, row.id, row.score, row.match_type)
    if len(results) > limit:
        logger.info("Search %s_summary total=%d logged=%d truncated=%d",
                    action, len(results), limit, len(results) - limit)


def _embedding_error(kb_id: str, reason: str, cause: Exception) -> RuntimeError:
    """构造附带知识库 ID 与原始异常链的向量化失败错误。"""
    error = RuntimeError(f"knowledge base {kb_id} {reason}: {cause}")
    error.__cause__ = cause
    return error


async def _noop() -> None:
    """并行子分支调用插件时使用的空 ``next`` 占位协程。"""
    return None
