"""文献多库多通道原始混合召回编排器。

本模块负责将一次文献检索请求从高层参数推进至底层各存储分组的原始召回结果集，
串联以下核心步骤并统一接入 ``RetrieveTracer`` Span 追踪：
1. 加载目标知识库元数据并校验跨库嵌入模型同构性；
2. 计算多库放大后的召回候选池深度，按文本或查询图片预计算查询向量；
3. 按向量存储分桶解析引擎、配置通道参数并探测多模态图像召回准入；
4. 并发扇出至全部存储分组执行召回，返回保留各通道与引擎边界的 ``list[RetrieveResult]``。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from .knowledgebase_search import get_query_embedding, get_query_image_embedding
from .knowledgebase_search_fanout import StoreGroup, retrieve_from_stores, sanitize_for_log
from .knowledgebase_search_image import apply_image_recall
from .knowledgebase_search_storegroup import (
    ChannelBuilder, KnowledgeBaseNotFoundError, SearchKnowledgeBase, SearchKnowledgeBaseRepository,
    SearchModelService, StoreEngineResolver,
    channel_builders, resolve_store_groups, validate_same_embedding_model,
)
from .retrieval_trace import LogTracer, RetrieveTracer, current_retrieve_span, summarize_retrieve_output
from .retriever import RetrieveResult, RetrieverType
from .retriever_config import DEFAULT_RETRIEVAL_TOP_K
from .search import ImageSearchParams, SearchParams, _MAX_RETRIEVAL_POOL_SIZE

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 核心混合召回服务
# ---------------------------------------------------------------------------


class HybridSearchRecall:
    """面向文献多模态检索的底层混合召回协调器。

    由调用方注入知识库仓储、模型服务与存储引擎解析器。``kb_id`` 标识主文献库，
    同一请求中的多个文献库可绑定相同或不同向量存储，但必须共享同一向量空间；
    具体文献过滤由 ``knowledge_ids`` 施加。

    本类返回的原始召回列表保留了每个后端引擎与检索通道的边界及部分错误，
    可直接交付下游 RRF 融合模块处理。
    """

    def __init__(
        self, *, repo: SearchKnowledgeBaseRepository, models: SearchModelService,
        resolve_engine: StoreEngineResolver, extra_channels: Mapping[RetrieverType, ChannelBuilder] | None = None,
        tracer: RetrieveTracer | None = None,
    ) -> None:
        self._repo = repo
        self._models = models
        self._resolve_engine = resolve_engine
        self._channels = channel_builders(extra_channels)
        self._tracer = tracer if tracer is not None else LogTracer()

    async def hybrid_search(
        self, kb_id: str, params: SearchParams, *, deadline: float | None = None,
    ) -> list[RetrieveResult]:
        """执行服务层原始多路召回（外部请求进入前可先调用 ``SearchParams.validate()``）。

        Args:
            kb_id: 主文献库 ID；当 ``params.knowledge_base_ids`` 为空时作为唯一目标库。
            params: 检索请求参数（支持文本 ``SearchParams`` 与图文 ``ImageSearchParams``）。
            deadline: 事件循环单调时钟下的绝对截止时间；召回期间取消任务会广播停止各分支，
                若各组均交回部分结果则保留返回，若某组因取消整组失败则向外传播取消。

        Returns:
            按存储分组与通道汇聚的原始 ``RetrieveResult`` 列表。
        """
        return (await self._recall(kb_id, params, deadline=deadline)).results

    async def get_query_embedding(self, kb_id: str, query_text: str) -> Sequence[float]:
        """复用内部知识库仓储与模型服务计算查询文本向量。"""
        return await get_query_embedding(kb_id, query_text, repo=self._repo, model_service=self._models)

    async def get_query_image_embedding(self, kb_id: str, image: bytes) -> Sequence[float]:
        """复用内部知识库仓储与模型服务计算查询图片的多模态向量。"""
        return await get_query_image_embedding(kb_id, image, repo=self._repo, model_service=self._models)

    # -----------------------------------------------------------------------
    # 内部召回编排与查询准备方法
    # -----------------------------------------------------------------------

    async def _recall(
        self, kb_id: str, params: SearchParams, *, deadline: float | None = None,
    ) -> _RecallBatch:
        """执行完整召回并打包上下文（主库、知识库列表、存储分组、深度与召回结果）供 FAQ 迭代复用。"""
        params = replace(params, match_count=params.effective_match_count)
        if params.tag_ids:
            raise NotImplementedError("tag filters are not supported by text recall")
        kb_ids = params.knowledge_base_ids or (kb_id,)
        logger.info("hybrid search: kb_ids=%r query=%s", kb_ids, sanitize_for_log(params.query_text))
        async with asyncio.timeout_at(deadline):
            primary, kbs, params, depth = await self._prepare_query(kb_id, kb_ids, params)

        groups = await resolve_store_groups(
            primary, kbs, params, depth, self._models, self._resolve_engine, self._channels, deadline=deadline,
        )
        if not any(group.base_params for group in groups):
            logger.info("no retrievable indexing pipelines across %d KBs", len(kbs))
            return _RecallBatch(primary, kbs, groups, depth, [])

        async with asyncio.timeout_at(deadline):
            groups = await apply_image_recall(groups, kbs, params, self._models)
        groups = [replace(group, tracer=self._tracer) for group in groups]
        logger.info("starting multi-store retrieval: group_count=%d", len(groups))
        span = self._tracer.start_span("retrieve", {
            "query_text": params.query_text, "kb_ids": kb_ids, "knowledge_ids": params.knowledge_ids,
            "match_count": depth, "vector_threshold": params.vector_threshold,
            "keyword_threshold": params.keyword_threshold, "disable_vector_match": params.disable_vector_match,
            "disable_keywords_match": params.disable_keywords_match, "group_count": len(groups),
        }, {
            "primary_kb_id": kb_id, "primary_kb_type": primary.knowledge_base_type,
            "embedding_model_id": primary.embedding_model_id,
            "has_query_embedding": params.query_embedding is not None and len(params.query_embedding) > 0,
        })
        token = current_retrieve_span.set(span)
        try:
            results = await retrieve_from_stores(groups, deadline=deadline)
        except BaseException as error:
            span.finish(summarize_retrieve_output(()), error)
            logger.error("retrieval failed: kb_ids=%r query=%s error=%r", kb_ids, sanitize_for_log(params.query_text), error)
            raise
        else:
            span.finish(summarize_retrieve_output(results), None)
            return _RecallBatch(primary, kbs, groups, depth, results)
        finally:
            current_retrieve_span.reset(token)

    async def _prepare_query(
        self, kb_id: str, kb_ids: Sequence[str], params: SearchParams,
    ) -> tuple[SearchKnowledgeBase, Sequence[SearchKnowledgeBase], SearchParams, int]:
        """加载并校验知识库集合，推导候选池放大深度，并在缺失时计算查询文本或图片向量。"""
        try:
            kbs = await self._repo.get_knowledge_bases_by_ids(kb_ids)
        except Exception:
            logger.exception("failed to load knowledge bases: kb_ids=%r", kb_ids)
            raise
        if not kbs:
            raise KnowledgeBaseNotFoundError("knowledge base not found")
        if not params.disable_vector_match:
            await validate_same_embedding_model([kb for kb in kbs if kb.has_embedding_model], self._models)
        primary = next((kb for kb in kbs if kb.id == kb_id), None)
        if primary is None:
            raise KnowledgeBaseNotFoundError("knowledge base not found")

        depth = min(max(params.match_count * 5, DEFAULT_RETRIEVAL_TOP_K) * len(kb_ids), _MAX_RETRIEVAL_POOL_SIZE)
        embedding_kb = primary if primary.has_embedding_model else next((kb for kb in kbs if kb.has_embedding_model), None)
        needs_embedding = params.query_embedding is None or len(params.query_embedding) == 0
        if isinstance(params, ImageSearchParams) and params.query_image and not params.disable_vector_match and needs_embedding:
            if embedding_kb is None:
                raise ValueError("no embedding model for the query image")
            embedding = await self.get_query_image_embedding(embedding_kb.id, params.query_image)
            params = replace(params, query_embedding=embedding)
        elif needs_embedding and embedding_kb is not None and not params.disable_vector_match:
            embedding = await self.get_query_embedding(embedding_kb.id, params.query_text)
            params = replace(params, query_embedding=embedding)
        return primary, kbs, params, depth


# ---------------------------------------------------------------------------
# 内部召回批次上下文容器
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _RecallBatch:
    """单次召回的内部快照，供 ``HybridSearchService`` 与 FAQ 迭代补抽共享存储组与目标库元数据。"""

    primary: SearchKnowledgeBase
    knowledge_bases: Sequence[SearchKnowledgeBase]
    groups: list[StoreGroup]
    depth: int
    results: list[RetrieveResult]
