"""多文献库检索的向量存储分组、同构嵌入模型校验与通道参数构造。

在跨专题/多文献库联合检索场景下，不同知识库可能绑定不同向量存储实例或配置不同的
索引通道开关。本模块在进入并发扇出召回前完成以下准备工作：
- 向量空间一致性校验：核验所有参与检索的知识库指向相同的嵌入模型（名称、端点、维度一致），
  避免将不同向量空间下的余弦相似度混入同一排序池；
- 按存储实例分桶：以 ``vector_store_id`` 将知识库归组，共享 12 秒总解析预算解析底层组合引擎；
- 通道请求构造：按知识库类型（文档库 / FAQ 库）及开关生成隔离的向量与关键词 ``RetrieveParams``。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from .knowledgebase_search import EmbeddingModelService, KnowledgeBaseRepository, _embed_with_model
from .knowledgebase_search_fanout import (
    CompositeRetrieveEngine, StoreGroup, VectorStoreBindingInvalidError, VectorStoreUnavailableError, sanitize_for_log,
)
from .retriever import RetrieveParams, RetrieverType
from .search import SearchParams

logger = logging.getLogger(__name__)

# 解析全部存储分组底层检索引擎共享的最大时间预算（秒）。
STORE_RESOLVE_BUDGET = 12


# ---------------------------------------------------------------------------
# 核心数据结构、依赖协议与领域异常
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class SearchKnowledgeBase:
    """参与文献检索的单个知识库元数据投影。

    ``id`` 标识知识库，该库内的每篇文献由 ``knowledge_id`` 标识；字段涵盖向量/关键词开关、
    外部向量存储绑定、离线派生问题与图像向量能力以及图表原件存储配置。
    """

    id: str
    embedding_model_id: str = ""
    vector_enabled: bool = True
    keyword_enabled: bool = True
    vector_store_id: str | None = None
    knowledge_base_type: str = "document"
    question_generation_enabled: bool = False
    image_vector_enabled: bool = False
    storage_provider: str = ""
    storage_backend_id: str | None = None

    @property
    def has_embedding_model(self) -> bool:
        """返回该知识库是否启用了向量检索且配置了非空嵌入模型 ID。"""
        return self.vector_enabled and bool(self.embedding_model_id)


@dataclass(frozen=True, slots=True)
class GroupRequest:
    """单一向量存储分组内的通道参数构造上下文。"""

    primary: SearchKnowledgeBase
    members: tuple[SearchKnowledgeBase, ...]
    search: SearchParams
    depth: int
    models: EmbeddingModelService

    def params_for(
        self, channel: RetrieverType, members: Sequence[SearchKnowledgeBase], threshold: float,
        *, embedding: Sequence[float] = (), knowledge_type: str = "",
    ) -> RetrieveParams:
        """为指定通道与成员知识库子集构造标准化 ``RetrieveParams``。

        每个通道只检索其成员库，沿用请求的文献 ID，并按库设置派生问题排除集。
        """
        return RetrieveParams(
            retriever_type=channel, query=self.search.query_text, embedding=embedding,
            knowledge_base_ids=tuple(kb.id for kb in members), knowledge_ids=self.search.knowledge_ids or (),
            exclude_generated_question_kb_ids=tuple(
                kb.id for kb in members if kb.knowledge_base_type != "faq" and not kb.question_generation_enabled
            ),
            top_k=self.depth, threshold=threshold, knowledge_type=knowledge_type,
        )


# 单个检索通道可展开为多个物理索引查询（例如同一向量通道拆分为普通文献与 FAQ 索引）。
ChannelBuilder = Callable[[GroupRequest], Awaitable[Sequence[RetrieveParams]]]
# 按可选绑定存储 ID 解析组合检索引擎的异步回调类型。
StoreEngineResolver = Callable[[str | None], Awaitable[CompositeRetrieveEngine]]


class SearchKnowledgeBaseRepository(KnowledgeBaseRepository, Protocol):
    """支持按 ID 列表批量读取检索知识库元数据的只读仓储协议。"""

    async def get_knowledge_bases_by_ids(self, kb_ids: Sequence[str]) -> Sequence[SearchKnowledgeBase]:
        """批量查询指定知识库 ID 对应的检索元数据。"""
        ...


@dataclass(frozen=True, slots=True)
class EmbeddingModelIdentity:
    """用于判断不同模型配置是否指向同一物理向量空间的归一化身份三元组。"""

    name: str
    base_url: str
    dimension: int


class SearchModelService(EmbeddingModelService, Protocol):
    """在向量化基础上支持查询模型身份元数据的服务协议。"""

    async def get_model_by_id(self, model_id: str) -> EmbeddingModelIdentity | None:
        """按配置 ID 读取模型名称、端点地址与向量维度信息。"""
        ...


class EmbeddingModelMismatchError(ValueError):
    """跨知识库检索时，所选知识库使用了互不兼容的嵌入模型时抛出（错误码 1000）。"""

    code = 1000


class KnowledgeBaseNotFoundError(LookupError):
    """请求的主知识库或全部目标知识库不存在时抛出（错误码 1003）。"""

    code = 1003


# ---------------------------------------------------------------------------
# 公开分组、模型校验与通道注册入口
# ---------------------------------------------------------------------------


async def resolve_store_groups(
    primary: SearchKnowledgeBase, kbs: Sequence[SearchKnowledgeBase], params: SearchParams, depth: int,
    models: EmbeddingModelService, resolve_engine: StoreEngineResolver, builders: Mapping[RetrieverType, ChannelBuilder],
    *, deadline: float | None = None,
) -> list[StoreGroup]:
    """按 ``vector_store_id`` 将知识库分桶，解析各自检索引擎并构建各通道召回参数。

    超时与错误映射策略：
        - 所有存储组的引擎解析共享 ``STORE_RESOLVE_BUDGET``（12 秒）与上层 ``deadline`` 的较小值；
        - 引擎解析遇到的 ``PermissionError`` 映射为 ``VectorStoreBindingInvalidError``，
          ``FileNotFoundError`` / ``ConnectionError`` / ``TimeoutError`` 映射为 ``VectorStoreUnavailableError``；
        - 通道参数构造遵循调用方传入的 ``deadline``，并在异常上附加 ``"build store-group params"`` 诊断注记。
    """
    buckets: dict[str, list[SearchKnowledgeBase]] = {}
    for kb in kbs:
        buckets.setdefault(kb.vector_store_id or "", []).append(kb)

    groups = []
    loop = asyncio.get_running_loop()
    resolve_deadline = loop.time() + STORE_RESOLVE_BUDGET
    if deadline is not None:
        resolve_deadline = min(resolve_deadline, deadline)
    for store_id, members in buckets.items():
        try:
            # 所有引擎解析共享 12 秒总预算；随后的参数构造仍使用调用方的完整取消截止时间。
            async with asyncio.timeout_at(resolve_deadline):
                if loop.time() >= resolve_deadline:
                    raise TimeoutError("store resolution budget exhausted")
                engine = await resolve_engine(store_id or None)
        except Exception as error:
            logger.warning("resolve store engine: store_id=%s reason=%s", sanitize_for_log(store_id), error)
            if isinstance(error, PermissionError):
                raise VectorStoreBindingInvalidError("vector store bound to the knowledge base is not available") from error
            if isinstance(error, (FileNotFoundError, ConnectionError, TimeoutError)):
                raise VectorStoreUnavailableError("vector store is currently unavailable") from error
            raise

        context = GroupRequest(primary, tuple(members), params, depth, models)
        base = []
        try:
            for channel, build in builders.items():
                if engine.supports(channel):
                    async with asyncio.timeout_at(deadline):
                        requests = await build(context)
                    if any(p.retriever_type != channel for p in requests):
                        raise ValueError(f"channel builder produced a request for a different retriever: {channel}")
                    base.extend(requests)
        except Exception as error:
            error.add_note("build store-group params")
            raise
        groups.append(StoreGroup(store_id, tuple(kb.id for kb in members), engine, tuple(base), depth))
    return groups


async def validate_same_embedding_model(kbs: Sequence[SearchKnowledgeBase], models: SearchModelService) -> None:
    """校验跨库检索涉及的所有知识库均使用同一向量空间（空模型键跳过校验）。

    Raises:
        EmbeddingModelMismatchError: 至少两个知识库指向了不同的向量模型身份键。
    """
    if len(kbs) <= 1:
        return
    keys = await resolve_embedding_model_keys(kbs, models)
    primary_key = None
    for kb in kbs:
        key = keys[kb.id]
        if key == "":
            continue
        if primary_key is None:
            primary_key = key
        elif key != primary_key:
            logger.warning("embedding model mismatch: primary=%s diverging=%s kb=%s kb_count=%d",
                           sanitize_for_log(primary_key), sanitize_for_log(key), sanitize_for_log(kb.id), len(kbs))
            raise EmbeddingModelMismatchError(
                "selected knowledge bases use different embedding models; "
                "multi-KB search requires every knowledge base to share a single embedding model"
            )


async def resolve_embedding_model_keys(
    kbs: Sequence[SearchKnowledgeBase], models: SearchModelService,
) -> dict[str, str]:
    """解析每个知识库对应的归一化向量空间标识（``name|base_url|dimension``）。

    相同的 ``embedding_model_id`` 仅查询一次模型服务；当模型记录缺失或查询异常时，
    安全降级为原始 ``embedding_model_id`` 字符串。
    """
    # 相同模型配置 ID 仅查询一次；不同配置 ID 若指向同一模型名、端点和维度仍视为兼容向量空间。
    keys: dict[str, str] = {}
    for model_id in dict.fromkeys(kb.embedding_model_id for kb in kbs):
        try:
            model = await models.get_model_by_id(model_id)
        except Exception as error:
            logger.warning("cannot resolve embedding model %s: %s", sanitize_for_log(model_id), error)
            model = None
        else:
            if model is None:
                logger.warning("cannot resolve embedding model %s", sanitize_for_log(model_id))
        keys[model_id] = f"{model.name}|{model.base_url}|{model.dimension}" if model is not None else model_id
    return {kb.id: keys[kb.embedding_model_id] for kb in kbs}


def channel_builders(extra: Mapping[RetrieverType, ChannelBuilder] | None) -> dict[RetrieverType, ChannelBuilder]:
    """构建默认通道（向量 + 关键词）与宿主扩展通道的参数构造器映射表。"""
    builders: dict[RetrieverType, ChannelBuilder] = {
        RetrieverType.VECTOR: _vector_requests, RetrieverType.KEYWORDS: _keyword_requests,
    }
    if extra:
        builders.update(extra)
    return builders


# ---------------------------------------------------------------------------
# 内置通道请求构造辅助函数
# ---------------------------------------------------------------------------


async def _vector_requests(group: GroupRequest) -> list[RetrieveParams]:
    """构造向量召回通道的物理请求列表，按文档型与 FAQ 型知识库自动拆分索引查询。"""
    if group.search.disable_vector_match:
        return []
    members = [kb for kb in group.members if kb.has_embedding_model]
    if not members:
        return []
    logger.info("vector retrieval supported, preparing vector retrieval parameters")
    embedding = group.search.query_embedding
    if embedding is None or len(embedding) == 0:
        kb = group.primary if group.primary.has_embedding_model else members[0]
        logger.info("generating query embedding for model %r", kb.embedding_model_id)
        try:
            embedding = await _embed_with_model(kb.embedding_model_id, group.search.query_text, group.models)
        except Exception:
            logger.exception("failed to resolve query embedding for model %r", kb.embedding_model_id)
            raise
        logger.info("generated query embedding, vector length=%d", len(embedding))
    else:
        logger.info("using precomputed query embedding, vector length=%d", len(embedding))

    docs = [kb for kb in members if kb.knowledge_base_type != "faq"]
    faqs = [kb for kb in members if kb.knowledge_base_type == "faq"]
    requests = [
        group.params_for(RetrieverType.VECTOR, subset, group.search.vector_threshold,
                         embedding=embedding, knowledge_type=kind)
        for subset, kind in ((docs, ""), (faqs, "faq")) if subset
    ]
    logger.info("vector retrieval parameters setup completed")
    return requests


async def _keyword_requests(group: GroupRequest) -> list[RetrieveParams]:
    """构造 BM25 关键词召回通道请求（自动排除禁用关键词或 FAQ 类型的知识库）。"""
    if group.search.disable_keywords_match:
        return []
    members = [kb for kb in group.members if kb.keyword_enabled and kb.knowledge_base_type != "faq"]
    if not members:
        return []
    logger.info("keyword retrieval supported, preparing keyword retrieval parameters")
    request = group.params_for(RetrieverType.KEYWORDS, members, group.search.keyword_threshold)
    logger.info("keyword retrieval parameters setup completed")
    return [request]
