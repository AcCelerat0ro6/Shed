"""学术文献多模态 RAG 运行时资源装配容器模块。

本模块是 RAG 检索引擎面向宿主应用的资源生命周期总入口，通过异步上下文管理器
``open_rag_container`` 统一托管 PostgreSQL 异步连接池、Elasticsearch 8 检索引擎与
预加载的只读提示词模板集（``RagPrompts``），并提供混合文献检索服务组装工厂。
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import httpx

from .prompts import RagPrompts
from .retrieval.elasticsearch_repository import ElasticsearchRetrieveRepository
from .retrieval.engine_factory import ElasticsearchStore, open_elasticsearch
from .retrieval.hybrid_search import HybridSearchRecall
from .retrieval.hybrid_search_service import HybridSearchService
from .retrieval.image_rerank import ImageLoader
from .retrieval.knowledgebase_search_rerank import RerankModelService
from .retrieval.knowledgebase_search_results import SearchResultRepository
from .retrieval.knowledgebase_search_storegroup import (
    ChannelBuilder,
    SearchKnowledgeBaseRepository,
    SearchModelService,
    StoreEngineResolver,
)
from .retrieval.postgres_search_result_repository import PostgresSearchResultRepository
from .retrieval.retrieval_trace import RetrieveTracer
from .retrieval.retriever import (
    RetrieveEngine,
    RetrieveEngineService,
    RetrieverEngineParams,
    RetrieverEngineType,
    RetrieverType,
)
from .retrieval.retriever_config import RetrievalConfig
from .retrieval.store_engine_registry import StoreEngineRegistry
from .settings import PDFParserSettings, PostgresSettings, RagSettings

if TYPE_CHECKING:
    from asyncpg import Pool


def open_postgres(settings: PostgresSettings) -> AbstractAsyncContextManager[Pool]:
    """延迟导入 ``asyncpg`` 并以 UTC 时区配置打开 PostgreSQL 异步连接池。"""
    try:
        import asyncpg
    except ModuleNotFoundError as exc:
        if exc.name != "asyncpg":
            raise
        raise RuntimeError("PostgreSQL support requires the rag extra: uv sync --extra rag") from exc
    return asyncpg.create_pool(
        host=settings.host,
        port=settings.port,
        user=settings.user,
        password=settings.password,
        database=settings.database,
        min_size=1,
        server_settings={"timezone": "UTC"},
    )


@dataclass(frozen=True, slots=True)
class RagContainer:
    """不可变 RAG 运行时资源容器，持有已打开的双存储连接、提示词与检索引擎。"""

    database: Pool
    elasticsearch: ElasticsearchStore
    prompts: RagPrompts
    engine: RetrieveEngine
    pdf_parser: PDFParserSettings | None = None

    def create_document_search(
        self, *, repo: SearchKnowledgeBaseRepository, results: SearchResultRepository | None = None,
        models: SearchModelService, resolve_engine: StoreEngineResolver | None = None,
        config: RetrievalConfig | None = None, rerank_models: RerankModelService | None = None,
        default_kb_id: str | None = None, extra_channels: Mapping[RetrieverType, ChannelBuilder] | None = None,
        extra_rrf_weights: Mapping[RetrieverType, float] | None = None, tracer: RetrieveTracer | None = None,
        load_image: ImageLoader | None = None,
    ) -> HybridSearchService:
        """默认通过容器的 PostgreSQL 连接池回查；宿主也可以注入自己的只读仓储。"""
        if results is None:
            results = PostgresSearchResultRepository(self.database)
        if resolve_engine is None:
            registry: StoreEngineRegistry[object] = StoreEngineRegistry([
                RetrieverEngineParams(retriever_type=channel) for channel in self.engine.support()
            ])
            registry.register(RetrieverEngineType.ELASTICSEARCH, self.engine)
            resolve_engine = registry
        recall = HybridSearchRecall(
            repo=repo,
            models=models,
            resolve_engine=resolve_engine,
            extra_channels=extra_channels,
            tracer=tracer,
        )
        return HybridSearchService(
            recall=recall,
            repo=repo,
            results=results,
            config=config,
            rerank_models=rerank_models,
            default_kb_id=default_kb_id,
            extra_rrf_weights=extra_rrf_weights,
            tracer=tracer,
            load_image=load_image,
        )


@asynccontextmanager
async def open_rag_container(
    settings: RagSettings | None = None, *,
    read_only: bool = False,
    engine_factory: Callable[[ElasticsearchStore], RetrieveEngineService] | None = None,
    open_database: Callable[[PostgresSettings], AbstractAsyncContextManager[Pool]] = open_postgres,
    transport: httpx.AsyncBaseTransport | None = None,
) -> AsyncIterator[RagContainer]:
    """打开元数据库、ES 和模板，默认装配 ES 检索仓储，或使用宿主提供的服务。"""
    config = settings if settings is not None else RagSettings.from_env()
    prompts = RagPrompts.load()
    async with open_database(config.postgres) as database:
        async with open_elasticsearch(config.elasticsearch, transport=transport) as store:
            engine = (
                engine_factory(store)
                if engine_factory is not None
                else await ElasticsearchRetrieveRepository.open(store, read_only=read_only)
            )
            yield RagContainer(database, store, prompts, engine, pdf_parser=config.pdf_parser)
