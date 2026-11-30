"""RAG 的资源装配入口。由调用方控制应用级生命周期。"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING

import httpx

from .engine_factory import ElasticsearchStore, open_elasticsearch
from .elasticsearch_repository import ElasticsearchRetrieveRepository
from .hybrid_search import HybridSearchRecall
from .image_rerank import ImageLoader
from .hybrid_search_service import HybridSearchService
from .knowledgebase_search_rerank import RerankModelService
from .postgres_search_result_repository import PostgresSearchResultRepository
from .knowledgebase_search_results import SearchResultRepository
from .knowledgebase_search_storegroup import (
    ChannelBuilder, SearchKnowledgeBaseRepository, SearchModelService, StoreEngineResolver,
)
from .prompts import RagPrompts
from .retrieval_trace import RetrieveTracer
from .retriever import RetrieveEngine, RetrieveEngineService, RetrieverEngineParams, RetrieverEngineType, RetrieverType
from .retriever_config import RetrievalConfig
from .settings import PostgresSettings, RagSettings
from .store_engine_registry import StoreEngineRegistry

if TYPE_CHECKING:
    from asyncpg import Pool


def _open_postgres(settings: PostgresSettings) -> AbstractAsyncContextManager[Pool]:
    try:
        import asyncpg
    except ModuleNotFoundError as exc:
        if exc.name != "asyncpg":
            raise
        raise RuntimeError("PostgreSQL support requires the rag extra: uv sync --extra rag") from exc
    return asyncpg.create_pool(host=settings.host, port=settings.port, user=settings.user,
                               password=settings.password, database=settings.database, min_size=1,
                               server_settings={"timezone": "UTC"})


@dataclass(frozen=True, slots=True)
class RagContainer:
    database: Pool
    elasticsearch: ElasticsearchStore
    prompts: RagPrompts
    engine: RetrieveEngine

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
        recall = HybridSearchRecall(repo=repo, models=models, resolve_engine=resolve_engine,
                                    extra_channels=extra_channels, tracer=tracer)
        return HybridSearchService(recall=recall, repo=repo, results=results, config=config,
                                   rerank_models=rerank_models, default_kb_id=default_kb_id,
                                   extra_rrf_weights=extra_rrf_weights, tracer=tracer, load_image=load_image)


@asynccontextmanager
async def open_rag_container(
    settings: RagSettings | None = None, *,
    engine_factory: Callable[[ElasticsearchStore], RetrieveEngineService] | None = None,
    open_database: Callable[[PostgresSettings], AbstractAsyncContextManager[Pool]] = _open_postgres,
    transport: httpx.AsyncBaseTransport | None = None,
) -> AsyncIterator[RagContainer]:
    """打开元数据库、ES 和模板，默认装配 ES 检索仓储，或使用宿主提供的服务。"""
    config = settings if settings is not None else RagSettings.from_env()
    prompts = RagPrompts.load()
    async with open_database(config.postgres) as database:
        async with open_elasticsearch(config.elasticsearch, transport=transport) as store:
            engine = (
                engine_factory(store) if engine_factory is not None
                else await ElasticsearchRetrieveRepository.open(store)
            )
            yield RagContainer(database, store, prompts, engine)
