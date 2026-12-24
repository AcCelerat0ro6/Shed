"""学术文献多模态 RAG 运行时资源装配容器模块。

本模块是整个 RAG 引擎面向宿主应用的资源生命周期总入口，由调用方通过异步上下文管理器
``open_rag_container`` 统一托管 PostgreSQL 异步连接池、Elasticsearch 8 读写/只读引擎与
预加载的只读 YAML 提示词模板集（``RagPrompts``），并提供四大业务服务组装工厂：
- 文献入库（``create_knowledge_service``）；
- 图表多模态消费（``create_image_multimodal_service``）；
- 文献后处理增强（``create_knowledge_post_process_service``）；
- 混合文献检索（``create_document_search``）。
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from .indexing.chunk_index import IndexEngineResolver, IndexWriter, KeywordsVectorHybridRetrieveEngineService
from .indexing.chunk_repository import PostgresChunkRepository, PostgresKnowledgeRepository
from .indexing.chunk_tasks import ImageTaskQueue, PostgresTaskQueue, TaskQueue, WorkerQueue
from .indexing.elasticsearch_repository import ElasticsearchRetrieveRepository
from .indexing.knowledge_process import KnowledgeService
from .ingest.document_source import LocalFileService
from .multimodal.image_multimodal import ImageKnowledgeBaseRepository, ImageMultimodalService, PipelineResolver
from .multimodal.image_pipeline_smartocr import SmartOCRPipeline
from .post_process.knowledge_post_process import KnowledgePostProcessService
from .post_process.post_process_models import PostProcessKnowledgeBaseRepository, PostProcessModelService
from .post_process.post_process_repository import PostgresKnowledgeBaseRepository, PostgresPostProcessRepository
from .prompts import RagPrompts
from .retrieval.elasticsearch_repository import ElasticsearchRetrieveRepository as SearchRepository
from .retrieval.engine_factory import ElasticsearchStore, open_elasticsearch
from .retrieval.hybrid_search import HybridSearchRecall
from .retrieval.hybrid_search_service import HybridSearchService
from .retrieval.image_rerank import ImageLoader
from .retrieval.knowledgebase_search import EmbeddingModelService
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

    def create_knowledge_service(
        self, *, models: EmbeddingModelService | None = None, index_engine: IndexWriter | None = None,
        resolve_index_engine: IndexEngineResolver | None = None, task_queue: TaskQueue | None = None,
        pdf_parser: PDFParserSettings | None = None, **conversion_options: Any,
    ) -> KnowledgeService:
        """组装复用容器双存储连接的文献端到端入库服务。"""
        if index_engine is None and isinstance(self.engine, ElasticsearchRetrieveRepository):
            index_engine = KeywordsVectorHybridRetrieveEngineService(self.engine)
        return KnowledgeService(
            repo=PostgresKnowledgeRepository(self.database),
            models=models,
            index_engine=index_engine,
            resolve_index_engine=resolve_index_engine,
            task_queue=task_queue,
            pdf_parser=pdf_parser or self.pdf_parser,
            **conversion_options,
        )

    def create_image_multimodal_service(
        self, *, pipeline: SmartOCRPipeline | None = None, storage_root: str | Path | None = None,
        models: EmbeddingModelService | None = None, index_engine: IndexWriter | None = None,
        resolve_index_engine: IndexEngineResolver | None = None,
        kb_repo: ImageKnowledgeBaseRepository | None = None, task_queue: ImageTaskQueue | None = None,
        resolve_pipeline: PipelineResolver | None = None,
    ) -> ImageMultimodalService:
        """组装复用容器双存储与知识库目录的图表多模态消费服务。"""
        if index_engine is None and isinstance(self.engine, ElasticsearchRetrieveRepository):
            index_engine = KeywordsVectorHybridRetrieveEngineService(self.engine)
        return ImageMultimodalService(
            chunk_repo=PostgresChunkRepository(self.database),
            pipeline=pipeline,
            file_service=LocalFileService(storage_root),
            models=models,
            index_engine=index_engine,
            resolve_index_engine=resolve_index_engine,
            knowledge_repo=PostgresKnowledgeRepository(self.database),
            kb_repo=kb_repo if kb_repo is not None else PostgresKnowledgeBaseRepository(self.database),
            resolve_pipeline=resolve_pipeline,
            task_queue=task_queue if task_queue is not None else PostgresTaskQueue(self.database),
        )

    def create_knowledge_post_process_service(
        self, *, models: PostProcessModelService | None = None, index_engine: IndexWriter | None = None,
        resolve_index_engine: IndexEngineResolver | None = None,
        kb_repo: PostProcessKnowledgeBaseRepository | None = None, task_queue: WorkerQueue | None = None,
        summary_max_input_chars: int = 8192, summary_max_tokens: int = 1024,
    ) -> KnowledgePostProcessService:
        """组装文献后处理（摘要、派生问题与知识库画像）消费服务。"""
        if index_engine is None and isinstance(self.engine, ElasticsearchRetrieveRepository):
            index_engine = KeywordsVectorHybridRetrieveEngineService(self.engine)
        return KnowledgePostProcessService(
            repo=PostgresPostProcessRepository(self.database),
            prompts=self.prompts,
            kb_repo=kb_repo if kb_repo is not None else PostgresKnowledgeBaseRepository(self.database),
            task_queue=task_queue if task_queue is not None else PostgresTaskQueue(self.database),
            models=models,
            index_engine=index_engine,
            resolve_index_engine=resolve_index_engine,
            summary_max_input_chars=summary_max_input_chars,
            summary_max_tokens=summary_max_tokens,
        )

    def create_document_search(
        self, *, repo: SearchKnowledgeBaseRepository | None = None, results: SearchResultRepository | None = None,
        models: SearchModelService, resolve_engine: StoreEngineResolver | None = None,
        config: RetrievalConfig | None = None, rerank_models: RerankModelService | None = None,
        default_kb_id: str | None = None, extra_channels: Mapping[RetrieverType, ChannelBuilder] | None = None,
        extra_rrf_weights: Mapping[RetrieverType, float] | None = None, tracer: RetrieveTracer | None = None,
        load_image: ImageLoader | None = None,
    ) -> HybridSearchService:
        """基于容器已托管资源组装完整的文献混合检索服务。"""
        if repo is None:
            repo = PostgresKnowledgeBaseRepository(self.database)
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
    """打开双存储、提示词模板与检索引擎，装配并返回 ``RagContainer``。"""
    config = settings if settings is not None else RagSettings.from_env()
    prompts = RagPrompts.load()
    async with open_database(config.postgres) as database:
        async with open_elasticsearch(config.elasticsearch, transport=transport) as store:
            if engine_factory is not None:
                engine = engine_factory(store)
            elif read_only:
                engine = await SearchRepository.open(store, read_only=True)
            else:
                engine = await ElasticsearchRetrieveRepository.open(store)
            yield RagContainer(database, store, prompts, engine, pdf_parser=config.pdf_parser)
