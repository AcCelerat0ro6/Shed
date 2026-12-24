"""学术文献多模态 RAG 运行时资源装配容器模块。

本模块是整个 RAG 引擎面向宿主应用（Shed Agent、独立后台 ``rag_worker`` 或离线脚本）的
资源生命周期总入口，由调用方通过异步上下文管理器 ``open_rag_container`` 统一托管：
1. PostgreSQL 异步连接池（承载文献元数据、分块正文、``source_locators``、图表资产与任务队列）；
2. Elasticsearch 8 存储客户端及读写/只读检索引擎（向量 + BM25 混合召回与写入扩展）；
3. 预加载的只读 YAML 提示词模板集（``RagPrompts``）；
4. 百炼图文向量/重排模型池（``BailianModels``）与可选的云端 SmartOCR 管线（``SmartOCRPipeline``）；
5. 四大业务服务组装工厂：文献入库（``create_knowledge_service``）、多模态图表消费
   （``create_image_multimodal_service``）、文献后处理（``create_knowledge_post_process_service``）
   以及混合文献检索（``create_document_search``）。
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import AbstractAsyncContextManager, asynccontextmanager, nullcontext
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx

from .indexing.chunk_index import IndexEngineResolver, IndexWriter, KeywordsVectorHybridRetrieveEngineService
from .indexing.chunk_repository import PostgresChunkRepository, PostgresKnowledgeRepository
from .indexing.chunk_tasks import ImageTaskQueue, PostgresTaskQueue, TaskQueue, WorkerQueue
from .indexing.elasticsearch_repository import ElasticsearchRetrieveRepository
from .indexing.knowledge_process import KnowledgeService
from .ingest.document_source import LocalFileService
from .ingest.knowledge_process_config import VLMConfig
from .multimodal.image_models import BailianCaptioner, open_image_pipeline
from .multimodal.image_multimodal import ImageKnowledgeBaseRepository, ImageMultimodalService, PipelineResolver
from .multimodal.image_pipeline_smartocr import SmartOCRPipeline
from .post_process.knowledge_post_process import KnowledgePostProcessService
from .post_process.post_process_models import (
    PostProcessKnowledgeBaseRepository,
    PostProcessModelService,
    ShedPostProcessModels,
)
from .post_process.post_process_repository import PostgresKnowledgeBaseRepository, PostgresPostProcessRepository
from .prompts import RagPrompts
from .retrieval.bailian import BailianModels, open_bailian_models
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


# ---------------------------------------------------------------------------
# 1. 不可变 RAG 运行时资源容器与四大业务服务工厂
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True)
class RagContainer:
    """不可变 RAG 运行时资源容器，持有已打开的双存储连接、提示词、检索引擎与模型客户端。"""

    database: Pool
    elasticsearch: ElasticsearchStore
    prompts: RagPrompts
    engine: RetrieveEngine
    bailian: BailianModels | None = None
    image_pipeline: SmartOCRPipeline | None = None
    pdf_parser: PDFParserSettings | None = None

    def create_knowledge_service(
        self, *, models: EmbeddingModelService | None = None, index_engine: IndexWriter | None = None,
        resolve_index_engine: IndexEngineResolver | None = None, task_queue: TaskQueue | None = None,
        pdf_parser: PDFParserSettings | None = None, **conversion_options: Any,
    ) -> KnowledgeService:
        """组装复用容器双存储连接的文献端到端入库服务。

        默认注入百炼向量编码器与 ES 8 混合写入引擎；自定义只读引擎可通过 ``index_engine``
        或 ``resolve_index_engine`` 单独接入写入端。
        """
        if models is None and self.bailian is not None:
            models = self.bailian.embedder
        if index_engine is None and isinstance(self.engine, ElasticsearchRetrieveRepository):
            index_engine = KeywordsVectorHybridRetrieveEngineService(self.engine)
        return KnowledgeService(
            repo=PostgresKnowledgeRepository(self.database), models=models, index_engine=index_engine,
            resolve_index_engine=resolve_index_engine, task_queue=task_queue,
            pdf_parser=pdf_parser or self.pdf_parser, **conversion_options,
        )

    def create_image_multimodal_service(
        self, *, pipeline: SmartOCRPipeline | None = None, storage_root: str | Path | None = None,
        models: EmbeddingModelService | None = None, index_engine: IndexWriter | None = None,
        resolve_index_engine: IndexEngineResolver | None = None,
        kb_repo: ImageKnowledgeBaseRepository | None = None, task_queue: ImageTaskQueue | None = None,
        resolve_pipeline: PipelineResolver | None = None,
    ) -> ImageMultimodalService:
        """组装复用容器双存储与知识库目录的图表多模态消费服务，支持宿主注入自定义存储目录与管线。"""
        if pipeline is None and resolve_pipeline is None and self.image_pipeline is not None:
            pipeline = self.image_pipeline
            resolve_pipeline = self._resolve_image_pipeline
        if models is None and self.bailian is not None:
            models = self.bailian.embedder
        if index_engine is None and isinstance(self.engine, ElasticsearchRetrieveRepository):
            index_engine = KeywordsVectorHybridRetrieveEngineService(self.engine)
        return ImageMultimodalService(
            chunk_repo=PostgresChunkRepository(self.database), pipeline=pipeline, file_service=LocalFileService(storage_root),
            models=models, index_engine=index_engine, resolve_index_engine=resolve_index_engine,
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
        """组装文献后处理（摘要、派生问题与知识库画像）消费服务，自动为 ``ShedPostProcessModels`` 补齐百炼向量器。"""
        if isinstance(models, ShedPostProcessModels) and models.embeddings is None and self.bailian is not None:
            models = replace(models, embeddings=self.bailian.embedder)
        if index_engine is None and isinstance(self.engine, ElasticsearchRetrieveRepository):
            index_engine = KeywordsVectorHybridRetrieveEngineService(self.engine)
        return KnowledgePostProcessService(
            repo=PostgresPostProcessRepository(self.database), prompts=self.prompts,
            kb_repo=kb_repo if kb_repo is not None else PostgresKnowledgeBaseRepository(self.database),
            task_queue=task_queue if task_queue is not None else PostgresTaskQueue(self.database),
            models=models, index_engine=index_engine, resolve_index_engine=resolve_index_engine,
            summary_max_input_chars=summary_max_input_chars, summary_max_tokens=summary_max_tokens,
        )

    def create_document_search(
        self, *, repo: SearchKnowledgeBaseRepository | None = None, results: SearchResultRepository | None = None,
        models: SearchModelService | None = None, resolve_engine: StoreEngineResolver | None = None,
        config: RetrievalConfig | None = None, rerank_models: RerankModelService | None = None,
        default_kb_id: str | None = None, extra_channels: Mapping[RetrieverType, ChannelBuilder] | None = None,
        extra_rrf_weights: Mapping[RetrieverType, float] | None = None, tracer: RetrieveTracer | None = None,
        load_image: ImageLoader | None = None,
    ) -> HybridSearchService:
        """基于容器已托管资源组装完整的文献混合检索服务（召回 + 融合 + 重排 + 图文回查）。

        默认复用容器的 PostgreSQL 连接池回查知识库配置、正文与定位元数据，并自动注册 ES 检索引擎与
        已配置的百炼向量/重排模型；宿主亦可显式覆盖仓储、解析器、扩展召回通道或图像加载器。
        """
        if repo is None:
            repo = PostgresKnowledgeBaseRepository(self.database)
        if models is None:
            if self.bailian is None:
                raise ValueError("provide embedding models or open the container with open_rag_container")
            models = self.bailian.embedder
        if rerank_models is None and self.bailian is not None and self.bailian.reranker.configured:
            rerank_models = self.bailian.reranker
            if config is None or not config.rerank_model_id:
                config = replace(config or RetrievalConfig(), rerank_model_id=self.bailian.reranker.get_model_id())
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

    async def _resolve_image_pipeline(self, cfg: VLMConfig) -> SmartOCRPipeline:
        """仅当知识库启用容器已注册的默认图注模型且未覆盖自定义端点时返回容器托管的云端管线。"""
        pipeline = self.image_pipeline
        if pipeline is None:
            raise LookupError("no SmartOCR pipeline configured")
        if isinstance(pipeline.captioner, BailianCaptioner):
            model = pipeline.captioner.settings.caption_model
            if cfg.base_url or cfg.api_key or (cfg.model_name and cfg.model_name != model):
                raise LookupError("custom VLM endpoints require an explicit pipeline or resolve_pipeline")
            if not cfg.enabled or cfg.model_id != model:
                raise LookupError(f"expected an enabled VLM with model_id={model}")
        return pipeline


# ---------------------------------------------------------------------------
# 2. PostgreSQL 连接池与容器生命周期上下文管理器
# ---------------------------------------------------------------------------
def open_postgres(settings: PostgresSettings) -> AbstractAsyncContextManager[Pool]:
    """延迟导入 ``asyncpg`` 并以 UTC 时区配置打开 PostgreSQL 异步连接池。"""
    try:
        import asyncpg
    except ModuleNotFoundError as exc:
        if exc.name != "asyncpg":
            raise
        raise RuntimeError("PostgreSQL support requires the rag extra: uv sync --extra rag") from exc
    return asyncpg.create_pool(host=settings.host, port=settings.port, user=settings.user,
                               password=settings.password, database=settings.database, min_size=1,
                               server_settings={"timezone": "UTC"})


@asynccontextmanager
async def open_rag_container(
    settings: RagSettings | None = None, *,
    read_only: bool = False,
    engine_factory: Callable[[ElasticsearchStore], RetrieveEngineService] | None = None,
    open_database: Callable[[PostgresSettings], AbstractAsyncContextManager[Pool]] = open_postgres,
    transport: httpx.AsyncBaseTransport | None = None,
    bailian_transport: httpx.AsyncBaseTransport | None = None,
    image_transport: httpx.AsyncBaseTransport | None = None,
) -> AsyncIterator[RagContainer]:
    """打开双存储、提示词模板、百炼图文模型与可选 SmartOCR 管线，装配并返回 ``RagContainer``。

    ``read_only=True`` 仅影响默认引擎初始化（跳过自动建索引与入库图片管线，面向只读检索宿主）；
    宿主可通过 ``engine_factory``、``open_database`` 或各 ``*_transport`` 注入测试替身。退出上下文时
    自动释放全部数据库与 HTTP 连接。
    """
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
            images = config.image_models
            pipeline_context = (
                open_image_pipeline(images, transport=image_transport)
                if not read_only and (images.caption_api_key or images.ocr_api_key) else nullcontext(None)
            )
            async with (
                open_bailian_models(config.bailian, transport=bailian_transport) as models,
                pipeline_context as pipeline,
            ):
                yield RagContainer(database, store, prompts, engine, models, pipeline, pdf_parser=config.pdf_parser)
