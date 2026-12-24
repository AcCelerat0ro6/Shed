"""文献入库编排、分块持久化、多通道索引写入与异步任务队列子包。

本子包承接 ``ingest``（文档转换基础层）与 ``chunker``（自适应分块引擎）的产出，
负责将学术论文（PDF / Markdown / 直链文件）端到端落地至 PostgreSQL 元数据/分块表、
Elasticsearch 8 混合检索索引以及后续异步增强任务队列：
1. **入库总编排**（``knowledge_process``）：``KnowledgeService`` 提供文件导入、去重登记、
   分块入库、多通道写入、中断回滚及下游任务派发的完整编排；
2. **分块与索引模型**（``chunk_models``）：统一定义写入侧 ``Knowledge`` / ``StoredChunk`` /
   ``ParsedChunk`` 契约及 ``split_document`` / ``build_chunks`` / ``build_index_window``；
3. **双存储写入仓储**（``chunk_repository`` / ``document_repository`` / ``elasticsearch_repository``）：
   提供按原件与解析代次条件更新的 PostgreSQL 仓储、事务性发件箱登记以及 ES 8 批量写入扩展；
4. **多通道索引路由**（``chunk_index``）：封装向量/关键词批量编码、预计算图像向量写入与多引擎聚合路由；
5. **文档预处理与任务队列**（``document_normalization`` / ``document_sources`` / ``document_tasks`` /
   ``chunk_tasks``）：负责解析后 HTML 表格归一化、SSRF 安全下载、远程图片转储、PostgreSQL/本地任务队列
   以及多模态图片批次屏障计数。

本包采用按需延迟导出（PEP 562），避免与 ``multimodal`` / ``post_process`` 之间的跨子包导入环。
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, str] = {
    # knowledge_process
    "KnowledgeService": ".knowledge_process",
    "finalize_indexed_knowledge_state": ".knowledge_process",
    # chunk_models
    "CHUNK_FLAG_RECOMMENDED": ".chunk_models",
    "CHUNK_STATUS_INDEXED": ".chunk_models",
    "Knowledge": ".chunk_models",
    "ParsedChunk": ".chunk_models",
    "ParsedImage": ".chunk_models",
    "ParsedParentChunk": ".chunk_models",
    "ProcessChunksOptions": ".chunk_models",
    "StoredChunk": ".chunk_models",
    "build_chunks": ".chunk_models",
    "build_index_window": ".chunk_models",
    "split_document": ".chunk_models",
    # chunk_repository
    "CREATE_CHUNKS_BATCH_SIZE": ".chunk_repository",
    "ChunkRepository": ".chunk_repository",
    "ImageChunkRepository": ".chunk_repository",
    "IndexingKnowledgeRepository": ".chunk_repository",
    "PostgresChunkRepository": ".chunk_repository",
    "PostgresKnowledgeRepository": ".chunk_repository",
    "install_chunk_schema": ".chunk_repository",
    "locator_records": ".chunk_repository",
    # chunk_index
    "INDEX_WINDOW_SIZE": ".chunk_index",
    "CompositeIndexEngine": ".chunk_index",
    "IndexEngineResolver": ".chunk_index",
    "IndexRepository": ".chunk_index",
    "IndexWriter": ".chunk_index",
    "KeywordsVectorHybridRetrieveEngineService": ".chunk_index",
    "PrecomputedVectorWriter": ".chunk_index",
    "resolve_index_embedder": ".chunk_index",
    "resolve_index_engine_for_kb": ".chunk_index",
    "sanitize_for_embedding": ".chunk_index",
    "validate_vectors": ".chunk_index",
    # chunk_tasks
    "IMAGE_FANOUT_CLEANUP_TIMEOUT": ".chunk_tasks",
    "IMAGE_LEASE_GRACE": ".chunk_tasks",
    "IMAGE_QUEUE": ".chunk_tasks",
    "IMAGE_TASK_TIMEOUT": ".chunk_tasks",
    "IMAGE_TASK_TYPE": ".chunk_tasks",
    "ImageDelivery": ".chunk_tasks",
    "ImageMultimodalPayload": ".chunk_tasks",
    "ImageTaskQueue": ".chunk_tasks",
    "KnowledgePostProcessPayload": ".chunk_tasks",
    "LocalTaskQueue": ".chunk_tasks",
    "PostgresTaskQueue": ".chunk_tasks",
    "QueuedTask": ".chunk_tasks",
    "TaskDelivery": ".chunk_tasks",
    "TaskQueue": ".chunk_tasks",
    "WorkerQueue": ".chunk_tasks",
    "build_image_multimodal_payloads": ".chunk_tasks",
    "check_and_finalize_all_images": ".chunk_tasks",
    "enqueue_image_multimodal_tasks": ".chunk_tasks",
    "enqueue_knowledge_post_process_task": ".chunk_tasks",
    "enqueue_post_process_payload": ".chunk_tasks",
    "image_chunk_owner": ".chunk_tasks",
    "wait_image_cleanup": ".chunk_tasks",
    # elasticsearch_repository
    "ElasticsearchRetrieveRepository": ".elasticsearch_repository",
    "inspect_bulk_response": ".elasticsearch_repository",
    # document_normalization
    "normalize_document": ".document_normalization",
    "normalize_html_tables": ".document_normalization",
    # document_repository
    "DocumentKnowledgeBaseRepository": ".document_repository",
    "PostgresDocumentRepository": ".document_repository",
    # document_sources
    "MAX_FILE_URL_SIZE": ".document_sources",
    "MAX_REMOTE_IMAGES": ".document_sources",
    "REMOTE_IMAGE_FETCH_TIMEOUT": ".document_sources",
    "download_original": ".document_sources",
    "resolve_remote_images": ".document_sources",
    "verify_original": ".document_sources",
    # document_tasks
    "DOCUMENT_MAX_RETRY": ".document_tasks",
    "DOCUMENT_PROCESS_TIMEOUT": ".document_tasks",
    "DOCUMENT_QUEUE": ".document_tasks",
    "DOCUMENT_TASK_TYPE": ".document_tasks",
    "SkipDocumentRetry": ".document_tasks",
    "build_document_task": ".document_tasks",
    "consume_document_task": ".document_tasks",
    "decode_document_task": ".document_tasks",
    "enqueue_document_process_task": ".document_tasks",
    "timeout_seconds": ".document_tasks",
    "validate_document_payload": ".document_tasks",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """按需延迟加载子包导出符号，消除与多模态和后处理子包之间的初始化环。"""
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(module_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
