"""学术文献端到端入库编排服务（转换、归一化、分块、双存储写入与下游任务派发）。

本模块继承 ``ingest.knowledge_process.KnowledgeService``（转换基类 ``ConversionService``），
在完全兼容原有 ``convert`` / ``resolve_images`` 能力的基础上，将本地 PDF/Markdown、文件直链
或预切分段落推进至完整可检索状态：
1. **事务性导入与去重**（``import_document``）：托管本地原件或安全校验直链，在单个 PostgreSQL
   事务内完成库内去重登记与 ``document:process`` 发件箱入队；
2. **队列消费与总超时保护**（``consume_one`` / ``handle``）：隔离任务租约重试次数与文献重解析
   代次，重试耗尽时精准收敛文献失败状态；
3. **文档全流程编排**（``process_document`` / ``process_chunks``）：
   - 进程内按文献 ID 加锁并基于数据库 ``parse_attempt`` CAS 启动解析；
   - 串联下载原件 → 文档解析 → HTML 表格归一化与定位重映射 → 内联/远程图片落盘 → 自适应分块；
   - 在替换任何旧数据之前预检 Embedding 输入预算与 ES 向量维度映射；
   - 原子替换 PostgreSQL 分块、窗口化写入多通道索引、中断取消时限时回滚本轮分块与部分索引；
   - 回收已被替代的旧软删分块，并原子提交终态与派发下游多模态图片或文献后处理任务。
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, cast
from uuid import uuid4
from weakref import WeakValueDictionary

import httpx

from ..ingest import AmbiguousInlineImageError, UnresolvedInlineImageError
from ..ingest.document_source import DocumentRejected, FileService, clean_invalid_utf8
from ..ingest.knowledge import DocumentProcessPayload, KnowledgeRepository, ParseStatus, _normalize_file_path
from ..ingest.knowledge_process import (
    DOCREADER_CALL_TIMEOUT,
    KnowledgeService as ConversionService,
    _STOPPED,
    _process_overrides,
    _same_source,
    _source,
)
from ..ingest.knowledge_process_config import (
    IMPORT_FILE_TYPES,
    MARKDOWN_TYPES,
    KnowledgeBase,
    KnowledgeProcessOverrides,
    normalize_file_type,
    resolve_file_import_process_config,
    resolve_process_config,
)
from ..ingest.models import StoredImage
from ..post_process.post_process_repository import PostgresKnowledgeBaseRepository
from ..retrieval.embedder import Embedder, EmbeddingPreflight
from ..retrieval.knowledge_image_reader import _pinned_host, parse_download_url
from ..retrieval.knowledgebase_search import EmbeddingModelService
from ..retrieval.knowledgebase_search_fanout import VectorStoreUnavailableError
from ..retrieval.knowledgebase_search_storegroup import KnowledgeBaseNotFoundError
from ..retrieval.retriever import IndexInfo
from .chunk_index import (
    INDEX_WINDOW_SIZE,
    CompositeIndexEngine,
    IndexEngineResolver,
    IndexWriter,
    resolve_index_embedder,
    resolve_index_engine_for_kb,
    sanitize_for_embedding,
)
from .chunk_models import (
    Knowledge,
    ParsedChunk,
    ProcessChunksOptions,
    StoredChunk,
    build_chunks,
    build_index_window,
    split_document,
)
from .chunk_repository import ChunkRepository, IndexingKnowledgeRepository, PostgresKnowledgeRepository
from .chunk_tasks import (
    LocalTaskQueue,
    PostgresTaskQueue,
    QueuedTask,
    TaskDelivery,
    TaskQueue,
    WorkerQueue,
    enqueue_image_multimodal_tasks,
    enqueue_knowledge_post_process_task,
)
from .document_normalization import normalize_document
from .document_repository import DocumentKnowledgeBaseRepository, PostgresDocumentRepository
from .document_sources import download_original, resolve_remote_images, verify_original
from .document_tasks import (
    SkipDocumentRetry,
    build_document_task,
    consume_document_task,
    decode_document_task,
    timeout_seconds,
    validate_document_payload,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. 文献端到端入库与索引编排服务
# ---------------------------------------------------------------------------
class KnowledgeService(ConversionService):
    """学术文献端到端入库编排服务（完全向后兼容转换基类 ``ConversionService``）。

    支持通过 ``RagContainer.create_knowledge_service`` 注入 PostgreSQL 双仓储、向量模型服务、
    可写索引路由与任务队列，既可作为后台 Worker 消费者运行，也可供脚本或测试直接调用。
    """

    def __init__(
        self, *, repo: KnowledgeRepository | None = None, chunk_repo: ChunkRepository | None = None,
        models: EmbeddingModelService | None = None, index_engine: IndexWriter | None = None,
        resolve_index_engine: IndexEngineResolver | None = None, task_queue: TaskQueue | None = None,
        kb_repo: DocumentKnowledgeBaseRepository | None = None,
        **conversion_options: Any,
    ) -> None:
        conversion_options.setdefault("docreader_call_timeout",
                                      timeout_seconds("WEKNORA_DOCREADER_CALL_TIMEOUT", DOCREADER_CALL_TIMEOUT))
        super().__init__(repo=repo, **conversion_options)
        self.documents = None
        if isinstance(repo, PostgresKnowledgeRepository):
            self.documents = PostgresDocumentRepository(repo)
            if kb_repo is None:
                kb_repo = PostgresKnowledgeBaseRepository(repo.database)
            if chunk_repo is None:
                chunk_repo = repo.chunks
            if task_queue is None:
                task_queue = PostgresTaskQueue(repo.database)
        self.chunk_repo = chunk_repo
        self.kb_repo = kb_repo
        self.models = models
        self.index_engine = index_engine
        self.resolve_index_engine = resolve_index_engine
        self.task_queue = task_queue if task_queue is not None else LocalTaskQueue()
        self._locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()

    async def import_document(
        self, knowledge_base_id: str, path: str | Path = "", *, file_url: str = "", file_name: str = "",
        file_type: str = "", title: str = "", overrides: KnowledgeProcessOverrides | None = None,
        enable_multimodel: bool | None = None, language: str = "", request_id: str = "",
    ) -> Knowledge:
        """托管本地文献原件或登记文件直链，并在单个 PostgreSQL 事务内去重落库与投递入库任务。

        若提交发生重复命中，自动清理本次新拷贝的冗余原件并返回已有文献记录；
        若提交期间连接中断导致事务结果未知，先反查数据库归属，绝不误删已成功提交的原件。
        """
        queue = self._outbox
        if not self.documents or queue is None or self.kb_repo is None:
            raise ValueError("import_document requires PostgreSQL repositories and their shared task queue")
        if bool(path) == bool(file_url):
            raise DocumentRejected("provide exactly one local path or file URL")
        kb = await self.kb_repo.get_knowledge_base_by_id(knowledge_base_id)
        if not kb or kb.id != knowledge_base_id:
            raise LookupError("knowledge base not found")
        if file_url:
            url = parse_download_url(file_url)
            original = Path(url.path).name
        else:
            original = Path(path).name
        name = file_name or (original if not file_url or Path(original).suffix else "")
        ext = normalize_file_type(file_type or Path(name).suffix)
        config = resolve_file_import_process_config(kb, ext, overrides, enable_multimodel)
        now = datetime.now(timezone.utc)
        record = Knowledge(
            id=str(uuid4()), knowledge_base_id=kb.id, type="file_url" if file_url else "file",
            file_name=name, file_type=ext, source=file_url, title=title or name or original,
            enable_status="disabled", created_at=now, updated_at=now, embedding_model_id=kb.embedding_model_id,
        )
        if overrides:
            record.set_process_overrides(overrides)
        _source(DocumentProcessPayload(file_name=name, file_type=ext, file_path=path, file_url=file_url), record)
        if file_url:
            # 注册时拒绝受限目标，实际下载和重定向仍逐跳重新校验。
            await _pinned_host(url)
        else:
            if not isinstance(self.file_service, FileService):
                raise ValueError("local file storage is required")
            data = await self.file_service.get_file(path)
            record.file_hash = await asyncio.to_thread(verify_original, data, ext)
            record.file_size = len(data)
            record.file_path = await self.file_service.save_file(data, name, record.id)
        try:
            payload = DocumentProcessPayload.from_knowledge(record, config, request_id=request_id, language=language)
            kid = await self.documents.register(record, build_document_task(payload), queue)
        except BaseException:
            # 提交时连接中断可能导致结果未知，先核对归属，不能删除已提交原件。
            if record.file_path:
                try:
                    if not await self.documents.repo.get_knowledge_by_id(record.id):
                        await self.image_store.delete_file(record.file_path)
                except Exception:
                    logger.warning("Could not reconcile original for %s", record.id)
            raise
        if kid == record.id:
            return record
        if record.file_path:
            await self.image_store.delete_file(record.file_path)
        existing = await self.documents.repo.get_knowledge_by_id(kid)
        if not existing:
            raise LookupError("duplicate document removed during import")
        return existing

    async def consume_one(self) -> bool:
        """非阻塞领取并消费 ``default`` 队列中的一条 ``document:process`` 任务。"""
        if not hasattr(self.task_queue, "claim_task") or not hasattr(self.task_queue, "settle_task"):
            raise ValueError("document consumption requires a worker queue")
        return await consume_document_task(self, cast(WorkerQueue, self.task_queue))

    async def handle(self, task: QueuedTask, *, retry_count: int | None = None) -> list[StoredChunk] | None:
        """执行一次 ``document:process`` 投递（供内置 Worker 或外部调度器调用）。

        在任务级总超时预算下驱动 ``process_document``；末次重试失败或租约耗尽时自动调用
        ``_settle_exhausted`` 收敛文献终态，确保文献不会永久滞留在处理中状态。
        """
        payload = decode_document_task(task)
        if retry_count is None:
            retry_count = task.retry_count if isinstance(task, TaskDelivery) else 0
        last = retry_count >= task.max_retry
        try:
            async with asyncio.timeout(task.timeout_seconds if task.timeout_seconds > 0 else None):
                if retry_count > task.max_retry:
                    raise TimeoutError("document lease expired after final delivery")
                return await self.process_document(payload, is_last_retry=last)
        except SkipDocumentRetry:
            raise
        except Exception as exc:
            if last:
                await self._settle_exhausted(payload, exc)
            raise

    async def process_document(
        self, payload: DocumentProcessPayload, kb: KnowledgeBase | None = None, knowledge: Knowledge | None = None,
        *, is_last_retry: bool = True,
    ) -> list[StoredChunk] | None:
        """单篇文献全流程入库入口（支持队列按 ID 回查，或直接传入已加载的知识库与文献对象）。

        依次处理直传 Markdown 段落分支、文件直链首次下载认领、PDF/Markdown 文档解析、
        表格归一化、内联与远程图片转储、自适应分块以及最终的分块持久化与多通道索引写入。
        """
        if (kb is None) != (knowledge is None):
            raise ValueError("provide both knowledge and knowledge base or neither")
        kid = knowledge.id if knowledge is not None else payload.knowledge_id
        async with self._locks.setdefault(kid, asyncio.Lock()):
            if kb is None or knowledge is None:
                loaded = await self._load_document(payload)
                if not loaded:
                    return None
                kb, knowledge = loaded
            if payload.file_url and knowledge.source and payload.file_url != knowledge.source:
                return None
            snapshot = await self._start(kb, knowledge, payload)
            if snapshot is None:
                return None
            payload = replace(payload, attempt=snapshot.parse_attempt, file_path=payload.file_path or snapshot.file_path)
            eff = resolve_process_config(kb, _process_overrides(snapshot))
            if payload.url or knowledge.type == "url":
                await self._fail(knowledge, snapshot, "web page import is not supported")
                return None
            if payload.passages:
                if (payload.file_path or payload.file_url or
                        any(normalize_file_type(ft) not in MARKDOWN_TYPES for ft in
                            (snapshot.file_type, payload.file_type, Path(payload.file_name).suffix,
                             Path(snapshot.file_name).suffix) if ft)):
                    await self._fail(knowledge, snapshot, "invalid Markdown passage source")
                    return None
                parts = []
                start = 0
                for seq, content in enumerate(payload.passages):
                    if content:
                        end = start + len(content)
                        parts.append(ParsedChunk(content=content, seq=seq, start=start, end=end, parent_index=-1))
                        start = end
                options = ProcessChunksOptions(enable_question_generation=payload.enable_question_generation,
                                               question_count=payload.question_count)
                return await self._process_chunks(kb, knowledge, snapshot, parts, options, payload, is_last_retry)
            if payload.file_url and not payload.file_path:
                try:
                    downloaded = await self._store_download(payload, knowledge, snapshot)
                except DocumentRejected as exc:
                    await self._fail(knowledge, snapshot, str(exc))
                    return None
                except Exception as exc:
                    if not await self._active(knowledge, snapshot):
                        return None
                    if is_last_retry:
                        await self._fail(knowledge, snapshot, f"failed to download or store original: {type(exc).__name__}")
                    raise
                if downloaded is None:
                    return None
                snapshot = downloaded
                payload = replace(payload, file_path=snapshot.file_path, file_name=snapshot.file_name,
                                  file_type=snapshot.file_type)
            result = await self.convert(payload, kb, knowledge, eff, is_last_retry)
            if result is None:
                return None
            try:
                result = await asyncio.to_thread(normalize_document, result, snapshot.file_hash)
                document = await self.resolve_images(result)
                document = await resolve_remote_images(document, self.image_store)
                parts, parents, images = await asyncio.to_thread(
                    split_document, document, eff.chunking_config, source_hash=snapshot.file_hash,
                )
            except (AmbiguousInlineImageError, UnresolvedInlineImageError) as exc:
                with self._stage(snapshot, "chunking", {}) as output:
                    output.fail(exc, "CHUNKING_FAILED", str(exc))
                    await self._fail(knowledge, snapshot, str(exc))
                return None
            except Exception as exc:
                if is_last_retry:
                    await self._fail(knowledge, snapshot, str(exc))
                raise
            options = ProcessChunksOptions(
                enable_question_generation=payload.enable_question_generation, question_count=payload.question_count,
                enable_multimodel=payload.enable_multimodel, stored_images=images, parent_chunks=parents,
                metadata=result.metadata,
            )
            return await self._process_chunks(kb, knowledge, snapshot, parts, options, payload, is_last_retry,
                                              assets=document.images)

    async def process_chunks(
        self, kb: KnowledgeBase, knowledge: Knowledge, chunks: Sequence[ParsedChunk],
        options: ProcessChunksOptions | None = None, *, payload: DocumentProcessPayload | None = None,
        is_last_retry: bool = True,
    ) -> list[StoredChunk] | None:
        """直接处理已切分好的 ``ParsedChunk`` 序列（跳过文档解析阶段）。

        若任务已失效或已记录终态失败则返回 ``None``；瞬态可重试错误向上传播交由调度器重试。
        """
        if payload is None:
            payload = DocumentProcessPayload(attempt=knowledge.parse_attempt)
        for hint in (knowledge.file_type, payload.file_type):
            if hint and normalize_file_type(hint) not in IMPORT_FILE_TYPES:
                raise ValueError(f"unsupported file type: {hint}")
        async with self._locks.setdefault(knowledge.id, asyncio.Lock()):
            snapshot = await self._start(kb, knowledge, payload)
            if snapshot is None:
                return None
            payload = replace(payload, attempt=snapshot.parse_attempt)
            return await self._process_chunks(
                kb, knowledge, snapshot, chunks, options or ProcessChunksOptions(), payload, is_last_retry,
            )

    # -- 内部属性与任务状态守卫 ----------------------------------------------
    @property
    def _outbox(self) -> PostgresTaskQueue | None:
        """若文档仓储与任务队列共享同一 PostgreSQL 连接池，则返回可用作事务发件箱的队列。"""
        if (self.documents is not None and isinstance(self.task_queue, PostgresTaskQueue)
                and self.task_queue.uses_pool(self.documents.database)):
            return self.task_queue
        return None

    @property
    def _state_repo(self) -> IndexingKnowledgeRepository | None:
        """校验并返回支持解析代次条件更新的文献状态仓储。"""
        # 仅转换的调用方仍可传入旧版最小 KnowledgeRepository。
        if self.repo is not None and not isinstance(self.repo, IndexingKnowledgeRepository):
            raise TypeError("chunk processing requires an IndexingKnowledgeRepository")
        return self.repo

    async def _load_document(
        self, payload: DocumentProcessPayload,
    ) -> tuple[KnowledgeBase, Knowledge] | None:
        """按队列载荷回查数据库中的文献与知识库配置，拦截过期、已移交或归属变更的任务。"""
        validate_document_payload(payload)
        repo = self._state_repo
        if repo is None or self.kb_repo is None:
            raise ValueError("document worker requires knowledge and knowledge base repositories")
        record = await repo.get_knowledge_by_id(payload.knowledge_id)
        if record is None or self._obsolete(payload, record):
            return None
        if self.documents and await self.documents.dispatched(record.id, payload.attempt):
            return None
        try:
            kb = await self.kb_repo.get_knowledge_base_by_id(payload.knowledge_base_id)
        except KnowledgeBaseNotFoundError:
            kb = None
        if kb is None:
            await repo.mark_failed_if_current(record, "failed to get knowledge base: knowledge base not found",
                                              datetime.now(timezone.utc))
            return None
        if kb.id != payload.knowledge_base_id:
            raise SkipDocumentRetry("knowledge base binding changed")
        return kb, record

    async def _start(
        self, kb: KnowledgeBase, knowledge: Knowledge, payload: DocumentProcessPayload,
    ) -> Knowledge | None:
        """校验任务归属并通过数据库 CAS 将文献置为 ``processing``，返回隔离的解析快照。"""
        requested = payload.attempt
        if requested < 0:
            raise ValueError("document task attempt must be non-negative")
        if (not knowledge.id or kb.id != knowledge.knowledge_base_id
                or (payload.knowledge_id and payload.knowledge_id != knowledge.id)
                or (payload.knowledge_base_id and payload.knowledge_base_id != kb.id)):
            raise ValueError("document task does not match knowledge or knowledge base")
        if self.chunk_repo is None:
            raise ValueError("chunk processing requires a chunk repository")
        path, task_path = _normalize_file_path(knowledge.file_path), _normalize_file_path(payload.file_path)
        if path and task_path and path != task_path:
            return None
        # 队列载荷的零代次只能认领未启动的行。Worker 重载记录不改变载荷的代次。
        if knowledge.parse_attempt > requested or (requested == 0 and knowledge.parse_attempt != 0):
            return None
        snapshot = replace(knowledge, parse_attempt=requested)
        if not _same_source(knowledge, snapshot):
            return None
        now = datetime.now(timezone.utc)
        if self._state_repo is not None and not await self._state_repo.mark_processing_if_current(snapshot, now):
            return None
        if not _same_source(knowledge, snapshot) or knowledge.parse_attempt > requested:
            return None
        knowledge.parse_attempt = max(1, requested)
        knowledge.parse_status, knowledge.error_message, knowledge.updated_at = ParseStatus.PROCESSING, "", now
        return replace(knowledge)

    async def _store_download(
        self, payload: DocumentProcessPayload, knowledge: Knowledge, snapshot: Knowledge,
    ) -> Knowledge | None:
        """下载文件直链并通过条件更新原子绑定至文献记录；绑定失败时清理孤立文件。"""
        if not isinstance(self.file_service, FileService):
            raise DocumentRejected("file URL import requires writable local storage")
        if (payload.file_type or snapshot.file_type or payload.file_name or snapshot.file_name):
            _source(payload, snapshot)
        downloaded = await download_original(payload, snapshot, self.file_service)
        if self.documents:
            stored = await self.documents.attach_original(snapshot, downloaded)
        elif self.repo is not None:
            attach = getattr(self.repo, "attach_original", None)
            if attach is None:
                await self.file_service.delete_file(downloaded.file_path)
                raise DocumentRejected("file URL import requires attach_original")
            stored = await attach(snapshot, downloaded)
        else:
            stored = self._matches(knowledge, snapshot)
        if not stored:
            await self.file_service.delete_file(downloaded.file_path)
            return None
        if not self._matches(knowledge, snapshot):
            return None
        knowledge.file_path, knowledge.file_hash = downloaded.file_path, downloaded.file_hash
        knowledge.file_name, knowledge.file_type = downloaded.file_name, downloaded.file_type
        knowledge.file_size = downloaded.file_size
        return downloaded

    # -- 核心分块落库、索引写入与中断回滚流水线 ------------------------------
    async def _process_chunks(
        self, kb: KnowledgeBase, knowledge: Knowledge, snapshot: Knowledge, chunks: Sequence[ParsedChunk],
        options: ProcessChunksOptions, payload: DocumentProcessPayload, is_last_retry: bool,
        *, assets: Sequence[StoredImage] | None = None,
    ) -> list[StoredChunk] | None:
        """执行分块组装、模型/存储预检、PG 替换、ES 写入、旧块回收与下游任务派发。"""
        if not await self._active(knowledge, snapshot):
            return None
        rows, texts = build_chunks(snapshot, chunks, options.parent_chunks)
        model = engine = None
        if kb.vector_enabled or kb.keyword_enabled:
            # 清理旧数据前先确定写入路由。纯关键词索引不需要向量模型或维度。
            reason = "failed to get embedding model"
            code = "EMBEDDING_PROVIDER_FAIL"
            try:
                model = await resolve_index_embedder(kb, self.models)
                dimension = model.get_dimensions() if model is not None else 0
                if isinstance(model, EmbeddingPreflight):
                    # 提交任何旧分块替换或索引删除前，逐窗口校验整篇文献，不调用远程模型。
                    reason = "embedding preflight failed"
                    model.validate_embedding_inputs(
                        sanitize_for_embedding(info.content)
                        for window in _index_windows(snapshot, texts) for info in window
                    )
                reason = "failed to resolve vector store"
                code = "VECTORSTORE_WRITE_FAILED"
                engine = await self._resolve_engine(kb)
            except (TimeoutError, VectorStoreUnavailableError):
                raise
            except Exception as exc:
                with self._stage(snapshot, "embedding", {"model_id": kb.embedding_model_id}) as output:
                    message = f"{reason}: {exc}"
                    output.fail(exc, code, message)
                    await self._fail(knowledge, snapshot, message)
                return None

            # 映射预检可能访问 ES。重试时保留旧分块和索引，维度冲突等配置错误直接收尾。
            try:
                await engine.prepare(dimension)
            except Exception as exc:
                with self._stage(snapshot, "embedding", {"model_id": kb.embedding_model_id, "dim": dimension}) as output:
                    message = f"failed to prepare vector store: {exc}"
                    retry = not is_last_retry and _retryable_prepare_error(exc)
                    output.fail(exc, "VECTORSTORE_WRITE_FAILED", message, retryable=retry)
                    if not await self._active(knowledge, snapshot):
                        return None
                    if retry:
                        raise
                    await self._fail(knowledge, snapshot, message)
                return None

        if not await self._active(knowledge, snapshot):
            return None
        repo = self.chunk_repo
        assert repo is not None
        with self._stage(snapshot, "chunking", {"chunks_planned": len(rows)}) as output:
            try:
                replace_rows = getattr(repo, "replace_chunks_if_current", None)
                if replace_rows is not None:
                    if not await replace_rows(snapshot, rows):
                        output["status"] = "cancelled"
                        return None
                else:
                    await repo.delete_chunks_by_knowledge_id(snapshot.id)
                    if not await self._active(knowledge, snapshot):
                        output["status"] = "cancelled"
                        return None
                    await repo.create_chunks(rows)
            except Exception as exc:
                output.fail(exc, "CHUNKING_FAILED", f"create chunks failed: {exc}")
                await self._fail(knowledge, snapshot, str(exc))
                return None
            output.update(chunks_written=len(rows), total_text_chars=sum(len(c.content.encode()) for c in rows))

        size = 0
        if engine is not None:
            try:
                size_or_none = await self._index(knowledge, snapshot, kb, engine, model, rows, texts, is_last_retry)
            except asyncio.CancelledError:
                rollback = asyncio.create_task(self._rollback_interrupted_index(knowledge, snapshot, rows, engine, model))
                while not rollback.done():
                    try:
                        await asyncio.shield(rollback)
                    except asyncio.CancelledError:
                        # 重复取消也要等回滚结束，才能释放文献锁。
                        continue
                raise
            if size_or_none is None:
                return None
            size = size_or_none
        else:
            with self._stage(snapshot, "embedding", {}) as output:
                output["status"] = "skipped"

        if not await self._active(knowledge, snapshot, rows, engine, model):
            return None
        purge = getattr(repo, "purge_superseded_chunks_by_knowledge_id", None)
        if purge is not None:
            try:
                await purge(snapshot.id)
            except Exception:
                logger.warning("Could not purge superseded chunks for %s", snapshot.id, exc_info=True)

        images = [img for img in options.stored_images if not img.skip_multimodal] if options.enable_multimodel else []
        now = datetime.now(timezone.utc)
        final = replace(snapshot)
        finalize_indexed_knowledge_state(final, size, len(texts), bool(images), now)
        if not await self._active(knowledge, snapshot, rows, engine, model):
            return None
        queue = self._outbox
        if self.documents and queue:
            with self._stage(snapshot, "multimodal", {"image_count": len(images)} if images else {}) as output:
                if not await self.documents.finalize_and_dispatch(
                    final, kb, queue, payload, chunks, images, options.metadata,
                    options.stored_images if assets is None else assets,
                ):
                    output["status"] = "cancelled"
                    await self._active(knowledge, snapshot, rows, engine, model)
                    return None
                output["status"] = "pending" if images else "skipped"
            if self._matches(knowledge, snapshot):
                finalize_indexed_knowledge_state(knowledge, size, len(texts), bool(images), now)
            return rows
        if self._state_repo is not None and not await self._state_repo.finalize_if_current(final):
            await self._active(knowledge, snapshot, rows, engine, model)
            return None
        if not self._matches(knowledge, snapshot):
            return None
        finalize_indexed_knowledge_state(knowledge, size, len(texts), bool(images), now)

        if images:
            with self._stage(snapshot, "multimodal", {"image_count": len(images)}) as output:
                await enqueue_image_multimodal_tasks(self.task_queue, final, kb, images, chunks, options.metadata, payload)
                output["status"] = "pending"
        else:
            with self._stage(snapshot, "multimodal", {}) as output:
                output["status"] = "skipped"
            await enqueue_knowledge_post_process_task(self.task_queue, final, payload)
        return rows

    async def _resolve_engine(self, kb: KnowledgeBase) -> CompositeIndexEngine:
        """为目标知识库解析组合索引写入路由。"""
        return await resolve_index_engine_for_kb(kb, self.index_engine, self.resolve_index_engine)

    async def _index(
        self, knowledge: Knowledge, snapshot: Knowledge, kb: KnowledgeBase, engine: CompositeIndexEngine,
        model: Embedder | None, rows: Sequence[StoredChunk], texts: Sequence[StoredChunk], is_last_retry: bool,
    ) -> int | None:
        """删除旧索引后按窗口批量写入向量与关键词索引，失败时定向清理本轮已写数据。"""
        dim = model.get_dimensions() if model is not None else 0
        count = len(texts) if model is not None else 0
        inputs = {"chunks_to_embed": count, "model_id": kb.embedding_model_id if model is not None else "", "dim": dim}

        with self._stage(snapshot, "embedding", inputs) as output:
            if not await self._active(knowledge, snapshot, rows):
                output["status"] = "cancelled"
                return None
            try:
                await engine.delete_by_knowledge_id_list([snapshot.id], dim, snapshot.type)
            except Exception:
                logger.warning("Could not delete existing index for %s", snapshot.id, exc_info=True)
            try:
                size = sum(engine.estimate_storage_size(model, window) for window in _index_windows(snapshot, texts))
            except Exception as exc:
                await self._cleanup(snapshot, rows)
                await self._fail(knowledge, snapshot, str(exc))
                output.fail(exc, _error_code(exc), str(exc))
                return None
            for window in _index_windows(snapshot, texts):
                if not await self._active(knowledge, snapshot, rows, engine, model):
                    output["status"] = "cancelled"
                    return None
                try:
                    await engine.batch_index(model, window)
                except Exception as exc:
                    retry = not is_last_retry and not isinstance(exc, ValueError)
                    output.fail(exc, _error_code(exc), str(exc), retryable=retry)
                    if not await self._active(knowledge, snapshot, rows, engine, model):
                        return None
                    await self._cleanup(snapshot, rows, engine, model)
                    if retry:
                        raise
                    await self._fail(knowledge, snapshot, str(exc))
                    return None
            output.update(vectors_written=count, storage_bytes=size)
            return size

    async def _rollback_interrupted_index(
        self, knowledge: Knowledge, snapshot: Knowledge, rows: Sequence[StoredChunk],
        engine: CompositeIndexEngine, model: Embedder | None,
    ) -> None:
        """协程在索引写入期间被取消时，在限时窗口内核验状态并清理本轮残留分块与索引。"""
        try:
            async with asyncio.timeout(_INDEX_ROLLBACK_TIMEOUT):
                # 同时保护状态核验，以及 _active 在删除状态下执行的清理。
                if await self._active(knowledge, snapshot, rows, engine, model):
                    await self._cleanup(snapshot, rows, engine, model)
        except TimeoutError:
            logger.warning("Timed out rolling back interrupted indexing for %s", snapshot.id)
        except Exception:
            logger.exception("Could not roll back interrupted indexing for %s", snapshot.id)

    async def _settle_exhausted(self, payload: DocumentProcessPayload, exc: Exception) -> None:
        """在重试耗尽或总超时后收敛文献失败状态；若此前已有具体原因或已完成移交则保留原状。"""
        repo = self._state_repo
        if repo is None:
            return
        current = await repo.get_knowledge_by_id(payload.knowledge_id)
        if (current is None or current.parse_status not in (ParseStatus.PENDING, ParseStatus.PROCESSING)
                or current.parse_attempt not in (0, payload.attempt or 1)
                or self._obsolete(payload, current, check_attempt=False)):
            return
        if self.documents and await self.documents.dispatched(current.id, current.parse_attempt):
            return
        message = "document processing timed out" if isinstance(exc, TimeoutError) else (
            f"document processing failed: {type(exc).__name__}"
        )
        await repo.mark_failed_if_current(current, message, datetime.now(timezone.utc))

    @staticmethod
    def _obsolete(payload: DocumentProcessPayload, knowledge: Knowledge, *, check_attempt: bool = True) -> bool:
        """判断当前文档任务是否因归属变更、文献迁移中、已停止、代次落后或换源而失效。"""
        if knowledge.id != payload.knowledge_id or knowledge.knowledge_base_id != payload.knowledge_base_id:
            raise SkipDocumentRetry("document task binding changed")
        try:
            transfer = knowledge._metadata_map().get("_knowledge_transfer")
        except ValueError:
            raise SkipDocumentRetry("invalid processing metadata") from None
        if transfer is not None and not isinstance(transfer, dict):
            raise SkipDocumentRetry("invalid transfer metadata")
        if transfer and transfer.get("operation") == "move" and transfer.get("phase") == "moving":
            raise SkipDocumentRetry("knowledge is being moved")
        if knowledge.parse_status in _STOPPED:
            return True
        if check_attempt and knowledge.parse_attempt > payload.attempt:
            return True
        if payload.file_path and _normalize_file_path(payload.file_path) != _normalize_file_path(knowledge.file_path):
            return True
        if payload.file_url and knowledge.source != payload.file_url:
            return True
        return False

    @staticmethod
    def _matches(knowledge: Knowledge, snapshot: Knowledge) -> bool:
        """检查内存文献对象是否仍与本轮启动快照保持同一原件、知识库与正解析代次。"""
        return (_same_source(knowledge, snapshot) and knowledge.id == snapshot.id
                and knowledge.knowledge_base_id == snapshot.knowledge_base_id
                and knowledge.parse_attempt == snapshot.parse_attempt > 0)

    async def _active(
        self, knowledge: Knowledge, snapshot: Knowledge, rows: Sequence[StoredChunk] | None = None,
        engine: CompositeIndexEngine | None = None, model: Embedder | None = None,
    ) -> bool:
        """复核文献是否仍处于当前有效代次。

        数据库读取失败上抛交由调用方重试；若文献进入删除状态则主动清理本轮已写分块与索引，
        若仅被取消或换源重解析则保留数据库中的有效持久化版本。
        """
        current = knowledge
        if self._state_repo is not None:
            current = await self._state_repo.get_knowledge_by_id(snapshot.id)
        if current is None or ParseStatus.DELETING in (current.parse_status, knowledge.parse_status):
            if rows is not None:
                await self._cleanup(snapshot, rows, engine, model)
            return False
        return self._matches(current, snapshot) and self._matches(knowledge, snapshot)

    async def _cleanup(
        self, snapshot: Knowledge, rows: Sequence[StoredChunk],
        engine: CompositeIndexEngine | None = None, model: Embedder | None = None,
    ) -> None:
        """按本轮分块 UUID 精准软删 PostgreSQL 分块并清理对应的部分 ES 索引文档。"""
        assert self.chunk_repo is not None
        ids = [c.id for c in rows]
        try:
            delete = getattr(self.chunk_repo, "delete_chunks", None)
            if delete is not None:
                await delete(ids)
            else:
                await self.chunk_repo.delete_chunks_by_knowledge_id(snapshot.id)
        except Exception:
            logger.exception("Could not remove failed chunks for %s", snapshot.id)
        if engine is not None:
            try:
                dim = model.get_dimensions() if model is not None else 0
                await engine.delete_partial_index(snapshot.id, ids, dim, snapshot.type)
            except Exception:
                logger.exception("Could not remove failed indices for %s", snapshot.id)

    async def _fail(self, knowledge: Knowledge, snapshot: Knowledge, message: str) -> None:
        """仅在快照仍有效时将文献标记为失败并同步更新内存记录状态。"""
        if not self._matches(knowledge, snapshot):
            return
        message = clean_invalid_utf8(message)
        now = datetime.now(timezone.utc)
        if self.repo is not None and not await self.repo.mark_failed_if_current(snapshot, message, now):
            return
        if self._matches(knowledge, snapshot):
            knowledge.parse_status, knowledge.error_message, knowledge.updated_at = ParseStatus.FAILED, message, now

    @contextmanager
    def _stage(self, snapshot: Knowledge, name: str, inputs: dict) -> Iterator[_StageOutput]:
        """开启分阶段可观测追踪 Span，确保无论正常、失败或取消均上报准确状态与异常原因。"""
        span = None
        if snapshot.parse_attempt > 0:
            try:
                span = self.tracer.start_span(name, inputs, {
                    "knowledge_id": snapshot.id, "knowledge_base_id": snapshot.knowledge_base_id,
                    "attempt": snapshot.parse_attempt,
                })
            except Exception:
                logger.warning("Failed to start %s span", name)
        output = _StageOutput()
        try:
            yield output
        except BaseException as exc:
            output["status"] = "cancelled" if isinstance(exc, asyncio.CancelledError) else "failed"
            self._end_stage(span, output, exc)
            raise
        else:
            self._end_stage(span, output, output.cause)


# ---------------------------------------------------------------------------
# 2. 公开文献索引完成状态更新工具
# ---------------------------------------------------------------------------
def finalize_indexed_knowledge_state(
    knowledge: Knowledge, total_storage_size: int, text_chunk_count: int, has_pending_multimodal: bool, now: datetime,
) -> None:
    """根据正文分块数与待处理图表状态计算文献索引完成后的状态字段。

    存在正文分块或待处理多模态图表时保持 ``processing``，交由下游图片/后处理阶段推进至
    ``completed``；若二者皆无则直接标记为已完成并清空错误消息。
    """
    pending = has_pending_multimodal or text_chunk_count > 0
    knowledge.parse_status = ParseStatus.PROCESSING if pending else ParseStatus.COMPLETED
    knowledge.summary_status = "none"
    knowledge.pending_subtasks_count = 0
    if not pending:
        knowledge.error_message = ""
    knowledge.enable_status = "enabled"
    knowledge.storage_size = total_storage_size
    knowledge.processed_at = knowledge.updated_at = now


# ---------------------------------------------------------------------------
# 3. 内部窗口切片、错误分类与阶段追踪容器
# ---------------------------------------------------------------------------
_INDEX_ROLLBACK_TIMEOUT = 10.0


class _StageOutput(dict[str, object]):
    """追踪阶段输出字典：即使终态故障在服务层被吞并确认，仍保留原始异常供追踪器上报。"""

    cause: Exception | None = None

    def fail(self, exc: Exception, code: str, message: str, *, retryable: bool = False) -> None:
        self.cause = exc
        self.update(status="failed", error_code=code, error_message=message, retryable=retryable)


def _index_windows(snapshot: Knowledge, texts: Sequence[StoredChunk]) -> Iterator[list[IndexInfo]]:
    """按 ``INDEX_WINDOW_SIZE`` 统一切片，保证预检、容量估算与批量写入使用一致的窗口边界。"""
    for start in range(0, len(texts), INDEX_WINDOW_SIZE):
        yield build_index_window(snapshot, texts[start:start + INDEX_WINDOW_SIZE])


def _error_code(error: Exception) -> str:
    """将索引写入异常粗分为限流（``EMBEDDING_RATE_LIMIT``）或存储写入故障错误码。"""
    message = str(error).lower()
    if any(word in message for word in ("rate limit", "ratelimit", "429", "too many requests", "quota")):
        return "EMBEDDING_RATE_LIMIT"
    return "VECTORSTORE_WRITE_FAILED"


def _retryable_prepare_error(exc: Exception) -> bool:
    """判定向量存储映射预检异常是否属于瞬态可重试网络/服务端故障。"""
    if isinstance(exc, httpx.HTTPStatusError):
        status = exc.response.status_code
        return status in (408, 425, 429) or status >= 500
    return isinstance(exc, (httpx.TransportError, OSError, VectorStoreUnavailableError))
