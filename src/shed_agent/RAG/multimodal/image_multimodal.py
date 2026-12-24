"""本地学术文献图表的 SmartOCR 提取、PostgreSQL 子块持久化与多通道索引消费者。

本模块负责将入库阶段落盘的每一张 ``local://`` 论文图表转化为可检索、可溯源的多模态证据：
1. **队列消费与租约守护**（``consume_one`` / ``handle``）：领取 ``multimodal`` 队列中的
   ``image:multimodal`` 任务，对无总超时的任务启动后台心跳续租，区分永久性失败（直接归档）、
   被新批次取代的过期任务（静默跳过）与孤立任务（释放屏障名额）；
2. **单图提取与子块落库**（``process_image``）：校验原图并调用 ``SmartOCRPipeline`` 产出
   属性、图注与按需 OCR 文本，注入解析器权威 ``source.page`` / ``source.image_index`` 元数据，
   将 ``image_ocr`` 与 ``image_caption`` 子块条件持久化至 PostgreSQL；
3. **文本 + 图像双通道索引**（``index_chunks`` / ``index_image_vector``）：先将图注/OCR 文本
   写入知识库绑定的混合索引并回写已索引状态，随后在开启图像向量且非扫描页时使用原图字节直接
   编码生成 ``image_vector`` 子块（文本索引与图像向量故障隔离，互不回滚）。
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol

from ..indexing.chunk_index import (
    CompositeIndexEngine,
    IndexEngineResolver,
    IndexWriter,
    resolve_index_embedder,
    resolve_index_engine_for_kb,
)
from ..indexing.chunk_models import CHUNK_STATUS_INDEXED, Knowledge, StoredChunk
from ..indexing.chunk_repository import ImageChunkRepository, PostgresChunkRepository
from ..indexing.chunk_tasks import (
    IMAGE_QUEUE,
    IMAGE_TASK_TIMEOUT,
    IMAGE_TASK_TYPE,
    ImageDelivery,
    ImageMultimodalPayload,
    ImageTaskQueue,
    PostgresTaskQueue,
    QueuedTask,
    check_and_finalize_all_images,
    wait_image_cleanup,
)
from ..ingest.document_source import DocumentFileService, DocumentRejected, LocalFileService
from ..ingest.knowledge import ParseStatus
from ..ingest.knowledge_process import _process_overrides
from ..ingest.knowledge_process_config import KnowledgeBase, VLMConfig, resolve_process_config
from ..retrieval.embedder import Embedder, as_image_embedder
from ..retrieval.image_evidence import ImageInfo
from ..retrieval.imageprep import ImageLimits, prepare_image
from ..retrieval.knowledgebase_search import EmbeddingModelService
from ..retrieval.knowledgebase_search_storegroup import KnowledgeBaseNotFoundError
from ..retrieval.retriever import IndexInfo, SourceType
from .image_attrs import IMAGE_ATTR_PROMPT_VERSION, IMAGE_ATTR_SCHEMA_VERSION
from .image_pipeline_smartocr import SmartOCRPipeline, SmartOCRResult
from .image_task_errors import image_failure_summary, is_permanent_vlm_failure

logger = logging.getLogger(__name__)

# JSON IEEE-754 安全整数上限（2^53 - 1）、取消归还超时及无期限任务续租超时常量（秒）。
IMAGE_SOURCE_MAX_ORDINAL = (1 << 53) - 1
IMAGE_RETURN_TIMEOUT = 10
IMAGE_RENEW_TIMEOUT = 10

# 根据生效 VLM 配置动态解析 SmartOCR 管线的异步回调协议。
PipelineResolver = Callable[[VLMConfig], Awaitable[SmartOCRPipeline]]


# ---------------------------------------------------------------------------
# 1. 仓储协议、结果模型与公开异常
# ---------------------------------------------------------------------------
class ImageKnowledgeRepository(Protocol):
    """图片消费者查询父文献状态与解析代次的最小仓储协议。"""

    async def get_knowledge_by_id(self, knowledge_id: str) -> Knowledge | None: ...


class ImageKnowledgeBaseRepository(Protocol):
    """图片消费者读取知识库视觉与索引配置的最小仓储协议。"""

    async def get_knowledge_base_by_id(self, kb_id: str) -> KnowledgeBase | None: ...


@dataclass(frozen=True, slots=True)
class ImageProcessResult:
    """单张图表多模态提取与双通道索引的结构化执行结果。"""

    outcome: str
    image_info: ImageInfo
    extraction: SmartOCRResult
    text_chunks: tuple[StoredChunk, ...] = ()
    indexed: bool = False
    image_vector: str = ""


class SkipImageRetry(RuntimeError):
    """输入或模型请求存在永久性错误，队列应直接归档；原始异常保存在 ``__cause__`` 中。"""


class InvalidSourceImageError(ValueError):
    """存储地址不合法或字节内容不是有效图片，重复提交相同输入无法恢复。"""


class ImageExtractionError(RuntimeError):
    """SmartOCR 观察与 OCR 均未产生可保留内容且发生失败；原始模型异常保留在异常链中。"""

    def __init__(self, result: SmartOCRResult) -> None:
        self.result = result
        super().__init__(f"image produced no content (observation={result.observation_result}, ocr={result.ocr_result})")


# ---------------------------------------------------------------------------
# 2. 图片多模态提取、落库与队列消费服务
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True, kw_only=True)
class ImageMultimodalService:
    """图表多模态处理服务。

    职责分层：
    - ``process_image``：仅处理单张图片并写入子块与索引；
    - ``handle``：接收一次任务投递，校验代次/批次并在终态结算批次屏障计数器；
    - ``consume_one``：负责队列领取、心跳续租、异常归档/退避重投及取消归还。
    """

    chunk_repo: ImageChunkRepository
    pipeline: SmartOCRPipeline | None = None
    file_service: DocumentFileService = field(default_factory=LocalFileService)
    models: EmbeddingModelService | None = None
    index_engine: IndexWriter | None = None
    resolve_index_engine: IndexEngineResolver | None = None
    resolve_pipeline: PipelineResolver | None = None
    knowledge_repo: ImageKnowledgeRepository | None = None
    kb_repo: ImageKnowledgeBaseRepository | None = None
    task_queue: ImageTaskQueue | None = None

    async def consume_one(self) -> bool:
        """非阻塞领取并处理一张到期图片任务；返回 ``False`` 表示暂无到期任务。"""
        queue, _, _ = self._consumer_dependencies()
        task = await queue.claim_image()
        if task is None:
            return False
        try:
            if task.timeout_seconds <= 0 and isinstance(queue, PostgresTaskQueue):
                heartbeat = asyncio.create_task(_renew_unbounded_image(queue, task))
                cancelling = False
                try:
                    await self.handle(task)
                except asyncio.CancelledError:
                    cancelling = True
                    raise
                finally:
                    await wait_image_cleanup(heartbeat, cancelling=cancelling, stop=True)
            else:
                await self.handle(task)
        except asyncio.CancelledError:
            await _return_cancelled_image(queue, task)
            raise
        except Exception as exc:
            terminal = isinstance(exc, SkipImageRetry) or task.retry_count >= task.max_retry
            error = image_failure_summary(exc)
            logger.warning("Image task %s (%s, retry=%d)", "archived" if terminal else "deferred", error, task.retry_count)
            if terminal:
                await queue.settle_image(task, failure=error)
            else:
                await queue.settle_image(task, next_retry=task.retry_count + 1)
        else:
            await queue.settle_image(task)
        return True

    async def handle(self, task: QueuedTask, *, retry_count: int | None = None) -> ImageProcessResult | None:
        """执行一次图片投递：仅在成功、孤立、不可重试或最终失败时释放批次屏障名额，过期任务直接跳过。"""
        if task.task_type != IMAGE_TASK_TYPE or task.queue != IMAGE_QUEUE:
            raise ValueError("expected an image:multimodal task")
        try:
            payload = ImageMultimodalPayload.from_json(task.payload)
        except ValueError as exc:
            # 无法可信定位父文献和批次，不释放任何名额，也不反复解码同一份坏消息。
            raise SkipImageRetry("invalid image task payload") from exc
        queue, repo, libraries = self._consumer_dependencies()
        delivery = task if isinstance(task, ImageDelivery) else None
        writer = _TaskChunks(self.chunk_repo, repo, queue, payload, delivery)
        if retry_count is None:
            retry_count = delivery.retry_count if delivery else 0
        counted = False
        result = None
        try:
            async with asyncio.timeout(task.timeout_seconds if task.timeout_seconds > 0 else None):
                pending = await queue.image_pending(payload)
                if pending is None:
                    return None
                counted = pending <= 0
                knowledge = await writer.current_knowledge()
                if not counted:
                    # 最后一次投递也失联时仅结算和归档，不再向模型发送这张图片。
                    if retry_count > task.max_retry:
                        raise TimeoutError("image lease expired after retry budget was exhausted")
                    kb = await libraries.get_knowledge_base_by_id(payload.knowledge_base_id)
                    if kb is None or kb.id != payload.knowledge_base_id:
                        raise _OrphanedImage
                    cfg = resolve_process_config(kb, _process_overrides(knowledge)).vlm_config
                    if not cfg.is_enabled():
                        raise ValueError(f"VLM is not enabled for knowledge base {kb.id}")
                    result = await replace(self, chunk_repo=writer).process_image(payload, kb, vlm_config=cfg)
        except _SupersededImage:
            return None
        except (_OrphanedImage, KnowledgeBaseNotFoundError):
            pass
        except Exception as exc:
            permanent = isinstance(exc, (InvalidSourceImageError, DocumentRejected)) or (
                isinstance(exc, ImageExtractionError) and is_permanent_vlm_failure(exc)
            )
            if not permanent and retry_count < task.max_retry:
                raise
            try:
                await check_and_finalize_all_images(queue, payload, counted=counted)
            except Exception as finalize_error:
                raise ExceptionGroup("image processing and post-process enqueue failed", [exc, finalize_error]) from None
            if permanent:
                raise SkipImageRetry("permanent image failure") from exc
            raise
        await check_and_finalize_all_images(queue, payload, counted=counted)
        return result

    async def process_image(
        self, payload: ImageMultimodalPayload, kb: KnowledgeBase, *, vlm_config: VLMConfig | None = None,
    ) -> ImageProcessResult:
        """处理单张图表：运行 SmartOCR、组装 ``ImageInfo`` 与子块、持久化并执行多通道索引。"""
        if kb.id != payload.knowledge_base_id:
            raise ValueError("image payload belongs to a different knowledge base")
        # 老任务可能携带旧管线标识。全部走同一条观察、决策、按需 OCR 的路径。
        pipeline, cfg = await self._resolve_pipeline(kb, vlm_config or kb.vlm_config)
        image = await self.read_image_bytes(payload)
        result = await pipeline.run(payload, image, cfg)
        source = {"schema": IMAGE_ATTR_SCHEMA_VERSION, "prompt": IMAGE_ATTR_PROMPT_VERSION}
        if result.observation_result == "failed":
            source = {"schema": "", "prompt": ""}
        info = ImageInfo(
            sha256=hashlib.sha256(image).hexdigest(), url=payload.image_url, original_url=payload.image_url,
            caption=result.caption, ocr_text=result.ocr_text, attrs={"source": source, "attrs": result.attrs},
        )
        set_image_source_attrs(info, payload)
        encoded = json.dumps([info.to_dict()], ensure_ascii=False, separators=(",", ":"))
        chunks = tuple(
            _image_chunk(payload, kind, text, encoded)
            for kind, text in (("image_ocr", info.ocr_text), ("image_caption", info.caption)) if text
        )
        if not chunks:
            if result.extraction_failed:
                raise ImageExtractionError(result) from result.error
            return ImageProcessResult("skipped_no_content", info, result)

        # OCR 失败时保留有效的图注，避免整图重试创建重复的子块。持久化失败必须向上传播。
        await self.chunk_repo.create_chunks(chunks)
        indexed, vector = await self.index_chunks(kb, payload, chunks, image)
        outcome = "partial_failure" if result.ocr_result == "failed" else "done"
        return ImageProcessResult(outcome, info, result, chunks, indexed, vector)

    async def read_image_bytes(self, payload: ImageMultimodalPayload) -> bytes:
        """仅允许从本地托管 ``local://`` 存储读取原图字节，并通过 ``prepare_image`` 验证图像格式合法性。"""
        if not payload.image_url.startswith("local://"):
            raise InvalidSourceImageError("expected a managed local:// image")
        image = await self.file_service.get_file(payload.image_url)
        try:
            prepare_image(image, ImageLimits())
        except ValueError as exc:
            raise InvalidSourceImageError(f"invalid source image: {exc}") from exc
        return image

    async def index_chunks(
        self, kb: KnowledgeBase, payload: ImageMultimodalPayload, chunks: Sequence[StoredChunk], image: bytes,
    ) -> tuple[bool, str]:
        """将图注/OCR 文本子块写入检索索引，并继续尝试图像向量索引。

        返回 ``(text_indexed, image_vector_status)``；文本索引失败时不回滚已落库的 PostgreSQL 子块。
        """
        if not kb.vector_enabled and not kb.keyword_enabled:
            await self._mark_indexed(chunks)
            return True, ""
        try:
            model = await resolve_index_embedder(kb, self.models)
            engine = await resolve_index_engine_for_kb(kb, self.index_engine, self.resolve_index_engine)
            await engine.batch_index(model, [_index_info(chunk, SourceType.CHUNK) for chunk in chunks])
        except Exception as exc:
            logger.warning("Could not index image text for %s (%s)", payload.knowledge_id, type(exc).__name__)
            return False, ""
        await self._mark_indexed(chunks)
        if model is None:
            return True, ""
        return True, await self.index_image_vector(kb, payload, image, chunks, model, engine)

    async def index_image_vector(
        self, kb: KnowledgeBase, payload: ImageMultimodalPayload, image: bytes, chunks: Sequence[StoredChunk],
        model: Embedder, engine: CompositeIndexEngine,
    ) -> str:
        """直接对原图字节执行多模态图像编码并写入独立的 ``image_vector`` 子块与向量索引。

        图注/OCR 文本仅附挂作为重排与回答上下文；扫描 PDF 整页跳过图像向量编码；
        图像向量失败仅记录告警并返回状态说明，不影响前面已完成的文本索引。
        """
        enabled = kb.image_vector_enabled if payload.image_vector_enabled is None else payload.image_vector_enabled
        if not kb.vector_enabled or not enabled:
            return ""
        try:
            image_model = as_image_embedder(model)
            if image_model is None:
                return ""
            if payload.image_source_type == "scanned_pdf":
                return "skipped: scanned page"
            source = next((c for c in chunks if c.chunk_type == "image_caption"), None)
            if source is None:
                source = next((c for c in chunks if c.chunk_type == "image_ocr"), None)
            if source is None:
                return "skipped: no caption or OCR text"

            prepared = await asyncio.to_thread(prepare_image, image, image_model.image_limits())
            vectors = await image_model.batch_embed_images([prepared])
            if len(vectors) != 1 or len(vectors[0]) == 0:
                return "failed: expected one non-empty image vector"
            dims = model.get_dimensions()
            if dims > 0 and len(vectors[0]) != dims:
                return f"failed: {len(vectors[0])} dimensions, index has {dims}"

            chunk = _image_chunk(payload, "image_vector", source.content, source.image_info)
            await self.chunk_repo.create_chunks([chunk])
            await engine.batch_index_vectors(model, [_index_info(chunk, SourceType.IMAGE)], vectors)
            await self._mark_indexed([chunk])
        except (_SupersededImage, _OrphanedImage):
            raise
        except Exception as exc:
            # 写索引失败时保留未索引状态，重新解析会替换这批子块。
            logger.warning("Could not index image vector for %s (%s)", payload.knowledge_id, type(exc).__name__)
            return f"failed: {type(exc).__name__}"
        return "indexed"

    # -- 内部依赖检查、管线回退与状态回写 ------------------------------------
    def _consumer_dependencies(self) -> tuple[ImageTaskQueue, ImageKnowledgeRepository, ImageKnowledgeBaseRepository]:
        """校验队列消费模式必需的队列、文献/知识库仓储及 SmartOCR 管线均已注入。"""
        if self.task_queue is None or self.knowledge_repo is None or self.kb_repo is None:
            raise ValueError("image consumption requires task_queue, knowledge_repo and kb_repo")
        if self.pipeline is None and self.resolve_pipeline is None:
            raise ValueError("image consumption requires pipeline or resolve_pipeline")
        return self.task_queue, self.knowledge_repo, self.kb_repo

    async def _resolve_pipeline(self, kb: KnowledgeBase, cfg: VLMConfig) -> tuple[SmartOCRPipeline, VLMConfig]:
        """按单篇文献生效配置解析 SmartOCR 管线；若单篇覆盖模型不可用则回退至知识库默认 VLM。"""
        if self.resolve_pipeline is None:
            if self.pipeline is None:
                raise ValueError("no SmartOCR pipeline configured")
            return self.pipeline, cfg
        try:
            return await self.resolve_pipeline(cfg), cfg
        except Exception as original:
            fallback = kb.vlm_config
            if not (cfg.model_id and fallback.is_enabled() and fallback.model_id and cfg.model_id != fallback.model_id):
                raise
            try:
                return await self.resolve_pipeline(fallback), fallback
            except Exception as failure:
                raise ExceptionGroup("could not resolve document or knowledge base VLM", [original, failure]) from None

    async def _mark_indexed(self, chunks: Sequence[StoredChunk]) -> None:
        """尽力回写子块已索引状态；数据库临时故障不中断流程，仅记录类型摘要告警。"""
        try:
            await self.chunk_repo.mark_chunks_indexed([chunk.id for chunk in chunks])
        except Exception as exc:
            logger.warning("Could not mark image chunks indexed (%s)", type(exc).__name__)
        else:
            for chunk in chunks:
                chunk.status = CHUNK_STATUS_INDEXED


# ---------------------------------------------------------------------------
# 3. 公开来源属性注入工具
# ---------------------------------------------------------------------------
def set_image_source_attrs(info: ImageInfo, payload: ImageMultimodalPayload) -> None:
    """将解析器提供的权威 ``source.page`` 与 ``source.image_index`` 写入 ``ImageInfo.attrs``。

    来源位置坐标以解析器定位为准，先清除模型观察中可能伪造的同名字段，再写入安全整数范围内的值。
    """
    record = dict(info.attrs or {})
    attrs = dict(record.get("attrs") or {})
    attrs.pop("source.page", None)
    attrs.pop("source.image_index", None)
    page = min(
        (loc.page for loc in payload.source_locators
         if loc.type == "pdf" and 0 < loc.page <= IMAGE_SOURCE_MAX_ORDINAL),
        default=0,
    )
    if page:
        attrs["source.page"] = page
    if 0 <= payload.image_index <= IMAGE_SOURCE_MAX_ORDINAL:
        attrs["source.image_index"] = payload.image_index
    record["schema"] = record.get("schema") or IMAGE_ATTR_SCHEMA_VERSION
    if attrs:
        record["attrs"] = attrs
    else:
        record.pop("attrs", None)
    info.attrs = record


# ---------------------------------------------------------------------------
# 4. 内部控制流异常、条件写入代理、心跳与子块构造辅助
# ---------------------------------------------------------------------------
class _SupersededImage(Exception):
    """文献解析代次、图片批次或任务领取权已变更，不得写入子块或递减屏障计数。"""


class _OrphanedImage(Exception):
    """父文献或知识库已被取消、删除或移除，需跳过处理但仍须结算本图名额。"""


@dataclass(frozen=True, slots=True)
class _TaskChunks:
    """为单次队列投递绑定的条件分块写入代理，使单图直调保持原有仓储行为不变。"""

    chunks: ImageChunkRepository
    repo: ImageKnowledgeRepository
    queue: ImageTaskQueue
    payload: ImageMultimodalPayload
    delivery: ImageDelivery | None

    async def current_knowledge(self) -> Knowledge:
        doc = await self.repo.get_knowledge_by_id(self.payload.knowledge_id)
        if doc is not None and self.payload.attempt > 0 and self.payload.attempt != doc.parse_attempt:
            raise _SupersededImage
        if (doc is None or doc.knowledge_base_id != self.payload.knowledge_base_id
                or doc.parse_status in (ParseStatus.CANCELLED, ParseStatus.DELETING)):
            raise _OrphanedImage
        return doc

    async def create_chunks(self, chunks: Sequence[StoredChunk]) -> None:
        if isinstance(self.chunks, PostgresChunkRepository) and isinstance(self.queue, PostgresTaskQueue):
            if not await self.chunks.create_image_chunks_if_current(chunks, self.payload, self.delivery):
                await self.current_knowledge()  # 区分中途取消与被新批次取代
                raise _SupersededImage
            return
        await self.current_knowledge()
        if not await self.queue.image_pending(self.payload):
            raise _SupersededImage
        await self.chunks.create_chunks(chunks)

    async def mark_chunks_indexed(self, ids: Sequence[str]) -> None:
        await self.chunks.mark_chunks_indexed(ids)


async def _return_cancelled_image(queue: ImageTaskQueue, task: ImageDelivery) -> None:
    """在限时内以原重试次数归还被取消的图片投递，归还失败或二次取消均不吞没宿主取消信号。"""
    async def release() -> None:
        try:
            async with asyncio.timeout(IMAGE_RETURN_TIMEOUT):
                await queue.settle_image(task, next_retry=task.retry_count)
        except Exception as exc:
            logger.warning("Could not return cancelled image task %s (%s)", task.row_id, image_failure_summary(exc))

    await wait_image_cleanup(asyncio.create_task(release()), cancelling=True)


async def _renew_unbounded_image(queue: PostgresTaskQueue, task: ImageDelivery) -> None:
    """周期性为无总超时的图片任务续租（间隔 ``IMAGE_TASK_TIMEOUT / 3``），租约失效时自动退出。"""
    while True:
        await asyncio.sleep(IMAGE_TASK_TIMEOUT / 3)
        try:
            async with asyncio.timeout(IMAGE_RENEW_TIMEOUT):
                if not await queue.renew_image_lease(task):
                    return
        except Exception as exc:
            logger.warning("Image task %s lease renewal failed (%s)", task.row_id, image_failure_summary(exc))


def _image_chunk(payload: ImageMultimodalPayload, kind: str, content: str, image_info: str) -> StoredChunk:
    """构造挂接在父正文分块下的图片衍生子块（``image_vector`` 不重复携带源码定位坐标）。"""
    return StoredChunk(
        knowledge_id=payload.knowledge_id, knowledge_base_id=payload.knowledge_base_id, parent_chunk_id=payload.chunk_id,
        content=content, chunk_type=kind, chunk_index=0, start_at=0, end_at=0, image_info=image_info,
        source_locators=payload.source_locators if kind != "image_vector" else (),
    )


def _index_info(chunk: StoredChunk, source_type: SourceType) -> IndexInfo:
    """将图片子块转换为索引条目（按子块自身内容原样索引，不拼接文献标题或章节路径）。"""
    # 图片子块按原内容索引，不拼接文献标题或章节路径。
    return IndexInfo(
        content=chunk.content, source_id=chunk.id, source_type=source_type, chunk_id=chunk.id,
        knowledge_id=chunk.knowledge_id, knowledge_base_id=chunk.knowledge_base_id,
        knowledge_type="", is_enabled=chunk.is_enabled,
    )
