"""文献入库异步任务队列、多模态图片批次屏障与后处理派发模块。

本模块以“队列名 + 任务类型”双维度隔离图片多模态理解、文献后处理与增强消费者，
为学术文献入库流水线提供可靠的任务投递与阶段汇合机制：
1. **消息契约与投递元数据**（``KnowledgePostProcessPayload`` / ``ImageMultimodalPayload`` /
   ``QueuedTask`` / ``TaskDelivery`` / ``ImageDelivery``）：兼容上游 Go JSON 零值与
   ``null`` 切片编码，严格区分队列重投次数 ``retry_count`` 与文献重解析代次 ``attempt``；
2. **双实现任务队列**（``PostgresTaskQueue`` / ``LocalTaskQueue``）：
   - 生产环境使用 PostgreSQL 短事务 ``FOR UPDATE SKIP LOCKED`` 领取租约，崩溃失联后自动回收；
   - 单元测试与轻量单进程场景使用 ``LocalTaskQueue`` 提供同语义的内存队列与批次计数器；
3. **多模态扇出与汇合屏障**（``enqueue_image_multimodal_tasks`` / ``check_and_finalize_all_images``）：
   为单篇文献的全部待处理图表分配批次 UUID 并初始化计数器，每张图表在终态（成功、孤立、
   永久失败或重试耗尽）释放 1 个名额，末张完成后原子移交 ``knowledge:post_process`` 任务。
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from time import monotonic
from typing import TYPE_CHECKING, Protocol
from uuid import UUID, uuid4

from pydantic import TypeAdapter

from ..ingest.knowledge import DocumentProcessPayload, Knowledge
from ..ingest.knowledge_process import _process_overrides
from ..ingest.knowledge_process_config import (
    SMART_OCR_PIPELINE_ID,
    ImageActionsConfig,
    KnowledgeBase,
    default_image_actions,
    resolve_process_config,
)
from ..ingest.markdown_image_scanner import HTML_IMAGE_SRC, scan_markdown_image_targets, split_markdown_image_target
from ..ingest.models import StoredImage
from ..multimodal.image_task_errors import image_failure_summary
from ..retrieval.search import SourceLocators
from .chunk_models import ParsedChunk
from .chunk_repository import locator_records

if TYPE_CHECKING:
    from asyncpg import Connection, Pool

logger = logging.getLogger(__name__)

# 图片多模态队列路由标识、默认执行租期及清理宽限时间常量（单位：秒）。
IMAGE_TASK_TYPE = "image:multimodal"
IMAGE_QUEUE = "multimodal"
IMAGE_TASK_TIMEOUT = 30 * 60
IMAGE_LEASE_GRACE = 30
IMAGE_FANOUT_CLEANUP_TIMEOUT = 30


# ---------------------------------------------------------------------------
# 1. 异步任务载荷与队列投递模型
# ---------------------------------------------------------------------------
@dataclass(frozen=True, slots=True, kw_only=True)
class KnowledgePostProcessPayload:
    """文献后处理任务载荷（摘要、派生问题与知识库画像的总入口消息）。"""

    knowledge_id: str
    knowledge_base_id: str
    language: str = ""
    attempt: int = 0
    lf_trace_id: str = ""
    lf_parent_obs_id: str = ""
    lf_traceparent: str = ""
    lf_session_id: str = ""

    def to_dict(self) -> dict:
        """导出非空字段字典，保持与上游紧凑线格式一致。"""
        return {key: value for key, value in asdict(self).items() if value}


@dataclass(frozen=True, slots=True, kw_only=True)
class ImageMultimodalPayload(KnowledgePostProcessPayload):
    """单张文献图表的异步多模态理解与索引任务载荷（含生效配置快照与源码页码定位）。"""

    language: str = ""
    chunk_id: str = ""
    image_url: str
    counter_batch: str = ""
    image_pipeline_id: str = field(default=SMART_OCR_PIPELINE_ID, metadata={"validation_alias": "image_pipeline"})
    image_pipeline_params: dict | None = None
    image_attrs_enabled: bool = True
    image_actions: ImageActionsConfig = field(default_factory=default_image_actions)
    image_source_type: str = ""
    image_index: int = 0
    source_locators: SourceLocators = ()
    # 缺省继承知识库开关，显式 False 禁止本篇的图片向量。
    image_vector_enabled: bool | None = None

    @staticmethod
    def from_json(raw: bytes | str) -> ImageMultimodalPayload:
        """反序列化并严格校验图片任务消息，兼容 Go 端 ``null`` 切片并保留显式 ``False`` 开关。"""
        # Go 的 nil 切片编码为 null。仅对这类旧消息规范化，其他字段仍按严格 JSON 校验。
        if (b"null" in raw if isinstance(raw, bytes) else "null" in raw):
            data = json.loads(raw)
            if isinstance(data, dict):
                if data.get("source_locators") is None:
                    data.pop("source_locators", None)
                actions = data.get("image_actions")
                ocr = actions.get("ocr") if isinstance(actions, dict) else None
                if isinstance(ocr, dict) and ocr.get("on") is None:
                    ocr.pop("on", None)
                raw = json.dumps(data, allow_nan=False)
        payload = _IMAGE_PAYLOAD.validate_json(raw, strict=True)
        if not payload.knowledge_id.strip() or not payload.knowledge_base_id.strip():
            raise ValueError("missing knowledge or knowledge base id")
        if not 0 <= payload.attempt < 2**31 or not 0 <= payload.image_index < 2**63:
            raise ValueError("invalid attempt or image index")
        return payload

    def post_process_payload(self) -> KnowledgePostProcessPayload:
        """投影提取基类字段，用于在末张图片完成后派发对应文献的后处理消息。"""
        return KnowledgePostProcessPayload(**{f.name: getattr(self, f.name) for f in fields(KnowledgePostProcessPayload)})

    def to_dict(self) -> dict:
        """序列化为线上 JSON 字典，兼容 ``image_pipeline`` 别名并保留显式布尔覆盖项。"""
        data = KnowledgePostProcessPayload.to_dict(self)
        data.pop("image_pipeline_id", None)
        data.update(
            chunk_id=self.chunk_id, image_url=self.image_url, image_pipeline=self.image_pipeline_id,
            image_attrs_enabled=self.image_attrs_enabled,
            image_actions=self.image_actions.model_dump(mode="json", by_alias=True),
        )
        if self.image_vector_enabled is not None:
            data["image_vector_enabled"] = self.image_vector_enabled
        if self.source_locators:
            data["source_locators"] = locator_records(self.source_locators)
        return data


@dataclass(frozen=True, slots=True)
class QueuedTask:
    """待入队的通用异步任务信封。"""

    task_type: str
    queue: str
    payload: bytes
    max_retry: int = 3
    timeout_seconds: int = IMAGE_TASK_TIMEOUT


@dataclass(frozen=True, slots=True)
class TaskDelivery(QueuedTask):
    """一次任务领取的运行时投递记录；``retry_count`` 独立于文献重解析代次 ``attempt``。"""

    retry_count: int = 0
    ready_at: float = 0.0
    row_id: int = 0
    lease_id: UUID | None = None

    def retry_delay(self, next_retry: int) -> int:
        """计算退避延迟秒数（与 WeKnora Lite 对齐；协程取消原次数归还时立即可重新领取）。"""
        # 与 WeKnora Lite 一致。协程取消时以原次数立即归还任务。
        return min(5 * next_retry, 30) if next_retry > self.retry_count else 0


@dataclass(frozen=True, slots=True)
class ImageDelivery(TaskDelivery):
    """图片多模态消费者的专用投递类型（兼容旧版消费者类型标注）。"""


# ---------------------------------------------------------------------------
# 2. 任务队列协议契约
# ---------------------------------------------------------------------------
class WorkerQueue(Protocol):
    """通用 Worker 队列协议：支持普通/去重入队、按路由领取与终态/重试结算。"""

    async def enqueue(self, task: QueuedTask) -> None: ...
    async def enqueue_unique(self, task: QueuedTask, key: str, delay: int) -> None: ...
    async def claim_task(self, routes: Mapping[str, str]) -> TaskDelivery | None: ...
    async def settle_task(
        self, task: TaskDelivery, *, next_retry: int | None = None, failure: str = "",
    ) -> None: ...


class TaskQueue(Protocol):
    """入库生产端队列协议：负责任务入队及多模态图片批次计数器的初始化、释放与丢弃。"""

    async def enqueue(self, task: QueuedTask) -> None: ...
    async def seed(self, knowledge_id: str, batch: str, count: int) -> None: ...
    async def release(self, knowledge_id: str, batch: str, count: int) -> int | None: ...
    async def discard(self, knowledge_id: str, batch: str) -> None: ...


class ImageTaskQueue(TaskQueue, Protocol):
    """图片多模态消费端队列协议：在生产端协议基础上补充图片任务领取、结算与批次状态查询。"""

    async def claim_image(self) -> ImageDelivery | None: ...
    async def settle_image(
        self, task: ImageDelivery, *, next_retry: int | None = None, failure: str = "",
    ) -> None: ...
    async def image_pending(self, payload: ImageMultimodalPayload) -> int | None: ...
    async def release(
        self, knowledge_id: str, batch: str, count: int, *, image_index: int | None = None,
    ) -> int | None: ...


# ---------------------------------------------------------------------------
# 3. PostgreSQL 持久化队列与本地内存队列实现
# ---------------------------------------------------------------------------
class PostgresTaskQueue:
    """基于 PostgreSQL ``rag_tasks`` 与 ``rag_multimodal_pending`` 表的持久化分布式任务队列。

    通过短事务 ``FOR UPDATE SKIP LOCKED`` 颁发唯一 ``lease_id`` 租约；支持同库事务发件箱、
    去重延迟入队、文档同代次串行防重、无期限任务心跳续租以及图片批次完成后的原子后处理移交。
    """

    def __init__(self, database: Pool) -> None:
        self._database = database

    def uses_pool(self, database: Pool) -> bool:
        """判断当前队列是否与调用方仓储共用同一个 PostgreSQL 连接池（用于开启事务发件箱）。"""
        return self._database is database

    async def enqueue(self, task: QueuedTask) -> None:
        """立即向 ``rag_tasks`` 插入一条待执行任务。"""
        await self._database.execute("""
            INSERT INTO rag_tasks(queue, task_type, payload, max_retry, timeout_seconds)
            VALUES ($1, $2, $3, $4, $5)
        """, task.queue, task.task_type, task.payload.decode("utf-8"), task.max_retry, task.timeout_seconds)

    async def enqueue_unique(self, task: QueuedTask, key: str, delay: int) -> None:
        """按 ``dedup_key`` 幂等延迟入队（用于知识库画像刷新防抖）。"""
        await self._database.execute("""
            INSERT INTO rag_tasks(queue, task_type, payload, max_retry, timeout_seconds, dedup_key, available_at)
            VALUES ($1,$2,$3,$4,$5,$6,CURRENT_TIMESTAMP + $7 * interval '1 second')
            ON CONFLICT (dedup_key) DO NOTHING
        """, task.queue, task.task_type, task.payload.decode(), task.max_retry, task.timeout_seconds, key, delay)

    async def enqueue_in_transaction(self, conn: Connection, tasks: Sequence[QueuedTask]) -> None:
        """在外部已开启的数据库事务中批量写入发件箱任务，与业务状态变更原子同成同败。"""
        await conn.executemany("""
            INSERT INTO rag_tasks(queue, task_type, payload, max_retry, timeout_seconds) VALUES ($1,$2,$3,$4,$5)
        """, [(t.queue, t.task_type, t.payload.decode(), t.max_retry, t.timeout_seconds) for t in tasks])

    async def enqueue_after_images(self, task: QueuedTask, knowledge_id: str, batch: str) -> None:
        """以单条 CTE 原子消费归零的图片批次计数器并入队文献后处理任务，杜绝并发重复派发。"""
        # 同库原子移交。入队失败会回滚删除，重投或并发收尾只有一个能取到本批计数器。
        await self._database.execute("""
            WITH finished AS (
                DELETE FROM rag_multimodal_pending
                 WHERE knowledge_id=$1 AND counter_batch=$2 AND pending<=0 RETURNING 1
            )
            INSERT INTO rag_tasks(queue, task_type, payload, max_retry, timeout_seconds)
            SELECT $3, $4, $5::jsonb, $6, $7 FROM finished
        """, knowledge_id, batch, task.queue, task.task_type, task.payload.decode("utf-8"), task.max_retry, task.timeout_seconds)

    async def claim_task(self, routes: Mapping[str, str]) -> TaskDelivery | None:
        """按 ``{task_type: queue}`` 路由映射非阻塞领取一条到期任务并颁发租约。

        仅当回收失联 Worker 过期租约时额外累加 ``retry_count``；同时对 ``document:process``
        施加同文献同代次 FIFO 约束，防止重复投递导致并发写分块与索引。
        """
        # 只有回收失联 worker 的租约才额外消耗一次重试。正常重排时 settle_image 已清除租约。
        # 无执行期限的任务使用可续租的有限租期，进程崩溃后仍可回收。
        row = await self._database.fetchrow("""
            UPDATE rag_tasks AS t
               SET lease_id=$3,
                   retry_count=CASE WHEN t.lease_id IS NULL THEN t.retry_count ELSE t.retry_count+1 END,
                   available_at=CURRENT_TIMESTAMP + (
                       CASE WHEN t.timeout_seconds>0 THEN t.timeout_seconds ELSE $4::integer END
                       + $5::bigint
                   ) * interval '1 second'
             WHERE t.id=(
                 SELECT id FROM rag_tasks candidate
                  WHERE (task_type, queue) IN (SELECT * FROM unnest($1::text[], $2::text[]))
                    AND failure IS NULL AND available_at<=CURRENT_TIMESTAMP
                    -- 同一文档同一轮即便误投两条消息，也只允许最早一条写入分块和索引。
                    AND (task_type <> 'document:process' OR NOT EXISTS (
                        SELECT 1 FROM rag_tasks earlier
                         WHERE earlier.task_type='document:process' AND earlier.queue=candidate.queue
                           AND earlier.failure IS NULL AND earlier.id<candidate.id
                           AND earlier.payload->>'knowledge_id'=candidate.payload->>'knowledge_id'
                           AND COALESCE(earlier.payload->>'attempt','0')=COALESCE(candidate.payload->>'attempt','0')
                    ))
                  ORDER BY available_at, id LIMIT 1 FOR UPDATE SKIP LOCKED
             )
            RETURNING id AS row_id, lease_id, queue, task_type, payload::text AS payload,
                      max_retry, timeout_seconds, retry_count
        """, list(routes), list(routes.values()), uuid4(), IMAGE_TASK_TIMEOUT, IMAGE_LEASE_GRACE)
        if row is None:
            return None
        data = dict(row)
        data["payload"] = data["payload"].encode("utf-8")
        return TaskDelivery(**data)

    async def claim_image(self) -> ImageDelivery | None:
        """领取一条待处理的图片多模态任务。"""
        task = await self.claim_task({IMAGE_TASK_TYPE: IMAGE_QUEUE})
        return ImageDelivery(**asdict(task)) if task else None

    async def renew_image_lease(self, task: ImageDelivery) -> bool:
        """为无总超时上限的图片任务续租；返回 ``False`` 表示租约已易主或任务已结算。"""
        return bool(await self._database.fetchval("""
            UPDATE rag_tasks SET available_at=CURRENT_TIMESTAMP + $3 * interval '1 second'
             WHERE id=$1 AND lease_id=$2 RETURNING 1
        """, task.row_id, task.lease_id, IMAGE_TASK_TIMEOUT + IMAGE_LEASE_GRACE))

    async def settle_task(
        self, task: TaskDelivery, *, next_retry: int | None = None, failure: str = "",
    ) -> None:
        """按 ``(row_id, lease_id)`` 精确结算当前投递：延后重试、归档失败摘要或删除已完成行。"""
        # 旧领取者的确认不能删除已被其他协程重新领取的任务。
        if next_retry is not None:
            await self._database.execute("""
                UPDATE rag_tasks SET lease_id=NULL, retry_count=GREATEST(retry_count,$3),
                       available_at=CURRENT_TIMESTAMP + $4 * interval '1 second'
                 WHERE id=$1 AND lease_id=$2
            """, task.row_id, task.lease_id, next_retry, task.retry_delay(next_retry))
        elif failure:
            await self._database.execute("""
                UPDATE rag_tasks SET lease_id=NULL, failure=$3 WHERE id=$1 AND lease_id=$2
            """, task.row_id, task.lease_id, failure)
        else:
            await self._database.execute(
                "DELETE FROM rag_tasks WHERE id=$1 AND lease_id=$2", task.row_id, task.lease_id,
            )

    async def settle_image(
        self, task: ImageDelivery, *, next_retry: int | None = None, failure: str = "",
    ) -> None:
        """结算一条图片多模态投递。"""
        await self.settle_task(task, next_retry=next_retry, failure=failure)

    async def seed(self, knowledge_id: str, batch: str, count: int) -> None:
        """初始化或重置指定文献的图片批次待处理计数。"""
        await self.seed_on(self._database, knowledge_id, batch, count)

    @staticmethod
    async def seed_on(conn: Pool | Connection, knowledge_id: str, batch: str, count: int) -> None:
        """在指定连接或事务内写入/覆写图片批次屏障计数器，清空旧批次已完成序号集合。"""
        await conn.execute("""
            INSERT INTO rag_multimodal_pending(knowledge_id, counter_batch, pending, expires_at)
            VALUES ($1, $2, $3, CURRENT_TIMESTAMP + interval '24 hours')
            ON CONFLICT (knowledge_id) DO UPDATE
                SET counter_batch=EXCLUDED.counter_batch, pending=EXCLUDED.pending,
                    expires_at=EXCLUDED.expires_at, completed_images='{}'
        """, knowledge_id, batch, count)

    async def image_pending(self, payload: ImageMultimodalPayload) -> int | None:
        """查询当前图片所属批次的剩余计数；若批次已被覆盖或该图已结算则返回 ``None``。"""
        # PG 持久化队列允许积压超过 24 小时。过期时间只表示空闲，归属由批次和完成序号决定。
        row = await self._database.fetchrow("""
            SELECT CASE WHEN counter_batch=$2 AND (pending<=0 OR NOT $3=ANY(completed_images))
                        THEN pending END AS remaining
              FROM rag_multimodal_pending WHERE knowledge_id=$1
        """, payload.knowledge_id, payload.counter_batch, payload.image_index)
        if row is None:
            return None if payload.counter_batch else 1
        return row["remaining"]

    async def release(
        self, knowledge_id: str, batch: str, count: int, *, image_index: int | None = None,
    ) -> int | None:
        """原子扣减图片批次剩余计数并登记已完成 ``image_index``（幂等防重扣）。"""
        return await self._database.fetchval("""
            UPDATE rag_multimodal_pending SET pending=pending-$3,
                   expires_at=CURRENT_TIMESTAMP + interval '24 hours',
                   completed_images=CASE WHEN $4::bigint IS NULL THEN completed_images
                                         ELSE array_append(completed_images, $4::bigint) END
             WHERE knowledge_id=$1 AND counter_batch=$2
               AND ($4::bigint IS NULL OR NOT $4::bigint=ANY(completed_images)) RETURNING pending
        """, knowledge_id, batch, count, image_index)

    async def discard(self, knowledge_id: str, batch: str) -> None:
        """仅当批次匹配时删除图片待处理计数器行。"""
        await self._database.execute(
            "DELETE FROM rag_multimodal_pending WHERE knowledge_id=$1 AND counter_batch=$2", knowledge_id, batch,
        )


class LocalTaskQueue:
    """面向单事件循环与单元测试的轻量内存任务队列。

    实现与 ``PostgresTaskQueue`` 一致的队列路由、防抖去重、延迟重投及按文献与批次隔离的
    图片屏障计数器语义（旧批次无法干扰或误释放新批次槽位）。
    """

    def __init__(self) -> None:
        self.tasks: asyncio.Queue[QueuedTask] = asyncio.Queue()
        self.pending: dict[str, tuple[str, int]] = {}
        self._completed: dict[str, set[int]] = {}
        self.failed_images: list[tuple[ImageDelivery, str]] = []
        self.failed_tasks: list[tuple[TaskDelivery, str]] = []
        self._scheduled: dict[str, float] = {}

    async def enqueue(self, task: QueuedTask) -> None:
        """向内存队列尾部放入一条任务。"""
        self.tasks.put_nowait(task)

    async def enqueue_unique(self, task: QueuedTask, key: str, delay: int) -> None:
        """基于单调时钟执行防抖去重延迟入队。"""
        now = monotonic()
        self._scheduled = {k: t for k, t in self._scheduled.items() if t > now}
        if key not in self._scheduled:
            await self.enqueue(TaskDelivery(**asdict(task), ready_at=now + delay))
            self._scheduled[key] = now + delay

    async def claim_task(self, routes: Mapping[str, str]) -> TaskDelivery | None:
        """单趟扫描队列并领取首个匹配路由且已到期的任务，其余任务原序放回。"""
        # 同一事件循环内不让出执行权。跳过的任务按原顺序放回，保持 join 计数平衡。
        found = None
        now = monotonic()
        for i in range(self.tasks.qsize()):
            task = self.tasks.get_nowait()
            if (found is None and routes.get(task.task_type) == task.queue
                    and (not isinstance(task, TaskDelivery) or task.ready_at <= now)):
                found = task if isinstance(task, TaskDelivery) else TaskDelivery(**asdict(task))
                if i == 0:
                    break
            else:
                self.tasks.put_nowait(task)
                self.tasks.task_done()
        return found

    async def claim_image(self) -> ImageDelivery | None:
        """领取一条到期的图片多模态任务。"""
        task = await self.claim_task({IMAGE_TASK_TYPE: IMAGE_QUEUE})
        return ImageDelivery(**asdict(task)) if task else None

    async def settle_task(
        self, task: TaskDelivery, *, next_retry: int | None = None, failure: str = "",
    ) -> None:
        """按参数决定延迟重投、归档失败列表或直接确认完成，并维护 ``asyncio.Queue`` 计数平衡。"""
        if next_retry is not None:
            self.tasks.put_nowait(replace(task, retry_count=next_retry, ready_at=monotonic() + task.retry_delay(next_retry)))
        elif failure and isinstance(task, ImageDelivery):
            self.failed_images.append((task, failure))
        elif failure:
            self.failed_tasks.append((task, failure))
        self.tasks.task_done()

    async def settle_image(
        self, task: ImageDelivery, *, next_retry: int | None = None, failure: str = "",
    ) -> None:
        """结算一条图片多模态任务。"""
        await self.settle_task(task, next_retry=next_retry, failure=failure)

    async def seed(self, knowledge_id: str, batch: str, count: int) -> None:
        """初始化指定文献的图片批次计数与已完成序号集合。"""
        self.pending[knowledge_id] = (batch, count)
        self._completed[knowledge_id] = set()

    async def image_pending(self, payload: ImageMultimodalPayload) -> int | None:
        """检查图片所属批次的剩余计数；旧批次或重复序号返回 ``None``。"""
        current = self.pending.get(payload.knowledge_id)
        if current is None:
            # 只有不带批次的旧任务可以在没有计数器时直接收尾。
            return None if payload.counter_batch else 1
        if current[0] != payload.counter_batch:
            return None
        if current[1] > 0 and payload.image_index in self._completed[payload.knowledge_id]:
            return None
        return current[1]

    async def release(
        self, knowledge_id: str, batch: str, count: int, *, image_index: int | None = None,
    ) -> int | None:
        """扣减匹配批次的待处理计数并记录已完成图片序号。"""
        current = self.pending.get(knowledge_id)
        if current is None or current[0] != batch:
            return None
        if image_index is not None:
            if image_index in self._completed[knowledge_id]:
                return None
            self._completed[knowledge_id].add(image_index)
        remaining = current[1] - count
        self.pending[knowledge_id] = (batch, remaining)
        return remaining

    async def discard(self, knowledge_id: str, batch: str) -> None:
        """移除匹配批次的计数器状态。"""
        current = self.pending.get(knowledge_id)
        if current is not None and current[0] == batch:
            self.pending.pop(knowledge_id, None)
            self._completed.pop(knowledge_id, None)


# ---------------------------------------------------------------------------
# 4. 上游图片扇出、汇合屏障、后处理入队与生命周期清理工具
# ---------------------------------------------------------------------------
def build_image_multimodal_payloads(
    knowledge: Knowledge, kb: KnowledgeBase, images: Sequence[StoredImage],
    chunks: Sequence[ParsedChunk], metadata: Mapping[str, str],
    payload: DocumentProcessPayload = DocumentProcessPayload(), *, counter_batch: str = "",
) -> tuple[ImageMultimodalPayload, ...]:
    """为单篇文献的全部待处理图表生成逐图任务快照（纯函数，不操作队列）。

    自动解析文献级配置覆盖、计算每张图所属的唯一父正文分块 ``chunk_id``，
    并综合文档元数据与图片自身标记确定每张图的 ``image_source_type``。
    """
    context = _context(knowledge, payload)
    eff = resolve_process_config(kb, _process_overrides(knowledge))
    owners = _image_owners(chunks)
    sources = {}
    if raw := metadata.get("image_source_types"):
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, dict) and all(isinstance(v, str) for v in parsed.values()):
                sources = parsed
        except ValueError:
            logger.warning("Invalid image_source_types for %s", knowledge.id)

    snapshots = []
    for idx, image in enumerate(images):
        source = sources.get(image.original_ref) or image.image_source_type
        if not source or source == "document":
            source = metadata.get("image_source_type") or source
        snapshots.append(ImageMultimodalPayload(
            **context, chunk_id=owners.get(image.serving_url, ""), image_url=image.serving_url,
            counter_batch=counter_batch, image_index=idx, image_source_type=source, source_locators=image.source_locators,
            image_pipeline_id=eff.image_pipeline_id, image_pipeline_params=eff.image_pipeline_params,
            image_attrs_enabled=eff.image_attrs_enabled, image_actions=eff.image_actions,
            image_vector_enabled=eff.image_vector_enabled,
        ))
    return tuple(snapshots)


async def enqueue_image_multimodal_tasks(
    queue: TaskQueue, knowledge: Knowledge, kb: KnowledgeBase, images: Sequence[StoredImage],
    chunks: Sequence[ParsedChunk], metadata: Mapping[str, str],
    payload: DocumentProcessPayload = DocumentProcessPayload(),
) -> None:
    """为非事务队列执行图片批次初始化与逐图扇出；部分失败或取消时自动归还多余槽位。"""
    if not images:
        return
    batch = str(uuid4())
    snapshots = build_image_multimodal_payloads(knowledge, kb, images, chunks, metadata, payload, counter_batch=batch)
    sent = 0

    async def cleanup(*, cancelled: bool) -> None:
        # 覆盖释放名额和后处理发送重试，避免宿主关闭时无限等待队列。
        async with asyncio.timeout(IMAGE_FANOUT_CLEANUP_TIMEOUT):
            if cancelled and not sent:
                # 中断前没有发出任何图片，不能提前启动后处理。
                await _discard_counter(queue, knowledge.id, batch)
            else:
                await _release_unowned_slots(queue, knowledge, payload, batch, len(images), sent)

    try:
        await queue.seed(knowledge.id, batch, len(images))
        for data in snapshots:
            try:
                await queue.enqueue(QueuedTask(IMAGE_TASK_TYPE, IMAGE_QUEUE, _encode(data)))
            except Exception:
                logger.warning("Image task %s/%d could not be enqueued", knowledge.id, data.image_index, exc_info=True)
            else:
                sent += 1
    except asyncio.CancelledError:
        await wait_image_cleanup(asyncio.create_task(cleanup(cancelled=True)), cancelling=True)
        raise
    if sent != len(images):
        await wait_image_cleanup(asyncio.create_task(cleanup(cancelled=False)))


async def check_and_finalize_all_images(
    queue: ImageTaskQueue, payload: ImageMultimodalPayload, *, counted: bool = False,
) -> None:
    """在单张图片进入终态时扣减批次屏障计数，末张图片完成后触发文献后处理入队。

    最后一张图片先入队后处理再清理计数器；若后处理发送失败则保留归零计数器，
    以便队列重投该消息时携带 ``counted=True`` 安全重试移交。
    """
    kid, batch = payload.knowledge_id, payload.counter_batch
    if not counted:
        try:
            pending = await queue.release(kid, batch, 1, image_index=payload.image_index if batch else None)
        except Exception as exc:
            if isinstance(queue, PostgresTaskQueue):
                # 持久队列由消费者重试同一图片，不能绕过批次屏障提前生成摘要。
                raise
            # 与上游一致，计数器不可用时尽力推进后处理，消息仍携带原解析代次。
            logger.warning("Image counter unavailable for %s (%s), enqueueing post-process", kid, image_failure_summary(exc))
            await enqueue_post_process_payload(queue, payload.post_process_payload())
            return
        if pending is None and (batch or await queue.image_pending(payload) is None):
            return
        if pending is not None and pending > 0:
            return
    await enqueue_post_process_payload(queue, payload.post_process_payload(), batch=batch)
    if not batch:
        await _discard_counter(queue, kid, batch)


async def enqueue_knowledge_post_process_task(
    queue: TaskQueue, knowledge: Knowledge, payload: DocumentProcessPayload = DocumentProcessPayload(),
) -> None:
    """根据文献与上游文档消息上下文构建并投递 ``knowledge:post_process`` 任务。"""
    await enqueue_post_process_payload(queue, KnowledgePostProcessPayload(**_context(knowledge, payload)))


async def enqueue_post_process_payload(
    queue: TaskQueue, data: KnowledgePostProcessPayload, *, batch: str = "",
) -> None:
    """带 3 次线性退避重试地投递文献后处理消息（PostgreSQL 同库批次采用原子 CTE 移交）。"""
    task = QueuedTask("knowledge:post_process", "postprocess", _encode(data))
    for attempt in range(1, 4):
        try:
            if batch and isinstance(queue, PostgresTaskQueue):
                await queue.enqueue_after_images(task, data.knowledge_id, batch)
            else:
                await queue.enqueue(task)
                if batch:
                    await _discard_counter(queue, data.knowledge_id, batch)
            return
        except Exception as exc:
            if attempt == 3:
                raise RuntimeError(f"enqueue {task.task_type} after 3 attempts: {exc}") from exc
            await asyncio.sleep(0.5 * attempt)


def image_chunk_owner(url: str, chunks: Sequence[ParsedChunk]) -> str:
    """查找在正文分块中唯一引用指定图片地址的分块 UUID；无引用或跨重叠多块出现时返回空串。"""
    return _image_owners(chunks).get(url, "")


async def wait_image_cleanup(task: asyncio.Task[None], *, cancelling: bool = False, stop: bool = False) -> None:
    """屏蔽宿主重复取消信号，可靠等待清理任务或续租心跳协程退出。

    调用方本身已在处理 ``CancelledError`` 时，静默记录清理失败以便调用方原样重抛取消；
    否则保留等待期间捕获到的首次取消异常，确保不丢弃外部停机信号。
    """
    if stop:
        task.cancel()
    interrupted = None
    while not task.done():
        try:
            # wait 不会把宿主的二次取消传给子任务，也不会把心跳主动退出当作宿主取消。
            await asyncio.wait((task,))
        except asyncio.CancelledError as exc:
            if interrupted is None:
                interrupted = exc
    if not cancelling and interrupted is None:
        # 只有主动停止的心跳允许以取消结束，正常收尾失败仍须让生产者感知。
        if not (stop and task.cancelled()):
            task.result()
        return
    if not task.cancelled() and (error := task.exception()) is not None:
        logger.warning("Image task cleanup failed during cancellation (%s)", image_failure_summary(error))
    if not cancelling and interrupted is not None:
        raise interrupted


# ---------------------------------------------------------------------------
# 5. 内部辅助函数与校验适配器
# ---------------------------------------------------------------------------
_IMAGE_PAYLOAD = TypeAdapter(ImageMultimodalPayload)


async def _discard_counter(queue: TaskQueue, knowledge_id: str, batch: str) -> None:
    """限时清理图片批次计数器，清理失败仅记录脱敏告警，不影响已完成的后处理投递。"""
    try:
        async with asyncio.timeout(10):
            await queue.discard(knowledge_id, batch)
    except Exception as exc:
        logger.warning("Could not clear image counter for %s (%s)", knowledge_id, image_failure_summary(exc))


async def _release_unowned_slots(
    queue: TaskQueue, knowledge: Knowledge, payload: DocumentProcessPayload, batch: str, planned: int, sent: int,
) -> None:
    """当图片扇出中途失败时归还未成功入队的名额；若剩余计数归零则立即触发后处理。"""
    if sent == planned:
        return
    if not sent:
        await _discard_counter(queue, knowledge.id, batch)
        await enqueue_knowledge_post_process_task(queue, knowledge, payload)
        return

    pending = None
    try:
        async with asyncio.timeout(10):
            for attempt in range(1, 4):
                try:
                    pending = await queue.release(knowledge.id, batch, planned - sent)
                    break
                except Exception:
                    if attempt == 3:
                        raise
                    await asyncio.sleep(0.1 * attempt)
    except Exception:
        logger.exception("Could not release unused image slots for %s", knowledge.id)
        return
    if pending is not None and pending <= 0:
        # 后处理发送失败必须上抛。清理计数器失败不能触发已入队任务的重复发送。
        await enqueue_post_process_payload(queue, KnowledgePostProcessPayload(**_context(knowledge, payload)), batch=batch)


def _image_owners(chunks: Sequence[ParsedChunk]) -> dict[str, str]:
    """扫描所有有效正文分块中的完整 HTML/Markdown 图片标记，构建 ``url -> 唯一 chunk_id`` 映射。

    遵循上游语义：当同一图片因分块重叠窗口出现在多个不同正文块中时，不强行指定归属（置为空串）。
    """
    owners = {}
    for chunk in chunks:
        if not chunk.chunk_id:
            continue
        urls = {match["src"].strip() for match in HTML_IMAGE_SRC.finditer(chunk.content)}
        for target in scan_markdown_image_targets(chunk.content):
            parsed = split_markdown_image_target(chunk.content[target.target_start:target.target_end])
            if parsed:
                urls.add(parsed[0])
        for url in urls:
            if url and owners.setdefault(url, chunk.chunk_id) != chunk.chunk_id:
                owners[url] = ""
    return owners


def _context(knowledge: Knowledge, payload: DocumentProcessPayload) -> dict:
    """提取贯穿下游图片与后处理任务的公共文献上下文、默认语言及链路追踪标识。"""
    return dict(
        knowledge_id=knowledge.id, knowledge_base_id=knowledge.knowledge_base_id,
        language=payload.language.strip() or os.getenv("WEKNORA_LANGUAGE", "").strip() or "zh-CN",
        attempt=payload.attempt, lf_trace_id=payload.lf_trace_id, lf_parent_obs_id=payload.lf_parent_obs_id,
        lf_traceparent=payload.lf_traceparent, lf_session_id=payload.lf_session_id,
    )


def _encode(payload: KnowledgePostProcessPayload) -> bytes:
    """将任务载荷编码为无 NaN 的紧凑 UTF-8 JSON 字节串。"""
    return json.dumps(payload.to_dict(), ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
