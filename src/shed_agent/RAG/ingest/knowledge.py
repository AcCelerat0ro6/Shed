"""文献入库写入侧领域模型、任务快照与最小状态仓储模块。

在文献深度调研助手的读写分离架构中：
- 检索侧使用只读的 ``SearchKnowledge`` / ``ListedKnowledge``；
- 入库与转换侧使用本模块定义的可写 ``Knowledge`` 记录、任务载荷 ``DocumentProcessPayload``
  以及带原件一致性校验（防旧 Worker 覆盖新原件）的 ``KnowledgeRepository`` / ``PostgresKnowledgeRepository``。
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum
from pathlib import Path, PurePosixPath
from typing import TYPE_CHECKING, Protocol

from .knowledge_process_config import EffectiveProcessConfig, KnowledgeProcessOverrides, normalize_file_type

if TYPE_CHECKING:
    from asyncpg import Pool


class ParseStatus(StrEnum):
    """文献原件在入库解析生命周期中的状态枚举。"""

    PENDING = "pending"
    PROCESSING = "processing"
    FINALIZING = "finalizing"
    COMPLETED = "completed"
    FAILED = "failed"
    DELETING = "deleting"
    CANCELLED = "cancelled"


@dataclass(slots=True, kw_only=True)
class Knowledge:
    """入库写入侧的文献主记录模型。

    与检索侧只读的 ``SearchKnowledge`` / ``ListedKnowledge`` 解耦，支持解析状态更新
    及单篇处理覆盖配置（``process_overrides``）的 JSON 元数据读写。
    """

    id: str
    knowledge_base_id: str
    type: str = "file"
    title: str = ""
    description: str = ""
    source: str = ""
    channel: str = "web"
    parse_status: str = ParseStatus.PENDING
    enable_status: str = "enabled"
    embedding_model_id: str = ""
    file_path: str | Path = ""
    file_name: str = ""
    file_type: str = ""
    file_size: int = 0
    file_hash: str = ""
    storage_size: int = 0
    metadata: dict[str, object] | str | bytes | None = field(default=None, repr=False)
    custom_metadata: dict[str, object] | str | bytes | None = None
    created_at: datetime | None = None
    updated_at: datetime | None = None
    processed_at: datetime | None = None
    error_message: str = ""

    def process_overrides(self) -> KnowledgeProcessOverrides | None:
        """从 ``metadata`` 中读取并反序列化单篇文献处理覆盖配置。"""
        raw = self._metadata_map().get("process_overrides")
        return KnowledgeProcessOverrides.model_validate(raw) if raw is not None else None

    def set_process_overrides(self, overrides: KnowledgeProcessOverrides | None) -> None:
        """更新或清除 ``metadata["process_overrides"]``，不修改原字典引用。"""
        metadata = self._metadata_map().copy()
        if overrides is None:
            metadata.pop("process_overrides", None)
        else:
            metadata["process_overrides"] = overrides.model_dump(mode="json", by_alias=True, exclude_none=True)
        self.metadata = metadata

    def _metadata_map(self) -> dict[str, object]:
        """将 ``metadata`` 统一解码为字典对象（支持 ``dict``、JSON 字符串或字节串）。"""
        value = self.metadata
        if isinstance(value, (str, bytes)) and value:
            value = json.loads(value)
        if value is None or value == "" or value == b"":
            return {}
        if not isinstance(value, dict):
            raise ValueError("knowledge metadata must be a JSON object")
        return value


@dataclass(frozen=True, slots=True, kw_only=True)
class DocumentProcessPayload:
    """文献入库处理任务队列载荷快照。

    同一轮队列重试复用相同的 ``attempt`` 编号；仅在发起新一轮重新解析时分配新的 ``attempt``。
    """

    knowledge_id: str = ""
    knowledge_base_id: str = ""
    request_id: str = ""
    file_path: str | Path = ""
    file_name: str = ""
    file_type: str = ""
    url: str = field(default="", repr=False)
    file_url: str = field(default="", repr=False)
    passages: tuple[str, ...] = ()
    enable_multimodel: bool = False
    enable_question_generation: bool = False
    question_count: int = 0
    language: str = ""
    attempt: int = 0
    lf_trace_id: str = ""
    lf_parent_obs_id: str = ""
    lf_traceparent: str = ""
    lf_session_id: str = ""

    @classmethod
    def from_knowledge(
        cls, knowledge: Knowledge, eff: EffectiveProcessConfig, *, request_id: str = "",
        attempt: int = 1, language: str = "",
    ) -> DocumentProcessPayload:
        """基于文献记录与生效配置构建入队任务载荷（保留空任务反序列化时的零值默认语义）。"""
        q = eff.question_generation_config
        path = _normalize_file_path(knowledge.file_path)
        # 若文献已显式声明文件类型，则不得将内部暂存键名伪装成用户声明的文件名。
        name = knowledge.file_name or (Path(path).name if not knowledge.file_type else "")
        return cls(
            knowledge_id=knowledge.id, knowledge_base_id=knowledge.knowledge_base_id,
            request_id=request_id, attempt=attempt,
            file_path=path, file_name=name,
            file_type=normalize_file_type(knowledge.file_type or Path(name).suffix),
            file_url=knowledge.source if knowledge.type == "file_url" and not path else "",
            url=knowledge.source if knowledge.type == "url" and not path else "",
            enable_multimodel=eff.enable_multimodel, enable_question_generation=q.enabled,
            question_count=q.question_count if q.question_count > 0 else 3,
            language=language.strip() or os.getenv("WEKNORA_LANGUAGE", "").strip() or "zh-CN",
        )


class KnowledgeRepository(Protocol):
    """文献转换阶段所需的最小状态仓储协议。

    所有检查与写回方法均核对原件身份；返回 ``False`` 表示原件已被替换或任务已终止。
    """

    async def is_current(self, knowledge: Knowledge) -> bool: ...

    async def mark_failed_if_current(self, knowledge: Knowledge, message: str, now: datetime) -> bool: ...


class PostgresKnowledgeRepository:
    """基于 PostgreSQL ``knowledges`` 表的文献状态仓储实现。

    所有状态校验与失败写回均附带原件路径与内容哈希条件，防止过期异步 Worker 覆盖新上传文献。
    """

    def __init__(self, database: Pool) -> None:
        self._database = database

    async def get_knowledge_by_id(self, knowledge_id: str) -> Knowledge | None:
        """按主键加载未软删除的文献记录。"""
        row = await self._database.fetchrow("""
            SELECT id, knowledge_base_id, type, title, COALESCE(description, '') AS description,
                   source, channel, parse_status, enable_status, COALESCE(embedding_model_id, '') AS embedding_model_id,
                   COALESCE(file_path, '') AS file_path, COALESCE(file_name, '') AS file_name,
                   COALESCE(file_type, '') AS file_type, COALESCE(file_hash, '') AS file_hash,
                   COALESCE(file_size, 0) AS file_size, storage_size, metadata::text AS metadata,
                   custom_metadata::text AS custom_metadata, created_at, updated_at, processed_at,
                   COALESCE(error_message, '') AS error_message
              FROM knowledges WHERE id = $1 AND deleted_at IS NULL
        """, knowledge_id)
        return Knowledge(**row) if row is not None else None

    async def is_current(self, knowledge: Knowledge) -> bool:
        """校验数据库中该文献记录是否仍处于活跃态且指向同一原件路径与哈希。"""
        return bool(await self._database.fetchval(
            "SELECT 1 FROM knowledges WHERE " + _CURRENT_SOURCE,
            knowledge.id, knowledge.knowledge_base_id, _normalize_file_path(knowledge.file_path), knowledge.file_hash,
        ))

    async def mark_failed_if_current(self, knowledge: Knowledge, message: str, now: datetime) -> bool:
        """仅当数据库记录仍匹配当前原件且未进入终态时，原子地标记为 ``failed`` 并记录错误原因。"""
        return bool(await self._database.fetchval(
            "UPDATE knowledges SET parse_status = 'failed', error_message = $5, updated_at = $6 WHERE "
            + _CURRENT_SOURCE + " RETURNING 1",
            knowledge.id, knowledge.knowledge_base_id, _normalize_file_path(knowledge.file_path), knowledge.file_hash,
            message, now,
        ))


# 原子校验文献原件未被替换且未进入终止态的公共 WHERE 子句（参数 $1..$4 对应 id/kb_id/path/hash）。
_CURRENT_SOURCE = """
    id = $1 AND knowledge_base_id = $2 AND deleted_at IS NULL
    AND parse_status NOT IN ('deleting', 'cancelled', 'completed', 'finalizing')
    AND (
        COALESCE(replace(file_path, chr(92), '/'), '') IN ('', replace($3, chr(92), '/'))
        OR (
            -- 旧记录的相对键可能含 ./ 和重复斜杠。跳过空段和单点，保留 ..、协议和绝对路径的语义。
            file_path NOT LIKE '%://%' AND left(file_path, 1) NOT IN ('/', chr(92))
            AND array_to_string(array_remove(
                string_to_array(replace(file_path, chr(92), '/'), '/', ''), '.'
            ), '/') = $3
        )
    )
    AND COALESCE(file_hash, '') IN ('', $4)
"""


def _normalize_file_path(value: str | Path) -> str:
    """规范化文献原件路径表示。

    托管相对键与 ``storage.py`` 的 POSIX 写法对齐（折叠重复斜杠与单点、保留 ``..`` 供越界检查）；
    协议路径保留原协议前缀（统一斜杠方向）；宿主机绝对路径保留原平台语义。
    """
    raw = str(value)
    if "://" in raw:
        # 保留 local:// 等协议前缀，非受支持协议仍由文件服务统一拒绝。
        return raw.replace("\\", "/")
    path = Path(raw)
    if path.is_absolute():
        return str(path)
    # 折叠重复分隔符和当前目录单点，保留 '..' 以触发后续托管目录越界防护。
    relative = PurePosixPath(raw.replace("\\", "/")).as_posix()
    return "" if relative == "." else relative
