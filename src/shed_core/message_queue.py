"""运行期动态干预消息队列：管理 Steering 转向消息与 Follow-up 追问消息。"""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal

from shed_llm import MessageContent


class MessageType(str, Enum):
    """排队干预消息类型。"""

    STEERING = "steering"  # 内层循环即时转向（在安全检查点注入）
    FOLLOWUP = "followup"  # 外层循环排队追问（当前任务完成后执行）


@dataclass
class QueuedMessage:
    """队列中的一条干预消息（支持附带该消息所属的上下文元数据，如阅读器作用域快照）。"""

    content: MessageContent
    type: MessageType
    created_at: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)


class MessageQueue:
    """管理运行期动态干预消息的队列。"""

    def __init__(
        self,
        steering_mode: Literal["one-at-a-time", "all"] = "one-at-a-time",
        followup_mode: Literal["one-at-a-time", "all"] = "one-at-a-time",
    ) -> None:
        self.queue: list[QueuedMessage] = []
        self.steering_mode = steering_mode
        self.followup_mode = followup_mode

    def add_steering(self, message: MessageContent, *, metadata: dict[str, Any] | None = None) -> None:
        """追加一条 Steering 转向消息（可选附带出队时生效的元数据）。"""
        safe_content = copy.deepcopy(message) if isinstance(message, list) else message
        safe_meta = dict(metadata) if metadata else {}
        self.queue.append(QueuedMessage(content=safe_content, type=MessageType.STEERING, metadata=safe_meta))

    def add_followup(self, message: MessageContent, *, metadata: dict[str, Any] | None = None) -> None:
        """追加一条 Follow-up 追问消息（可选附带出队时生效的元数据）。"""
        safe_content = copy.deepcopy(message) if isinstance(message, list) else message
        safe_meta = dict(metadata) if metadata else {}
        self.queue.append(QueuedMessage(content=safe_content, type=MessageType.FOLLOWUP, metadata=safe_meta))

    @staticmethod
    def _select_scope_compatible_batch(items: list[QueuedMessage]) -> list[QueuedMessage]:
        """在 `mode="all"` 下按阅读器作用域边界切分连续可合批前缀，防止后续不同作用域覆盖前序消息的默认检索库。"""
        if len(items) <= 1:
            return list(items)
        first = items[0]
        batch_has_ctx = bool(first.metadata.get("has_reader_context"))
        batch_ctx = first.metadata.get("reader_context") if batch_has_ctx else None
        batch = [first]
        for msg in items[1:]:
            msg_has_ctx = bool(msg.metadata.get("has_reader_context"))
            if not msg_has_ctx:
                # 未显式指定新作用域，自然沿用当前批次已激活作用域
                batch.append(msg)
                continue
            if batch_has_ctx and msg.metadata.get("reader_context") == batch_ctx:
                # 显式指定了与当前批次完全相同的作用域，可安全合批
                batch.append(msg)
                continue
            # 遇到切换不同作用域的消息，在此截断，留待下一轮迭代激活新作用域后执行
            break
        return batch

    def _pop_batch(self, batch: list[QueuedMessage]) -> list[QueuedMessage]:
        popped_ids = {id(m) for m in batch}
        self.queue = [m for m in self.queue if id(m) not in popped_ids]
        return batch

    def get_steering_messages(self) -> list[QueuedMessage]:
        """获取并弹出待消费的 steering 消息（`all` 模式下遇到不同阅读器作用域时自动分批隔离）。"""
        steering = [m for m in self.queue if m.type == MessageType.STEERING]
        if not steering:
            return []

        if self.steering_mode == "one-at-a-time":
            return self._pop_batch([steering[0]])

        batch = self._select_scope_compatible_batch(steering)
        return self._pop_batch(batch)

    def get_followup_messages(self) -> list[QueuedMessage]:
        """获取并弹出待消费的 followup 消息（`all` 模式下遇到不同阅读器作用域时自动分批隔离）。"""
        followup = [m for m in self.queue if m.type == MessageType.FOLLOWUP]
        if not followup:
            return []

        if self.followup_mode == "one-at-a-time":
            return self._pop_batch([followup[0]])

        batch = self._select_scope_compatible_batch(followup)
        return self._pop_batch(batch)

    def has_steering(self) -> bool:
        """检查是否存在未决的 steering 消息。"""
        return any(m.type == MessageType.STEERING for m in self.queue)

    def has_followup(self) -> bool:
        """检查是否存在未决的 followup 消息。"""
        return any(m.type == MessageType.FOLLOWUP for m in self.queue)

    def peek(self) -> QueuedMessage | None:
        """查看队首消息但不弹出。"""
        return self.queue[0] if self.queue else None

    def clear(self) -> list[QueuedMessage]:
        """清空队列并返回被清除的消息列表。"""
        cleared = list(self.queue)
        self.queue.clear()
        return cleared

    def get_status(self) -> str:
        """获取当前队列的可读状态。"""
        if not self.queue:
            return "Queue empty"
        steering_count = sum(1 for m in self.queue if m.type == MessageType.STEERING)
        followup_count = sum(1 for m in self.queue if m.type == MessageType.FOLLOWUP)
        parts = []
        if steering_count:
            parts.append(f"{steering_count} steering")
        if followup_count:
            parts.append(f"{followup_count} follow-up")
        return f"Queued: {', '.join(parts)}"

    def __len__(self) -> int:
        return len(self.queue)

    def __bool__(self) -> bool:
        return len(self.queue) > 0
