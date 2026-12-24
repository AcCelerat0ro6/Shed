"""源码定位块线协议序列化模块。

将内存中的 ``SourceBlock`` 或 ``PreparedPDFDocument`` 打包为紧凑的 ``WireSourceBlock``
（字符起止偏移 + 去除空字段且禁止 NaN 的 UTF-8 兼容 JSON），供跨进程传递、入库持久化或
向前端阅读工作台下发原文高亮元数据使用。
"""

import json
from collections.abc import Sequence
from dataclasses import dataclass, fields

from .models import PreparedPDFDocument, SourceBlock


@dataclass(frozen=True, slots=True)
class WireSourceBlock:
    """可序列化传输的单条源码定位块记录（半开码点区间与紧凑定位器 JSON）。"""

    start: int
    end: int
    locator_json: str


def source_blocks_to_wire(blocks: Sequence[SourceBlock] | PreparedPDFDocument) -> list[WireSourceBlock]:
    """将 ``PreparedPDFDocument`` 的引文定位区间或显式 ``SourceBlock`` 序列编码为线协议列表。

    自动过滤越界偏移（须满足 ``0 <= start < end < 2**32``）、缺失类型或含非法浮点数的异常条目。
    """
    ranges = blocks.locator_blocks if isinstance(blocks, PreparedPDFDocument) else blocks
    out = []
    for block in ranges:
        try:
            start, end = int(block.start), int(block.end)
            locator = block.locator
            if not 0 <= start < end < 2**32 or not locator.type:
                continue
            payload = {
                field.name: value for field in fields(locator)
                if (value := getattr(locator, field.name))
            }
            out.append(WireSourceBlock(start, end, json.dumps(payload, ensure_ascii=False, allow_nan=False)))
        except (AttributeError, OverflowError, TypeError, ValueError):
            continue
    return out
