"""长表格跨块续接的表头状态追踪模块。

学术文献常包含跨越多页的实验结果对比表、消融实验表或文献综述汇总表。当长表格在 Tier 3
单元归并阶段被切分到多个文本块时，后续文本块若缺失表头将丧失列名语义，显著降低检索与阅读精度。
本模块提供基于钩子（``HeaderTrackerHook``）的状态机 ``HeaderTracker``，在归并流中追踪
活跃表格表头、识别空表头占位行（如转换器生成的 ``||``）、检测相邻不同表格的段落分隔与列数变化，
并在续块前执行重复与列数校验，安全合成零宽度表头前缀。
"""

import re
from dataclasses import dataclass

from .models import TRIM_SPACE
from .patterns import _SPACE

# 默认 Markdown 表格表头钩子优先级。
_TABLE_PRIORITY = 15
# 匹配包含至少两根竖线的标准 Markdown 表格数据行。
_TABLE_ROW = re.compile(rf"(?m)^[{_SPACE}]*+(?:\|[^|\n]*+)+\|[{_SPACE}]*$")


@dataclass(frozen=True, slots=True)
class HeaderTrackerHook:
    """表头追踪钩子定义，描述某类跨块结构头的起始正则、结束正则与合成排序优先级。"""

    start_pattern: re.Pattern[str]
    end_pattern: re.Pattern[str]
    priority: int


# 默认启用的结构表头追踪钩子集合（当前内置 Markdown 表格表头+分隔线钩子）。
DEFAULT_HEADER_HOOKS = (
    HeaderTrackerHook(
        re.compile(
            rf"(?si)^[{_SPACE}]*+(?:\|[^|\n]*)+[\r\n]++[{_SPACE}]*+"
            rf"(?:\|[{_SPACE}]*:?-{{3,}}:?[{_SPACE}]*)+\|?[\r\n]+\Z"
        ),
        re.compile(rf"(?si)^[{_SPACE}]*\Z|^[{_SPACE}]*[^|{_SPACE}].*\Z"),
        _TABLE_PRIORITY,
    ),
)


class HeaderTracker:
    """跨切分单元维护活跃表头上下文的状态机。

    按钩子优先级独立维护表头生命周期，妥善处理两类学术转换常见边界情形：
    - 延迟表格结束（``pending_table_break``）：前表末行自带段落空行分隔下一个紧邻表格；
    - 匿名空表头补全（``pending_extend``）：部分 PDF 转 Markdown 工具生成空表头 ``||``，
      将真实列名放在分隔线后的首行数据中。
    """

    def __init__(self, hooks: tuple[HeaderTrackerHook, ...] = DEFAULT_HEADER_HOOKS) -> None:
        self.hooks = hooks
        self.active_headers: dict[int, str] = {}
        self.ended_headers: set[int] = set()
        self.pending_extend: set[int] = set()
        self.pending_table_break = False
        self.header_ended_this_unit = False

    def update(self, split: str) -> None:
        """消费下一个待归并切分单元，更新活跃表头集合与表格结束标记。

        Args:
            split: 当前处理的 ``SplitUnit.text``。
        """
        self.header_ended_this_unit = False
        if self.pending_table_break:
            self.pending_table_break = False
            if _TABLE_PRIORITY in self.active_headers:
                self.header_ended_this_unit = first_table_row_column_count(split) > 0
                self._clear_table_header()

        for hook in self.hooks:
            p = hook.priority
            if p in self.active_headers and hook.end_pattern.search(split):
                self.ended_headers.add(p)
                del self.active_headers[p]
                self.pending_extend.discard(p)

        # 两张相邻表格之间的空行可能附着在前一张表的最后一行数据末尾，需延迟至下一单元判定。
        if _TABLE_PRIORITY in self.active_headers and _TABLE_PRIORITY not in self.pending_extend:
            if split_ends_with_paragraph_break(split):
                self.pending_table_break = True
            elif header_column_mismatch(self.active_headers[_TABLE_PRIORITY], split):
                self._clear_table_header()
                self.header_ended_this_unit = True

        # 部分文档转换器输出空表头行 "||"，实际列名出现在下一行数据中，此处动态回填真实表头。
        for p in self.pending_extend:
            if p in self.active_headers and _TABLE_ROW.search(split):
                self.active_headers[p] = split + extract_separator_line(self.active_headers[p])
        self.pending_extend.clear()

        for hook in self.hooks:
            p = hook.priority
            if p in self.active_headers or p in self.ended_headers:
                continue
            match = hook.start_pattern.search(split)
            if match and match[0]:
                self.active_headers[p] = match[0]
                if is_empty_table_header_row(match[0]):
                    self.pending_extend.add(p)

        if not self.active_headers:
            self.ended_headers.clear()

    def get_headers(self) -> str:
        """按钩子优先级从高到低拼接当前所有活跃表头，用于新块头部注入。"""
        return "\n".join(self.active_headers[p] for p in sorted(self.active_headers, reverse=True))

    def _clear_table_header(self) -> None:
        """清空当前活跃的表格表头并登记至本轮已结束集合。"""
        self.ended_headers.add(_TABLE_PRIORITY)
        self.active_headers.pop(_TABLE_PRIORITY, None)
        self.pending_extend.discard(_TABLE_PRIORITY)


def header_already_present(headers: str, overlap_text: str, unit_text: str) -> bool:
    """判断待注入的表头（或其核心列名行）是否已存在于重叠区或即将写入的新单元中。"""
    if headers in overlap_text or headers in unit_text:
        return True
    row = header_column_row(headers)
    return bool(row) and (row in overlap_text or row in unit_text)


def header_column_mismatch(headers: str, next_unit: str) -> bool:
    """判断活跃表头与下一表格数据行的列数是否不一致（用于识别相邻不同表格的切换）。"""
    header_cols = header_table_column_count(headers)
    row_cols = first_table_row_column_count(next_unit)
    return header_cols > 0 and row_cols > 0 and header_cols != row_cols


def header_column_row(header: str) -> str:
    """从多行表头中提取首个非分隔线、非全空单元格的列名文本行。"""
    for line in header.split("\n"):
        line = line.strip(TRIM_SPACE)
        if line and "---" not in line and line.strip("| \t"):
            return line
    return ""


def header_table_column_count(header: str) -> int:
    """统计活跃表头中首个有效列名行的列数。"""
    for line in header.split("\n"):
        line = line.strip(TRIM_SPACE)
        if line and "---" not in line and (count := table_row_column_count(line)) > 0:
            return count
    return 0


def first_table_row_column_count(text: str) -> int:
    """提取文本中首个 Markdown 表格行的列数，未命中表格行时返回 0。"""
    for line in text.split("\n"):
        line = line.strip(TRIM_SPACE)
        if line and _TABLE_ROW.search(line):
            return table_row_column_count(line)
    return 0


def table_row_column_count(line: str) -> int:
    """计算单行 Markdown 表格的逻辑列数（正确处理反斜杠转义竖线与外侧边框竖线）。"""
    line = line.strip(TRIM_SPACE)
    if not line.startswith("|"):
        return 0
    parts = split_table_cells(line)
    if parts and not parts[0].strip(TRIM_SPACE):
        parts = parts[1:]
    if parts and not parts[-1].strip(TRIM_SPACE):
        parts.pop()
    return len(parts)


def split_table_cells(line: str) -> list[str]:
    """按未转义的竖线 ``|`` 拆分单行表格单元格，跳过 ``\\|`` 转义序列。"""
    parts: list[str] = []
    start = backslashes = 0
    for i, char in enumerate(line):
        if char == "\\":
            backslashes += 1
            continue
        if char == "|" and backslashes % 2 == 0:
            parts.append(line[start:i])
            start = i + 1
        backslashes = 0
    parts.append(line[start:])
    return parts


def is_empty_table_header_row(header: str) -> bool:
    """判断表头首行是否仅由竖线与空白构成（即空表头占位行）。"""
    row, newline, _ = header.partition("\n")
    return bool(newline) and not row.strip(TRIM_SPACE).strip("| \t")


def extract_separator_line(header: str) -> str:
    """从表头文本中提取包含 ``---`` 的 Markdown 表格对齐分隔线并保留结尾换行。"""
    return next((line + "\n" for line in header.split("\n") if "---" in line), "")


def split_ends_with_paragraph_break(split: str) -> bool:
    """判断切分单元末尾是否以连续空行（段落分隔）结束。"""
    return split.rstrip(" \t\r").endswith(("\n\n", "\r\n\r\n"))
