"""递归分块器的有界语义重叠窗口计算模块。

在相邻文献文本块之间构造上下文重叠时，直接按固定字符数回退容易把学术句子、公式或
表格从中间截断，导致检索召回片段语义残缺。本模块在严格满足 ``chunk_overlap`` 与
剩余窗口容量上限的前提下，按 **段落空行 > 单换行 > 中英文句末标点** 的优先级寻找
不落入保护区间的自然语义起点，并自动排除前块中合成的零宽表格表头。
"""

import re
from bisect import bisect_right
from operator import attrgetter

from .models import TRIM_SPACE, SplitUnit
from .units import protected_spans, units_text

# 向前多回看的最大分隔符宽度（对应双 CRLF：\r\n\r\n）。
_LOOKBEHIND = 4
_PARAGRAPH = re.compile(r"\r\n\r\n|\n\n")
_LINE = re.compile(r"\r\n|\n")
_SENTENCE = re.compile(r"[。？！]|[.?!] ")


def compute_overlap(
    current: list[SplitUnit],
    chunk_overlap: int,
    chunk_size: int,
    next_len: int,
) -> tuple[list[SplitUnit], int]:
    """从刚冲刷的文本块尾部提取符合预算与语义边界的重叠前缀供下一块复用。

    Args:
        current: 刚冲刷文本块包含的切分单元列表。
        chunk_overlap: 配置期望的最大重叠字符数。
        chunk_size: 单块目标容量上限。
        next_len: 即将写入下一块的首个待落盘单元长度。

    Returns:
        二元组 ``(重叠单元列表, 重叠总字符数)``；若无法找到合法的非空白语义重叠则返回 ``([], 0)``。
    """
    max_overlap = min(chunk_overlap, chunk_size - next_len)
    if max_overlap <= 0:
        return [], 0
    window = semantic_overlap_window(current, max_overlap + _LOOKBEHIND)
    if not window:
        return [], 0
    text = units_text(window)
    boundary = find_semantic_overlap_boundary(text, max(0, len(text) - max_overlap))
    if boundary is None:
        return [], 0
    overlap = trim_units_prefix(window, boundary)
    size = sum(len(unit.text) for unit in overlap)
    if size <= 0 or size > max_overlap or not units_text(overlap).strip(TRIM_SPACE):
        return [], 0
    return overlap, size


def semantic_overlap_window(current: list[SplitUnit], max_len: int) -> list[SplitUnit]:
    """从当前单元序列尾部反向截取不超过 ``max_len`` 的真实源码窗口。

    一旦遇到零宽度或跨度与文本长度不一致的合成表头单元即立刻停止回溯，
    防止将人为注入的虚拟表头带入重叠区造成重复拼接。
    """
    remaining = max_len
    window: list[SplitUnit] = []
    for unit in reversed(current):
        if remaining <= 0:
            break
        size = len(unit.text)
        if not size:
            continue
        if unit.start == unit.end or unit.end - unit.start != size:
            break
        if size <= remaining:
            window.append(unit)
            remaining -= size
        else:
            window.append(SplitUnit(unit.text[-remaining:], unit.end - remaining, unit.end))
            break
    window.reverse()
    return window


def find_semantic_overlap_boundary(text: str, min_end: int = 0) -> int | None:
    """在候选尾窗文本中查找最高优先级且满足最小起点约束的自然语义边界。

    优先级依次为段落分隔、单行换行、中英文句末标点；落在保护区间内部或仅剩尾部空白的
    分隔符均会被跳过。返回首个合格分隔符的结束偏移（Unicode 码点）。
    """
    if not text or min_end > len(text):
        return None
    protected = protected_spans(text)
    meaningful_end = len(text.rstrip(TRIM_SPACE))
    paragraph_runes: set[int] = set()
    for pattern in (_PARAGRAPH, _LINE, _SENTENCE):
        for match in pattern.finditer(text):
            start, end = match.span()
            if pattern is _PARAGRAPH:
                # 即使某个段落空行因位置不满足条件被跳过，其包含的换行符仍归属段落而非单行分隔。
                paragraph_runes.update(range(start, end))
            elif pattern is _LINE and (start in paragraph_runes or end - 1 in paragraph_runes):
                continue
            if end < min_end or end >= meaningful_end:
                continue
            i = bisect_right(protected, start, key=attrgetter("start")) - 1
            if i >= 0 and start < protected[i].end:
                continue
            return end
    return None


def trim_units_prefix(units: list[SplitUnit], prefix_len: int) -> list[SplitUnit]:
    """裁掉单元列表开头指定长度的字符前缀，并同步修正被截断单元的源码起始偏移。"""
    if prefix_len <= 0:
        return units.copy()
    out: list[SplitUnit] = []
    for unit in units:
        if prefix_len >= len(unit.text):
            prefix_len -= len(unit.text)
            continue
        if prefix_len > 0:
            unit = SplitUnit(unit.text[prefix_len:], unit.start + prefix_len, unit.end)
            prefix_len = 0
        out.append(unit)
    return out
