"""Markdown ATX 标题层级栈与面包屑生成器。

在学术文献分块（Tier 1）扫描文档章节时，论文标题经常存在跳级（如 ``#`` 直接跳至 ``###``）
或包含字面尾随 ``#`` 号的情形。本模块维护固定 6 层（H1~H6）的活跃标题槽位，
在进入新标题时自动清空所有更深层级槽位，并输出供 ``Chunk.context_header`` 使用的
多行或单行章节面包屑路径。
"""

from .models import TRIM_SPACE
from .patterns import MARKDOWN_HEADING_PATTERN


class HeadingHierarchy:
    """维护当前扫描位置对应的 1~6 级 Markdown ATX 活跃标题路径。"""

    def __init__(self) -> None:
        self.reset()

    def observe(self, line: str) -> tuple[int, str]:
        """解析单行文本，若为合法 ATX 标题（H1~H6）则更新标题栈状态。

        同级或更浅层级标题出现时会自动清除其下全部子标题，并重新计算当前有效最大深度。

        Args:
            line: 待检测的原始行文本。

        Returns:
            二元组 ``(标题级别 1..6, 清理首尾空白后的标题文本)``；非标题行返回 ``(0, "")``。
        """
        match = MARKDOWN_HEADING_PATTERN.search(line)
        if match is None or not 1 <= len(match[1]) <= 6:
            return 0, ""
        level = len(match[1])
        heading = match[2].strip(TRIM_SPACE)
        self._stack[level - 1] = heading
        for i in range(level, 6):
            self._stack[i] = ""
        if level > self._depth:
            self._depth = level
        else:
            self._depth = max((i for i, title in enumerate(self._stack, 1) if title), default=0)
        return level, heading

    def breadcrumb_with_hashes(self) -> str:
        """以多行 Markdown 标题形式输出当前完整祖先路径（如 ``# 1 Intro\\n## 1.1 Motivation``）。"""
        return "\n".join(
            "#" * level + " " + title for level, title in enumerate(self._stack[: self._depth], 1) if title
        )

    def breadcrumb(self) -> str:
        """以 ``" > "`` 连接的单行可读格式输出当前活跃标题路径。"""
        return " > ".join(title for title in self._stack[: self._depth] if title)

    def depth(self) -> int:
        """返回当前活跃标题栈的最深非空层级（0~6）。"""
        return self._depth

    def copy(self) -> "HeadingHierarchy":
        """返回当前标题栈状态的独立值拷贝，用于章节内子块回放而不污染主扫描栈。"""
        snapshot = HeadingHierarchy()
        snapshot._stack = self._stack.copy()
        snapshot._depth = self._depth
        return snapshot

    def reset(self) -> None:
        """清空全部 6 级标题槽位并将深度重置为 0。"""
        self._stack = [""] * 6
        self._depth = 0
