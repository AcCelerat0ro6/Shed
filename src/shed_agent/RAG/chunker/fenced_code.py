"""Markdown 顶层围栏代码块状态机。

在文献结构扫描（文档画像与 Tier 1 标题切分）过程中，论文常包含附带 ``#`` 注释的
Python/Shell/R 示例代码或伪代码围栏。本模块实现轻量级 CommonMark 顶层围栏状态机，
用于逐行判定当前行是否处于围栏代码块内部，防止代码注释被误识别为 Markdown 章节标题。
"""


class MarkdownFence:
    """逐行追踪顶层反引号（```` ``` ````）与波浪号（``~~~``）代码围栏的开闭状态。"""

    __slots__ = ("marker", "length")

    def __init__(self) -> None:
        self.marker = ""
        self.length = 0

    def consume(self, line: str) -> tuple[bool, bool]:
        """消费单行文本并推进围栏状态机。

        遵循 CommonMark 规则：围栏前最多允许 3 个前导空格、标记字符至少连续 3 个、
        反引号开启行之后的信息字符串不得包含反引号、闭合行须使用同种字符且长度不小于开启行
        且仅含尾随空白。对于文件末尾未闭合的围栏，后续行一律视为仍处于围栏内部。

        Args:
            line: 按 ``\\n`` 拆分得到的单行文本（可能带尾随 ``\\r``）。

        Returns:
            二元组 ``(是否处于围栏代码块内, 当前行是否为围栏开启/闭合分隔行)``。
        """
        inside = self.length > 0
        line = line.removesuffix("\r")
        content = line.lstrip(" ")
        if len(line) - len(content) > 3 or not content:
            return inside, False

        marker = content[0]
        if marker not in ("`", "~"):
            return inside, False
        rest = content.lstrip(marker)
        length = len(content) - len(rest)
        if length < 3:
            return inside, False

        if inside:
            if marker == self.marker and length >= self.length and not rest.strip(" \t"):
                self.marker = ""
                self.length = 0
                return True, True
            return True, False

        if marker == "`" and "`" in rest:
            return False, False
        self.marker, self.length = marker, length
        return True, True
