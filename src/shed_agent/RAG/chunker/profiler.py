"""文献结构画像扫描与自适应分块策略链选择器。

在执行自动分块（``strategy="auto"``）前，本模块以单次线性扫描分析解析后 Markdown
文献的结构特征（忽略围栏代码块内的伪标题）：
- 统计各级 ATX 标题密度与主层级（``dominant_heading_level``）、编号章节、中英文章节标记、
  全大写短标题、视觉分隔线、换页符、表格、代码块占比及前 4 KiB 语种分布；
- 依据特征阈值有序构建策略回退链：优先尝试 Markdown 标题层级切分（``HEADING``），
  其次尝试启发式结构边界切分（``HEURISTIC``），最终始终以递归保护切分（``LEGACY``）兜底。
"""

from dataclasses import dataclass, field
from enum import StrEnum
from math import sqrt

from .fenced_code import MarkdownFence
from .language import LANG_CHINESE, LANG_ENGLISH, LANG_MIXED, detect_language, utf8_prefix
from .patterns import (
    ALL_CAPS_HEADING_PATTERN,
    CHINESE_CHAPTER_PATTERN,
    ENGLISH_CHAPTER_PATTERN,
    MARKDOWN_HEADING_PATTERN,
    NUMBERED_SECTION_PATTERN,
    PAGE_FOOTER_PATTERN,
    VISUAL_SEPARATOR_PATTERN,
)


# ---------------------------------------------------------------------------
# 分块策略层级枚举与文档结构画像模型
# ---------------------------------------------------------------------------


class StrategyTier(StrEnum):
    """自适应分块引擎的三级切分策略标识。"""

    HEADING = "heading"
    HEURISTIC = "heuristic"
    LEGACY = "legacy"


@dataclass(slots=True)
class DocProfile:
    """文献结构特征统计画像（字段命名与入库预览 JSON 契约严格对齐）。"""

    total_chars: int = 0
    total_lines: int = 0
    avg_line_len: float = 0.0
    std_line_len: float = 0.0

    md_heading_counts: dict[int, int] = field(default_factory=dict)
    md_heading_total: int = 0

    numbered_section_count: int = 0
    all_caps_short_line_count: int = 0
    blank_paragraph_breaks: int = 0
    form_feed_count: int = 0
    visual_sep_count: int = 0
    german_chapter_count: int = 0  # 保留字段以兼容既有持久化画像结构。
    english_chapter_count: int = 0
    chinese_chapter_count: int = 0
    repeated_footer_count: int = 0

    has_tables: bool = False
    has_code: bool = False
    code_ratio: float = 0.0
    detected_langs: list[str] | None = None

    def heading_density(self) -> float:
        """计算 Markdown ATX 标题行占总行数的比例。"""
        if self.total_lines == 0:
            return 0.0
        return self.md_heading_total / self.total_lines

    def dominant_heading_level(self) -> int:
        """选定主切分标题层级：优先取首个命中次数 >= 3 的最浅层级，否则退回出现过的最深层级。"""
        if self.md_heading_total == 0:
            return 0
        for level in range(1, 7):
            if self.md_heading_counts.get(level, 0) >= 3:
                return level
        for level in range(6, 0, -1):
            if self.md_heading_counts.get(level, 0) > 0:
                return level
        return 0

    def heuristic_marker_total(self) -> int:
        """汇总可用于启发式边界切分的全部非 ATX 结构化标记命中总数。"""
        return (
            self.numbered_section_count
            + self.english_chapter_count
            + self.chinese_chapter_count
            + self.all_caps_short_line_count
            + self.visual_sep_count
            + self.form_feed_count
        )


# ---------------------------------------------------------------------------
# 公开文档画像与策略选择入口
# ---------------------------------------------------------------------------


def profile_document(text: str) -> DocProfile:
    """逐行扫描文献正文提取结构信号与行长统计，并基于前 4096 UTF-8 字节推断语种提示。"""
    profile = DocProfile()
    if not text:
        return profile

    profile.total_chars = len(text)
    profile.form_feed_count = text.count("\f")
    lines = text.split("\n")
    profile.total_lines = len(lines)

    lengths: list[float] = []
    fence = MarkdownFence()
    code_chars = 0
    for line in lines:
        trimmed = line.strip(_TRIM_SPACE)
        code, delimiter = fence.consume(line)
        if code:
            profile.has_code = True
            if not delimiter:
                code_chars += len(line)
            continue

        lengths.append(float(len(line)))
        if _match_heading(line, profile.md_heading_counts):
            profile.md_heading_total += 1
            continue
        if NUMBERED_SECTION_PATTERN.search(line):
            profile.numbered_section_count += 1
        if ENGLISH_CHAPTER_PATTERN.search(line):
            profile.english_chapter_count += 1
        if CHINESE_CHAPTER_PATTERN.search(line):
            profile.chinese_chapter_count += 1
        if ALL_CAPS_HEADING_PATTERN.search(line):
            profile.all_caps_short_line_count += 1
        if VISUAL_SEPARATOR_PATTERN.search(line):
            profile.visual_sep_count += 1
        if PAGE_FOOTER_PATTERN.search(line):
            profile.repeated_footer_count += 1
        if trimmed.startswith("|") and trimmed.endswith("|"):
            profile.has_tables = True

    if lengths:
        total_length = 0.0
        for length in lengths:
            total_length += length
        profile.avg_line_len = total_length / len(lengths)
        variance = 0.0
        for length in lengths:
            deviation = length - profile.avg_line_len
            variance += deviation * deviation
        profile.std_line_len = sqrt(variance / len(lengths))

    profile.code_ratio = code_chars / profile.total_chars
    profile.blank_paragraph_breaks = text.count("\n\n\n")

    sample = utf8_prefix(text, 4096).decode("utf-8", errors="replace")
    language = detect_language(sample)
    profile.detected_langs = [LANG_ENGLISH, LANG_CHINESE] if language == LANG_MIXED else [language]
    return profile


def select_strategy(profile: DocProfile | None) -> list[StrategyTier]:
    """根据 ``DocProfile`` 特征阈值按优先级生成候选切分策略链，末尾始终以 ``LEGACY`` 兜底。"""
    if profile is None:
        return [StrategyTier.LEGACY]

    chain: list[StrategyTier] = []
    if profile.md_heading_total >= 3 and profile.heading_density() > 0.005 and profile.dominant_heading_level() > 0:
        chain.append(StrategyTier.HEADING)
    if (
        profile.heuristic_marker_total() >= 5
        or profile.form_feed_count > 0
        or profile.english_chapter_count + profile.chinese_chapter_count > 0
    ):
        chain.append(StrategyTier.HEURISTIC)
    chain.append(StrategyTier.LEGACY)
    return chain


# ---------------------------------------------------------------------------
# 内部空白字符表与标题匹配辅助函数
# ---------------------------------------------------------------------------

# 对齐 Unicode White_Space 空白集合。
_TRIM_SPACE = " \t\n\v\f\r\x85\xa0\u1680\u2000\u2001\u2002\u2003\u2004\u2005\u2006\u2007\u2008\u2009\u200a\u2028\u2029\u202f\u205f\u3000"


def _match_heading(line: str, counts: dict[int, int]) -> bool:
    """识别单行是否为 1~6 级 Markdown ATX 标题，若是则累加对应层级计数并返回 ``True``。"""
    match = MARKDOWN_HEADING_PATTERN.search(line)
    if match is None:
        return False
    level = len(match[1])
    if not 1 <= level <= 6:
        return False
    counts[level] = counts.get(level, 0) + 1
    return True
