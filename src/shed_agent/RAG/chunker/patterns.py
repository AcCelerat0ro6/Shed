"""文献结构标记正则库、边界信号优先级与语种分隔符配置。

集中维护文档画像（``profiler``）、Tier 1 标题切分（``heading_splitter``）、
Tier 2 启发式边界切分（``heuristic_splitter``）以及 Tier 3 分隔符归一化所共用的
学术版面模式定义，包括：
- Markdown ATX 标题（H1~H6）
- 编号小节（如 ``1.2.3``、``II.``）、中英文章节词（``Chapter 1`` / ``第一章``）
- 全大写学术小节标题（如 ``ABSTRACT``、``RELATED WORK``、``REFERENCES``）
- 换页符、连续空行块、视觉分隔线与页码页脚
"""

import re

from .language import LANG_CHINESE, LANG_ENGLISH

# Tier 2 启发式结构边界信号优先级（数值越大表示结构分割意图越强）。
PRIO_FORM_FEED = 100
PRIO_NUMBERED_HEAD = 90
PRIO_CHAPTER_MARKER = 85
PRIO_ALL_CAPS_HEADING = 70
PRIO_VISUAL_SEP = 60
PRIO_PAGE_FOOTER = 50
PRIO_BLANK_BLOCK = 40


def chapter_patterns_for_langs(langs: list[str]) -> list[re.Pattern[str]]:
    """根据目标语种列表返回对应的中/英文章节标题正则集合。

    当 ``langs`` 为空或均不在已知映射内时，回退返回全语种章节正则列表。
    """
    selected = [_CHAPTER_PATTERNS[lang] for lang in langs if lang in _CHAPTER_PATTERNS]
    return selected or list(_CHAPTER_PATTERNS.values())


def sentence_separators(lang: str) -> list[str]:
    """根据文献语种返回按语义粒度排列的句末与换行分隔符列表。"""
    if lang == LANG_CHINESE:
        return ["。", "！", "？", "；", "\n"]
    if lang == LANG_ENGLISH:
        return [". ", "! ", "? ", "; ", "\n"]
    return ["。", "！", "？", "；", ". ", "! ", "? ", "; ", "\n"]


# 对齐 Go regexp 的 \s 定义，排除垂直制表符与非 ASCII 空白字符。
_SPACE = r"\t\n\f\r "

# 捕获标题级别（# 序列）与正文标题；通过负向后行断言仅在连续空白/闭合 # 起始处尝试匹配，
# 避免长行场景下发生平方级正则回溯。
MARKDOWN_HEADING_PATTERN = re.compile(
    rf"(?m)^(#{{1,6}})[{_SPACE}]+(.+?)(?:(?<![ \t])[ \t]+#+)?"
    rf"(?:(?<![{_SPACE}])[{_SPACE}]+)?$"
)
NUMBERED_SECTION_PATTERN = re.compile(
    rf"(?m)^[ \t]*(?:[0-9]+(?:\.[0-9]+){{1,3}}\.?|(?:[0-9]+|[IVX]{{1,5}})\.)[ \t]+[^{_SPACE}].{{0,200}}$"
)
FORM_FEED_PATTERN = re.compile(r"\f")
EXCESSIVE_BLANKS_PATTERN = re.compile(r"\n{3,}")
ALL_CAPS_HEADING_PATTERN = re.compile(rf"(?m)^[ \t]*([A-Z][A-Z \-]{{3,80}}):?[{_SPACE}]*$")
VISUAL_SEPARATOR_PATTERN = re.compile(r"(?m)^[ \t]*(?:-{3,}|={3,}|\*{3,}|_{3,})[ \t]*$")
PAGE_FOOTER_PATTERN = re.compile(
    rf"^[ \t]*(?:Page|页码?)[{_SPACE}]+[0-9]+(?:[{_SPACE}]*(?:of|/)[{_SPACE}]*[0-9]+)?[ \t]*$",
    re.MULTILINE | re.IGNORECASE | re.ASCII,
)
ENGLISH_CHAPTER_PATTERN = re.compile(
    rf"(?m)^[ \t]*(?:Chapter|Section|Part)[{_SPACE}]+(?:[0-9]+|[IVX]{{1,5}})[.: ].{{0,200}}$"
)
CHINESE_CHAPTER_PATTERN = re.compile(
    r"(?m)^[ \t]*第[ \t]*[一二三四五六七八九十百千零〇0-9]+[ \t]*(?:章|节|節|部分|篇)[ \t]?.{0,200}$"
)

_CHAPTER_PATTERNS = {
    LANG_ENGLISH: ENGLISH_CHAPTER_PATTERN,
    LANG_CHINESE: CHINESE_CHAPTER_PATTERN,
}
