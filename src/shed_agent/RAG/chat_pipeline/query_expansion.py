"""零 LLM 开销的本地关键词查询扩展模块。

当首轮混合召回结果偏少时，本模块基于启发式文本分析从改写查询中派生最多 5 个
互异的关键词检索变体（不消耗额外模型 Token）：
1. 去除中英文停用词后的实词组合；
2. 引号/书名号包裹的精确学术短语或论文名称；
3. 按标点与空白切分后的有效子句；
4. 剥离常见中文疑问前缀后的核心陈述句。
"""

from collections.abc import Iterator
import re
import unicodedata

from ..retrieval.rerank_passage import _HAN, chinese_search_words


# ---------------------------------------------------------------------------
# 公开查询扩展入口
# ---------------------------------------------------------------------------


def expand_queries(original_query: str, rewrite_query: str) -> list[str]:
    """基于改写后的查询文本生成最多 ``_MAX_VARIANTS``（5）个去重关键词扩展变体。

    所有候选均排除与 ``original_query``、``rewrite_query`` 大小写不敏感重复以及 UTF-8
    字节长度小于 3 的碎片项。
    """
    query = rewrite_query.strip()
    if not query:
        return []

    seen = {original_query.lower(), query.lower()}
    variants = []

    def add(candidate: str) -> None:
        candidate = candidate.strip()
        key = candidate.lower()
        if len(candidate.encode("utf-8")) >= 3 and key not in seen:
            seen.add(key)
            variants.append(candidate)

    keywords = [word for word in _tokenize(query) if len(word) > 1 and word.lower() not in _STOPWORDS]
    if len(keywords) >= 2:
        add(" ".join(keywords))
    for phrase in _QUOTED_PHRASES.findall(query):
        if len(phrase.encode("utf-8")) > 2:
            add(phrase)
    for segment in _DELIMITERS.split(query):
        if len(segment.encode("utf-8")) > 5:
            add(segment)
    add(_QUESTION_WORDS.sub("", query))
    return variants[:_MAX_VARIANTS]


# ---------------------------------------------------------------------------
# 内部词法规则常量与中英混合分词辅助函数
# ---------------------------------------------------------------------------

_STOPWORDS = frozenset(
    "的 是 在 了 和 与 或 a an the is are was were be been being have has had do does did will would could "
    "should may might must can to of in for on with at by from as into through about what how why when where "
    "which who whom whose".split()
)
_QUESTION_WORDS = re.compile(r"^(什么是|什么|如何|怎么|怎样|为什么|为何|哪个|哪些|谁|何时|何地|请问|请告诉我|帮我|我想知道|我想了解)")
_QUOTED_PHRASES = re.compile(r"""["'「」『』]([^"'「」『』]+)["'「」『』]""")
_DELIMITERS = re.compile(r"[,，;；、。！？!?\s]+")
_MAX_VARIANTS = 5


def _tokenize(text: str) -> Iterator[str]:
    """将中英混合问句按连续汉字块与非汉字字母/数字块分段切词（汉字块交由 ``chinese_search_words``）。"""
    def split_han(run: str) -> Iterator[str]:
        for token in chinese_search_words(run):
            if word := token.strip():
                yield word

    run: list[str] = []
    current_han = False
    for char in text:
        han = bool(_HAN.fullmatch(char))
        word_char = han or char.isalpha() or unicodedata.category(char) == "Nd"
        if run and (not word_char or current_han != han):
            if current_han:
                yield from split_han("".join(run))
            else:
                yield "".join(run)
            run.clear()
        if word_char:
            current_han = han
            run.append(char)
    if run:
        if current_han:
            yield from split_han("".join(run))
        else:
            yield "".join(run)
