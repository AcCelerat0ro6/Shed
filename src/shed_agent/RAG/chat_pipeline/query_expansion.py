"""WeKnora 的本地关键词查询扩展。"""

from collections.abc import Iterator
import re
import unicodedata

from ..rerank_passage import _HAN, chinese_search_words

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


def expand_queries(original_query: str, rewrite_query: str) -> list[str]:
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
