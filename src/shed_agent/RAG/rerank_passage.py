"""WeKnora 的文本重排 passage 构造和 MMR 去重分词。"""

from __future__ import annotations

import logging
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass

from .image_evidence import image_infos
from .retriever import JsonValue
from .search import SearchResult, decode_chunk_metadata

logger = logging.getLogger(__name__)

_URL_ATOM = r"[^() \t\n\f\r]*"
_URL = rf"{_URL_ATOM}(?:\([^)]*\){_URL_ATOM})*"
_TABLE_ROW = re.compile(r"^[ \t]*\|(.+?)\|[ \t]*$", re.MULTILINE)
_BEFORE_TABLE = (
    (re.compile(r"\$\$(.*?)\$\$", re.DOTALL), r"\1"),
    (re.compile(r"</?[a-zA-Z][^>]*>"), ""),
    (re.compile(rf"\[!\[([^\]]*)\]\(({_URL})\)\]\({_URL}\)"), r"![\1](\2)"),
    (re.compile(rf"!\[[^\]]*\]\({_URL}\)"), ""),
    (re.compile(rf"\[([^\]]+)\]\({_URL}\)"), r"\1"),
    (re.compile(r"https?://[^ \t\n\f\r)\]>]+"), ""),
    (re.compile(r"^[ \t]*\|[ \t:|-]+\|[ \t]*$", re.MULTILINE), ""),
)
_AFTER_TABLE = (
    (re.compile(r"^#{1,6}[ \t\n\f\r]+", re.MULTILINE), ""),
    (re.compile(r"^>[ \t\n\f\r]?", re.MULTILINE), ""),
    (re.compile(r"\*{3}(.+?)\*{3}"), r"\1"),
    (re.compile(r"\*{2}(.+?)\*{2}"), r"\1"),
    (re.compile(r"\*(.+?)\*"), r"\1"),
    (re.compile(r"^[\t ]*(?:[-*+]|[0-9]+\.)[ \t\n\f\r]+", re.MULTILINE), ""),
    (re.compile(r"\n{3,}"), "\n\n"),
)
_FENCE = re.compile(r"^ {0,3}(`+|~+)([^\n]*)")
_HAN = re.compile(r"[\u2e80-\u2fff\u3005\u3007\u3021-\u3029\u3038-\u303b"
                  r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
                  r"\U00020000-\U000323af]")


@dataclass(frozen=True, slots=True, kw_only=True)
class GeneratedQuestion:
    id: str = ""
    question: str = ""
    content_revision: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class DocumentChunkMetadata:
    generated_questions: tuple[GeneratedQuestion, ...] = ()
    generated_questions_revision: int = 0

    @classmethod
    def from_chunk_metadata(cls, raw: JsonValue | bytes) -> DocumentChunkMetadata:
        data = {key.casefold(): value for key, value in decode_chunk_metadata(raw).items()}
        revision = data.get("generated_questions_revision")
        if revision is not None and type(revision) is not int:
            raise ValueError("generated_questions_revision must be an integer")
        questions = data.get("generated_questions")
        if questions is None:
            questions = []
        if not isinstance(questions, list):
            raise ValueError("generated_questions must be an array")

        entries = []
        for question in questions:
            if question is not None and not isinstance(question, dict):
                raise ValueError("generated_questions entries must be objects")
            values = {key.casefold(): value for key, value in (question or {}).items()}
            question_id, text = values.get("id"), values.get("question")
            question_revision = values.get("content_revision")
            if any(value is not None and not isinstance(value, str) for value in (question_id, text)):
                raise ValueError("generated question ID and text must be strings")
            if question_revision is not None and type(question_revision) is not int:
                raise ValueError("generated question content_revision must be an integer")
            entries.append(GeneratedQuestion(id=question_id or "", question=text or "", content_revision=question_revision))
        return cls(generated_questions=tuple(entries), generated_questions_revision=revision or 0)

    def get_question_strings(self) -> list[str]:
        # Questions from earlier revisions are still valid retrieval aliases.
        return [entry.question for entry in self.generated_questions]


def _clean_prose(text: str) -> str:
    for pattern, replacement in _BEFORE_TABLE:
        text = pattern.sub(replacement, text)
    text = _TABLE_ROW.sub(lambda row: ", ".join(filter(None, map(str.strip, row[1].split("|")))), text)
    for pattern, replacement in _AFTER_TABLE:
        text = pattern.sub(replacement, text)
    return text


def clean_passage(text: str) -> str:
    prose: list[str] = []
    output: list[str] = []
    fence = ""
    # Split on LF as in Go's SplitAfterSeq, preserving all other characters.
    lines = text.split("\n")
    for index, value in enumerate(lines):
        line = value + "\n" if index < len(lines) - 1 else value
        match = _FENCE.match(line)
        marker, tail = match.groups() if match is not None else ("", "")
        if not fence:
            if len(marker) < 3 or (marker.startswith("`") and "`" in tail):
                prose.append(line)
                continue
            output.append(_clean_prose("".join(prose)))
            prose.clear()
            fence = marker
        elif marker.startswith(fence) and not tail.strip(" \t\r\n"):
            fence = ""
        else:
            output.append(line)
    output.append(_clean_prose("".join(prose)))
    return "".join(output).strip()


def enriched_passage(result: SearchResult, skip_generated_questions: bool) -> str:
    body = clean_passage(result.content)
    original_body = result.content.strip()
    additions: list[str] = []
    if result.image_info:
        try:
            images = image_infos(result.image_info)
        except (ValueError, TypeError) as error:
            logger.warning("failed to parse image info for rerank: chunk_id=%r: %s", result.id, error)
        else:
            additions.extend(text for image in images for text in (image.caption, image.ocr_text)
                             if text and text.strip() != original_body)
    try:
        metadata = DocumentChunkMetadata.from_chunk_metadata(result.chunk_metadata)
    except ValueError as error:
        logger.warning("failed to parse chunk metadata for rerank: chunk_id=%r: %s", result.id, error)
    else:
        if not skip_generated_questions and metadata.generated_questions:
            additions.append("; ".join(metadata.get_question_strings()))
    if not additions:
        return body
    return (body + "\n\n" if body else "") + "\n".join(additions)


def model_passage(result: SearchResult, enriched: str) -> str:
    if not enriched.strip() or result.chunk_type == "faq":
        return enriched
    return "\n\n".join(filter(None, (result.knowledge_title.strip(), result.context_header.strip(), enriched)))


def chinese_search_words(text: str) -> Iterable[str]:
    try:
        import jieba
    except ModuleNotFoundError as error:
        if error.name != "jieba":
            raise
        # Keep intact runs when the optional segmenter is absent to avoid matching on isolated characters.
        return text.split()
    return jieba.cut_for_search(text, HMM=True)


def tokenize_simple(text: str) -> set[str]:
    text = text.strip().lower()
    words = chinese_search_words(text) if _HAN.search(text) else text.split()
    return {word for token in words if len(word := token.strip()) > 1
            and any(not c.isspace() and unicodedata.category(c)[0] not in "PS" for c in word)}
