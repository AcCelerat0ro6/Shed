"""学术文献重排段落构造、代码块保护清洗与中英文 MMR 去重分词。

交叉编码器（Cross-Encoder）重排模型对 Markdown 噪点（图片链接、HTML 标签、表格分隔符）
高度敏感，同时学术文献中的公式内容与围栏代码块必须避免被正则误伤。本模块负责：
1. ``clean_passage``：逐行识别围栏代码块并原样保护，仅对散文区剥离 Markdown/HTML 格式噪声、
   将 Markdown 表格行展平为逗号分隔单元格并保留 LaTeX 公式核心内容；
2. ``enriched_passage`` / ``model_passage``：将清洗后的正文与去重后的图表 Caption/OCR、
   离线派生研究问题以及论文标题、章节路径（``context_header``）拼接为重排输入段落；
3. ``tokenize_simple``：对中文文本启用 ``jieba`` 搜索引擎模式分词（缺失依赖时安全降级），
   用于 MMR 多样性去重与合并去重叠阶段的 Jaccard 词项相似度计算。
"""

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


# ---------------------------------------------------------------------------
# 公开重排段落构造、文本清洗与分词入口
# ---------------------------------------------------------------------------


def enriched_passage(result: SearchResult, skip_generated_questions: bool) -> str:
    """构造用于 MMR 相似度计算与重排模型主体的富化正文段落。

    依次拼入：
        1. 经 ``clean_passage`` 清洗的分块正文；
        2. 关联图表的 ``caption`` 与 ``ocr_text``（跳过与原始正文完全相同的重复文本）；
        3. 未被知识库开关抑制的离线派生研究问题列表（以 ``"; "`` 连接）。
    """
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
    """为非空且非 FAQ 类型的富化段落前置论文标题与章节路径（``context_header``），构成最终重排输入。"""
    if not enriched.strip() or result.chunk_type == "faq":
        return enriched
    return "\n\n".join(filter(None, (result.knowledge_title.strip(), result.context_header.strip(), enriched)))


def clean_passage(text: str) -> str:
    """保护围栏代码块内的原始代码行，仅对外部 Markdown 散文与表格执行去噪清洗。"""
    prose: list[str] = []
    output: list[str] = []
    fence = ""
    # 按 LF 切分保留每行原有的其余字符（如 CR/缩进），对齐既有逐行扫描边界语义。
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


def tokenize_simple(text: str) -> set[str]:
    """将中英文段落切分为小写有效词项集合（过滤单字符及纯标点/符号词项），供 MMR 与重叠度计算。"""
    text = text.strip().lower()
    words = chinese_search_words(text) if _HAN.search(text) else text.split()
    return {word for token in words if len(word := token.strip()) > 1
            and any(not c.isspace() and unicodedata.category(c)[0] not in "PS" for c in word)}


def chinese_search_words(text: str) -> Iterable[str]:
    """使用 ``jieba`` 搜索引擎模式对中文文本切词；未安装 ``jieba`` 时降级按空白切分。"""
    try:
        import jieba
    except ModuleNotFoundError as error:
        if error.name != "jieba":
            raise
        # 缺少可选分词器时保留完整连续词串，避免退化为单字切分导致误匹配。
        return text.split()
    return jieba.cut_for_search(text, HMM=True)


# ---------------------------------------------------------------------------
# 分块离线派生问题元数据模型
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class GeneratedQuestion:
    """离线增强索引阶段为文献分块生成的单条潜在研究问题条目。"""

    id: str = ""
    question: str = ""
    content_revision: int | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class DocumentChunkMetadata:
    """分块级 JSON 元数据中与派生研究问题相关的结构化投影。"""

    generated_questions: tuple[GeneratedQuestion, ...] = ()
    generated_questions_revision: int = 0

    @classmethod
    def from_chunk_metadata(cls, raw: JsonValue | bytes) -> DocumentChunkMetadata:
        """从原始分块元数据解码派生问题列表并严格校验字段类型（键名大小写不敏感）。"""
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
        """返回全部派生问题文本列表（早期正文修订生成的有效检索别名亦一并保留）。"""
        # 早期修订版本生成的问题仍作为有效语义检索别名参与重排富化。
        return [entry.question for entry in self.generated_questions]


# ---------------------------------------------------------------------------
# 内部散文去噪正则与清洗辅助函数
# ---------------------------------------------------------------------------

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
# 汉字及 CJK 扩展区正则，用于判断是否启用中文搜索引擎分词。
_HAN = re.compile(r"[\u2e80-\u2fff\u3005\u3007\u3021-\u3029\u3038-\u303b"
                  r"\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
                  r"\U00020000-\U000323af]")


def _clean_prose(text: str) -> str:
    """按固定管线顺序清洗非代码块散文：先解包公式/链接/HTML，再展平表格行，最后去除标题与强调符。"""
    for pattern, replacement in _BEFORE_TABLE:
        text = pattern.sub(replacement, text)
    text = _TABLE_ROW.sub(lambda row: ", ".join(filter(None, map(str.strip, row[1].split("|")))), text)
    for pattern, replacement in _AFTER_TABLE:
        text = pattern.sub(replacement, text)
    return text
