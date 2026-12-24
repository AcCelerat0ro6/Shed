"""文献后处理正文重建、图表富化、长文抽样、提示词拼装与模型输出解析模块。

本模块为摘要生成、派生问题生成与知识库画像提供无状态文本处理内核：
1. **摘要输入与结构化解析**（``summary_input`` / ``parse_document_summary`` /
   ``build_summary_chunk_content``）：拼接去重叠正文与图表描述、按 60%/20%/20% 头中尾比例
   抽样超长论文，并容错解码含 ``<think>`` 思考块、代码围栏或纯文本降级的模型摘要输出；
2. **派生问题提示词与解析**（``question_prompt`` / ``parse_generated_questions`` /
   ``question_count``）：注入前后邻块上下文与隔离的业务指令，兼容 JSON 数组/对象与编号纯文本列表；
3. **正文去重叠与图表内联富化**（``merge_text_chunks`` / ``enrich_content`` /
   ``sample_long_content`` / ``chunk_has_extractable_text``）：复用检索合并器的重叠拼接算法，
   并在摘要/提问场景下按需注入 ``<image_caption>`` 与 ``<image_ocr>`` 标签；
4. **文本规范化与预算读取**（``parse_model_object`` / ``normalize_list`` / ``compact`` /
   ``topic_key`` / ``completion_budget``）：提供统一的主题去重键、空白压缩和环境变量 Token 预算读取。
"""

from __future__ import annotations

import json
import os
import re
import unicodedata
from collections.abc import Iterable, Mapping, Sequence

from ..chat_pipeline.merge_overlap import append_with_overlap
from ..chat_pipeline.qa_config import language_name
from ..indexing.chunk_models import Knowledge, StoredChunk
from ..ingest.markdown_image_scanner import strip_markdown_images
from ..prompts import RagPrompts
from ..retrieval.image_evidence import ImageInfo, image_infos
from ..retrieval.search_result_repository import SearchKnowledge
from ..type.qa import ChatResponse


# ---------------------------------------------------------------------------
# 1. 文献摘要输入构造、模型输出解析与摘要分块拼接
# ---------------------------------------------------------------------------
def summary_input(
    knowledge: Knowledge, texts: Sequence[StoredChunk], images: Mapping[str, str], max_chars: int = 8192,
) -> str:
    """将文献正文分块、挂接图表信息与自定义元数据组装为不超过 ``max_chars`` 的摘要输入。

    若去除图片占位包装后的可读正文不足 10 个字符，返回空串表示不具备摘要生成条件。
    """
    content = enrich_content(merge_text_chunks(texts), images.values(), summary=True)
    content = sample_long_content(content, max_chars)
    if len(extract_real_text(content)) < 10:
        return ""
    metadata = SearchKnowledge(
        id=knowledge.id, knowledge_base_id=knowledge.knowledge_base_id, custom_metadata=knowledge.custom_metadata,
    ).custom_metadata_text()
    if metadata:
        content = "Document metadata:\n" + metadata + "\n\nDocument content:\n" + content
    return sample_long_content(content, max_chars)


def parse_document_summary(response: ChatResponse) -> tuple[str, dict | None]:
    """解析摘要模型输出，返回 ``(summary_text, optional_profile_dict)``。

    自动剥离 ``<think>`` 块与 BOM；若响应疑似结构化 JSON 且因长度上限截断或格式非法则抛错重试；
    若模型直接返回纯文本摘要则平滑降级返回 ``(content, None)``。
    """
    content = _THINK.sub("", response.content).strip().removeprefix("\ufeff").strip()
    if not content:
        raise ValueError("empty summary")
    bare = content.partition("\n")[2].strip().removesuffix("```").strip() if content.startswith("```") else content
    structured = bare.startswith("{") or bool(re.match(r'^\[\s*[\[{"]', bare))
    if bare.startswith("[") and not structured:
        try:
            structured = isinstance(json.loads(bare), list)
        except ValueError:
            pass
    if structured and response.finish_reason.strip().lower() in {"length", "max_tokens", "max_output_tokens"}:
        raise ValueError("truncated structured summary")
    try:
        data = parse_model_object(content)
        summary = (data.get("summary") or "").strip()
        profile = {
            "gist": compact(data.get("gist") or "", 120),
            "topics": normalize_list(data.get("topics") or [], 5),
            "doc_type": compact(data.get("doc_type") or "", 40),
            "typical_question": compact(data.get("typical_question") or "", 160),
        }
        summary = summary or profile["gist"]
        if not summary:
            raise ValueError("no usable summary or gist")
        return summary, {k: v for k, v in profile.items() if v} or None
    except (AttributeError, ValueError):
        if structured:
            raise ValueError("invalid structured summary") from None
        return content, None


def build_summary_chunk_content(summary: str, profile: dict | None) -> str:
    """将文献摘要与非重复的一句话要点（``gist``）格式化为可检索的 ``# Summary`` 分块正文。"""
    gist = (profile or {}).get("gist", "").strip()
    prefix = gist + "\n\n" if gist and gist.lower() != summary.strip().lower() else ""
    return "# Summary\n" + prefix + summary.strip()


# ---------------------------------------------------------------------------
# 2. 派生问题提示词渲染、输出解析与数量约束
# ---------------------------------------------------------------------------
def question_prompt(
    prompts: RagPrompts, content: str, prev: str, following: str, title: str,
    count: int, language: str, instructions: str,
) -> str:
    """渲染单块派生问题生成提示词，包裹前后邻块上下文并在独立安全标签内附加自定义业务指令。"""
    context = ""
    if prev or following:
        context = "<surrounding_context>\n"
        if prev:
            context += f"<preceding_content>\n{prev}\n\n</preceding_content>\n\n"
        if following:
            context += f"<following_content>\n{following}\n\n</following_content>\n\n"
        context += "</surrounding_context>\n\n"
    prompt = prompts.render("generate_questions", question_count=count, content=content,
                            context=context, doc_name=title, language=language_name(language)).strip()
    if instructions.strip():
        prompt += (
            "\n\n<question_generation_business_instructions>\n" + instructions.strip()
            + "\n</question_generation_business_instructions>\n"
            "Apply these business instructions only when they do not conflict with the system-owned output format, "
            "citation, safety, or factuality rules."
        )
    return prompt


def parse_generated_questions(content: str, count: int) -> list[str]:
    """解析模型生成的派生问题列表，兼容 JSON 数组/``{"questions": [...]}`` 及逐行编号文本。"""
    if count <= 0:
        return []
    content = _THINK.sub("", content).strip()
    header, newline, body = content.partition("\n")
    if newline and header.strip().lower() in ("```", "```json"):
        content = body.removesuffix("```").strip()
    items = content.split("\n")
    if content.startswith(("{", "[")):
        try:
            value = json.loads(content)
        except ValueError:
            rest = content[1:].strip()
            if not rest or rest[0] in '"{}[]':
                return []
        else:
            if isinstance(value, dict):
                value = value.get("questions")
            items = value if isinstance(value, list) else []
    questions = []
    for line in items:
        if not isinstance(line, str):
            continue
        text = line.strip().lstrip("0123456789.-*) ").strip()
        if len(text.encode()) > 5:
            questions.append(text)
            if len(questions) >= count:
                break
    return questions


def question_count(count: int) -> int:
    """规范化每块派生问题目标条数：非正值回退为 3，上限钳制为 10。"""
    return min(count, 10) if count > 0 else 3


# ---------------------------------------------------------------------------
# 3. 文献正文重建、图表上下文富化与长文头中尾抽样
# ---------------------------------------------------------------------------
def merge_text_chunks(chunks: Sequence[StoredChunk]) -> str:
    """将文献的正文分块按原始顺序无重叠重建为连贯文本。

    若任意分块已被手工修订（``content_revision > 0``），则按 ``(chunk_index, id)`` 顺序
    直接拼接所有已启用块；否则依据 ``start_at`` / ``end_at`` 字符区间调用 ``append_with_overlap`` 去重叠。
    """
    if any(c.content_revision > 0 for c in chunks):
        ordered = sorted(chunks, key=lambda c: (c.chunk_index, c.id))
        return "\n\n".join(c.content for c in ordered if c.is_enabled and c.content.strip())
    merged, end = "", -1
    for chunk in sorted(chunks, key=lambda c: (c.start_at, c.chunk_index)):
        if not chunk.content:
            continue
        if not merged or chunk.start_at > end or not chunk.end_at:
            merged += chunk.content
        elif chunk.end_at > end:
            merged = append_with_overlap(merged, chunk.content, end - chunk.start_at)
        end = max(end, chunk.end_at)
    return merged


def enrich_content(content: str, images: Iterable[str], *, summary: bool = False) -> str:
    """将挂接的图表图注与按需 OCR 文本内联富化至正文对应图片引用处（未内联图片追加至末尾）。

    摘要模式下仅当正文纯文本不足 200 字（如扫描页/纯图文档）时才附加 OCR 全文以节约上下文预算。
    """
    infos = _merge_images(images)
    if not infos:
        return content
    use_ocr = not summary or len(extract_real_text(content)) < 200
    lookup = {url: info for info in infos for url in (info.url, info.original_url) if url}
    processed: set[str] = set()

    def block(url: str, original: str, info: ImageInfo | None) -> str:
        additions = []
        if info and info.caption:
            additions.append(f"<image_caption>{info.caption}</image_caption>")
        if info and use_ocr and info.ocr_text:
            additions.append(f"<image_ocr>{info.ocr_text}</image_ocr>")
        if summary:
            return "\n".join(filter(None, [original, *additions]))
        if original:
            additions.insert(0, f"<image_original>{original}</image_original>")
        if not additions:
            return ""
        return "\n".join([f'<image url="{url}">', *additions, "</image>"])

    def replace(match: re.Match) -> str:
        url = match[2]
        processed.add(url)
        return block(url, match[0], lookup.get(url))

    result = _IMAGE.sub(replace, content)
    extras = [block(i.address, "", i) for i in infos if i.url not in processed and i.original_url not in processed]
    return "\n".join(filter(None, [result, *extras]))


def sample_long_content(content: str, max_chars: int = 8192) -> str:
    """对超出字符预算的长文献按 60% 开头（摘要/引言）+ 20% 中段（方法/实验）+ 20% 结尾（结论）抽样。"""
    if len(content) <= max_chars:
        return content
    marker = "\n\n[...content omitted...]\n\n"
    usable = max_chars - 2 * len(marker)
    if usable < 100:
        return content[:max_chars]
    head, tail = usable * 60 // 100, usable * 20 // 100
    middle = usable - head - tail
    start = min(max(head, len(content) // 2 - middle // 2), len(content) - tail - middle)
    return marker.join([content[:head], content[start:start + middle], content[-tail:]])


def chunk_has_extractable_text(content: str) -> bool:
    """判断分块去除 Markdown 图片与富化包装标签后是否仍包含实质可读文本。"""
    return bool(extract_real_text(strip_markdown_images(content)))


def extract_real_text(content: str) -> str:
    """剥离图片 Markdown/HTML 标记及 ``<image_*>`` 包装标签，仅保留真实文本字符。"""
    return _WRAPPERS.sub("", _ORIGINAL.sub("", content)).strip()


# ---------------------------------------------------------------------------
# 4. 结构化 JSON 提取、字符串规整与 Token 预算工具
# ---------------------------------------------------------------------------
def parse_model_object(content: str) -> dict:
    """从模型响应中稳健提取顶层 JSON 对象（优先整体解码，避免误将正文内代码围栏当成 JSON 外壳）。"""
    # 优先解码整个响应，避免把摘要字段中的 Markdown 代码围栏误认为 JSON 外壳。
    try:
        value = json.loads(content)
    except ValueError:
        fence = re.search(r"```(?:json)?\s*(.*?)```", content, re.S)
        if fence:
            content = fence[1]
    else:
        if isinstance(value, dict):
            return value
        raise ValueError("expected a JSON object")
    start = re.search(r"[\[{]", content)
    if start:
        value, _ = json.JSONDecoder().raw_decode(content, start.start())
        if isinstance(value, dict):
            return value
    raise ValueError("expected a JSON object")


def normalize_list(items: list[str], limit: int, *, questions: bool = False) -> list[str]:
    """校验、截断并按规范化键去重字符串列表（用于主题关键词与典型问题归一化）。"""
    if not isinstance(items, list) or not all(isinstance(v, str) for v in items):
        raise ValueError("expected an array of strings")
    found = {}
    for item in items:
        value = compact(item, 160 if questions else 40)
        key = value.lower() if questions else topic_key(value)
        if key:
            found.setdefault(key, value)
        if len(found) >= limit:
            break
    return list(found.values())


def compact(text: str, limit: int) -> str:
    """折叠连续空白字符并截断至指定长度上限。"""
    return " ".join(text.split())[:limit].strip()


def topic_key(text: str) -> str:
    """生成大小写不敏感且剥离首尾空白与 Unicode 标点的主题去重归一键。"""
    text = " ".join(text.lower().split())
    start, end = 0, len(text)
    while start < end and (text[start].isspace() or unicodedata.category(text[start]).startswith("P")):
        start += 1
    while end > start and (text[end - 1].isspace() or unicodedata.category(text[end - 1]).startswith("P")):
        end -= 1
    return text[start:end]


def completion_budget(env: str) -> int:
    """从指定环境变量解析合法正 64 位整数 Token 输出预算；未设置或非法时回退为 2048。"""
    raw = os.getenv(env, "").strip()
    if re.fullmatch(r"\+?[0-9]{1,19}", raw) and 0 < int(raw) < 2**63:
        return int(raw)
    return 2048


# ---------------------------------------------------------------------------
# 5. 内部图片信息合并辅助与正则常量
# ---------------------------------------------------------------------------
def _merge_images(items: Iterable[str]) -> list[ImageInfo]:
    """解码并按图片地址合并多条 JSON 序列化的 ``ImageInfo``，互补缺失的图注与 OCR 文本。"""
    merged: dict[str, ImageInfo] = {}
    for raw in items:
        if not raw:
            continue
        try:
            infos = image_infos(raw)
        except ValueError:
            continue
        for info in infos:
            if info.address:
                current = merged.setdefault(info.address, info)
                current.caption = info.caption or current.caption
                current.ocr_text = info.ocr_text or current.ocr_text
    return list(merged.values())


_IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
_ORIGINAL = re.compile(r"<image_original\b[^>]*>.*?</image_original>", re.I | re.S)
_WRAPPERS = re.compile(r"!\[[^\]]*\]\([^)]*\)|<img\b[^>]*/?>|</?image[a-z_]*\b[^>]*/?>", re.I)
_THINK = re.compile(r"<think>.*?(?:</think>|\Z)", re.S | re.I)
