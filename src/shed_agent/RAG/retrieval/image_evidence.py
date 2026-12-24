"""多模态论文图表证据身份追踪、Top-K 保底、两级子块富化与 VLM 上下文组装。

在文献深度调研场景中，命中图表既可能直接来自 ``image_vector`` 召回，也可能挂载在
父文本块的 ``image_ocr`` / ``image_caption`` 子块上。本模块维护图表证据从水合、去重合并、
重排保底、Top-K 截断到最终注入多模态大模型视野的全生命周期：
- 证据身份与继承：通过 ``capture_image_evidence`` 与 ``inherit_image_evidence`` 在结果去重和
  父子块合并时保留全部被命中图表的原始 ``MatchedImage`` 身份，防止图表引用丢失；
- Top-K 越界保护：通过 ``top_k_keeping_kept`` 确保经纯图保底策略打标（``kept_by``）的关键图表
  在最终证据预算截断时不被文本条目挤出；
- 两级子块图表富化：``enrich_image_info`` 批量回查直接子块及文本子块下的二级子块，补充缺失的
  ``image_info``（Caption / OCR）与弱页级 PDF ``SourceLocator`` 引用摘录；
- VLM 视野注入：``context_images`` 将去重后的命中图表原图按 ``VISION_IMAGE_LIMITS`` 压缩为
  最多 ``MAX_CONTEXT_IMAGES``（3）张 Base64 Data URI 随多模态 ``ToolResult`` 送入 VLM。
"""

from __future__ import annotations

import html
import json
import logging
import re
from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass, replace
from typing import TypeVar

from ..common.image_markup import HTML_IMAGE_SRC as _HTML_IMAGE
from .imageprep import ImageLimits, prepare_image
from .retriever import MatchType
from .search import ImageSearchResult, MatchedImage, SearchResult, SourceLocator
from .search_result_repository import ChunkChildrenRepository, SearchChunk

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# 多模态图片证据常量与类型变量
# ---------------------------------------------------------------------------

# 归属于图表解析产物的子分块类型集合。
IMAGE_CHILD_TYPES = frozenset({"image_ocr", "image_caption", "image_vector"})
# 单次检索工具结果中默认注入多模态模型（VLM）视野的最大原图数量。
MAX_CONTEXT_IMAGES = 3
# 标记某条结果因保底机制免于常规 Top-K 截断的元数据键名与值。
METADATA_KEPT_BY = "kept_by"
KEPT_BY_IMAGE_VECTOR = "image_vector"
# 注入对话上下文（VLM）时的单张图片体积上限（5 MB）与允许格式白名单。
VISION_IMAGE_LIMITS = ImageLimits(max_bytes=5_000_000, mime_types=("image/png", "image/jpeg", "image/webp", "image/gif"))

_SearchHit = TypeVar("_SearchHit", bound=SearchResult | None)
_MARKDOWN_IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")


# ---------------------------------------------------------------------------
# 图片元数据模型
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class ImageInfo:
    """挂载于文献分块 ``image_info`` JSON 数组中的单张论文图表元数据条目。"""

    url: str = ""
    original_url: str = ""
    caption: str = ""
    ocr_text: str = ""
    sha256: str = ""
    start_pos: int = 0
    end_pos: int = 0
    attrs: dict | None = None

    @property
    def address(self) -> str:
        """返回优先用于读取图表原件的有效地址（托管 ``url`` 优先于 ``original_url``）。"""
        return self.url.strip() or self.original_url.strip()

    def to_dict(self) -> dict:
        """序列化为紧凑字典，省略为空的 ``attrs`` 与 ``sha256`` 字段。"""
        return {k: v for k, v in asdict(self).items() if k not in ("attrs", "sha256") or v}


# ---------------------------------------------------------------------------
# 核心公开图片证据追踪、Top-K 保底与 VLM 上下文组装接口
# ---------------------------------------------------------------------------


def capture_image_evidence(row: SearchResult) -> SearchResult:
    """为首次水合的 ``image_vector`` 命中捕获首张图表身份（``MatchedImage``），避免合并后丢失原图归属。

    对话历史回放（``MatchType.HISTORY``）或已捕获过 ``matched_images`` 的条目直接原样返回。
    """
    if row is None or row.chunk_type != "image_vector" or row.matched_images or row.match_type == MatchType.HISTORY:
        return row
    try:
        infos = image_infos(row.image_info)
    except ValueError:
        return row
    if not infos or not infos[0].address:
        return row
    ref = MatchedImage(chunk_id=row.id, knowledge_base_id=row.knowledge_base_id, url=infos[0].address)
    return replace(ImageSearchResult.from_result(row), matched_images=(ref,))


def is_image_evidence(row: SearchResult | None) -> bool:
    """判断检索结果是否承载了图像向量命中证据（含合并继承或纯图保底产生的图像证据）。"""
    if row is None:
        return False
    metadata = row.metadata or {}
    return (bool(row.matched_images) or row.chunk_type == "image_vector" or
            metadata.get("image_vector_match") == "true" or metadata.get(METADATA_KEPT_BY) == KEPT_BY_IMAGE_VECTOR)


def inherit_image_evidence(kept: SearchResult, dropped: SearchResult | None) -> SearchResult:
    """在结果去重或合并丢弃 ``dropped`` 时，将其携带的图像证据身份完整继承至保留项 ``kept``。"""
    if kept is None or not is_image_evidence(dropped):
        return kept
    kept = ImageSearchResult.from_result(capture_image_evidence(kept))
    refs = dict.fromkeys((*kept.matched_images, *capture_image_evidence(dropped).matched_images))
    return replace(kept, matched_images=tuple(refs), metadata={**(kept.metadata or {}), "image_vector_match": "true"})


def is_kept_outside_top_k(row: SearchResult | None) -> bool:
    """判断检索结果是否带有保底标记（``kept_by``），从而不受常规 Top-K 预算截断限制。"""
    return row is not None and bool((row.metadata or {}).get(METADATA_KEPT_BY))


def top_k_keeping_kept(results: Sequence[_SearchHit], k: int) -> list[_SearchHit]:
    """截取前 ``k`` 条常规排序证据，同时在尾部完整保留所有带保底标记的图表证据。

    当 ``k < 0`` 时保留全部常规条目。
    """
    ranked: list[_SearchHit] = []
    kept: list[_SearchHit] = []
    for row in results:
        if is_kept_outside_top_k(row):
            kept.append(row)
        elif k < 0 or len(ranked) < k:
            ranked.append(row)
    return ranked + kept


async def context_images(
    results: Sequence[SearchResult], read: Callable[[SearchResult], Awaitable[bytes]] | None,
    max_images: int = MAX_CONTEXT_IMAGES,
) -> tuple[list[str], list[int]]:
    """从最终证据列表中提取并预处理最多 ``max_images`` 张命中图表原图，用于多模态 VLM 精读。

    按 ``(knowledge_base_id, url)`` 去重，单张原图加载或压缩失败时记录告警并跳过；
    返回 ``(Base64 Data URI 列表, 每张图对应的 results 位置下标列表)``。
    """
    images: list[str] = []
    positions: list[int] = []
    if read is None or max_images <= 0:
        return images, positions
    seen = set()
    for i, row in enumerate(results):
        if not is_image_evidence(row):
            continue
        captured = ImageSearchResult.from_result(capture_image_evidence(row))
        for ref in captured.matched_images:
            key = (ref.knowledge_base_id, ref.url)
            if not ref.url or key in seen:
                continue
            seen.add(key)
            original = replace(captured, id=ref.chunk_id, knowledge_base_id=ref.knowledge_base_id,
                               image_info=json.dumps([{"url": ref.url}]))
            try:
                prepared = prepare_image(await read(original), VISION_IMAGE_LIMITS)
            except Exception:
                logger.warning("cannot prepare context image for chunk %s", ref.chunk_id, exc_info=True)
                continue
            images.append(prepared.data_uri())
            positions.append(i)
            if len(images) == max_images:
                return images, positions
    return images, positions


# ---------------------------------------------------------------------------
# 两级子块图表元数据富化与图文内容同步工具
# ---------------------------------------------------------------------------


async def enrich_image_info(repo: ChunkChildrenRepository, results: list[SearchResult]) -> list[SearchResult]:
    """为缺失 ``image_info`` 或仅有弱页级 PDF 定位的结果批量回查两级子块证据。

    先批量查询直接子块，再对其中文本子块执行一次二级子块查询；已禁用的子块永不贡献证据。
    """
    targets = dict.fromkeys((r.knowledge_base_id, r.knowledge_id, r.id) for r in results
                            if not r.image_info or (r.source_locators and all(map(_weak_page, r.source_locators))))
    if not targets:
        return results
    infos, pages = await _collect_child_evidence(repo, targets, require_index_ready=True)

    output = []
    for row in results:
        key = (row.knowledge_base_id, row.knowledge_id, row.id)
        if not row.image_info and key in infos:
            info = json.dumps([item.to_dict() for item in infos[key].values()], ensure_ascii=False)
            row = replace(ImageSearchResult.from_result(row), image_info=info)
        if key in pages:
            row = _with_page_quotes(row, pages[key], row.knowledge_base_id, row.knowledge_id)
        output.append(row)
    return output


async def collect_scoped_image_info(
    repo: ChunkChildrenRepository, targets: dict[tuple[str, str, str], None], *,
    check_cancelled: Callable[[], None] | None = None,
) -> dict[tuple[str, str, str], str]:
    """在上下文合并阶段，为指定命中的文本子块及其后代批量收集最新 ``image_info`` JSON 映射。"""
    infos, _ = await _collect_child_evidence(repo, targets, require_index_ready=False, check_cancelled=check_cancelled)
    return {target: json.dumps([item.to_dict() for item in items.values()], ensure_ascii=False,
                               separators=(",", ":")) for target, items in infos.items()}


def image_infos(raw: str) -> list[ImageInfo]:
    """严格解析分块 ``image_info`` JSON 数组为 ``ImageInfo`` 列表（键名大小写不敏感）。"""
    items = json.loads(raw)
    if items is None:
        return []
    if not isinstance(items, list):
        raise ValueError("image_info must be an array")
    result = []
    for item in items:
        info = ImageInfo()
        if item is not None and not isinstance(item, dict):
            raise ValueError("invalid image_info entry")
        for name, value in (item or {}).items():
            name = name.lower()
            if name not in ImageInfo.__dataclass_fields__ or value is None:
                continue
            expected = dict if name == "attrs" else type(getattr(info, name))
            if type(value) is not expected:
                raise ValueError(f"invalid image_info field {name}")
            setattr(info, name, value)
        result.append(info)
    return result


def clear_image_info_text_matching_body(raw: str, recognized: str, chunk_type: str) -> str:
    """清除 ``image_info`` 中与当前图像子块正文完全重复的 ``caption`` 或 ``ocr_text``，避免上下文重复拼接。"""
    if not raw or not recognized or chunk_type not in IMAGE_CHILD_TYPES:
        return raw
    try:
        infos = image_infos(raw)
    except ValueError:
        return raw
    changed = False
    for info in infos:
        if chunk_type in {"image_caption", "image_vector"} and info.caption == recognized:
            info.caption = ""
            changed = True
        elif chunk_type in {"image_ocr", "image_vector"} and info.ocr_text == recognized:
            info.ocr_text = ""
            changed = True
    return json.dumps([i.to_dict() for i in infos], ensure_ascii=False, separators=(",", ":")) if changed else raw


def filter_image_info_by_content_urls(content: str, raw: str) -> str:
    """仅保留实际在 ``content`` 正文（Markdown 或 HTML ``<img>``）中被引用的 ``image_info`` 条目。"""
    if not raw:
        return ""
    try:
        infos = image_infos(raw)
    except ValueError:
        return ""
    urls = {match[2] for match in _MARKDOWN_IMAGE.finditer(content)}
    urls.update(match["src"].strip() for match in _HTML_IMAGE.finditer(content))
    filtered = [info.to_dict() for info in infos if _image_info_urls(info) & urls]
    return json.dumps(filtered, ensure_ascii=False, separators=(",", ":")) if filtered else ""


def prune_markdown_images_by_image_info(content: str, raw: str) -> str:
    """裁剪正文中不在允许 ``image_info`` 集合内的 Markdown 图片引用，并收拢多余空行。"""
    try:
        allowed = {url for info in image_infos(raw) for url in _image_info_urls(info)} if raw else set()
    except ValueError:
        allowed = set()
    pruned = _MARKDOWN_IMAGE.sub(lambda match: match[0] if match[2] in allowed else "", content)
    return re.sub(r"\n{3,}", "\n\n", pruned).strip()


def enrich_content_with_image_info_for_chat(content: str, raw: str) -> str:
    """在正文每处已匹配的 Markdown / HTML 图片标记之后，以引用块形式内联追加图表说明与 OCR 文本。"""
    try:
        infos = image_infos(raw)
    except ValueError:
        return content
    by_url = {key: info for info in infos for key in (info.url, info.original_url) if key}
    injections = []
    for pattern in (_MARKDOWN_IMAGE, _HTML_IMAGE):
        for match in pattern.finditer(content):
            url = match["src"].strip() if pattern is _HTML_IMAGE else match[2]
            info = by_url.get(url)
            if info is None:
                continue
            notes = [label + text.strip() for label, text in
                     (("**Image caption:** ", info.caption), ("**Image text (OCR):** ", info.ocr_text)) if text.strip()]
            if notes:
                injections.append((match.end(), "\n\n> " + "\n\n".join(notes).replace("\n", "\n> ")))
    # 所有插入偏移均基于原始 content 计算，逆序回写以确保已注入的 OCR 文本不会被再次当作图片标记扫描。
    for pos, text in sorted(injections, key=lambda item: item[0], reverse=True):
        content = content[:pos] + text + content[pos:]
    return content


# ---------------------------------------------------------------------------
# 内部两级子块扫描与弱页定位补全辅助函数
# ---------------------------------------------------------------------------


def _image_info_urls(info: ImageInfo) -> set[str]:
    """返回单条 ``ImageInfo`` 所含全部非空地址（托管 ``url`` 与 ``original_url``）。"""
    return set(filter(None, (info.url, info.original_url)))


def _weak_page(loc: SourceLocator) -> bool:
    """判定 PDF 定位是否缺少精确 ``bbox`` 且引用文本为空或仅为图片标记（需要用图表 OCR/Caption 补全）。"""
    return loc.type == "pdf" and loc.page > 0 and not loc.bbox and (
        not loc.quote.strip() or loc.quote.strip().startswith("![")
    )


def _clean_quote(text: str) -> str:
    """清洗图表子块文本中的 Markdown 链接/图片与 HTML 标签，折叠空白并截断至 300 字符作为定位摘录。"""
    text = re.sub(r"!\[[^\]\n]*\]\([^)\n]*\)", " ", text)
    text = re.sub(r"\[([^\]\n]*)\]\([^)\n]*\)", r"\1", text)
    text = re.sub(r"</?[a-zA-Z][^>\n]*>|<!--.*?-->", " ", text)
    return re.sub(r"[ \t\n\f\r]+", " ", html.unescape(text)).strip()[:300]


def _with_page_quotes(row: SearchResult, pages: dict[int, str], kb_id: str, knowledge_id: str) -> SearchResult:
    """将按页聚合的图表摘录回填至弱页级 PDF ``SourceLocator``；对已合并结果递归更新其原始 ``citation_sources``。"""
    if row.content_rewritten and row.citation_sources:
        # 合并结果的顶层 source_locators 会在 dataclass 重建时重新派生；
        # 因此直接富化已核实的原始 citation_sources，同时严格隔离不同文献的相同页码。
        sources = tuple(_with_page_quotes(s, pages, kb_id, knowledge_id) for s in row.citation_sources)
        if any(new is not old for new, old in zip(sources, row.citation_sources)):
            return replace(row, citation_sources=sources)
        return row
    if not row.source_locators or (row.knowledge_base_id, row.knowledge_id) != (kb_id, knowledge_id):
        return row
    locs = tuple(replace(loc, quote=pages[loc.page]) if _weak_page(loc) and loc.page in pages else loc
                 for loc in row.source_locators)
    return replace(row, source_locators=locs) if locs != row.source_locators else row


async def _collect_child_evidence(
    repo: ChunkChildrenRepository, targets: dict[tuple[str, str, str], None], *, require_index_ready: bool,
    check_cancelled: Callable[[], None] | None = None,
) -> tuple[dict[tuple[str, str, str], dict[str, ImageInfo]], dict[tuple[str, str, str], dict[int, str]]]:
    """批量读取目标分块的直接子块及文本子块下的二级子块，聚合 ``ImageInfo`` 与按页索引的图表摘录。"""
    if not targets:
        return {}, {}
    infos: dict[tuple[str, str, str], dict[str, ImageInfo]] = defaultdict(dict)
    pages: dict[tuple[str, str, str], dict[int, str]] = defaultdict(dict)
    text_parents: dict[tuple[str, str, str], tuple[str, str, str]] = {}

    def collect(target: tuple[str, str, str], child: SearchChunk) -> None:
        if child.chunk_type not in {"image_ocr", "image_caption"}:
            return
        quote = _clean_quote(child.source.text)
        for loc in child.source.source_locators or ():
            if loc.type == "pdf" and loc.page > 0 and quote:
                if child.chunk_type == "image_ocr" or loc.page not in pages[target]:
                    pages[target][loc.page] = quote
        if not child.source.image_info:
            return
        try:
            items = image_infos(child.source.image_info)
        except ValueError:
            return
        for info in items:
            key = info.url or info.original_url
            if not key:
                continue
            existing = infos[target].setdefault(key, info)
            if info.caption:
                existing.caption = info.caption
            if info.ocr_text:
                existing.ocr_text = info.ocr_text

    async def children(ids: Sequence[str]) -> Sequence[SearchChunk]:
        if check_cancelled is not None:
            check_cancelled()
        try:
            return await repo.list_chunks_by_parent_ids(ids)
        except Exception:
            logger.warning("failed to read child image evidence", exc_info=True)
            return ()

    def parent_key(child: SearchChunk) -> tuple[str, str, str]:
        return (child.source.knowledge_base_id, child.source.knowledge_id, child.source.parent_chunk_id or "")

    def usable(child: SearchChunk) -> bool:
        return child.is_enabled and (not require_index_ready or child.index_status not in {"processing", "failed"})

    for child in await children(list(dict.fromkeys(key[2] for key in targets))):
        target = parent_key(child)
        if target not in targets or not usable(child):
            continue
        if child.chunk_type == "text":
            text_parents[(target[0], target[1], child.source.chunk_id)] = target
        else:
            collect(target, child)
    if text_parents:
        for child in await children(list(dict.fromkeys(key[2] for key in text_parents))):
            target = text_parents.get(parent_key(child))
            if target is not None and usable(child):
                collect(target, child)
    return infos, pages
