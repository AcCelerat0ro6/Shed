"""Image identity and two-level child evidence for hydrated search results."""

from __future__ import annotations

import html
import json
import logging
import re
from collections import defaultdict
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import asdict, dataclass, replace
from typing import TypeVar

from .retriever import MatchType
from .imageprep import ImageLimits, prepare_image
from .search import ImageSearchResult, MatchedImage, SearchResult, SourceLocator
from .search_result_repository import ChunkChildrenRepository, SearchChunk

logger = logging.getLogger(__name__)
IMAGE_CHILD_TYPES = frozenset({"image_ocr", "image_caption", "image_vector"})
MAX_CONTEXT_IMAGES = 3
METADATA_KEPT_BY = "kept_by"
KEPT_BY_IMAGE_VECTOR = "image_vector"
VISION_IMAGE_LIMITS = ImageLimits(max_bytes=5_000_000, mime_types=("image/png", "image/jpeg", "image/webp", "image/gif"))
_SearchHit = TypeVar("_SearchHit", bound=SearchResult | None)
_MARKDOWN_IMAGE = re.compile(r"!\[([^\]]*)\]\(([^)]+)\)")
_HTML_IMAGE = re.compile(r"""<img\b([^>]*?)\ssrc\s*=\s*['"]([^'"]+)['"]([^>]*)>""", re.I | re.ASCII)


@dataclass(slots=True)
class ImageInfo:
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
        return self.url.strip() or self.original_url.strip()

    def to_dict(self) -> dict:
        return {k: v for k, v in asdict(self).items() if k not in ("attrs", "sha256") or v}


def image_infos(raw: str) -> list[ImageInfo]:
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


def capture_image_evidence(row: SearchResult) -> SearchResult:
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
    if row is None:
        return False
    metadata = row.metadata or {}
    return (bool(row.matched_images) or row.chunk_type == "image_vector" or
            metadata.get("image_vector_match") == "true" or metadata.get(METADATA_KEPT_BY) == KEPT_BY_IMAGE_VECTOR)


def inherit_image_evidence(kept: SearchResult, dropped: SearchResult | None) -> SearchResult:
    """Return the retained row with the original image identities of both hits."""
    if kept is None or not is_image_evidence(dropped):
        return kept
    kept = ImageSearchResult.from_result(capture_image_evidence(kept))
    refs = dict.fromkeys((*kept.matched_images, *capture_image_evidence(dropped).matched_images))
    return replace(kept, matched_images=tuple(refs), metadata={**(kept.metadata or {}), "image_vector_match": "true"})


def is_kept_outside_top_k(row: SearchResult | None) -> bool:
    return row is not None and bool((row.metadata or {}).get(METADATA_KEPT_BY))


def top_k_keeping_kept(results: Sequence[_SearchHit], k: int) -> list[_SearchHit]:
    ranked: list[_SearchHit] = []
    kept: list[_SearchHit] = []
    for row in results:
        if is_kept_outside_top_k(row):
            kept.append(row)
        elif k < 0 or len(ranked) < k:
            ranked.append(row)
    return ranked + kept


async def context_images(results: Sequence[SearchResult], read: Callable[[SearchResult], Awaitable[bytes]] | None,
                         max_images: int = MAX_CONTEXT_IMAGES) -> tuple[list[str], list[int]]:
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


def clear_image_info_text_matching_body(raw: str, recognized: str, chunk_type: str) -> str:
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


def _image_info_urls(info: ImageInfo) -> set[str]:
    return set(filter(None, (info.url, info.original_url)))


def filter_image_info_by_content_urls(content: str, raw: str) -> str:
    if not raw:
        return ""
    try:
        infos = image_infos(raw)
    except ValueError:
        return ""
    urls = {match[2] for match in _MARKDOWN_IMAGE.finditer(content)}
    urls.update(match[2].strip() for match in _HTML_IMAGE.finditer(content))
    filtered = [info.to_dict() for info in infos if _image_info_urls(info) & urls]
    return json.dumps(filtered, ensure_ascii=False, separators=(",", ":")) if filtered else ""


def prune_markdown_images_by_image_info(content: str, raw: str) -> str:
    try:
        allowed = {url for info in image_infos(raw) for url in _image_info_urls(info)} if raw else set()
    except ValueError:
        allowed = set()
    pruned = _MARKDOWN_IMAGE.sub(lambda match: match[0] if match[2] in allowed else "", content)
    return re.sub(r"\n{3,}", "\n\n", pruned).strip()


def enrich_content_with_image_info_for_chat(content: str, raw: str) -> str:
    try:
        infos = image_infos(raw)
    except ValueError:
        return content
    by_url = {key: info for info in infos for key in (info.url, info.original_url) if key}
    injections = []
    for pattern in (_MARKDOWN_IMAGE, _HTML_IMAGE):
        for match in pattern.finditer(content):
            url = match[2].strip() if pattern is _HTML_IMAGE else match[2]
            info = by_url.get(url)
            if info is None:
                continue
            notes = [label + text.strip() for label, text in
                     (("**Image caption:** ", info.caption), ("**Image text (OCR):** ", info.ocr_text)) if text.strip()]
            if notes:
                injections.append((match.end(), "\n\n> " + "\n\n".join(notes).replace("\n", "\n> ")))
    # All positions refer to the original content. Never scan injected OCR as markup.
    for pos, text in sorted(injections, key=lambda item: item[0], reverse=True):
        content = content[:pos] + text + content[pos:]
    return content


def _weak_page(loc: SourceLocator) -> bool:
    return loc.type == "pdf" and loc.page > 0 and not loc.bbox and (
        not loc.quote.strip() or loc.quote.strip().startswith("![")
    )


def _clean_quote(text: str) -> str:
    text = re.sub(r"!\[[^\]\n]*\]\([^)\n]*\)", " ", text)
    text = re.sub(r"\[([^\]\n]*)\]\([^)\n]*\)", r"\1", text)
    text = re.sub(r"</?[a-zA-Z][^>\n]*>|<!--.*?-->", " ", text)
    return re.sub(r"[ \t\n\f\r]+", " ", html.unescape(text)).strip()[:300]


def _with_page_quotes(row: SearchResult, pages: dict[int, str], kb_id: str, knowledge_id: str) -> SearchResult:
    if row.content_rewritten and row.citation_sources:
        # Rewritten locators are derived on every dataclass replacement. Enrich
        # the verified sources themselves, keeping equal page numbers in other documents separate.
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


async def collect_scoped_image_info(
    repo: ChunkChildrenRepository, targets: dict[tuple[str, str, str], None], *,
    check_cancelled: Callable[[], None] | None = None,
) -> dict[tuple[str, str, str], str]:
    """Collect current image metadata for the matched text children and their descendants."""
    infos, _ = await _collect_child_evidence(repo, targets, require_index_ready=False, check_cancelled=check_cancelled)
    return {target: json.dumps([item.to_dict() for item in items.values()], ensure_ascii=False,
                               separators=(",", ":")) for target, items in infos.items()}


async def enrich_image_info(repo: ChunkChildrenRepository, results: list[SearchResult]) -> list[SearchResult]:
    """Read direct children once and text grandchildren once. Disabled rows never contribute evidence."""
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
