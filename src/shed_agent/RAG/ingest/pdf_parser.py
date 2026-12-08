"""Prepare a local research PDF through the source-index boundary."""

from __future__ import annotations

import asyncio
import os
from collections import defaultdict
from collections.abc import Iterator
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from functools import partial
from hashlib import sha256
from multiprocessing import get_context
from pathlib import Path
from threading import Lock
from typing import TYPE_CHECKING, TypeVar

from ..search import SourceLocator
from .inline_images import has_unresolved_inline_image
from .models import BBox, ExtractedImage, PDFParseError, PDFParseOptions, PreparedPDFDocument, SourceBlock, StoredImage
from .source_remap import TextEdit, remap_source_blocks, rewrite_markdown
from .storage import PDFInput, read_pdf_input, store_document
from .text_cleaner import (
    FIGURE_CAPTION,
    PageSections,
    TextBlock,
    TextLine,
    classify_column,
    clean_pages,
    figure_region,
    format_sections,
    has_figure_line_spacing,
    is_chart_debris_line,
    is_column_prose,
    is_figure_interior_line,
    is_in_figure_label_area,
    is_prose_paragraph,
    is_table_caption,
    merge_orphan_punctuation_lines,
    sanitize_block_text,
    union_bbox,
)

if TYPE_CHECKING:
    from pymupdf import Document, Page

    from .image_filters import PositionedImage

_LayoutItem = TypeVar("_LayoutItem", bound="TextBlock | PositionedImage")
_pool_lock = Lock()
_default_pool: ProcessPoolExecutor | None = None


def _default_pdf_executor() -> ProcessPoolExecutor:
    global _default_pool
    with _pool_lock:
        if _default_pool is None:
            _default_pool = ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1), mp_context=get_context("spawn"))
        return _default_pool


@dataclass(slots=True)
class _ParsedPage:
    number: int
    kind: str
    image_area_ratio: float
    bounds: BBox
    body_font_size: float | None = None
    blocks: list[TextBlock] = field(default_factory=list)
    bitmap_bounds: tuple[BBox, ...] = ()
    drawing_clusters: tuple[BBox, ...] = ()
    layout_lines: tuple[TextLine, ...] = ()
    figure_labels: dict[int, list[TextLine]] = field(default_factory=dict)
    images: list[PositionedImage] = field(default_factory=list)
    sections: PageSections = PageSections()
    two_columns: bool = False

    @property
    def retained_blocks(self) -> list[TextBlock]:
        return [block for block in self.blocks if block.index not in self.sections.excluded]


def _classify_page(image_area_ratio: float, text_len: int, options: PDFParseOptions) -> str:
    if options.force_scanned or image_area_ratio >= options.scan_image_area_ratio:
        return "scanned"
    if text_len < options.scan_min_chars_per_page and image_area_ratio >= options.low_text_image_ratio:
        return "scanned"
    return "text"


def _order_in_bands(
    items: list[_LayoutItem], bounds: BBox, options: PDFParseOptions, *,
    two_columns: bool, spanning_tops: dict[int, float] | None = None,
) -> list[_LayoutItem]:
    # An uncaptioned image goes immediately before the first block below its bottom.
    def reading_key(item: _LayoutItem) -> tuple[float, bool, float]:
        is_text = isinstance(item, TextBlock)
        return round(item.bbox[1] if is_text else item.bbox[3] - 3, 1), is_text, item.bbox[0]

    if not two_columns:
        return sorted(items, key=reading_key)

    full_images = [
        item.bbox for item in items if not isinstance(item, TextBlock) and classify_column(item.bbox, bounds, options) == "full"
    ]
    positioned = []
    for item in items:
        column = classify_column(item.bbox, bounds, options)
        band_top = item.bbox[1]
        if isinstance(item, TextBlock):
            if spanning_tops and item.index in spanning_tops:
                column = "full"
                band_top = min(band_top, spanning_tops[item.index])
            elif is_table_caption(item.lines[0].text) or FIGURE_CAPTION.match(item.lines[0].text):
                matched_above = [
                    image for image in full_images
                    if item.bbox[0] >= image[0] - 4 and item.bbox[2] <= image[2] + 4
                    and 0 <= image[1] - item.bbox[3] <= 2.5 * item.lines[-1].visual_height
                ]
                matched_below = [
                    image for image in full_images
                    if item.bbox[0] >= image[0] - 4 and item.bbox[2] <= image[2] + 4
                    and 0 <= item.bbox[1] - image[3] <= 3.5 * item.lines[0].visual_height
                ]
                if matched_above:
                    column = "full"
                elif matched_below:
                    column = "full"
                    band_top = min(band_top, min(image[1] for image in matched_below))
        # Spanning images and their titles/captions divide bands at their top.
        top = round(band_top, 1)
        positioned.append(((top, isinstance(item, TextBlock), item.bbox[0]), column, item))
    bands = []
    current: list[tuple[str, _LayoutItem]] = []
    for _, column, item in sorted(positioned, key=lambda entry: entry[0]):
        if column == "full":
            bands.extend((current, [(column, item)]))
            current = []
        else:
            current.append((column, item))
    bands.append(current)
    return [item for band in bands for _, item in sorted(band, key=lambda pair: (pair[0], reading_key(pair[1])))]


def _chart_label(line: TextLine, clusters: tuple[BBox, ...]) -> bool:
    if is_chart_debris_line(line.text):
        return True
    if not clusters or not is_figure_interior_line(line.text):
        return False
    x = (line.bbox[0] + line.bbox[2]) / 2
    y = (line.bbox[1] + line.bbox[3]) / 2
    return any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in clusters)


def _prose_columns(
    block: TextBlock, bounds: BBox, clusters: tuple[BBox, ...], options: PDFParseOptions,
) -> set[str]:
    # A PyMuPDF block can contain both columns when their baselines nearly align.
    columns = set()
    by_column: dict[str, list[str]] = defaultdict(list)
    for line in block.lines:
        if FIGURE_CAPTION.match(line.text):
            break
        if _chart_label(line, clusters):
            continue
        col = classify_column(line.bbox, bounds, options)
        if is_column_prose(line.text):
            columns.add(col)
        if col in ("left", "right"):
            by_column[col].append(line.text)
    for col, texts in by_column.items():
        if len(texts) >= 2 and is_prose_paragraph(" ".join(texts)):
            columns.add(col)
    return columns


def _split_cross_column_blocks(
    blocks: list[TextBlock], bounds: BBox, options: PDFParseOptions,
) -> list[TextBlock]:
    """Split PyMuPDF blocks that merged left- and right-column lines across the gutter."""
    next_index = max((block.index for block in blocks), default=0) + 1
    result: list[TextBlock] = []
    for block in blocks:
        tagged = [(classify_column(line.bbox, bounds, options), line) for line in block.lines]
        sides = {col for col, _ in tagged}
        if not ({"left", "right"} <= sides):
            result.append(block)
            continue
        emitted = 0
        run: list[tuple[str, TextLine]] = []

        def flush_run(items: list[tuple[str, TextLine]]) -> None:
            nonlocal emitted, next_index
            if not items:
                return
            run_sides = {col for col, _ in items}
            groups = (
                [[line for col, line in items if col == wanted] for wanted in ("left", "right")]
                if {"left", "right"} <= run_sides
                else [[line for _, line in items]]
            )
            for lines in groups:
                if not lines:
                    continue
                idx = block.index if emitted == 0 else next_index
                if emitted > 0:
                    next_index += 1
                emitted += 1
                result.append(TextBlock(idx, lines, union_bbox([ln.bbox for ln in lines]), block.heading_level))

        for col, line in tagged:
            if col == "full":
                flush_run(run)
                run = []
                idx = block.index if emitted == 0 else next_index
                if emitted > 0:
                    next_index += 1
                emitted += 1
                result.append(TextBlock(idx, [line], line.bbox, block.heading_level))
            else:
                run.append((col, line))
        flush_run(run)
    return result


def _follows_chart_labels(lines: list[TextLine], caption: TextLine, clusters: tuple[BBox, ...]) -> bool:
    for line in reversed(lines):
        if _chart_label(line, clusters):
            return True
        if not is_figure_interior_line(line.text):
            break
    # A short label can occur below the drawing and above a tight caption
    # even if the chart's explicit tick marks were extracted into another block.
    return is_figure_interior_line(lines[-1].text) and any(
        box[0] < caption.bbox[2] and box[2] > caption.bbox[0] and box[3] <= caption.bbox[1] + 4
        and is_in_figure_label_area(lines[-1], box)
        for box in clusters
    )


def _split_at_captions(blocks: list[TextBlock], clusters: tuple[BBox, ...]) -> list[TextBlock]:
    """Ensure an image can be inserted immediately before its caption line."""
    next_index = max((block.index for block in blocks), default=0) + 1
    segments = []
    for block in blocks:
        start = 0
        for i, line in enumerate(block.lines[1:], 1):
            if FIGURE_CAPTION.match(line.text):
                previous = block.lines[i - 1]
                if (has_figure_line_spacing(previous, line)
                        and not previous.text.endswith(tuple(".。!?！？:：;；"))
                        and not _follows_chart_labels(block.lines[start:i], line, clusters)):
                    continue
                lines = block.lines[start:i]
                segments.append(TextBlock(block.index if start == 0 else next_index, lines, union_bbox([line.bbox for line in lines])))
                next_index += start > 0
                start = i
        if start:
            lines = block.lines[start:]
            segments.append(TextBlock(next_index, lines, union_bbox([line.bbox for line in lines])))
            next_index += 1
        else:
            segments.append(block)
    return segments


def _spanning_caption_tops(
    blocks: list[TextBlock], bounds: BBox, two_columns: bool,
    clusters: tuple[BBox, ...], bitmaps: tuple[BBox, ...], options: PDFParseOptions,
) -> dict[int, float]:
    if not two_columns:
        return {}
    full_bitmaps = [box for box in bitmaps if classify_column(box, bounds, options) == "full"]
    tops: dict[int, float] = {}
    for block in blocks:
        first = block.lines[0]
        if FIGURE_CAPTION.match(first.text):
            region = figure_region(first, blocks, bounds, True, clusters, options)
            if classify_column(region.window, bounds, options) == "full" and region.vector_box is not None:
                if classify_column(region.vector_box, bounds, options) == "full":
                    tops[block.index] = region.vector_box[1]
                    continue
            matched_below = [
                box for box in full_bitmaps
                if block.bbox[0] >= box[0] - 4 and block.bbox[2] <= box[2] + 4
                and 0 <= block.bbox[1] - box[3] <= 3.5 * first.visual_height
            ]
            if matched_below:
                tops[block.index] = min(box[1] for box in matched_below)
        elif is_table_caption(first.text):
            matched_above = [
                box for box in full_bitmaps
                if block.bbox[0] >= box[0] - 4 and block.bbox[2] <= box[2] + 4
                and 0 <= box[1] - block.bbox[3] <= 2.5 * block.lines[-1].visual_height
            ]
            if matched_above:
                tops[block.index] = block.bbox[1]
    return tops


def _parse_page(page: Page, options: PDFParseOptions) -> _ParsedPage:
    from . import pdf_backend

    bounds = pdf_backend.page_bounds(page)
    area = bounds.get_area()
    bitmaps = [pdf_backend.image_bbox(page, info["bbox"]) for info in pdf_backend.image_info(page)]
    image_area = sum(box.get_area() for box in bitmaps)
    coverage = image_area / area if area else 0.0
    blocks, body_size = [], None
    if not options.force_scanned and coverage < options.scan_image_area_ratio:
        blocks, body_size = pdf_backend.extract_visible_blocks(page, options)
    text_len = len("\n".join(block.text for block in blocks).strip())
    kind = _classify_page(coverage, text_len, options)
    number = page.number + 1
    parsed = _ParsedPage(number, kind, coverage, tuple(bounds))
    if kind == "text":
        parsed.body_font_size = body_size
        parsed.bitmap_bounds = tuple(tuple(box) for box in bitmaps if not box.is_empty)
        has_caption = any(FIGURE_CAPTION.match(line.text) for block in blocks for line in block.lines)
        if has_caption:
            parsed.drawing_clusters = pdf_backend.drawing_clusters(page)
        # Captions and chart labels can occupy opposite halves of a single-column page.
        columns = {
            column for block in blocks
            for column in _prose_columns(block, parsed.bounds, parsed.drawing_clusters, options)
        }
        parsed.two_columns = {"left", "right"} <= columns
        if parsed.two_columns:
            blocks = _split_cross_column_blocks(blocks, parsed.bounds, options)
        ordered = _order_in_bands(blocks, parsed.bounds, options, two_columns=parsed.two_columns)
        split_blocks = _split_at_captions(
            merge_orphan_punctuation_lines(ordered, parsed.bounds, options), parsed.drawing_clusters,
        )
        spanning_tops = _spanning_caption_tops(
            split_blocks, parsed.bounds, parsed.two_columns, parsed.drawing_clusters, parsed.bitmap_bounds, options,
        )
        parsed.blocks = (
            _order_in_bands(split_blocks, parsed.bounds, options, two_columns=parsed.two_columns, spanning_tops=spanning_tops)
            if spanning_tops else split_blocks
        )
        if options.render_vector_figures:
            # Keep pre-cleaning glyph geometry for crop fallback, never for emitted text.
            parsed.layout_lines = tuple(line for block in parsed.blocks for line in block.lines)
    return parsed


def _image_in_scope(page: _ParsedPage, options: PDFParseOptions, bbox: BBox) -> bool:
    from .image_filters import PositionedImage

    sections = page.sections
    if not sections.excluded and not sections.starts_excluded:
        return True
    if not page.blocks:
        return not sections.starts_excluded
    column = classify_column(bbox, page.bounds, options) if page.two_columns else "full"
    for block in page.blocks:
        side = classify_column(block.bbox, page.bounds, options) if page.two_columns else "full"
        if (column == "full" or side in (column, "full")) and bbox[1] < block.bbox[1] < bbox[3]:
            if block.index in sections.excluded:
                return False
    probe = PositionedImage(
        ExtractedImage(ref_path="", image_bytes=b"", mime_type="image/jpeg", sha256="", page=page.number, bbox=None, image_source_type=""),
        bbox,
    )
    spanning_tops = _spanning_caption_tops(
        page.blocks, page.bounds, page.two_columns, page.drawing_clusters, page.bitmap_bounds, options,
    )
    ordered = _order_in_bands(
        [*page.blocks, probe], page.bounds, options, two_columns=page.two_columns, spanning_tops=spanning_tops,
    )
    pos = ordered.index(probe)
    if pos == 0:
        return not sections.starts_excluded
    preceding = ordered[pos - 1]
    return isinstance(preceding, TextBlock) and preceding.index not in sections.excluded


def _ordered_page_items(page: _ParsedPage, options: PDFParseOptions) -> Iterator[TextBlock | PositionedImage]:
    captions: dict[int, list[PositionedImage]] = defaultdict(list)
    items: list[TextBlock | PositionedImage] = list(page.retained_blocks)
    spanning_tops = _spanning_caption_tops(
        page.retained_blocks, page.bounds, page.two_columns, page.drawing_clusters, page.bitmap_bounds, options,
    )
    needs_band_reorder = False
    for item in page.images:
        if item.caption_block is None:
            items.append(item)
            needs_band_reorder = True
        else:
            captions[item.caption_block].append(item)
            if page.two_columns and classify_column(item.bbox, page.bounds, options) == "full":
                previous = spanning_tops.get(item.caption_block, item.bbox[1])
                spanning_tops[item.caption_block] = min(previous, item.bbox[1])
                needs_band_reorder = True
    if needs_band_reorder:
        items = _order_in_bands(
            items, page.bounds, options, two_columns=page.two_columns, spanning_tops=spanning_tops,
        )
    for item in items:
        if isinstance(item, TextBlock):
            yield from captions.get(item.index, ())
        yield item


def _assemble_markdown(
    doc: Document, pages: list[_ParsedPage], file_hash: str, options: PDFParseOptions,
) -> tuple[str, tuple[SourceBlock, ...], list[tuple[int, ExtractedImage]]]:
    from .pdf_backend import displayed_bbox, render_jpeg

    entries: list[str] = []
    blocks: list[SourceBlock] = []
    image_refs: list[tuple[int, ExtractedImage]] = []
    offset = 0

    def append(text: str, locator: SourceLocator) -> None:
        nonlocal offset
        if entries:
            offset += 2
        blocks.append(SourceBlock(start=offset, end=offset + len(text), locator=locator))
        entries.append(text)
        offset += len(text)

    def append_image(image: ExtractedImage) -> None:
        name = image.ref_path.rsplit("/", 1)[-1]
        prefix = f"![{name}]("
        append(prefix + image.ref_path + ")", SourceLocator(
            type="pdf", page=image.page, bbox=image.bbox, mapping="exact", source_hash=file_hash,
            source_id=f"pdf:{image.page}:{name}" if image.bbox is not None else "",
        ))
        image_refs.append((blocks[-1].start + len(prefix), image))

    for page in pages:
        pdf_page = doc[page.number - 1]
        if page.kind == "scanned":
            if not page.sections.starts_excluded:
                jpeg = render_jpeg(pdf_page, options)
                append_image(ExtractedImage(
                    ref_path=f"images/page_{page.number}.jpg", image_bytes=jpeg, mime_type="image/jpeg",
                    sha256=sha256(jpeg).hexdigest(), page=page.number, bbox=None, image_source_type="scanned_pdf",
                ))
            continue
        for block in _ordered_page_items(page, options):
            if not isinstance(block, TextBlock):
                append_image(block.image)
                continue
            append(block.text, SourceLocator(
                type="pdf", page=page.number, bbox=displayed_bbox(pdf_page, block.bbox), mapping="exact",
                source_id=f"pdf:{page.number}:{block.index}", source_hash=file_hash,
            ))
    return "\n\n".join(entries), tuple(blocks), image_refs


def parse_pdf(
    source: PDFInput, options: PDFParseOptions | None = None, *,
    file_hash: str | None = None, storage_root: str | Path | None = None,
) -> PreparedPDFDocument:
    """Prepare a PDF path, bytes or binary stream. Use a worker process for concurrent calls.

    Set LOCAL_STORAGE_BASE_DIR for both the parser and the retrieval image reader.
    storage_root can override it for callers managing a separate local store.
    """
    from . import pdf_backend
    from .image_filters import extract_embedded_images, extract_vector_figures

    options = options or PDFParseOptions()
    data = read_pdf_input(source)
    digest = sha256(data).hexdigest()
    if file_hash is not None and file_hash.lower() != digest:
        raise PDFParseError("supplied SHA-256 does not match PDF bytes")

    with pdf_backend.open_pdf(data) as doc:
        # Pass 1: classify pages and determine which sections survive cleanup.
        pages = [_parse_page(page, options) for page in doc]
        text_pages = [page for page in pages if page.kind == "text"]
        clean_pages(text_pages, options)
        metadata_title = sanitize_block_text((doc.metadata or {}).get("title") or "", normalize_nfkc=options.normalize_nfkc).strip()
        title, sections = format_sections([page.blocks for page in pages], options, metadata_title, pages[0].bounds)
        for page, page_sections in zip(pages, sections, strict=True):
            page.sections = page_sections

        # Pass 2: excluded pages and regions do not enter the image quota or repeat counts.
        scopes = {
            page.number: partial(_image_in_scope, page, options) for page in text_pages
            if page.retained_blocks or (not page.blocks and not page.sections.starts_excluded)
        }
        embedded = extract_embedded_images(doc, scopes, options) if options.extract_embedded_images else {}
        for page in text_pages:
            if page.number not in scopes:
                continue
            page.images = embedded.get(page.number, [])
            if options.render_vector_figures:
                page.images.extend(extract_vector_figures(
                    doc[page.number - 1], page.retained_blocks, page.layout_lines, page.images, options,
                    clusters=page.drawing_clusters, labels=page.figure_labels,
                    two_columns=page.two_columns, in_scope=scopes[page.number],
                ))

        # Pass 3: assemble normalized Markdown and its source ranges together.
        parsed, source_blocks, refs = _assemble_markdown(doc, pages, digest, options)

    # WeKnora's pre-chunker boundary: store, rewrite, reject unresolved inline
    # images, build the final source index and bind each image to that index.
    with store_document(data, digest, [image for _, image in refs], storage_root) as (original_path, urls):
        edits = [TextEdit(at, at + len(image.ref_path), urls[image.ref_path]) for at, image in refs]
        markdown = rewrite_markdown(parsed, edits)
        if has_unresolved_inline_image(markdown):
            raise PDFParseError("unresolved inline image base64 payload remains before chunking")
        source_blocks = remap_source_blocks(source_blocks, edits)
        images = []
        block_i, delta = 0, 0
        for (at, image), edit in zip(refs, edits, strict=True):
            serving_at = at + delta
            while source_blocks[block_i].end <= serving_at:
                block_i += 1
            images.append(StoredImage(
                original_ref=image.ref_path, serving_url=edit.replacement, mime_type=image.mime_type,
                sha256=image.sha256, image_source_type=image.image_source_type, caption_hint=image.caption_hint,
                source_locators=(source_blocks[block_i].locator,),
            ))
            delta += len(edit.replacement) - (edit.end - edit.start)

        return PreparedPDFDocument(
            markdown=markdown, source_blocks=source_blocks, images=tuple(images), file_hash=digest,
            metadata={
                "title": title, "page_count": len(pages), "scanned_page_count": len(pages) - len(text_pages),
                "text_page_count": len(text_pages), "original_path": original_path,
                "embedded_image_count": sum(image.image_source_type == "pdf_embedded" for image in images),
                "vector_figure_count": sum(image.image_source_type == "pdf_vector_figure" for image in images),
                "pages": tuple({"page": p.number, "kind": p.kind, "image_area_ratio": p.image_area_ratio,
                                "body_font_size": p.body_font_size} for p in pages),
            },
        )


async def parse_pdf_async(
    source: PDFInput, options: PDFParseOptions | None = None, *, executor: ProcessPoolExecutor | None = None,
    file_hash: str | None = None, storage_root: str | Path | None = None,
) -> PreparedPDFDocument:
    """Isolate MuPDF in a shared bounded process pool or a caller-owned pool."""
    if executor is not None and not isinstance(executor, ProcessPoolExecutor):
        raise TypeError("PDF parsing requires a ProcessPoolExecutor")
    if not isinstance(source, (str, Path, bytes)):
        source = await asyncio.to_thread(read_pdf_input, source)
    parse = partial(parse_pdf, source, options, file_hash=file_hash, storage_root=storage_root)
    return await asyncio.get_running_loop().run_in_executor(executor if executor is not None else _default_pdf_executor(), parse)
