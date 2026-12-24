"""PDF 文献解析统一入口与本地 PyMuPDF 多栏版面解析引擎模块。

本模块提供双引擎调度总入口及完整的本地离线解析管线：
1. **统一调度入口（``parse_pdf`` / ``parse_pdf_async``）**：
   按 ``options.parser`` > 环境变量/.env ``PDF_PARSER_BACKEND`` > 默认 ``mineru`` 路由至主力云端
   MinerU 后端或本地 PyMuPDF 后端；异步模式下 MinerU 走原生 ``httpx.AsyncClient``，PyMuPDF 在
   ``spawn`` 进程池中隔离运行以防阻塞事件循环；
2. **本地 PyMuPDF 三遍解析管线（``parse_pdf_pymupdf``）**：
   - 第一遍：逐页扫描判断扫描页/文本页、识别三线表、双栏判定与跨栏拆分、按阅读带重排并完成清洗与章节裁剪；
   - 第二遍：在保留章节范围内执行嵌入式位图提取、图注锚定与矢量图表裁剪渲染；
   - 第三遍：执行展示公式重建、折行链接恢复、段落级源码定位对齐、资产原子落盘与内联载荷守卫校验。"""

from __future__ import annotations

import asyncio
import os
from collections import defaultdict
from collections.abc import Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from functools import partial
from hashlib import sha256
from itertools import groupby
from multiprocessing import get_context
from pathlib import Path
import re
from statistics import median
from threading import Lock
from typing import TYPE_CHECKING, TypeVar

from ..retrieval.search import SourceLocator
from .inline_images import has_unresolved_inline_image
from .models import BBox, ExtractedImage, PDFParseError, PDFParseOptions, PreparedPDFDocument, SourceBlock, StoredImage
from .source_index import build_source_index
from .source_locator import VisualLine, page_blocks, remap_edited_page_blocks
from .source_remap import TextEdit, remap_source_blocks, rewrite_markdown, rewritten_edit_starts
from .storage import PDFInput, read_pdf_input, read_verified_pdf_input, store_document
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
    inside_figure,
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


def parse_pdf(
    source: PDFInput, options: PDFParseOptions | None = None, *,
    file_hash: str | None = None, storage_root: str | Path | None = None,
) -> PreparedPDFDocument:
    """同步解析 PDF 文献（支持本地路径、字节或二进制流），默认路由至 MinerU 主力后端。

    后端选择优先级：``options.parser`` > 环境变量 / ``.env`` 中的 ``PDF_PARSER_BACKEND`` > 默认 ``"mineru"``。
    可通过 ``LOCAL_STORAGE_BASE_DIR`` 或 ``storage_root`` 统一指定本地原件与图表托管根目录。
    """
    from .mineru_parser import parse_pdf_mineru, resolve_parser_backend

    resolved_options = options or PDFParseOptions()
    backend = resolve_parser_backend(resolved_options)
    if backend == "mineru":
        return parse_pdf_mineru(source, resolved_options, file_hash=file_hash, storage_root=storage_root)
    return parse_pdf_pymupdf(source, resolved_options, file_hash=file_hash, storage_root=storage_root)


async def parse_pdf_async(
    source: PDFInput, options: PDFParseOptions | None = None, *, executor: ProcessPoolExecutor | None = None,
    file_hash: str | None = None, storage_root: str | Path | None = None,
) -> PreparedPDFDocument:
    """异步解析 PDF 文献：MinerU 分支采用原生异步 HTTP，PyMuPDF 分支通过进程池隔离执行。"""
    from .mineru_parser import parse_pdf_mineru_async, resolve_parser_backend

    if executor is not None and not isinstance(executor, ProcessPoolExecutor):
        raise TypeError("PDF parsing requires a ProcessPoolExecutor")
    resolved_options = options or PDFParseOptions()
    backend = resolve_parser_backend(resolved_options)
    if backend == "mineru":
        return await parse_pdf_mineru_async(source, resolved_options, file_hash=file_hash, storage_root=storage_root)
    if not isinstance(source, (str, Path, bytes)):
        source = await asyncio.to_thread(read_pdf_input, source)
    if resolved_options.mineru_api_token:
        # 本地解析进程不需要接收云端凭据。
        resolved_options = replace(resolved_options, mineru_api_token=None)
    parse = partial(parse_pdf_pymupdf, source, resolved_options, file_hash=file_hash, storage_root=storage_root)
    return await asyncio.get_running_loop().run_in_executor(executor if executor is not None else _default_pdf_executor(), parse)


def parse_pdf_pymupdf(
    source: PDFInput, options: PDFParseOptions | None = None, *,
    file_hash: str | None = None, storage_root: str | Path | None = None,
) -> PreparedPDFDocument:
    """使用本地 PyMuPDF 引擎执行三遍版面解析、图表提取与源码索引构建（离线/回退分支开关）。"""
    from . import pdf_backend
    from .image_filters import anchor_embedded_images, extract_embedded_images, extract_vector_figures

    options = options or PDFParseOptions()
    data, digest = read_verified_pdf_input(source, file_hash)

    with pdf_backend.open_pdf(data) as doc:
        # 第一遍：页面分类、噪声清洗、章节识别与参考文献/附录裁剪。
        pages = [_parse_page(page, options) for page in doc]
        text_pages = [page for page in pages if page.kind == "text"]
        metadata_title = sanitize_block_text((doc.metadata or {}).get("title") or "", normalize_nfkc=options.normalize_nfkc).strip()
        clean_pages(text_pages, options, metadata_title)
        title, sections = format_sections([page.blocks for page in pages], options, metadata_title, pages[0].bounds)
        for page, page_sections in zip(pages, sections, strict=True):
            page.sections = page_sections

        # 第二遍：被裁剪的页面与区域不计入图片配额，也不参与跨页重复统计。
        scopes = {
            page.number: partial(_image_in_scope, page, options) for page in text_pages
            if page.retained_blocks or (not page.blocks and not page.sections.starts_excluded)
        }
        embedded = extract_embedded_images(doc, scopes, options) if options.extract_embedded_images else {}
        for page in text_pages:
            if page.number not in scopes:
                continue
            page.images = anchor_embedded_images(embedded.get(page.number, []), page.retained_blocks)
            if options.render_vector_figures:
                page.images.extend(extract_vector_figures(
                    doc[page.number - 1], page.retained_blocks, page.layout_lines, page.images, options,
                    clusters=page.drawing_clusters, labels=page.figure_labels,
                    two_columns=page.two_columns, in_scope=scopes[page.number], rotated_figures=page.rotated_figures,
                    panel_figures=page.panel_figures,
                ))

        # 第三遍：同步拼装规范化 Markdown 与对应的源码定位区间。
        parsed, source_blocks, paragraph_blocks, refs = _assemble_markdown(doc, pages, digest, options)

    # 分块前边界契约：原子落盘原件与图片、重写链接、拦截残留内联 Base64，
    # 构建最终源码索引并将每张持久化图片精准绑定至对应定位器。
    with store_document(data, digest, [image for _, image in refs], storage_root) as (original_path, urls):
        edits = [TextEdit(at, at + len(image.ref_path), urls[image.ref_path]) for at, image in refs]
        markdown = rewrite_markdown(parsed, edits)
        if has_unresolved_inline_image(markdown, plain_pdf=True):
            raise PDFParseError("unresolved inline image base64 payload remains before chunking")
        source_blocks = remap_source_blocks(source_blocks, edits)
        stored = [
            StoredImage(
                original_ref=image.ref_path, serving_url=edit.replacement, mime_type=image.mime_type,
                sha256=image.sha256, image_source_type=image.image_source_type, caption_hint=image.caption_hint,
            ) for (_, image), edit in zip(refs, edits, strict=True)
        ]
        index, images = build_source_index(
            markdown, remap_source_blocks(paragraph_blocks, edits), markdown, stored,
            image_offsets=rewritten_edit_starts(edits),
        )

        return PreparedPDFDocument(
            markdown=markdown, source_blocks=source_blocks, images=images, file_hash=digest, source_index=index,
            metadata={
                "parser": "pymupdf",
                "title": title, "page_count": len(pages), "scanned_page_count": len(pages) - len(text_pages),
                "text_page_count": len(text_pages), "original_path": original_path,
                "embedded_image_count": sum(image.image_source_type == "pdf_embedded" for image in images),
                "vector_figure_count": sum(image.image_source_type == "pdf_vector_figure" for image in images),
                "equation_image_count": sum(image.image_source_type == "pdf_equation" for image in images),
                "pages": tuple({"page": p.number, "kind": p.kind, "image_area_ratio": p.image_area_ratio,
                                "body_font_size": p.body_font_size} for p in pages),
            },
        )


@dataclass(slots=True)
class _ParsedPage:
    """单页 PDF 在三遍本地解析管线中流转的中间版面状态容器。"""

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
    rotated_figures: dict[int, BBox] = field(default_factory=dict)
    panel_figures: dict[int, tuple[BBox, tuple[BBox, ...]]] = field(default_factory=dict)
    images: list[PositionedImage] = field(default_factory=list)
    sections: PageSections = PageSections()
    two_columns: bool = False

    @property
    def retained_blocks(self) -> list[TextBlock]:
        return [block for block in self.blocks if block.index not in self.sections.excluded]


def _parse_page(page: Page, options: PDFParseOptions) -> _ParsedPage:
    """提取单页位图覆盖率、可见文本块、矢量绘图簇与表格横线，完成双栏判定、跨栏拆块与带状排序。"""
    from . import pdf_backend

    bounds = pdf_backend.page_bounds(page)
    area = bounds.get_area()
    bitmaps = [pdf_backend.image_bbox(page, info["bbox"]) for info in pdf_backend.image_info(page)]
    nonempty_bitmaps = tuple(tuple(box) for box in bitmaps if not box.is_empty)
    image_area = _rectangles_union_area(nonempty_bitmaps)
    coverage = image_area / area if area else 0.0
    blocks, body_size = [], None
    if not options.force_scanned:
        blocks, body_size = pdf_backend.extract_visible_blocks(page, options)
    text_len = len("\n".join(block.raw_text for block in blocks).strip())
    kind = _classify_page(
        coverage, text_len, options,
        has_text_outside_images=coverage >= options.scan_image_area_ratio and _has_text_outside_images(blocks, nonempty_bitmaps),
    )
    number = page.number + 1
    parsed = _ParsedPage(number, kind, coverage, tuple(bounds))
    if kind == "text":
        parsed.body_font_size = body_size
        parsed.bitmap_bounds = nonempty_bitmaps
        has_caption = any(FIGURE_CAPTION.match(line.text) for block in blocks for line in block.lines)
        if has_caption:
            parsed.drawing_clusters = pdf_backend.drawing_clusters(page)
        if any(is_table_caption(line.text) for block in blocks for line in block.lines):
            blocks = _reflow_ruled_tables(blocks, parsed.bounds, pdf_backend.spanning_rules(page, parsed.bounds, options))
        parsed.two_columns = _detect_two_columns(
            blocks, parsed.bounds, parsed.drawing_clusters, parsed.bitmap_bounds, options,
            body_size=body_size,
        )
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
            # 保留清洗前的原始字形几何供矢量图裁剪回退使用，不直接用于输出正文。
            parsed.layout_lines = tuple(line for block in parsed.blocks for line in block.lines)
    return parsed


def _classify_page(
    image_area_ratio: float, text_len: int, options: PDFParseOptions, *, has_text_outside_images: bool = False,
) -> str:
    """依据图像面积覆盖率、页内文字量与图外正文存在性判定页面为 ``scanned`` 或 ``text``。"""
    if options.force_scanned or (image_area_ratio >= options.scan_image_area_ratio and not has_text_outside_images):
        return "scanned"
    if text_len < options.scan_min_chars_per_page and image_area_ratio >= options.low_text_image_ratio:
        return "scanned"
    return "text"


def _has_text_outside_images(blocks: list[TextBlock], bitmaps: tuple[BBox, ...]) -> bool:
    """检测大面积位图之外是否存在真实散文行或图注，避免将含大图的图文混排页误判为纯扫描页。"""
    if not bitmaps:
        return False
    prose_lines = 0
    for block in blocks:
        for line in block.lines:
            if line.vertical:
                continue
            caption = FIGURE_CAPTION.match(line.text)
            if not caption and not is_column_prose(line.text):
                continue
            x0, y0, x1, y1 = line.bbox
            if any(left < x1 and x0 < right and top < y1 and y0 < bottom for left, top, right, bottom in bitmaps):
                continue
            if caption:
                return True
            prose_lines += 1
            if prose_lines >= 2:
                return True
    return False


def _rectangles_union_area(boxes: Sequence[BBox]) -> float:
    """通过扫描线算法计算轴对齐图像矩形集合的精确并集面积，防止多图层叠加重复累加误判扫描页。"""
    valid = list({
        (round(x0, 2), round(y0, 2), round(x1, 2), round(y1, 2))
        for x0, y0, x1, y1 in boxes
        if x1 > x0 and y1 > y0
    })
    if not valid:
        return 0.0
    if len(valid) == 1:
        x0, y0, x1, y1 = valid[0]
        return (x1 - x0) * (y1 - y0)
    xs = sorted({x for box in valid for x in (box[0], box[2])})
    total = 0.0
    for left, right in zip(xs, xs[1:]):
        width = right - left
        if width <= 0:
            continue
        intervals = sorted((y0, y1) for x0, y0, x1, y1 in valid if x0 <= left and right <= x1)
        if not intervals:
            continue
        cur_y0, cur_y1 = intervals[0]
        height = 0.0
        for y0, y1 in intervals[1:]:
            if y0 <= cur_y1:
                cur_y1 = max(cur_y1, y1)
            else:
                height += cur_y1 - cur_y0
                cur_y0, cur_y1 = y0, y1
        height += cur_y1 - cur_y0
        total += width * height
    return total


def _detect_two_columns(
    blocks: list[TextBlock], bounds: BBox, clusters: tuple[BBox, ...],
    bitmaps: tuple[BBox, ...], options: PDFParseOptions, *, body_size: float | None = None,
) -> bool:
    """结合左右半栏散文分布、全宽段落主导性与对侧图表并排关系，判定当前页是否为双栏学术版面。"""
    page_w = bounds[2] - bounds[0]
    page_area = max(1.0, page_w * (bounds[3] - bounds[1]))
    side_lines: dict[str, int] = {"left": 0, "right": 0}
    body_side_lines: dict[str, int] = {"left": 0, "right": 0}
    side_y_spans: dict[str, list[tuple[float, float]]] = {"left": [], "right": []}
    multiline_full_lines = 0
    has_any_full_prose = False

    for block in blocks:
        if block.is_table:
            continue
        cols = _prose_columns(block, bounds, clusters, options)
        if "full" in cols:
            full_prose = [
                ln for ln in block.lines
                if classify_column(ln.bbox, bounds, options) == "full"
                and not FIGURE_CAPTION.match(ln.text) and not is_table_caption(ln.text)
                and not _is_formula_or_table_fragment(ln.text)
                and is_column_prose(ln.text)
            ]
            if full_prose:
                has_any_full_prose = True
                if len(full_prose) >= 2 and (block.bbox[2] - block.bbox[0]) >= 0.52 * page_w and is_prose_paragraph(block.raw_text):
                    multiline_full_lines += len(full_prose)
            continue

        is_small_caption_font = (
            body_size is not None
            and max((ln.main_font_size for ln in block.lines), default=body_size) < 0.92 * body_size
        )
        is_true_paragraph = is_prose_paragraph(block.raw_text)
        if cols == {"left"} or cols == {"right"}:
            side = next(iter(cols))
            lane_lines = [ln for ln in block.lines if classify_column(ln.bbox, bounds, options) == side]
            prose = [ln for ln in lane_lines if not _chart_label(ln, clusters) and not _is_formula_or_table_fragment(ln.text)]
            count = max(1, len(prose))
            side_lines[side] += count
            if not is_small_caption_font and is_true_paragraph:
                body_side_lines[side] += sum(is_column_prose(ln.text) for ln in prose)
            side_y_spans[side].extend((ln.bbox[1], ln.bbox[3]) for ln in prose)
        elif {"left", "right"} <= cols:
            left_lns = [ln for ln in block.lines if classify_column(ln.bbox, bounds, options) == "left"]
            right_lns = [ln for ln in block.lines if classify_column(ln.bbox, bounds, options) == "right"]
            if left_lns and right_lns and max(ln.bbox[2] for ln in left_lns) <= min(ln.bbox[0] for ln in right_lns) + 2.0:
                side_lines["left"] += len(left_lns)
                side_lines["right"] += len(right_lns)
                if not is_small_caption_font and is_true_paragraph:
                    for side, lines in (("left", left_lns), ("right", right_lns)):
                        body_side_lines[side] += sum(
                            is_column_prose(ln.text) and not _is_formula_or_table_fragment(ln.text)
                            and not _chart_label(ln, clusters) for ln in lines
                        )
                side_y_spans["left"].append((min(ln.bbox[1] for ln in left_lns), max(ln.bbox[3] for ln in left_lns)))
                side_y_spans["right"].append((min(ln.bbox[1] for ln in right_lns), max(ln.bbox[3] for ln in right_lns)))

    # 1. 左右两侧均存在有效半栏散文
    if side_lines["left"] >= 1 and side_lines["right"] >= 1:
        if multiline_full_lines == 0:
            return True
        # 若同页存在大段通栏主正文，仅统计达到主正文字号的半栏散文，排除单栏页并排小字图注/脚注干扰
        return (
            body_side_lines["left"] >= 3
            and body_side_lines["right"] >= 3
            and (body_side_lines["left"] + body_side_lines["right"]) >= 0.6 * multiline_full_lines
        )

    # 2. 单侧有明确多行半栏正文 + 全页零通栏正文 + 对侧有严格居于半栏的并排图表/图注（如 ResNet 第 4 页）
    if not has_any_full_prose and multiline_full_lines == 0:
        for prose_side, opp_side in (("right", "left"), ("left", "right")):
            if side_lines[prose_side] < 4 or not side_y_spans[prose_side]:
                continue
            p_top = min(y0 for y0, _ in side_y_spans[prose_side])
            p_bot = max(y1 for _, y1 in side_y_spans[prose_side])
            opp_blocks = [
                b for b in blocks
                if classify_column(b.bbox, bounds, options) == opp_side
                and min(p_bot, b.bbox[3]) > max(p_top, b.bbox[1])
            ]
            has_opp_caption_or_multi = (
                len(opp_blocks) >= 3
                or any(FIGURE_CAPTION.match(b.lines[0].text) or is_table_caption(b.lines[0].text) for b in opp_blocks)
            )
            has_opp_visual = any(
                classify_column(box, bounds, options) == opp_side
                and ((box[2] - box[0]) * (box[3] - box[1]) / page_area) >= 0.03
                and min(p_bot, box[3]) > max(p_top, box[1])
                for box in (*bitmaps, *clusters)
            )
            if has_opp_caption_or_multi or has_opp_visual:
                return True
    return False


def _prose_columns(
    block: TextBlock, bounds: BBox, clusters: tuple[BBox, ...], options: PDFParseOptions,
) -> set[str]:
    # 若块内自身包含跨越中轴线的全宽散文行，则整块属于通栏段落，其段末短行或公式断片不计为半栏证据
    """判定单个文本块归属通栏（``full``）还是左/右半栏有效正文证据。"""
    tagged = [(classify_column(line.bbox, bounds, options), line) for line in block.lines]
    if any(
        col == "full" and not FIGURE_CAPTION.match(line.text) and not is_table_caption(line.text)
        and not _chart_label(line, clusters) and not _is_formula_or_table_fragment(line.text)
        and is_column_prose(line.text)
        for col, line in tagged
    ):
        return {"full"}

    columns = set()
    by_column: dict[str, list[str]] = defaultdict(list)
    for col, line in tagged:
        if FIGURE_CAPTION.match(line.text) or is_table_caption(line.text) or _SUBFIG_LABEL.match(line.text):
            break
        if _chart_label(line, clusters) or _is_formula_or_table_fragment(line.text):
            continue
        if is_column_prose(line.text):
            columns.add(col)
        if col in ("left", "right"):
            by_column[col].append(line.text)
    for col, texts in by_column.items():
        if len(texts) >= 2 and is_prose_paragraph(" ".join(texts)):
            columns.add(col)
    return columns


def _is_formula_or_table_fragment(text: str) -> bool:
    """识别公式编号尾巴、子图短标签与多数值表格行，避免在单栏页中被误判为半栏正文。"""
    stripped = text.strip()
    if not stripped:
        return True
    if _SUBFIG_LABEL.match(stripped) and len(stripped) < 65:
        return True
    op_count = sum(ch in _FORMULA_OPERATORS for ch in stripped)
    if op_count >= 2:
        return True
    if _EQ_TAIL_NUM.search(stripped) and (op_count >= 1 or "· · ·" in stripped or "..." in stripped or len(stripped) < 65):
        return True
    nums = _METRIC_NUMS.findall(stripped)
    if len(nums) >= 3 or ("±" in stripped and len(nums) >= 2):
        return True
    return False


def _chart_label(line: TextLine, clusters: tuple[BBox, ...]) -> bool:
    """判断视觉行是否属于坐标轴刻度碎片或落在矢量绘图簇内部的短图内标签。"""
    if is_chart_debris_line(line.text):
        return True
    if not clusters or not is_figure_interior_line(line.text):
        return False
    x = (line.bbox[0] + line.bbox[2]) / 2
    y = (line.bbox[1] + line.bbox[3]) / 2
    return any(x0 <= x <= x1 and y0 <= y <= y1 for x0, y0, x1, y1 in clusters)


def _split_cross_column_blocks(
    blocks: list[TextBlock], bounds: BBox, options: PDFParseOptions,
) -> list[TextBlock]:
    """拆分被 PyMuPDF 跨中缝误合并的左右双栏块，同时保护含通栏散文的正常段落。"""
    next_index = max((block.index for block in blocks), default=0) + 1
    result: list[TextBlock] = []
    for block in blocks:
        if block.is_table:
            result.append(block)
            continue
        tagged = [(classify_column(line.bbox, bounds, options), line) for line in block.lines]
        sides = {col for col, _ in tagged}
        if not ({"left", "right"} <= sides):
            result.append(block)
            continue
        # 块内已含全宽散文行时，属于通栏块内部断片，不作左右拆栏
        if any(col == "full" and is_column_prose(line.text) for col, line in tagged):
            result.append(block)
            continue
        emitted = 0
        run: list[tuple[str, TextLine]] = []

        def flush_run(items: list[tuple[str, TextLine]]) -> None:
            nonlocal emitted, next_index
            if not items:
                return
            run_sides = {col for col, _ in items}
            can_split = False
            if {"left", "right"} <= run_sides:
                left_max_x1 = max(ln.bbox[2] for col, ln in items if col == "left")
                right_min_x0 = min(ln.bbox[0] for col, ln in items if col == "right")
                can_split = left_max_x1 <= right_min_x0 + 2.0
            groups = (
                [[line for col, line in items if col == wanted] for wanted in ("left", "right")]
                if can_split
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


def _order_in_bands(
    items: list[_LayoutItem], bounds: BBox, options: PDFParseOptions, *,
    two_columns: bool, spanning_tops: dict[int, float] | None = None,
) -> list[_LayoutItem]:
    # 无图注图片紧邻插入至其底边下方首个文本块之前。
    """按通栏元素（通栏标题、通栏图表及对应图注）切分水平阅读带，带内严格按先左栏后右栏排序。"""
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
        # 通栏图片及其标题/图注以自身顶边作为水平阅读带分界线。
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


def _split_at_captions(blocks: list[TextBlock], clusters: tuple[BBox, ...]) -> list[TextBlock]:
    """在块内嵌套 ``Figure/图`` 图注处拆分文本块，确保对应图片能够准确插在图注正上方。"""
    next_index = max((block.index for block in blocks), default=0) + 1
    segments = []
    for block in blocks:
        if block.is_table:
            segments.append(block)
            continue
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


def _follows_chart_labels(lines: list[TextLine], caption: TextLine, clusters: tuple[BBox, ...]) -> bool:
    """判断块内当前图注之前是否紧邻图表内部标签行（用于区分真实图注与正文续行）。"""
    for line in reversed(lines):
        if _chart_label(line, clusters):
            return True
        if not is_figure_interior_line(line.text):
            break
    # 紧贴图注上方、绘图框下方可能存在短标签（即便坐标刻度被拆入另一文本块）。
    # 此时结合图内标签区几何关系仍判定其紧邻图表标签。
    return is_figure_interior_line(lines[-1].text) and any(
        box[0] < caption.bbox[2] and box[2] > caption.bbox[0] and box[3] <= caption.bbox[1] + 4
        and is_in_figure_label_area(lines[-1], box)
        for box in clusters
    )


def _reflow_ruled_tables(blocks: list[TextBlock], bounds: BBox, rules: tuple[BBox, ...]) -> list[TextBlock]:
    """在拆栏之前依据跨越页面中轴线的水平三线表横线与表注位置，重建对齐的表格行（完整网格转为 Markdown 表格）。"""
    if len(rules) < 2 or not blocks:
        return blocks
    page_h = bounds[3] - bounds[1]
    ordered_rules = sorted(rules, key=lambda r: r[1])
    captions = [line for block in blocks for line in block.lines if is_table_caption(line.text)]
    boundaries = [line for line in captions if _TABLE_BOUNDARY.match(line.text)]
    caption_bottoms: dict[int, float] = {}
    for block in blocks:
        caption = previous = None
        for line in block.lines:
            if is_table_caption(line.text):
                caption = line
            elif caption is not None and previous is not None:
                height = caption.visual_height
                gap = line.bbox[1] - previous.bbox[3]
                if (
                    line.vertical or line.main_font_size < 0.85 * caption.main_font_size
                    or not -0.3 * height <= gap <= 0.65 * height
                    or abs(line.bbox[0] - caption.bbox[0]) > 2 * height
                    or any(previous.bbox[3] <= rule[1] <= line.bbox[1] for rule in ordered_rules)
                ):
                    caption = None
                else:
                    caption_bottoms[id(caption)] = line.bbox[3]
            previous = line
    groups: list[list[BBox]] = [[ordered_rules[0]]]
    for rule in ordered_rules[1:]:
        prev = groups[-1][-1]
        same_span = abs(rule[0] - groups[-1][0][0]) <= 24.0 and abs(rule[2] - groups[-1][0][2]) <= 24.0
        between_tables = any(
            prev[3] <= line.bbox[1] and line.bbox[3] <= rule[1]
            and line.bbox[0] < rule[2] and rule[0] < line.bbox[2]
            for line in boundaries
        )
        if same_span and rule[1] - prev[3] <= 0.45 * page_h and not between_tables:
            groups[-1].append(rule)
        else:
            groups.append([rule])

    tables: list[TextBlock] = []
    positioned_lines = [line for block in blocks for line in block.lines if not line.vertical]
    used: set[int] = set()
    next_index = max(b.index for b in blocks) + 1
    for grp in groups:
        if len(grp) < 2:
            continue
        x0 = min(r[0] for r in grp)
        x1 = max(r[2] for r in grp)
        y_top = grp[0][1]
        y_bot = grp[-1][3]
        if y_bot - y_top < 18.0:
            continue
        nearby = [
            line for line in captions if line.bbox[0] < x1 and line.bbox[2] > x0
            and (0 <= y_top - caption_bottoms.get(id(line), line.bbox[3]) <= 4 * line.visual_height
                 or 0 <= line.bbox[1] - y_bot <= 11 * line.visual_height)
        ]
        if not nearby:
            continue
        previous = max(
            (caption_bottoms.get(id(line), line.bbox[3]) for line in nearby if line.bbox[1] < y_top),
            default=y_top - 3 * median(line.visual_height for line in nearby),
        )
        following = min((line.bbox[1] for line in nearby if line.bbox[1] >= y_bot), default=y_bot)
        surrounding = [
            line for line in positioned_lines if id(line) not in used and line.bbox[1] >= previous
            and line.bbox[3] <= following and line.bbox[0] >= x0 - 7.0 and line.bbox[2] <= x1 + 7.0
            and not is_table_caption(line.text)
        ]
        lines = [
            line for line in positioned_lines
            if id(line) not in used and y_top <= (line.bbox[1] + line.bbox[3]) / 2 <= y_bot
            and line.bbox[0] >= x0 - 7.0 and line.bbox[2] <= x1 + 7.0
            and not _TABLE_BOUNDARY.match(line.text)
        ]
        if not lines:
            continue
        height = median(line.visual_height for line in lines)
        rows = _table_rows(lines, max(1.5, 0.26 * height))
        # 要求多行同时具备左侧文本标签与明显横向分隔的数值单元格，过滤非表格横线。
        aligned = sum(
            min(line.bbox[0] for line in row) + 0.22 * (x1 - x0) < max(line.bbox[0] for line in row)
            and any(any(c.isalpha() for c in line.text) for line in row)
            and any(_TABLE_NUMBER.fullmatch(line.text) for line in row)
            for row in rows if len(row) > 1
        )
        if aligned < 2:
            continue
        rows, template = _extend_table_rows(rows, surrounding, y_top, y_bot, height)
        lines = [line for row in rows for line in row]
        box = union_bbox([line.bbox for line in lines])
        if not any(
            min(abs(y_top - caption_bottoms.get(id(line), line.bbox[3])),
                abs(line.bbox[1] - max(y_bot, box[3]))) <= 3.5 * line.visual_height
            for line in nearby
        ):
            continue
        grid = [_fits_table_grid(row, template, 0.72 * height) for row in rows] if template else []
        grid_complete = bool(
            grid and len(grid[0]) == len(template or []) and not any(_TABLE_NUMBER.fullmatch(line.text) for line in rows[0])
            and all(sum(map(len, cells.values())) == len(row) for cells, row in zip(grid, rows, strict=True))
        )
        table_lines = []
        for i, row in enumerate(rows):
            row.sort(key=lambda line: line.bbox[0])
            row_text = " ".join(line.text for line in row)
            if grid_complete and template:
                values = [" ".join(line.text for line in grid[i].get(j, ())).replace("|", r"\|") for j in range(len(template))]
                row_text = "| " + " | ".join(values) + " |"
                if not i:
                    row_text += "\n| " + " | ".join("---" for _ in template) + " |"
            table_lines.append(TextLine(
                row_text, union_bbox([line.bbox for line in row]),
                tuple(size for line in row for size in line.font_sizes), False,
            ))
        used.update(map(id, lines))
        tables.append(TextBlock(next_index, table_lines, union_bbox([line.bbox for line in table_lines]), is_table=True))
        next_index += 1
    if not tables:
        return blocks
    remaining = []
    for b in blocks:
        block_index = b.index
        for retained, run in groupby(b.lines, key=lambda line: id(line) not in used):
            if retained:
                lines = list(run)
                remaining.append(TextBlock(block_index, lines, union_bbox([line.bbox for line in lines])))
                if block_index == next_index:
                    next_index += 1
                block_index = next_index
    return [*remaining, *tables]


def _extend_table_rows(
    rows: list[list[TextLine]], surrounding: list[TextLine], top: float, bottom: float, height: float,
) -> tuple[list[list[TextLine]], list[TextLine] | None]:
    """沿重复列网格坐标向横线上下方扩展无底线/半包围的学术表格行。"""
    numeric_rows = [
        row for row in rows if len(row) >= 4 and sum(bool(_TABLE_NUMBER.fullmatch(line.text)) for line in row) >= 2
    ]
    if len(numeric_rows) < 2:
        return rows, None
    template = sorted(max(numeric_rows, key=len), key=lambda line: line.bbox[0])
    min_cells = max(4, (3 * len(template) + 3) // 4)
    before = [line for line in surrounding if (line.bbox[1] + line.bbox[3]) / 2 < top]
    after = [line for line in surrounding if (line.bbox[1] + line.bbox[3]) / 2 > bottom]
    before_rows = _table_rows(before, 0.34 * height)
    after_rows = _table_rows(after, 0.34 * height)

    def extend(edge: float, candidates: list[list[TextLine]], direction: int) -> list[list[TextLine]]:
        added = []
        for row in candidates:
            y = _table_baseline(row[0])
            if abs(y - edge) > 2.25 * height or any(is_prose_paragraph(line.text) for line in row):
                break
            matches = _fits_table_grid(row, template, 0.72 * height)
            if len(matches) < min_cells or sum(map(len, matches.values())) != len(row):
                break
            if direction > 0 and sum(bool(_TABLE_NUMBER.fullmatch(line.text)) for line in row) < 2:
                break
            added.append(row)
            edge = y
        return added

    above = extend(top, list(reversed(before_rows)), -1)
    below = extend(bottom, after_rows, 1)
    if not above and not below:
        return rows, None
    return [*reversed(above), *rows, *below], template


def _fits_table_grid(row: list[TextLine], template: list[TextLine], tolerance: float) -> dict[int, list[TextLine]]:
    """将候选行的各单元格按左右边缘或中心距最近匹配至表格列模板。"""
    matches: dict[int, list[TextLine]] = defaultdict(list)
    for line in row:
        def distance(cell: TextLine) -> float:
            left = abs(line.bbox[0] - cell.bbox[0])
            right = abs(line.bbox[2] - cell.bbox[2])
            center = abs(line.bbox[0] + line.bbox[2] - cell.bbox[0] - cell.bbox[2]) / 2
            return min(left, right, center)

        column = min(range(len(template)), key=lambda i: distance(template[i]))
        if distance(template[column]) <= tolerance:
            matches[column].append(line)
    return matches


def _table_rows(lines: list[TextLine], tolerance: float) -> list[list[TextLine]]:
    """按视觉基线容差将表格区域内的零散文本行聚类为水平表格行。"""
    rows: list[list[TextLine]] = []
    for line in sorted(lines, key=lambda line: (_table_baseline(line), line.bbox[0])):
        if not rows or _table_baseline(line) - _table_baseline(rows[-1][0]) > tolerance:
            rows.append([])
        rows[-1].append(line)
    return rows


def _table_baseline(line: TextLine) -> float:
    """返回文本行基线纵坐标（缺失时按底边与字号估算）。"""
    return line.baseline if line.baseline is not None else line.bbox[3] - 0.2 * line.main_font_size


def _spanning_caption_tops(
    blocks: list[TextBlock], bounds: BBox, two_columns: bool,
    clusters: tuple[BBox, ...], bitmaps: tuple[BBox, ...], options: PDFParseOptions,
) -> dict[int, float]:
    """为双栏页中的通栏表格、通栏矢量图与通栏位图图注计算统一的水平带切分顶边。"""
    if not two_columns:
        return {}
    full_bitmaps = [box for box in bitmaps if classify_column(box, bounds, options) == "full"]
    tops = _spanning_table_tops(blocks, bounds, options)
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


def _spanning_table_tops(blocks: list[TextBlock], bounds: BBox, options: PDFParseOptions) -> dict[int, float]:
    """收集通栏表格及其紧邻上下表注的带状排序顶边位置。"""
    tops = {}
    for table in blocks:
        if not table.is_table or classify_column(table.bbox, bounds, options) != "full":
            continue
        x0, y_top, x1, y_bot = table.bbox
        tops[table.index] = y_top
        for b in blocks:
            if b.is_table or not is_table_caption(b.lines[0].text):
                continue
            h = max(b.lines[0].visual_height, 1.0)
            above = 0.0 <= y_top - b.bbox[3] <= 3.0 * h
            below = 0.0 <= b.bbox[1] - y_bot <= 3.5 * h
            if (above or below) and b.bbox[0] >= x0 - 16.0 and b.bbox[2] <= x1 + 16.0:
                tops[b.index] = b.bbox[1]
    return tops


def _first_page_header_tops(page: _ParsedPage) -> dict[int, float]:
    """将双栏首页主标题下方、首个正文章节上方的并排作者/机构信息块置于正文双栏带之前。"""
    if page.number != 1 or not page.two_columns or not page.retained_blocks:
        return {}
    title_block = next((b for b in page.retained_blocks if b.heading_level == 1), None)
    if title_block is None:
        return {}
    first_section = next(
        (b for b in page.retained_blocks if b.heading_level >= 2 and b.bbox[1] >= title_block.bbox[3] - 1.0),
        None,
    )
    if first_section is None:
        return {}
    page_h = page.bounds[3] - page.bounds[1]
    if first_section.bbox[1] > page.bounds[1] + 0.55 * page_h:
        return {}
    tops: dict[int, float] = {}
    for b in page.retained_blocks:
        if b is title_block or b is first_section or b.heading_level >= 1:
            continue
        if title_block.bbox[3] - 1.0 <= b.bbox[1] and b.bbox[3] <= first_section.bbox[1] + 2.0:
            if not is_prose_paragraph(b.raw_text):
                tops[b.index] = round(b.bbox[1] / 3.0) * 3.0
    return tops


def _image_in_scope(page: _ParsedPage, options: PDFParseOptions, bbox: BBox) -> bool:
    """按阅读顺序判定页面中给定矩形框位置是否落在未被裁剪（非参考文献/附录）的正文作用域内。"""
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
    spanning_tops.update(_first_page_header_tops(page))
    ordered = _order_in_bands(
        [*page.blocks, probe], page.bounds, options, two_columns=page.two_columns, spanning_tops=spanning_tops,
    )
    pos = ordered.index(probe)
    if pos == 0:
        return not sections.starts_excluded
    preceding = ordered[pos - 1]
    return isinstance(preceding, TextBlock) and preceding.index not in sections.excluded


def _ordered_page_items(page: _ParsedPage, options: PDFParseOptions) -> Iterator[TextBlock | PositionedImage]:
    """融合保留文本块、已锚定图注图片与无图注图片，按阅读带顺序产出页面最终排版流。"""
    captions: dict[int, list[PositionedImage]] = defaultdict(list)
    uncaptioned: list[PositionedImage] = []
    blocks = page.retained_blocks
    spanning_tops = _spanning_caption_tops(
        blocks, page.bounds, page.two_columns, page.drawing_clusters, page.bitmap_bounds, options,
    )
    header_tops = _first_page_header_tops(page)
    spanning_tops.update(header_tops)
    if header_tops:
        blocks = _order_in_bands(blocks, page.bounds, options, two_columns=page.two_columns, spanning_tops=spanning_tops)
    for item in page.images:
        if item.caption_block is None:
            uncaptioned.append(item)
        else:
            captions[item.caption_block].append(item)
    before_block: dict[int, list[PositionedImage]] = defaultdict(list)
    trailing: list[PositionedImage] = []
    if uncaptioned:
        items = _order_in_bands(
            [*blocks, *uncaptioned], page.bounds, options, two_columns=page.two_columns, spanning_tops=spanning_tops,
        )
        # 借助图片几何定位插槽，同时严格维持已确立的文本阅读顺序。
        for item in items:
            if isinstance(item, TextBlock):
                before_block[item.index] = trailing
                trailing = []
            else:
                trailing.append(item)
    for block in blocks:
        yield from before_block.get(block.index, ())
        yield from captions.get(block.index, ())
        yield block
    yield from trailing


def _assemble_markdown(
    doc: Document, pages: list[_ParsedPage], file_hash: str, options: PDFParseOptions,
) -> tuple[str, tuple[SourceBlock, ...], tuple[SourceBlock, ...], list[tuple[int, ExtractedImage]]]:
    """逐页拼装规范化 Markdown 正文、公式重建块、折行链接恢复、段落级源码定位与扫描页/公式切图引用。"""
    from .pdf_backend import annotated_web_links, displayed_bbox, render_jpeg, source_line_bbox, source_page_geometry
    from .pdf_links import render_prose_with_edits, restore_wrapped_web_links
    from .pdf_math import rebuild_display_equations

    entries: list[str] = []
    blocks: list[SourceBlock] = []
    paragraph_blocks: list[SourceBlock] = []
    image_refs: list[tuple[int, ExtractedImage]] = []
    offset = 0

    def append(text: str, locator: SourceLocator) -> None:
        nonlocal offset
        if entries:
            offset += 2
        block = SourceBlock(start=offset, end=offset + len(text), locator=locator)
        blocks.append(block)
        paragraph_blocks.append(block)
        entries.append(text)
        offset += len(text)

    def append_image(image: ExtractedImage, *, body: str = "") -> None:
        name = image.ref_path.rsplit("/", 1)[-1]
        alt = image.caption_hint if image.image_source_type == "pdf_equation" else name
        prefix = f"![{alt}]("
        append(prefix + image.ref_path + ")" + (f"\n\n{body}" if body else ""), SourceLocator(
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
        ordered = list(_ordered_page_items(page, options))
        if (page.rotated_figures or page.panel_figures) and options.strip_chart_text_debris:
            rendered = {item.bbox for item in page.images if item.image.image_source_type == "pdf_vector_figure"}
            figures = rendered.intersection(page.rotated_figures.values())
            panels = [panel for box, panels in page.panel_figures.values() if box in rendered for panel in panels]
            if figures or panels:
                kept: list[TextBlock | PositionedImage] = []
                for item in ordered:
                    if isinstance(item, TextBlock) and not item.is_table and not item.heading_level:
                        lines = [
                            line for line in item.lines
                            if not (line.vertical and any(inside_figure(line.bbox, figure) for figure in figures))
                            and not any(inside_figure(line.bbox, panel) for panel in panels)
                        ]
                        if len(lines) == len(item.lines):
                            kept.append(item)
                        elif lines:
                            kept.append(replace(item, lines=lines, bbox=union_bbox([line.bbox for line in lines])))
                    else:
                        kept.append(item)
                ordered = kept
        math_blocks = rebuild_display_equations(
            pdf_page, [block for block in ordered if isinstance(block, TextBlock)], page.bounds, two_columns=page.two_columns,
            figure_boxes=tuple(image.bbox for image in page.images),
        )
        links = annotated_web_links(pdf_page)
        geometry = source_page_geometry(pdf_page)
        for block in ordered:
            if not isinstance(block, TextBlock):
                append_image(block.image)
                continue
            block = math_blocks.get(block.index, block)
            if block is None:
                continue
            if block.equation_number is not None and options.render_vector_figures:
                try:
                    jpeg = render_jpeg(pdf_page, options, block.bbox)
                except Exception:
                    jpeg = None
                if jpeg:
                    append_image(ExtractedImage(
                        ref_path=f"images/p{page.number}_eq{block.index}.jpg", image_bytes=jpeg,
                        mime_type="image/jpeg", sha256=sha256(jpeg).hexdigest(), page=page.number,
                        bbox=displayed_bbox(pdf_page, block.bbox), image_source_type="pdf_equation",
                        caption_hint=f"Equation ({block.equation_number})",
                    ), body=block.text)
                    continue
            coarse_locator = SourceLocator(
                type="pdf", page=page.number, bbox=displayed_bbox(pdf_page, block.bbox), mapping="exact",
                source_id=f"pdf:{page.number}:{block.index}", source_hash=file_hash,
            )
            if len(block.lines) < 2 or block.is_table or block.heading_level or block.equation_number is not None:
                append(restore_wrapped_web_links(block, links), coarse_locator)
                continue

            raw, rendered, edit_batches = render_prose_with_edits(block, links)
            visual_lines: list[VisualLine] = [
                {"text": line.text, "bbox": source_line_bbox(line.bbox, geometry)} for line in block.lines
            ]
            located_blocks = page_blocks(raw, 0, page.number, visual_lines, geometry, source_hash=file_hash)
            for edits in edit_batches:
                if edits:
                    located_blocks = remap_edited_page_blocks(located_blocks, edits)

            append(rendered, coarse_locator)
            if len(located_blocks) == 1 and located_blocks[0].locator.bbox is None:
                # 未验证出更细粒度的段落框时，保留原文本块已测量的粗粒度边界框。
                continue
            original = paragraph_blocks.pop()
            for located in located_blocks:
                locator = located.locator
                if locator.source_id:
                    locator = replace(locator, source_id=f"{coarse_locator.source_id}:{located.start}")
                paragraph_blocks.append(replace(
                    located, start=original.start + located.start, end=original.start + located.end, locator=locator,
                ))
    return "\n\n".join(entries), tuple(blocks), tuple(paragraph_blocks), image_refs


def _default_pdf_executor() -> ProcessPoolExecutor:
    """懒初始化本地 PyMuPDF 解析专用的全局 ``spawn`` 进程池（最多 4 Worker）。"""
    global _default_pool
    with _pool_lock:
        if _default_pool is None:
            _default_pool = ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1), mp_context=get_context("spawn"))
        return _default_pool


_SUBFIG_LABEL = re.compile(r"^\([a-z0-9]\)\s+", re.I)

_EQ_TAIL_NUM = re.compile(r"\((?:[A-Z]?\d+(?:\.\d+)?|[ivx]{1,4})\)\s*$")

_METRIC_NUMS = re.compile(r"(?<![A-Za-z0-9.-])[+-]?\d+(?:\.\d+)?%?(?![A-Za-z0-9.])")

_TABLE_NUMBER = re.compile(r"^[+−-]?\d[\d.,]*\s*[%KMGBkmb†‡§*±()\d⁰¹²³⁴⁵⁶⁷⁸⁹., /-]*$")

_TABLE_BOUNDARY = re.compile(r"^(?:Table\s+|表\s*)(?:[A-Z]\.)?\d+[a-z]?\s*[.:：]", re.I)

_FORMULA_OPERATORS = frozenset("=≤≥≠≈∼∈∉⊂⊆←→↔⇒±∑∏∫×")
