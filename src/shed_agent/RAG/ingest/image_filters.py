"""本地 PyMuPDF 路径的嵌入式位图两阶段筛选与图注锚定矢量图表裁剪模块。

学术论文 PDF 中既包含嵌入式位图（实验截图、定性视觉对比图），也包含大量由矢量绘图指令
绘制的折线图、架构框图与多子图面板，同时还夹杂着每页重复出现的会议页眉 Logo 与微小装饰图标。
本模块负责：
1. **两阶段嵌入式位图提取（``extract_embedded_images`` / ``select_embedded_images``）**：
   先全篇扫描候选并统计内容哈希跨页频次，过滤过小图标与重复页眉/水印图，再按上限导出选中图片；
2. **图注锚定（``anchor_embedded_images``）**：将嵌入式位图就近绑定至其下方的 ``Figure/图`` 图注块；
3. **矢量图表裁剪渲染（``extract_vector_figures``）**：综合绘图聚类、旋转标签、多子图面板与
   坐标轴刻度回退策略定位矢量图区域，规避表格与已提取位图重叠后裁剪渲染为 JPEG。
"""

from __future__ import annotations

import logging
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from decimal import Decimal, ROUND_CEILING
from hashlib import sha256
from typing import TYPE_CHECKING

from . import pdf_backend
from .models import BBox, ExtractedImage, PDFParseOptions
from .text_cleaner import (
    FIGURE_CAPTION,
    TextBlock,
    TextLine,
    figure_region,
    has_figure_line_spacing,
    is_chart_debris_line,
    is_figure_interior_line,
    union_bbox,
)

if TYPE_CHECKING:
    from pymupdf import Document, Page

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class EmbeddedCandidate:
    """第一阶段扫描收集的 PDF 嵌入式位图候选元数据（不含解码后像素字节）。"""

    page: int
    xref: int
    bbox: BBox
    width: int
    height: int
    area_ratio: float
    digest: str
    placement_number: int | None = None


@dataclass(frozen=True, slots=True)
class PositionedImage:
    """已定位至页面未旋转裁剪坐标、可选关联图注块索引的提取图片包装。"""

    image: ExtractedImage
    bbox: BBox
    caption_block: int | None = None


def extract_embedded_images(
    doc: Document, text_pages: Mapping[int, Callable[[BBox], bool]], options: PDFParseOptions,
) -> dict[int, list[PositionedImage]]:
    """执行两阶段嵌入式位图提取：先全篇去重筛选，再仅解码导出通过筛选的位图。

    仅扫描处于保留章节范围内（由 ``text_pages[page_num](bbox)`` 判定）的文本页，
    确保被裁剪掉的参考文献或附录区域图片不占用篇级配额，也不干扰重复页眉统计。
    """
    if not options.embed_max_images:
        return {}
    # 第一阶段：仅保留候选几何与内容哈希，避免对最终会被过滤掉的重复/微小图像执行完整像素导出。
    candidates = []
    hashes: dict[int, str | None] = {}
    for number, in_scope in text_pages.items():
        page = doc[number - 1]
        page_area = page.rect.get_area()
        if not page_area:
            continue
        for info in pdf_backend.image_info(page, xrefs=True):
            box = pdf_backend.image_bbox(page, info["bbox"])
            area_ratio = box.get_area() / page_area
            bbox = tuple(box)
            if box.is_empty or _below_minimum(info["width"], info["height"], area_ratio, options) or not in_scope(bbox):
                continue
            xref = info["xref"]
            if xref and xref not in hashes:
                try:
                    hashes[xref] = _embedded_content_hash(doc, xref, info["digest"])
                except Exception:
                    logger.debug("cannot decode PDF image xref %s on page %s", xref, number, exc_info=True)
                    hashes[xref] = None
            digest = hashes[xref] if xref else _embedded_content_hash(doc, 0, info.get("appearance_digest", info["digest"]))
            if digest is not None:
                candidates.append(EmbeddedCandidate(
                    number, xref, bbox, info["width"], info["height"], area_ratio, digest,
                    info.get("placement_number") if not xref else None,
                ))

    # 第二阶段：仅对筛选通过的候选执行 JPEG 编码导出，并在每页内按自上而下位置排序。
    result: dict[int, list[PositionedImage]] = defaultdict(list)
    per_page: Counter[int] = Counter()
    selected = select_embedded_images(candidates, len(text_pages), replace(options, embed_max_images=len(candidates)))
    exported = 0
    for candidate in selected:
        number = candidate.page
        page = doc[number - 1]
        try:
            placement = {"placement_number": candidate.placement_number} if candidate.placement_number is not None else {}
            data = pdf_backend.embedded_jpeg(doc, page, candidate.xref, candidate.bbox, options, **placement)
        except Exception:
            logger.debug("cannot export PDF image xref %s on page %s", candidate.xref, number, exc_info=True)
            continue
        per_page[number] += 1
        image = ExtractedImage(
            ref_path=f"images/p{number}_img{per_page[number]}.jpg", image_bytes=data,
            mime_type="image/jpeg", sha256=sha256(data).hexdigest(), page=number,
            bbox=pdf_backend.displayed_bbox(page, candidate.bbox), image_source_type="pdf_embedded",
        )
        result[number].append(PositionedImage(image, candidate.bbox))
        exported += 1
        if exported >= options.embed_max_images:
            break
    for images in result.values():
        images.sort(key=lambda item: item.bbox[1])
    return dict(result)


def select_embedded_images(
    candidates: Sequence[EmbeddedCandidate], num_text_pages: int, options: PDFParseOptions,
) -> list[EmbeddedCandidate]:
    """过滤小于最小尺寸/面积比、跨页重复出现（页眉徽标/水印）及同页重复的位图候选。"""
    hash_pages: dict[str, set[int]] = defaultdict(set)
    for item in candidates:
        hash_pages[item.digest].add(item.page)
    fraction = Decimal(str(options.embed_repeat_page_frac))
    threshold = max(2, int((fraction * num_text_pages).to_integral_value(rounding=ROUND_CEILING)))
    banned = {digest for digest, pages in hash_pages.items() if len(pages) >= threshold}

    kept = []
    seen = set()
    for item in candidates:
        if len(kept) >= options.embed_max_images:
            break
        if _below_minimum(item.width, item.height, item.area_ratio, options) or item.digest in banned:
            continue
        key = (item.page, item.digest)
        if key in seen:
            continue
        seen.add(key)
        kept.append(item)
    return kept


def anchor_embedded_images(images: list[PositionedImage], blocks: list[TextBlock]) -> list[PositionedImage]:
    """为每张嵌入式位图寻找其下方水平重叠且距离最近的 ``Figure/图`` 图注块并绑定索引。"""
    captions = [(block, block.lines[0]) for block in blocks if not block.is_table and FIGURE_CAPTION.match(block.lines[0].text)]
    anchored = []
    for image in images:
        x0, _, x1, bottom = image.bbox
        matches = []
        for block, line in captions:
            left, top, right, _ = line.bbox
            overlap = min(x1, right) - max(x0, left)
            gap = top - bottom
            if 0 <= gap <= 3.5 * line.visual_height and overlap >= 0.65 * (right - left):
                matches.append((gap, -overlap, block.index))
        if matches:
            image = replace(image, caption_block=min(matches)[2])
        anchored.append(image)
    return anchored


def extract_vector_figures(
    page: Page, blocks: Sequence[TextBlock], layout_lines: Sequence[TextLine], embedded: Sequence[PositionedImage],
    options: PDFParseOptions, *, clusters: Sequence[BBox], labels: Mapping[int, list[TextLine]],
    two_columns: bool, in_scope: Callable[[BBox], bool], rotated_figures: Mapping[int, BBox],
    panel_figures: Mapping[int, tuple[BBox, tuple[BBox, ...]]],
) -> list[PositionedImage]:
    """以页面图注为锚点定位并裁剪渲染矢量图表（支持多子图面板、旋转标签与坐标轴刻度回退）。"""
    captions = sorted(
        ((block.lines[0], block) for block in blocks if not block.is_table and FIGURE_CAPTION.match(block.lines[0].text)),
        key=lambda entry: (entry[0].bbox[1], entry[0].bbox[0]),
    )
    if not captions:
        return []

    bounds = tuple(pdf_backend.page_bounds(page))
    tables = [block.bbox for block in blocks if block.is_table]
    lines = sorted(
        (line for line in layout_lines if not any(_area(_intersection(line.bbox, table)) > 0 for table in tables)),
        key=lambda line: (line.bbox[1], line.bbox[0]),
    )
    anchored = {item.caption_block for item in embedded}
    results = []
    for ordinal, (caption, block) in enumerate(captions, 1):
        fixed_box = rotated_figures.get(id(caption))
        if (panel_region := panel_figures.get(id(caption))) and _valid_figure_box(panel_region[0], caption.bbox[1], bounds, options):
            fixed_box = panel_region[0]
        geometry = figure_region(caption, blocks, bounds, two_columns, clusters, options)
        left, _, right, cap_top = geometry.window
        region = (left, geometry.drawing_floor, right, cap_top)
        box = fixed_box or (_valid_figure_box(geometry.vector_box, cap_top, bounds, options) if geometry.vector_box else None)
        if box is not None and (figure_labels := labels.get(id(caption))):
            label_boxes = [line.bbox for line in figure_labels if line.bbox[3] >= box[1]]
            if label_boxes:
                # 扩大裁剪框以囊括已从 Markdown 正文中剥离的图内短标签，保证图表可读性完整。
                expanded = _intersection(union_bbox([box, *label_boxes]), region)
                valid = _valid_figure_box(expanded, cap_top, bounds, options)
                if valid is not None:
                    box = valid
        if box is None:
            if block.index in anchored:
                continue
            fallback = _bbox_above_caption(lines, caption, bounds, region, options.max_figure_height_ratio)
            if fallback is not None:
                box = _valid_figure_box(fallback, cap_top, bounds, options)
                # 短行回扫已经为图内标签预留了上边距并准确停在正文段落处。
                region = (left, fallback[1], right, cap_top)
        if box is None:
            box = _chart_region_bbox(lines, geometry.window, bounds, options)
            region = geometry.window
        if box is None:
            continue
        clip = fixed_box or _expand(box, (left, region[1], right, cap_top), 0.06)
        if any(_area(_intersection(clip, table)) > 2 for table in tables) or not in_scope(clip):
            continue
        if any(max(_iou(box, item.bbox), _iou(clip, item.bbox)) > 0.6 for item in embedded):
            continue
        try:
            data = pdf_backend.render_jpeg(page, options, clip)
        except Exception:
            logger.debug("cannot render figure %s on PDF page %s", ordinal, page.number + 1, exc_info=True)
            continue
        number = page.number + 1
        image = ExtractedImage(
            ref_path=f"images/p{number}_fig{ordinal}.jpg", image_bytes=data, mime_type="image/jpeg",
            sha256=sha256(data).hexdigest(), page=number, bbox=pdf_backend.displayed_bbox(page, clip),
            image_source_type="pdf_vector_figure", caption_hint=caption.text,
        )
        results.append(PositionedImage(image, clip, block.index))
    return results


def _embedded_content_hash(doc: Document, xref: int, image_digest: bytes) -> str:
    """计算嵌入式位图连同其软蒙版（SMask/Mask）的综合 SHA-256 哈希用于跨页去重。"""
    if not xref:
        # 行内图像无独立 xref，直接使用 MuPDF 提供的解码像素摘要。
        return sha256(image_digest).hexdigest()
    extracted = doc.extract_image(xref)
    if extracted is None:
        return sha256(image_digest).hexdigest()
    digest = sha256(extracted["image"])
    mask_xref = pdf_backend.embedded_mask_xref(doc, xref)
    if mask_xref:
        mask = doc.extract_image(mask_xref)
        if mask:
            digest.update(sha256(mask["image"]).digest())
    return digest.hexdigest()


def _below_minimum(width: int, height: int, ratio: float, options: PDFParseOptions) -> bool:
    """判断位图面积占比或短边像素是否低于配置允许的最小入库阈值。"""
    return ratio < options.embed_min_area_ratio or min(width, height) < options.embed_min_pixels


def _bbox_above_caption(
    lines: Sequence[TextLine], caption: TextLine, bounds: BBox, region: BBox, max_height_ratio: float,
) -> BBox | None:
    """第一级矢量图回退策略：自图注向上回扫连续图内短标签行以反推图表外包框。"""
    left, band_top, right, _ = region
    page_height = bounds[3] - bounds[1]
    x0, cap_top, x1, _ = caption.bbox
    figure_height = page_height * min(max_height_ratio, 0.35)
    scan_top = max(band_top, cap_top - figure_height)
    y_top = None
    below = caption
    for line in reversed(lines):
        line_x0, line_y0, line_x1, line_y1 = line.bbox
        if line_y0 >= cap_top or line_x0 >= right or line_x1 <= left:
            continue
        if line_y1 < scan_top - 4:
            break
        if line_y0 < band_top:
            continue
        if not line.text.strip():
            continue
        if not is_figure_interior_line(line.text):
            band_top = max(band_top, line_y1)
            break
        if not is_chart_debris_line(line.text) and not has_figure_line_spacing(line, below):
            band_top = max(band_top, line_y1)
            break
        below = line
        x0, x1 = min(x0, line_x0), max(x1, line_x1)
        y_top = line_y0 - figure_height * 0.15

    if y_top is None:
        return None
    y_top = max(band_top, scan_top, min(y_top, cap_top - page_height * 0.08))
    margin = max(8.0, (x1 - x0) * 0.05)
    return max(left, x0 - margin), y_top, min(right, x1 + margin), cap_top


def _chart_region_bbox(
    lines: Sequence[TextLine], region: BBox, bounds: BBox, options: PDFParseOptions,
) -> BBox | None:
    """第二级矢量图回退策略：在图注上方窗口内聚集至少 18 个坐标轴数字刻度字形求外包框。"""
    ticks = [
        box for line in lines if is_chart_debris_line(line.text) for box in line.axis_ticks
        if region[0] <= (box[0] + box[2]) / 2 <= region[2] and region[1] <= box[1] and box[3] <= region[3]
    ]
    if len(ticks) < 18:
        return None
    box = union_bbox(ticks)
    ratio = _area(box) / _area(bounds)
    if not options.min_chart_area_ratio <= ratio <= options.max_chart_area_ratio:
        return None
    return _expand(box, region, 0.08, minimum=8)


def _valid_figure_box(box: BBox, cap_top: float, bounds: BBox, options: PDFParseOptions) -> BBox | None:
    """将候选图表框裁剪至图注上方合法高度及页面边界内，并校验面积占比处于合理范围。"""
    height = (bounds[3] - bounds[1]) * options.max_figure_height_ratio
    x0, y0, x1, y1 = box
    box = _intersection((x0, max(y0, cap_top - height), x1, min(y1, cap_top)), bounds)
    ratio = _area(box) / _area(bounds)
    if not ratio or not options.min_chart_area_ratio <= ratio <= options.max_chart_area_ratio:
        return None
    return box


def _expand(box: BBox, bounds: BBox, fraction: float, minimum: float = 0.0) -> BBox:
    """按给定比例与最小边距向外扩展矩形框并限制在允许边界 ``bounds`` 内。"""
    x0, y0, x1, y1 = box
    dx, dy = max(minimum, (x1 - x0) * fraction), max(minimum, (y1 - y0) * fraction)
    return _intersection((x0 - dx, y0 - dy, x1 + dx, y1 + dy), bounds)


def _iou(a: BBox, b: BBox) -> float:
    """计算两个轴对齐边界框的交并比（IoU）。"""
    intersection = _area(_intersection(a, b))
    return intersection / (_area(a) + _area(b) - intersection) if intersection else 0.0


def _intersection(a: BBox, b: BBox) -> BBox:
    """计算两个轴对齐边界框的交集矩形。"""
    return max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])


def _area(box: BBox) -> float:
    """计算轴对齐矩形面积（空或反转矩形返回 0.0）。"""
    return max(0.0, box[2] - box[0]) * max(0.0, box[3] - box[1])
