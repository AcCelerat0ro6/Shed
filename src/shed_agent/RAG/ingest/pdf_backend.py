"""PyMuPDF adapter. Keep extraction geometry in unrotated crop coordinates."""

from __future__ import annotations

import io
import logging
from collections import defaultdict
from math import isfinite
from statistics import median

import pymupdf
from PIL import Image

from .models import BBox, EmptyPDFError, EncryptedPDFError, PDFParseError, PDFParseOptions
from .source_remap import normalize_bbox
from .text_cleaner import TextBlock, TextLine, sanitize_block_text, union_bbox

logger = logging.getLogger(__name__)


def open_pdf(data: bytes) -> pymupdf.Document:
    try:
        doc = pymupdf.open(stream=data, filetype="pdf")
    except (RuntimeError, ValueError) as exc:
        raise PDFParseError("cannot open PDF") from exc
    try:
        if doc.is_encrypted and not doc.authenticate(""):
            raise EncryptedPDFError("PDF requires a password")
        if not doc.page_count:
            raise EmptyPDFError("PDF has no pages")
        return doc
    except BaseException:
        doc.close()
        raise


def page_bounds(page: pymupdf.Page) -> pymupdf.Rect:
    return page.rect * page.derotation_matrix


def image_bbox(page: pymupdf.Page, box: BBox) -> pymupdf.Rect:
    return pymupdf.Rect(box) & page_bounds(page)


def displayed_bbox(page: pymupdf.Page, bbox: BBox) -> BBox:
    # get_text, get_image_info and get_drawings return unrotated coordinates.
    return normalize_bbox(tuple(pymupdf.Rect(bbox) * page.rotation_matrix), tuple(page.rect))


def _resource_bbox(page: pymupdf.Page, item: tuple) -> pymupdf.Rect:
    bbox = page.get_image_bbox(item)
    # Direct page resources use display coordinates. For resources inside Form
    # XObjects PyMuPDF delegates to get_image_rects, which uses get_image_info.
    if not item[-1] and not (bbox.is_empty or bbox.is_infinite):
        bbox = bbox * page.derotation_matrix
    return bbox


def image_info(page: pymupdf.Page, *, xrefs: bool = False) -> list[dict]:
    try:
        infos = page.get_image_info(hashes=xrefs)
    except Exception:
        logger.debug("cannot inspect images on PDF page %s", page.number + 1, exc_info=True)
        infos = []
    if not xrefs:
        return infos

    # get_image_info(xrefs=True) decodes every XObject in one unguarded loop.
    # Resolve its placement digests individually so one corrupt resource cannot hide its siblings.
    try:
        objects = page.get_images(full=True)
    except Exception:
        logger.debug("cannot enumerate PDF image resources on page %s", page.number + 1, exc_info=True)
        objects = []
    by_digest = defaultdict(dict)
    fallback = []
    for item in objects:
        xref = item[0]
        try:
            pixmap = pymupdf.Pixmap(page.parent, xref)
            digest = pixmap.digest
            if infos:
                by_digest[digest][xref] = item
            else:
                bbox = _resource_bbox(page, item)
                if not (bbox.is_empty or bbox.is_infinite):
                    fallback.append({"xref": xref, "bbox": tuple(bbox), "width": item[2], "height": item[3], "digest": digest})
        except Exception:
            logger.debug("cannot inspect PDF xref %s on page %s", xref, page.number + 1, exc_info=True)
    if not infos:
        return fallback

    resolved = []
    for info in infos:
        matches = by_digest.get(info["digest"], {})
        xref = 0
        if len(matches) == 1:
            xref = next(iter(matches))
        elif matches:
            # Identical base pixels may have different soft masks. A placement
            # resolves the tie; inline extraction also preserves its own mask.
            placement = pymupdf.Rect(info["bbox"])
            for candidate, item in matches.items():
                try:
                    resource = _resource_bbox(page, item)
                    if max(abs(a - b) for a, b in zip(placement, resource, strict=True)) < 0.5:
                        xref = candidate
                        break
                except Exception:
                    continue
        resolved.append({**info, "xref": xref})
    return resolved


def _white_span_has_dark_background(
    page: pymupdf.Page, bbox: pymupdf.Rect, background: Image.Image, scale: float,
) -> bool:
    # Include a margin outside the ink so a heavy white face cannot hide its own backdrop.
    clip = bbox * page.rotation_matrix
    pad = min(5.0, min(clip.width, clip.height) * 0.25)
    clip += (-pad, -pad, pad, pad)
    clip &= page.rect
    sample = (clip * pymupdf.Matrix(scale, scale)).irect
    with background.crop(tuple(sample)) as patch:
        return sum(patch.histogram()[:200]) >= patch.width * patch.height * 0.18


def extract_visible_blocks(page: pymupdf.Page, options: PDFParseOptions) -> tuple[list[TextBlock], float | None]:
    bounds = page_bounds(page)
    blocks = page.get_text("rawdict", clip=bounds, flags=pymupdf.TEXTFLAGS_RAWDICT & ~pymupdf.TEXT_PRESERVE_IMAGES)["blocks"]
    # Older text dictionaries may not carry the low-level fill/stroke flags or alpha.
    trace_visibility: dict[tuple[float, float], set[bool]] = defaultdict(set)
    if options.filter_hidden_text and any(
        "char_flags" not in span or "alpha" not in span
        for block in blocks if block["type"] == 0 for line in block["lines"] for span in line["spans"]
    ):
        for trace in page.get_texttrace():
            visible = trace["type"] in (0, 1) and trace["opacity"] > 0
            for _, _, origin, _ in trace["chars"]:
                trace_visibility[tuple(round(value, 2) for value in origin)].add(visible)

    visible_blocks: list[TextBlock] = []
    background = None
    sampled_background = False
    background_scale = min(1.0, 2048 / max(page.rect.width, page.rect.height, 1.0))
    for index, block in enumerate(blocks, 1):
        if block["type"] != 0:
            continue
        lines = []
        for line in block["lines"]:
            texts, boxes, sizes, heights, axis_ticks = [], [], [], [], []
            bold = False
            for span in line["spans"]:
                rect = pymupdf.Rect(span["bbox"])
                clipped = rect & bounds
                if clipped.is_empty:
                    continue
                if options.filter_hidden_text:
                    center = (rect.tl + rect.br) / 2
                    if center not in bounds or span["size"] < 1 or not span.get("alpha", 255):
                        continue
                    if not (span.get("char_flags", 16) & (8 | 16)):
                        continue
                    origin = tuple(round(value, 2) for value in span["origin"])
                    if trace_visibility.get(origin) == {False}:
                        continue
                    color = span["color"]
                    if min(color >> 16, (color >> 8) & 255, color & 255) >= 248:
                        if not sampled_background:
                            sampled_background = True
                            try:
                                pix = page.get_pixmap(
                                    matrix=pymupdf.Matrix(background_scale, background_scale), colorspace=pymupdf.csGRAY,
                                    alpha=False, annots=False,
                                )
                                background = pix.pil_image()
                            except Exception:
                                logger.debug("cannot sample PDF background on page %s", page.number + 1, exc_info=True)
                        if background is None or not _white_span_has_dark_background(page, clipped, background, background_scale):
                            continue
                chars = span["chars"]
                span_text = "".join(char["c"] for char in chars)
                texts.append(span_text)
                if span_text.strip():
                    boxes.append(tuple(clipped))
                    sizes.append(span["size"])
                    bold |= bool(span["flags"] & 16)
                    horizontal = abs(line["dir"][0]) >= abs(line["dir"][1])
                    for char in chars:
                        if char["c"].isspace():
                            continue
                        box = pymupdf.Rect(char["bbox"]) & bounds
                        if not box.is_empty:
                            heights.append(box.height if horizontal else box.width)
                            if options.render_vector_figures and char["c"] in "0123456789.%()-":
                                axis_ticks.append(tuple(box))
            text = sanitize_block_text(
                "".join(texts), normalize_nfkc=options.normalize_nfkc, preserve_trailing_soft_hyphen=True,
            ).strip()
            if text and boxes:
                lines.append(TextLine(text, union_bbox(boxes), tuple(sizes), bold, median(heights) if heights else None, tuple(axis_ticks)))
        if not lines:
            continue
        bbox = union_bbox([line.bbox for line in lines])
        width, height = bbox[2] - bbox[0], bbox[3] - bbox[1]
        if width < 0.12 * bounds.width and height > 3.5 * width and (
            any("arxiv:" in line.text.casefold() for line in lines)
            or sum(len(line.text) <= 2 for line in lines) / len(lines) >= 0.8
        ):
            continue
        visible_blocks.append(TextBlock(index, lines, bbox))
    if background is not None:
        background.close()
    sizes = [median(line.font_sizes) for block in visible_blocks for line in block.lines]
    return visible_blocks, median(sizes) if sizes else None


def encode_jpeg(image: Image.Image, options: PDFParseOptions) -> bytes:
    image.thumbnail((options.render_max_edge, options.render_max_edge), Image.Resampling.LANCZOS)
    with io.BytesIO() as output:
        image.save(output, format="JPEG", quality=options.jpeg_quality, optimize=True)
        return output.getvalue()


def render_jpeg(page: pymupdf.Page, options: PDFParseOptions, bbox: BBox | None = None) -> bytes:
    clip = (pymupdf.Rect(bbox) * page.rotation_matrix) & page.rect if bbox is not None else page.rect
    longest_edge = max(clip.width, clip.height)
    if clip.is_empty or clip.is_infinite or not isfinite(longest_edge):
        raise ValueError("degenerate PDF image clip")
    scale = min(options.render_dpi / 72.0, options.render_max_edge / longest_edge)
    pix = page.get_pixmap(matrix=pymupdf.Matrix(scale, scale), clip=clip, alpha=False, annots=False)
    with Image.frombytes("RGB", (pix.width, pix.height), pix.samples) as image:
        return encode_jpeg(image, options)


def embedded_mask_xref(doc: pymupdf.Document, xref: int) -> int:
    for key in ("SMask", "Mask"):
        kind, value = doc.xref_get_key(xref, key)
        if kind == "xref":
            return int(value.split()[0])
    return 0


def _with_mask(base: pymupdf.Pixmap, mask: pymupdf.Pixmap) -> pymupdf.Pixmap:
    if base.alpha:
        base = pymupdf.Pixmap(base, 0)
    if (base.width, base.height) != (mask.width, mask.height):
        mask = pymupdf.Pixmap(mask, base.width, base.height)
    return pymupdf.Pixmap(base, mask)


def embedded_jpeg(
    doc: pymupdf.Document, page: pymupdf.Page, xref: int, bbox: BBox, options: PDFParseOptions,
) -> bytes:
    if xref:
        pix = pymupdf.Pixmap(doc, xref)
        mask_xref = embedded_mask_xref(doc, xref)
        if mask_xref:
            pix = _with_mask(pix, pymupdf.Pixmap(doc, mask_xref))
    else:
        block = next((
            block for block in page.get_text("dict", clip=pymupdf.INFINITE_RECT())["blocks"]
            if block["type"] == 1 and tuple(image_bbox(page, block["bbox"])) == bbox
        ), None)
        if block is None:
            raise ValueError("inline PDF image object unavailable")
        pix = pymupdf.Pixmap(block["image"])
        if block.get("mask"):
            pix = _with_mask(pix, pymupdf.Pixmap(block["mask"]))
    if not pix.colorspace or pix.colorspace.n not in (1, 3):
        if not pix.colorspace:
            raise ValueError("PDF image has no image colorspace")
        pix = pymupdf.Pixmap(pymupdf.csRGB, pix)
    if not pix.alpha:
        with pix.pil_image() as image:
            return encode_jpeg(image, options)
    # PNG export unpremultiplies MuPDF's samples before Pillow composites them.
    with Image.open(io.BytesIO(pix.tobytes("png"))) as image, image.convert("RGBA") as foreground:
        with Image.new("RGBA", foreground.size, (255, 255, 255, 255)) as white:
            with Image.alpha_composite(white, foreground) as merged, merged.convert("RGB") as rgb:
                return encode_jpeg(rgb, options)


def drawing_clusters(page: pymupdf.Page) -> tuple[BBox, ...]:
    try:
        return tuple(tuple(rect) for rect in page.cluster_drawings())
    except Exception:
        logger.debug("cannot cluster PDF drawings on page %s", page.number + 1, exc_info=True)
        return ()
