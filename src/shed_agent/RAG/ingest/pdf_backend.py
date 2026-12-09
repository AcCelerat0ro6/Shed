"""PyMuPDF adapter. Keep extraction geometry in unrotated crop coordinates."""

from __future__ import annotations

import io
import logging
import re
from collections import defaultdict, deque
from math import isfinite
from statistics import median
from urllib.parse import urlsplit

import pymupdf
from PIL import Image

from .models import BBox, EmptyPDFError, EncryptedPDFError, PDFParseError, PDFParseOptions
from .source_remap import normalize_bbox
from .text_cleaner import TextBlock, TextLine, TextRun, sanitize_block_text, union_bbox

logger = logging.getLogger(__name__)
_BOLD_FONT = re.compile(r"(?:bold|black|heavy|demi|semibold|(?:^|[-+_])medi(?:um)?(?=$|[-+_0-9])|cmbx|cmbsy)", re.I)
_WEB_URI = re.compile(r"https?://[^\s\x00-\x1f\x7f<>`\\]+\Z", re.I)


def _is_bold_span(span: dict) -> bool:
    return bool(span["flags"] & 16) or bool(_BOLD_FONT.search(span.get("font") or ""))


def annotated_web_links(page: pymupdf.Page) -> dict[str, tuple[BBox, ...]]:
    """Return web link annotations in the same coordinates as the extracted text."""
    try:
        links = page.get_links()
    except (RuntimeError, ValueError):
        logger.debug("cannot read PDF links on page %s", page.number + 1, exc_info=True)
        return {}
    bounds = page_bounds(page)
    results: dict[str, list[BBox]] = defaultdict(list)
    for link in links:
        uri = link.get("uri")
        if link.get("kind") != pymupdf.LINK_URI or not isinstance(uri, str) or not _WEB_URI.fullmatch(uri):
            continue
        try:
            if not urlsplit(uri).hostname:
                continue
        except ValueError:
            continue
        rect = (link["from"] * page.derotation_matrix) & bounds
        if not rect.is_empty:
            results[uri].append(tuple(rect))
    return {uri: tuple(rects) for uri, rects in results.items()}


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


def _same_placement(left: BBox | pymupdf.Rect, right: BBox | pymupdf.Rect) -> bool:
    return all(abs(a - b) < 0.5 for a, b in zip(left, right, strict=True))


def _image_blocks(page: pymupdf.Page) -> list[dict]:
    try:
        return [block for block in page.get_text("dict", clip=pymupdf.INFINITE_RECT())["blocks"] if block["type"] == 1]
    except Exception:
        logger.debug("cannot decode image placements on PDF page %s", page.number + 1, exc_info=True)
        return []


def _match_image_blocks(infos: list[dict], blocks: list[dict]) -> list[dict | None]:
    # The two MuPDF APIs can number blocks differently when the CropBox
    # hides objects. Geometrically coincident placements keep paint order.
    available = dict(enumerate(blocks))
    positions = defaultdict(deque)
    for index, block in available.items():
        positions[tuple(block["bbox"])].append(index)
    matched = []
    for info in infos:
        bbox = tuple(info["bbox"])
        exact = positions.get(bbox)
        while exact and exact[0] not in available:
            exact.popleft()
        index = exact.popleft() if exact else next(
            (i for i, block in available.items() if _same_placement(bbox, block["bbox"])), None,
        )
        matched.append(available.pop(index) if index is not None else None)
    return matched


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
    by_digest = defaultdict(list)
    digest_by_xref: dict[int, bytes] = {}
    fallback = []
    for item in objects:
        xref = item[0]
        try:
            if xref not in digest_by_xref:
                digest_by_xref[xref] = pymupdf.Pixmap(page.parent, xref).digest
            digest = digest_by_xref[xref]
            by_digest[digest].append(item)
            if not infos:
                bbox = _resource_bbox(page, item)
                if not (bbox.is_empty or bbox.is_infinite):
                    fallback.append({"xref": xref, "bbox": tuple(bbox), "width": item[2], "height": item[3], "digest": digest})
        except Exception:
            logger.debug("cannot inspect PDF xref %s on page %s", xref, page.number + 1, exc_info=True)
    blocks: list[dict] | None = None
    if not infos and any(item[-1] for item in objects):
        blocks = _image_blocks(page)
        for block in blocks:
            try:
                infos.append({**block, "digest": pymupdf.Pixmap(block["image"]).digest})
            except Exception:
                logger.debug("cannot hash PDF image placement on page %s", page.number + 1, exc_info=True)
    if not infos:
        return fallback

    mask_hashes = {}
    mask_matches: dict[bytes, bytes] = {}
    placements = None
    resolved = []
    for index, info in enumerate(infos):
        matches = by_digest.get(info["digest"], ())
        xrefs_for_digest = {item[0] for item in matches}
        xref = 0
        if len(xrefs_for_digest) == 1:
            xref = next(iter(xrefs_for_digest))
        elif matches:
            placed = set()
            for item in matches:
                if item[-1]:
                    # Form resource bbox lookup uses the same base-pixel
                    # digest and cannot distinguish these candidates.
                    continue
                try:
                    if _same_placement(info["bbox"], _resource_bbox(page, item)):
                        placed.add(item[0])
                except Exception:
                    continue
            if len(placed) == 1 and not any(item[-1] for item in matches):
                xref = next(iter(placed))
        result = {**info, "xref": xref}
        if not xref:
            if placements is None:
                placements = _match_image_blocks(infos, blocks if blocks is not None else _image_blocks(page))
            block = placements[index]
            if block is not None:
                result["placement_number"] = block["number"]
                try:
                    mask = block.get("mask")
                    if mask and mask not in mask_matches:
                        mask_matches[mask] = pymupdf.Pixmap(mask).digest
                    placement_mask = mask_matches[mask] if mask else None
                    matching_xrefs = set()
                    for candidate in xrefs_for_digest:
                        if candidate not in mask_hashes:
                            mask_xref = embedded_mask_xref(page.parent, candidate)
                            try:
                                mask_hashes[candidate] = pymupdf.Pixmap(page.parent, mask_xref).digest if mask_xref else None
                            except Exception:
                                logger.debug("cannot decode mask for PDF xref %s", candidate, exc_info=True)
                                continue
                        if mask_hashes[candidate] == placement_mask:
                            matching_xrefs.add(candidate)
                    if matching_xrefs:
                        result["xref"] = min(matching_xrefs)
                    if placement_mask:
                        result["appearance_digest"] = info["digest"] + placement_mask
                except Exception:
                    logger.debug("cannot match mask for PDF image placement on page %s", page.number + 1, exc_info=True)
        resolved.append(result)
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


_RAISED_DIGITS = str.maketrans("0123456789+-−", "⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁻")
_LOWERED_DIGITS = str.maketrans("0123456789+-−", "₀₁₂₃₄₅₆₇₈₉₊₋₋")


def _positioned_digits(text: str, span: dict, base: dict | None) -> str:
    if base is None or not text or not any(c.isdigit() for c in text) or any(ord(c) not in _RAISED_DIGITS for c in text):
        return text
    size = base["size"]
    dx = span["bbox"][0] - base["bbox"][2]
    dy = span["origin"][1] - base["origin"][1]
    if span["size"] >= 0.86 * size or not -0.23 * size <= dx <= 0.2 * size:
        return text
    if -0.65 * size <= dy <= -0.2 * size:
        return text.translate(_RAISED_DIGITS)
    if 0.15 * size <= dy <= 0.55 * size:
        return text.translate(_LOWERED_DIGITS)
    return text


def _reflow_word_spaces(text: str, glyphs: list[tuple[dict, float]]) -> str:
    """Correct strong spacing outliers in one visible Latin prose line."""
    if (
        len(glyphs) != len(text) or len(text.split()) < 5 or len(text) < 26
        or not any(c.isspace() for c in text) or re.search(r"[@_=<>/\\]|[^\x00-\x7f]", text)
        or re.search(r"\S-\s+\S", text)
    ):
        return text
    letters = [
        (i, char, size) for i, (char, size) in enumerate(glyphs)
        if len(char["c"]) == 1 and char["c"].isalpha()
    ]
    if len(letters) < 2:
        return text
    result = list(text)
    for (i, left, size), (j, right, next_size) in zip(letters, letters[1:]):
        if abs(size - next_size) > 0.08 * size or abs(left["origin"][1] - right["origin"][1]) > 0.10 * size:
            continue
        gap = right["bbox"][0] - left["bbox"][2]
        if j == i + 1 and 0.34 * size <= gap <= 0.85 * size:
            result[j] = " " + result[j]
        elif j == i + 2 and text[i + 1] == " " and -0.20 * size <= gap <= 0.08 * size:
            space = glyphs[i + 1][0]["bbox"]
            if 0 <= space[2] - space[0] <= 0.12 * size:
                result[i + 1] = ""
    result_text = "".join(result)
    if result_text != text:
        return result_text

    words = [
        (glyphs[word.start()][0]["bbox"][0], glyphs[word.end() - 1][0]["bbox"][2], word[0])
        for word in re.finditer(r"\S+", text)
    ]
    if all(left[0] <= right[0] for left, right in zip(words, words[1:])):
        return text
    font = median(size for _, size in glyphs)
    baselines = [char["origin"][1] for char, _ in glyphs if not char["c"].isspace()]
    visual = sorted(words, key=lambda word: word[0])
    if max(baselines) - min(baselines) <= 0.12 * font and all(
        0.08 * font <= right[0] - left[1] <= 1.2 * font for left, right in zip(visual, visual[1:])
    ):
        return " ".join(word[2] for word in visual)
    return text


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
            horizontal = abs(line["dir"][0]) >= abs(line["dir"][1])
            texts, boxes, sizes, heights, axis_ticks = [], [], [], [], []
            # 按非空白字符统计粗体占比与主导字号，防止段首单个加粗词或公式大算子带偏整行样式
            bold_chars = total_chars = 0
            weighted_sizes: list[float] = []
            alpha_chars: list[tuple[str, float]] = []
            base = None
            baseline_span = None
            runs = []
            glyphs: list[tuple[dict, float]] = []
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
                positioned = _positioned_digits(span_text, span, base) if horizontal else span_text
                texts.append(positioned)
                if horizontal and line["dir"][0] > 0:
                    glyphs.extend((char, span["size"]) for char in chars)
                if span_text.strip():
                    if horizontal:
                        ink = [char for char in chars if not char["c"].isspace()]
                        ink_box = pymupdf.Rect(union_bbox([tuple(char["bbox"]) for char in ink])) & bounds
                        run_box = clipped if ink_box.is_empty else ink_box
                        runs.append(TextRun(span_text, tuple(run_box), ink[0]["origin"][1], span["size"]))
                    if positioned == span_text:
                        base = span
                    if baseline_span is None or span["size"] > baseline_span["size"]:
                        baseline_span = span
                    boxes.append(tuple(clipped))
                    sizes.append(span["size"])
                    span_bold = _is_bold_span(span)
                    for char in chars:
                        if char["c"].isspace():
                            continue
                        total_chars += 1
                        if span_bold:
                            bold_chars += 1
                        weighted_sizes.append(span["size"])
                        if char["c"].isalpha():
                            alpha_chars.append((char["c"], span["size"]))
                        box = pymupdf.Rect(char["bbox"]) & bounds
                        if not box.is_empty:
                            heights.append(box.height if horizontal else box.width)
                            if options.render_vector_figures and char["c"] in "0123456789.%()-":
                                axis_ticks.append(tuple(box))
            text = sanitize_block_text(
                _reflow_word_spaces("".join(texts), glyphs), normalize_nfkc=options.normalize_nfkc,
                preserve_trailing_soft_hyphen=True,
            ).strip()
            if text and boxes:
                bold = total_chars > 0 and (bold_chars / total_chars) >= 0.65
                # LaTeX Small-Caps (\scshape) 标题的词首大写字号为真实标题字号，其余小型大写字母约为 0.8 倍
                if alpha_chars and all(ch.isupper() for ch, _ in alpha_chars if "A" <= ch.upper() <= "Z") and any("A" <= ch <= "Z" for ch, _ in alpha_chars):
                    dominant_size = max(sz for ch, sz in alpha_chars if "A" <= ch <= "Z")
                else:
                    dominant_size = median(weighted_sizes) if weighted_sizes else None
                lines.append(TextLine(
                    text, union_bbox(boxes), tuple(sizes), bold,
                    median(heights) if heights else None, tuple(axis_ticks), dominant_size, vertical=not horizontal,
                    baseline=baseline_span["origin"][1] if horizontal and baseline_span is not None else None,
                    runs=tuple(runs),
                ))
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
    *, placement_number: int | None = None,
) -> bytes:
    if xref:
        pix = pymupdf.Pixmap(doc, xref)
        mask_xref = embedded_mask_xref(doc, xref)
        if mask_xref:
            pix = _with_mask(pix, pymupdf.Pixmap(doc, mask_xref))
    else:
        block = next((
            block for block in _image_blocks(page)
            if (placement_number is None or placement_number == block["number"])
            and _same_placement(image_bbox(page, block["bbox"]), bbox)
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


def spanning_rules(page: pymupdf.Page, bounds: BBox, options: PDFParseOptions) -> tuple[BBox, ...]:
    """提取跨越页面中轴线的独立水平细线（如 LaTeX 通栏三线表的 toprule/midrule/bottomrule）。"""
    width = bounds[2] - bounds[0]
    height = bounds[3] - bounds[1]
    if width <= 0 or height <= 0:
        return ()
    mid_x = (bounds[0] + bounds[2]) / 2
    min_width = options.full_width_min_ratio * width
    page_rect = pymupdf.Rect(bounds)
    rules: list[BBox] = []
    try:
        drawings = page.get_drawings()
    except Exception:
        logger.debug("cannot inspect PDF drawings for table rules on page %s", page.number + 1, exc_info=True)
        return ()
    for item in drawings:
        raw_rect = item.get("rect")
        if raw_rect is None:
            continue
        rect = pymupdf.Rect(raw_rect)
        if rect.y0 == rect.y1 and item.get("width"):
            half_stroke = item["width"] / 2
            rect.y0 -= half_stroke
            rect.y1 += half_stroke
        rect &= page_rect
        if rect.is_empty or rect.height > 4.0 or rect.width < min_width:
            continue
        # 排除紧贴页眉页脚边缘的装饰横线
        if rect.y1 <= bounds[1] + 0.06 * height or rect.y0 >= bounds[3] - 0.06 * height:
            continue
        if rect.x0 <= mid_x - 20.0 and rect.x1 >= mid_x + 20.0:
            rules.append(tuple(rect))
    return tuple(rules)
