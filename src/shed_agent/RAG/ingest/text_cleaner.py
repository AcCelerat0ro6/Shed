"""PaperAgent headings and WeKnora page cleanup on positioned PDF text lines."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median
from typing import TYPE_CHECKING

from .models import BBox, PDFParseOptions

if TYPE_CHECKING:
    from .pdf_parser import _ParsedPage

_ARTIFACTS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200b-\u200f\ud800-\udfff\ufeff\ufffe\uffff]")
_LINE_WRAP = re.compile(r"([-\u00ad])\n(?=.)")
_EN_FIG_ID = r"(?:(?-i:[A-Z])\.)?\d+(?-i:[a-z])?|(?-i:[A-Z])\d+"
_ZH_FIG_ID = r"(?:(?-i:[A-Z])\.)?\d+"
_FIGURE_NUMBER = rf"^(?:(?:Figure|Fig\.?)[ \t]+({_EN_FIG_ID})\b|图[ \t]*({_ZH_FIG_ID})(?![0-9A-Za-z]))"
_FIGURE_REFERENCE = re.compile(_FIGURE_NUMBER, re.I)
_CAPTION_END = r"(?:\.(?!\d|[ \t]+(?i:in contrast|in comparison|however|conversely|therefore)\b)|[:：|–—-](?!\d)|\Z)"
_SUBFIGURE = r"\((?:[a-z0-9]|[ivx]{1,4})\)[ \t]*"
_ZH_PROSE_CONT = r"(?:展示|给出|显示|表明|说明|描述|对比|比较|总结|列出|绘制|呈现|体现|反映|如|中|所|可|为|是|的|与|和|及|在)"
FIGURE_CAPTION = re.compile(
    rf"^(?:(?:Figure|Fig\.?)[ \t]+(?:{_EN_FIG_ID})\b(?:[ \t]*{_SUBFIGURE}(?=(?-i:[A-Z]))|[ \t]*(?:{_SUBFIGURE})?{_CAPTION_END}|[ \t]+(?=(?-i:[A-Z])))"
    rf"|图[ \t]*(?:{_ZH_FIG_ID})(?![0-9A-Za-z])(?:[ \t]*(?:{_SUBFIGURE})?{_CAPTION_END}|[ \t]+(?!{_ZH_PROSE_CONT})(?=[\u3400-\u9fffA-Z(（])))",
    re.I,
)
_ARXIV_LINE = re.compile(r"^arXiv:\s*\S+", re.I)
_ARXIV_INLINE = re.compile(r"\s*arXiv:\s*\S+\s*(?:\[[^\]]+\])?[^\n]*", re.I)
_PAGE_NUMBER = re.compile(r"\d{1,3}\Z")
_PAGE_CONTEXT = re.compile(r"(?:\bpage\b|\bp\.\s*\d+\b|\b\d+\s*(?:of|/)\s*\d+\b)", re.I)
_PAGE_LABEL = re.compile(r"(?:page\s+|p\.\s*)\d+(?:\s*(?:of|/)\s*\d+)?", re.I)
_CHART_DEBRIS = re.compile(r"^(?:[\d\s.]+|\d{1,2}|\d+-layer|iter\.\s*\(1e4\)|(?:training|test)\s+error\s*\(%\))$", re.I)
_CHART_LAYER = re.compile(r"^\d+-layer$", re.I)
_CHART_CONTEXT = re.compile(r"(?:\biter\.\s*\(1e4\)|\b(?:training|test)\s+error\b|\b\d+-layer\b)", re.I)
_LIST_ITEM = re.compile(r"^(?:[-*+•·]|\(\d+\)|\d+[.)])\s+")
_NUMBER = r"[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?"
_NUMERIC_VALUE = re.compile(_NUMBER)
_NUMERIC_ROW = re.compile(rf"(?P<label>[^\d\n]+?)\s+(?P<value>{_NUMBER})")
_CJK = re.compile(r"[\u3400-\u9fff\uf900-\ufaff\U00020000-\U000323af]")
_ALNUM_WORD = re.compile(r"[A-Za-z0-9]+")
_TABLE_CAPTION = re.compile(r"^(?:Table[ \t]+(?:(?-i:[A-Z])\.)?\d+\b|表[ \t]*(?:(?-i:[A-Z])\.)?\d+(?![0-9A-Za-z]))", re.I)

_SECTION_NUMBER = r"\d{1,2}(?:\.\d{1,2}){0,4}|(?-i:[A-Z])\.\d{1,2}(?:\.\d{1,2}){0,3}|[IVXLCDM]{1,6}"
_SECTION_PREFIX = rf"(?P<number>{_SECTION_NUMBER})(?:[.)][ \t]*|[ \t]+)"
SECTION_PATTERN = re.compile(
    rf"^(?:{_SECTION_PREFIX})?"
    r"(?P<section>Abstract|Introduction|Related\s+Work|Background|Preliminaries|"
    r"Methods?|Methodology|Approach|Experiments?|Results?|Evaluation|"
    r"Discussion|Conclusions?|Limitations|Acknowledgments?|Acknowledgements?|"
    r"References|Bibliography|"
    r"Appendix|Appendices|(?:Supplementary|Supplemental)(?:\s+Materials?)?|"
    r"摘要|引言|相关工作|背景|方法|实验|结果|讨论|结论|局限|致谢|参考文献|附录)"
    r"(?P<suffix>[ \t]+(?-i:[A-Z0-9])[.)]?)?"
    r"(?:[ \t]*[:：–—-][ \t]*(?P<description>.+)|(?P<appendix_name>[ \t]+.+))?[ \t]*$",
    re.I,
)
_NUMBERED_HEADING = re.compile(rf"^{_SECTION_PREFIX}(?=[^\W\d_])", re.I)
_ROMAN_HEADING = re.compile(
    r"^(?P<number>(?-i:I{1,3}|IV|VI{0,3}|IX|XI{0,3}))\.[ \t]+(?=[A-Z\u3400-\u9fff])(?!.*,)(?!.*[A-Z]\.[ \t]*[A-Z])"
)
_DOTTED_HEADING = re.compile(
    r"^(?P<number>(?:[1-9]|1\d)(?:\.(?:[1-9]|1\d)){1,3})(?:[.)][ \t]*|[ \t]+)(?=[A-Z\u3400-\u9fff])"
)
_LETTERED_HEADING = re.compile(
    r"^(?P<number>[A-Z](?:\.\d{1,2}){0,3})(?:(?P<mark>[.)])[ \t]*(?=[^\W\d_])|[ \t]+(?=[A-Z\u3400-\u9fff]))"
)
_REFERENCES = {"references", "bibliography", "参考文献"}
_APPENDICES = {
    "appendix", "appendices",
    "supplementary", "supplementary material", "supplementary materials",
    "supplemental", "supplemental material", "supplemental materials",
    "附录",
}


@dataclass(slots=True)
class TextLine:
    text: str
    bbox: BBox
    font_sizes: tuple[float, ...]
    is_bold: bool
    height: float | None = None
    axis_ticks: tuple[BBox, ...] = ()

    @property
    def visual_height(self) -> float:
        return self.height if self.height is not None else median(self.font_sizes)


@dataclass(slots=True)
class TextBlock:
    index: int
    lines: list[TextLine]
    bbox: BBox
    heading_level: int = 0

    @property
    def text(self) -> str:
        text = _join_wrapped_words("\n".join(line.text for line in self.lines))
        if self.heading_level:
            text = " ".join(part.strip() for part in text.splitlines() if part.strip())
        return f"{'#' * self.heading_level} {text}" if self.heading_level else text

    @property
    def is_bold(self) -> bool:
        return any(line.is_bold for line in self.lines)


def union_bbox(boxes: list[BBox]) -> BBox:
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def classify_column(box: BBox, bounds: BBox, options: PDFParseOptions) -> str:
    x0, _, x1, _ = box
    width = bounds[2] - bounds[0]
    mid_x = (bounds[0] + bounds[2]) / 2
    tolerance = max(options.column_mid_tolerance_pt, width * 0.01)
    if x1 <= mid_x + tolerance:
        return "left"
    if x0 >= mid_x - tolerance:
        return "right"
    center = (x0 + x1) / 2
    if x1 - x0 >= options.full_width_min_ratio * width or abs(center - mid_x) <= 0.12 * width:
        return "full"
    return "left" if center < mid_x else "right"


def _in_lane(box: BBox, left: float, right: float) -> bool:
    return left <= (box[0] + box[2]) / 2 <= right


def _spans_both_columns(
    caption: TextLine, blocks: Sequence[TextBlock], clusters: Sequence[BBox],
    bounds: BBox, window_top: float, options: PDFParseOptions,
) -> bool:
    middle = (bounds[0] + bounds[2]) / 2
    cap_top = caption.bbox[1]
    nearby = [box for box in clusters if window_top < box[3] <= cap_top + 4]
    left = [box for box in nearby if box[0] < middle - 4]
    right = [box for box in nearby if box[2] > middle + 4]
    drawing_top = min(
        (min(a[1], b[1]) for a in left for b in right
         if min(a[3], b[3]) - max(a[1], b[1]) >= 0.5 * min(a[3] - a[1], b[3] - b[1])),
        default=None,
    )
    if drawing_top is None:
        return False
    if any(
        box[1] < cap_top and box[3] > cap_top + 4 and classify_column(box, bounds, options) == "right"
        for box in clusters
    ):
        return False
    # Independent figures and right-column paragraphs are boundaries, even
    # when a short caption at the left happens to align with their drawings.
    drawing_top = max(window_top, drawing_top)
    right_boundaries = sorted(
        (line.bbox[1], bool(line is block.lines[0] and FIGURE_CAPTION.match(line.text)) or is_table_caption(line.text))
        for block in blocks for line in block.lines
        if line.bbox[3] > drawing_top + 4 and classify_column(line.bbox, bounds, options) == "right"
        and (is_column_prose(line.text) or is_table_caption(line.text)
             or (line is block.lines[0] and FIGURE_CAPTION.match(line.text)))
    )
    if not right_boundaries:
        return True
    first_top, first_is_caption = right_boundaries[0]
    return first_top >= cap_top + caption.visual_height and not (
        first_is_caption and first_top <= cap_top + max(cap_top - drawing_top, 3 * caption.visual_height)
    )


@dataclass(frozen=True, slots=True)
class FigureRegion:
    window: BBox
    drawing_floor: float
    vector_box: BBox | None


def figure_region(
    caption: TextLine, blocks: Sequence[TextBlock], bounds: BBox, two_columns: bool,
    clusters: Sequence[BBox], options: PDFParseOptions,
) -> FigureRegion:
    left, top, right, bottom = bounds
    cap_top = caption.bbox[1]
    window_top = cap_top - (bottom - top) * options.max_figure_height_ratio
    column = classify_column(caption.bbox, bounds, options) if two_columns else "full"
    if column == "left" and _spans_both_columns(caption, blocks, clusters, bounds, window_top, options):
        column = "full"
    middle = (left + right) / 2
    if column == "left":
        right = max(middle, caption.bbox[2])
    elif column == "right":
        left = min(middle, caption.bbox[0])
    previous_caption = previous_body = top
    for block in blocks:
        for line in block.lines:
            box = line.bbox
            if not window_top < box[3] <= cap_top or box[0] >= right or box[2] <= left:
                continue
            if column != "full" and classify_column(box, bounds, options) not in (column, "full"):
                continue
            if FIGURE_CAPTION.match(block.lines[0].text):
                previous_caption = max(previous_caption, box[3])
            elif is_body_paragraph_line(line.text) or (_CJK.search(line.text) and not is_figure_interior_line(line.text)):
                previous_body = max(previous_body, box[3])
    top = max(window_top, previous_caption)
    boundary = max(previous_caption, previous_body)
    drawing_floor = max(window_top, boundary)
    panels = [
        (max(left, box[0]), max(drawing_floor, box[1]), min(right, box[2]), min(cap_top, box[3]))
        for box in clusters
        if boundary - 4 <= box[1] < cap_top and drawing_floor < min(cap_top, box[3]) and box[3] <= cap_top + 4
        and _in_lane(box, left, right)
    ]
    return FigureRegion((left, top, right, cap_top), drawing_floor, union_bbox(panels) if panels else None)


def _join_wrapped_words(text: str) -> str:
    def join(match: re.Match[str]) -> str:
        start, end = match.span()
        if start and text[start - 1].isalpha() and text[end].isalpha():
            return ""
        return match[0]

    return _LINE_WRAP.sub(join, text).replace("\u00ad", "")


def sanitize_block_text(text: str, *, normalize_nfkc: bool = True, preserve_trailing_soft_hyphen: bool = False) -> str:
    text = _ARTIFACTS.sub("", text).replace("\r\n", "\n").replace("\r", "\n")
    if normalize_nfkc:
        text = unicodedata.normalize("NFKC", text)
    if preserve_trailing_soft_hyphen and text.rstrip().endswith("\u00ad"):
        return _join_wrapped_words(text.rstrip()[:-1]) + "\u00ad"
    return _join_wrapped_words(text)


def merge_orphan_punctuation_lines(blocks: list[TextBlock], bounds: BBox, options: PDFParseOptions) -> list[TextBlock]:
    """Join WeKnora's punctuation-only fragments within a visual column."""
    result: list[TextBlock] = []
    for block in blocks:
        joined: list[TextLine] = []
        for line in block.lines:
            preceding = joined[-1] if joined else (result[-1].lines[-1] if result else None)
            text = line.text.strip()
            punctuation = 0 < len(text) <= 4 and all(c in ".,;:!?…·" or c.isspace() for c in text)
            if preceding is not None and punctuation:
                height = max(preceding.visual_height, line.visual_height)
                same_column = (
                    classify_column(preceding.bbox, bounds, options) == classify_column(line.bbox, bounds, options)
                    or abs(preceding.bbox[2] - line.bbox[0]) <= height
                )
                nearby = abs(preceding.bbox[3] - line.bbox[3]) <= height and same_column
                if joined or nearby:
                    suffix = "".join(text.split())
                    preceding.text = preceding.text + suffix if not preceding.text.endswith((" ", "-")) else f"{preceding.text} {text}".strip()
                    preceding.bbox = union_bbox([preceding.bbox, line.bbox])
                    if not joined:
                        result[-1].bbox = union_bbox([result[-1].bbox, line.bbox])
                    continue
            joined.append(line)
        if joined:
            block.lines = joined
            block.bbox = union_bbox([line.bbox for line in joined])
            result.append(block)
    return result


def is_chart_debris_line(line: str) -> bool:
    text = line.strip()
    if not text:
        return False
    if _CHART_DEBRIS.fullmatch(text) or _CHART_LAYER.fullmatch(text):
        return True
    return bool(re.fullmatch(r"[\d\s.()-]+", text) and len(text) <= 24 and sum(c.isdigit() for c in text) >= 3)


def is_body_paragraph_line(text: str) -> bool:
    text = text.strip()
    return (len(text) >= 48 and len(text.split()) >= 8) or len(_CJK.findall(text)) >= 16


def is_table_caption(text: str) -> bool:
    return bool(_TABLE_CAPTION.match(text))


def is_column_prose(text: str) -> bool:
    stripped = text.strip()
    if is_body_paragraph_line(stripped):
        return True
    if len(stripped) >= 35 and len(stripped.split()) >= 6:
        return True
    cjk_count = len(_CJK.findall(stripped))
    if cjk_count and 2 * cjk_count + sum(len(w) for w in _ALNUM_WORD.findall(stripped)) >= 24:
        return True
    return len(stripped) >= 15 and (
        stripped.endswith(("。", "！", "？")) or (len(stripped.split()) >= 3 and stripped.endswith((".", "!", "?")))
    )


def is_prose_paragraph(text: str) -> bool:
    stripped = text.strip()
    if not any(mark in stripped for mark in ".。!?！？,，;；:："):
        return False
    if len(stripped) >= 48 and len(stripped.split()) >= 8:
        return True
    cjk_count = len(_CJK.findall(stripped))
    return bool(cjk_count and 2 * cjk_count + sum(len(w) for w in _ALNUM_WORD.findall(stripped)) >= 24)


def is_figure_interior_line(text: str) -> bool:
    text = text.strip()
    if (not text or _FIGURE_REFERENCE.match(text) or _section_match(text) or _NUMBERED_HEADING.match(text) or _LIST_ITEM.match(text)
            or _TABLE_CAPTION.match(text) or re.match(r"^算法\s*\d+\b", text) or "=" in text):
        return False
    if _ARXIV_LINE.match(text) or _PAGE_NUMBER.fullmatch(text):
        return True
    if is_body_paragraph_line(text):
        return False
    if is_chart_debris_line(text):
        return True
    if _CJK.search(text) and text.endswith(tuple("，；：。！？、,;:.!?")):
        return False
    if text.endswith((".", "。", "!", "?", "！")) and len(text) >= 15:
        return False
    return len(text.split()) < 7 and len(text) <= 40


def has_figure_line_spacing(above: TextLine, below: TextLine) -> bool:
    return below.bbox[1] - above.bbox[3] <= 2.5 * max(above.visual_height, below.visual_height)


def is_in_figure_label_area(line: TextLine, drawing: BBox) -> bool:
    center = (line.bbox[0] + line.bbox[2]) / 2
    # Tick rows, an axis title and panel labels can sit below the drawing.
    return (
        drawing[0] <= center <= drawing[2]
        and drawing[1] <= line.bbox[3]
        and line.bbox[1] <= drawing[3] + 4.5 * max(line.font_sizes)
    )


def _structured_numeric_rows(lines: list[str]) -> list[int]:
    rows = []
    for index, line in enumerate(lines):
        match = _NUMERIC_ROW.fullmatch(line.strip())
        if not match:
            continue
        label = match["label"].strip()
        if label and len(label) <= 60 and len(label.split()) <= 4 and label[-1] not in ".,;:!?" and any(c.isalpha() for c in label):
            rows.append(index)
    return rows if any(second - first <= 3 for first, second in zip(rows, rows[1:])) else []


def _tail_looks_like_numeric_table(lines: list[TextLine]) -> bool:
    tail = [line.text.strip() for line in lines[-10:] if line.text.strip()]
    rows = _structured_numeric_rows(tail)
    if rows and rows[-1] == len(tail) - 1:
        return True

    for index, header in enumerate(tail[:-2]):
        if (not is_chart_debris_line(header) and any(c.isalpha() for c in header)
                and not is_body_paragraph_line(header)
                and all(_NUMERIC_VALUE.fullmatch(value) for value in tail[index + 1:])):
            return True
    pairs = 0
    index = len(tail) - 1
    while index >= 1:
        label, value = tail[index - 1:index + 1]
        if not (label and len(label) <= 60 and not is_chart_debris_line(label)
                and any(c.isalpha() for c in label) and _NUMERIC_VALUE.fullmatch(value)):
            break
        pairs += 1
        index -= 2
    return pairs >= 2


def _bitmap_between(upper: TextLine, lower: TextLine, bitmaps: Sequence[BBox]) -> bool:
    # A glyph box can extend a fraction of a point into the top of the image.
    return any(upper.bbox[3] <= box[1] + 1 and box[3] <= lower.bbox[1] + 3 for box in bitmaps)


def _vector_chart_labels(lines: list[TextLine], region: FigureRegion, clusters: Sequence[BBox]) -> set[int]:
    box = region.vector_box
    if box is None:
        return set()
    inside = [
        line for line in lines
        if line.bbox[3] >= box[1] - 4 and line.bbox[1] <= box[3] + 4 and is_figure_interior_line(line.text)
    ]
    ticks, labels = [], []
    for line in inside:
        (ticks if is_chart_debris_line(line.text) else labels).append(line)

    # A legend and its axis ticks are separated across the page. Cells
    # sharing a baseline are evidence for aligned table columns instead.
    aligned = set()
    separated = []
    for tick in ticks:
        for label in labels:
            if min(tick.bbox[2], label.bbox[2]) >= max(tick.bbox[0], label.bbox[0]):
                continue
            if abs(tick.bbox[3] - label.bbox[3]) <= 0.5 * max(tick.visual_height, label.visual_height):
                aligned.update((id(tick), id(label)))
            else:
                separated.append((id(tick), id(label)))
    legend = [(tick, label) for tick, label in separated if tick not in aligned and label not in aligned]
    chart = {line for pair in legend for line in pair} if len({tick for tick, _ in legend}) >= 2 else set()

    # Repeated numbered labels in separate drawn boxes are diagram nodes,
    # independently of the words used to name them.
    area = (box[2] - box[0]) * (box[3] - box[1])
    children = [c for c in clusters if (c[2] - c[0]) * (c[3] - c[1]) < 0.65 * area]
    numbered_nodes = defaultdict(list)
    for line in labels:
        if match := _NUMERIC_ROW.fullmatch(line.text):
            x = (line.bbox[0] + line.bbox[2]) / 2
            y = (line.bbox[1] + line.bbox[3]) / 2
            child = next((c for c in children if c[0] <= x <= c[2] and c[1] <= y <= c[3]), None)
            if child is not None:
                numbered_nodes[match["label"].casefold()].append((child, id(line)))
    for nodes in numbered_nodes.values():
        if len({child for child, _ in nodes}) >= 2:
            chart.update(node for _, node in nodes)
    return chart


def _strip_chart_text_debris(
    lines: list[TextLine], max_height: float, bitmaps: Sequence[BBox], *, caption: TextLine | None = None,
) -> set[int]:
    def connected(upper: TextLine, lower: TextLine) -> bool:
        return lower.bbox[1] - upper.bbox[1] <= max_height and not _bitmap_between(upper, lower, bitmaps)

    removed = set()
    i = 0
    while i < len(lines):
        if not is_chart_debris_line(lines[i].text):
            i += 1
            continue
        j = i + 1
        while j < len(lines) and is_chart_debris_line(lines[j].text) and connected(lines[i], lines[j]):
            j += 1
        if j - i >= 3 and not _tail_looks_like_numeric_table(lines[max(0, i - 2):j]):
            start = i - 1 if i and connected(lines[i - 1], lines[i]) else i
            end = j + 1 if j < len(lines) and connected(lines[i], lines[j]) else j
            has_context = any(
                line is caption or (not _FIGURE_REFERENCE.match(line.text) and _CHART_CONTEXT.search(line.text))
                for line in lines[start:end]
            )
            # Tick rows may be separated from their caption by explanatory text.
            if caption and j + 1 < len(lines) and lines[j + 1] is caption and is_body_paragraph_line(lines[j].text):
                rows = [line.text.split() for line in lines[i:j]]
                has_context |= all(len(row) >= 2 and all(_NUMERIC_VALUE.fullmatch(n) for n in row) for row in rows)
            if has_context:
                removed.update(id(line) for line in lines[i:j])
        i = j
    return removed


def _strip_lines_above_figure_captions(
    lines: list[TextLine], page: _ParsedPage, options: PDFParseOptions,
) -> list[TextLine]:
    removed = set()
    visual = sorted(lines, key=lambda line: (line.bbox[1], line.bbox[0]))
    bounds = page.bounds
    height = (bounds[3] - bounds[1]) * options.max_figure_height_ratio
    surviving = {id(line) for line in lines}
    captions = (block.lines[0] for block in page.blocks if FIGURE_CAPTION.match(block.lines[0].text))
    for caption in sorted(captions, key=lambda line: (line.bbox[1], line.bbox[0])):
        if id(caption) not in surviving:
            continue
        region = figure_region(caption, page.blocks, bounds, page.two_columns, page.drawing_clusters, options)
        left, top, right, cap_top = region.window
        lane_bitmaps = [box for box in page.bitmap_bounds if box[0] < right and box[2] > left]
        lane = []
        for line in visual:
            if not top <= line.bbox[1] < cap_top or not _in_lane(line.bbox, left, right) or id(line) in removed:
                continue
            if _bitmap_between(line, caption, lane_bitmaps):
                continue
            if region.vector_box:
                middle = (line.bbox[1] + line.bbox[3]) / 2
                if middle < region.vector_box[1] and not (is_chart_debris_line(line.text) and line.bbox[3] >= region.vector_box[1] - 4):
                    continue
            lane.append(line)
        chart_labels = _vector_chart_labels(lane, region, page.drawing_clusters)
        below = caption
        while lane:
            above = lane[-1]
            if not is_figure_interior_line(above.text) or (
                id(above) not in chart_labels and _tail_looks_like_numeric_table(lane)
            ):
                break
            within_drawing = region.vector_box and above.bbox[1] <= region.vector_box[3]
            if not within_drawing and not is_chart_debris_line(above.text) and not has_figure_line_spacing(above, below):
                break
            if options.render_vector_figures and region.vector_box is not None and (
                within_drawing or is_in_figure_label_area(above, region.vector_box)
            ):
                page.figure_labels.setdefault(id(caption), []).append(above)
            if options.strip_chart_text_debris:
                removed.add(id(above))
            below = lane.pop()
        if options.strip_chart_text_debris and lane:
            removed.update(_strip_chart_text_debris([*lane, caption], height, lane_bitmaps, caption=caption))
    if options.strip_chart_text_debris:
        mid = (bounds[0] + bounds[2]) / 2
        lanes = [(bounds[0], mid), (mid, bounds[2])] if page.two_columns else [(bounds[0], bounds[2])]
        for left, right in lanes:
            lane = [line for line in visual if _in_lane(line.bbox, left, right) and id(line) not in removed]
            lane_bitmaps = [box for box in page.bitmap_bounds if box[0] < right and box[2] > left]
            removed.update(_strip_chart_text_debris(lane, height, lane_bitmaps))
    return [line for line in lines if id(line) not in removed]


def _strip_repeating_lines(pages: list[list[TextLine]]) -> list[list[TextLine]]:
    if len(pages) < 4:
        return pages
    edges: Counter[str] = Counter()
    page_edges = [_visual_edge_indices(lines) for lines in pages]
    for lines, indices in zip(pages, page_edges, strict=True):
        edges.update({lines[i].text for i in indices if len(lines[i].text) <= 80 and not _section_match(lines[i].text)})
    threshold = max(2, len(pages) * 3 // 5)
    repeating = {text for text, count in edges.items() if count >= threshold}
    return [
        [line for i, line in enumerate(lines) if i not in indices or line.text not in repeating]
        for lines, indices in zip(pages, page_edges, strict=True)
    ]


def _visual_edge_indices(lines: list[TextLine], tolerance: float = 4) -> set[int]:
    if not lines:
        return set()
    top = min(line.bbox[1] for line in lines)
    bottom = max(line.bbox[3] for line in lines)
    return {i for i, line in enumerate(lines) if line.bbox[1] <= top + tolerance or line.bbox[3] >= bottom - tolerance}


def _strip_arxiv_and_page_num_lines(lines: list[TextLine], bounds: BBox) -> list[TextLine]:
    edges = _visual_edge_indices(lines)
    margin = 0.1 * (bounds[3] - bounds[1])
    kept = []
    for index, line in enumerate(lines):
        text = line.text
        if _ARXIV_LINE.match(text):
            continue
        if _PAGE_NUMBER.fullmatch(text):
            neighbors = lines[max(0, index - 1):index] + lines[index + 1:index + 2]
            if any(_ARXIV_LINE.match(other.text) for other in neighbors):
                continue
            if index in edges and any(_PAGE_CONTEXT.search(other.text) for other in neighbors):
                continue
        if text := _ARXIV_INLINE.sub("", text).strip():
            line.text = text
            kept.append(line)
    edges = _visual_edge_indices(kept)
    return [
        line for i, line in enumerate(kept) if not _PAGE_LABEL.fullmatch(line.text)
        or (i not in edges and bounds[1] + margin < line.bbox[1] and line.bbox[3] < bounds[3] - margin)
    ]


def clean_pages(pages: list[_ParsedPage], options: PDFParseOptions) -> None:
    page_lines = []
    for page in pages:
        visual = sorted(
            (line for block in page.blocks for line in block.lines if line.text),
            key=lambda line: (line.bbox[1], line.bbox[0]),
        )
        lines = _strip_arxiv_and_page_num_lines(visual, page.bounds)
        if options.strip_chart_text_debris or options.render_vector_figures:
            lines = _strip_lines_above_figure_captions(lines, page, options)
        page_lines.append(lines)
    without_repeated = _strip_repeating_lines(page_lines) if options.strip_repeating_edges else page_lines
    for page, lines in zip(pages, without_repeated, strict=True):
        kept = {id(line) for line in lines}
        for block in page.blocks:
            block.lines = [line for line in block.lines if id(line) in kept]
            if block.lines:
                block.bbox = union_bbox([line.bbox for line in block.lines])
        page.blocks[:] = [block for block in page.blocks if block.lines]


def _short_heading(text: str, *, max_len: int = 80) -> bool:
    return len(text) <= max_len and "\n" not in text and not text.endswith(tuple(".。!！?？,，;；:："))


def _same_heading_style(first: TextLine, second: TextLine) -> bool:
    return first.is_bold == second.is_bold and abs(max(first.font_sizes) - max(second.font_sizes)) <= 0.5


def _block_heading_text(block: TextBlock) -> str | None:
    if len(block.lines) == 1:
        return block.text if _short_heading(block.text) else None
    if 2 <= len(block.lines) <= 3 and all(_same_heading_style(block.lines[0], line) for line in block.lines[1:]):
        flat = " ".join(part.strip() for part in block.text.splitlines() if part.strip())
        if _short_heading(flat, max_len=100):
            return flat
    return None


def _section_key(match: re.Match[str]) -> str:
    return " ".join(match["section"].casefold().split())


def _section_match(text: str, *, strong: bool = False) -> re.Match[str] | None:
    if not _short_heading(text, max_len=100) or not (match := SECTION_PATTERN.fullmatch(text)):
        return None
    appendix = _section_key(match) in _APPENDICES
    if match["suffix"] and not appendix:
        return None
    if match["appendix_name"] and not (appendix and (match["suffix"] or "").endswith((".", ")"))):
        return None
    if match["description"] and not (strong or (appendix and match["suffix"])):
        return None
    return match


def _visual_level(text: str, height: float, body: float, *, max_len: int = 80) -> int:
    minimum = 4 if _CJK.search(text) or _NUMBERED_HEADING.match(text) else 8
    if (len(text) < minimum or not _short_heading(text, max_len=max_len) or _FIGURE_REFERENCE.match(text)
            or is_table_caption(text) or "=" in text or not any(c.isalpha() for c in text)):
        return 0
    return 2 if height >= 1.15 * body else 0


def _is_distinct_heading_line(line: TextLine, body: float, detect_headings: bool) -> bool:
    if not detect_headings:
        return False
    if _visual_level(line.text, max(line.font_sizes), body):
        return True
    return (
        line.is_bold and _short_heading(line.text) and len(line.text) >= 4
        and bool(_NUMBERED_HEADING.match(line.text))
        and not _FIGURE_REFERENCE.match(line.text) and not is_table_caption(line.text) and "=" not in line.text
    )


def _split_at_headings(blocks: list[TextBlock], body: float, detect_headings: bool) -> list[TextBlock]:
    # A descriptive heading needs typographic evidence even in a standalone block.
    next_index = max((block.index for block in blocks), default=0) + 1
    result = []
    for block in blocks:
        groups: list[list[TextLine]] = [[]]
        index = 0
        while index < len(block.lines):
            line = block.lines[index]
            strong = line.is_bold or (detect_headings and bool(_visual_level(line.text, max(line.font_sizes), body)))
            if (index == 0 or strong) and _section_match(line.text, strong=strong):
                if groups[-1]:
                    groups.append([])
                groups[-1].append(line)
                groups.append([])
                index += 1
                continue
            if _is_distinct_heading_line(line, body, detect_headings):
                end = index + 1
                while (
                    end < min(len(block.lines), index + 3)
                    and _same_heading_style(line, block.lines[end])
                    and not block.lines[end - 1].text.endswith(tuple(".。!！?？;；:："))
                ):
                    end += 1
                candidate = " ".join(ln.text.strip() for ln in block.lines[index:end] if ln.text.strip())
                has_contrasting_neighbor = (
                    (index > 0 and not _same_heading_style(line, block.lines[index - 1]))
                    or (end < len(block.lines) and not _same_heading_style(line, block.lines[end]))
                )
                if has_contrasting_neighbor and _short_heading(candidate, max_len=100) and (
                    not _FIGURE_REFERENCE.match(candidate) and not is_table_caption(candidate) and "=" not in candidate
                ):
                    if groups[-1]:
                        groups.append([])
                    groups[-1].extend(block.lines[index:end])
                    groups.append([])
                    index = end
                    continue
            groups[-1].append(line)
            index += 1
        for i, group in enumerate(group for group in groups if group):
            result.append(TextBlock(block.index if i == 0 else next_index, group, union_bbox([line.bbox for line in group])))
            if i:
                next_index += 1
    return result


def _find_title(blocks: list[TextBlock], bounds: BBox, body: float, options: PDFParseOptions, metadata: str) -> str:
    _, top, _, bottom = bounds
    top_blocks = sorted(blocks, key=lambda block: block.bbox[1])[:8]
    match_title = " ".join(metadata.split()).casefold()
    candidates = []
    preceding_prose = False
    for block in top_blocks:
        text = " ".join(block.text.split())
        if (block.bbox[1] > top + 0.35 * (bottom - top) or _section_match(text, strong=True)
                or _FIGURE_REFERENCE.match(text) or _NUMBERED_HEADING.match(text)
                or is_table_caption(text) or "=" in text):
            continue
        if match_title and text.casefold() == match_title:
            block.heading_level = 1
            return text
        height = median(max(line.font_sizes) for line in block.lines)
        minimum = 4 if _CJK.search(text) else 8
        if not preceding_prose and options.detect_headings and height >= 1.35 * body and minimum <= len(text) <= 220 and len(block.lines) <= 3:
            if not text.endswith(tuple(".。!！?？,，;；:：")) and any(c.isalpha() for c in text):
                full = classify_column(block.bbox, bounds, options) == "full"
                candidates.append((full, height, text, block))
        preceding_prose |= is_body_paragraph_line(text) and text.endswith((".", "。", "!", "！", "?", "？"))
    if not candidates:
        return metadata
    _, _, title, block = max(candidates, key=lambda candidate: candidate[:2])
    block.heading_level = 1
    return title


@dataclass(frozen=True, slots=True)
class PageSections:
    starts_excluded: bool = False
    excluded: frozenset[int] = frozenset()


def format_sections(
    pages: list[list[TextBlock]], options: PDFParseOptions, metadata_title: str, first_bounds: BBox,
) -> tuple[str, list[PageSections]]:
    heights = [median(line.font_sizes) for blocks in pages for block in blocks for line in block.lines]
    body = median(heights) if heights else 1.0
    for blocks in pages:
        blocks[:] = _split_at_headings(blocks, body, options.detect_headings)

    visual = {}
    if options.detect_headings:
        for blocks in pages:
            for block in blocks:
                candidate = _block_heading_text(block)
                if candidate is None:
                    continue
                max_len = 80 if len(block.lines) == 1 else 100
                min_line_max = min(max(line.font_sizes) for line in block.lines)
                level = _visual_level(candidate, min_line_max, body, max_len=max_len)
                if level:
                    visual[id(block)] = level
        if len(visual) > max(1, int(0.4 * len(heights))):
            visual.clear()

    title = _find_title(pages[0], first_bounds, body, options, metadata_title)
    sections = []
    excluded_section: str | None = None
    appendix_context: str | None = None
    active_h2_size: float | None = None
    for blocks in pages:
        starts_excluded = excluded_section is not None
        skipped: set[int] = set()
        for block in blocks:
            if block.heading_level == 1:
                if excluded_section is not None:
                    skipped.add(block.index)
                    title = metadata_title
                continue
            candidate_text = _block_heading_text(block)
            text = candidate_text if candidate_text is not None else block.text
            visual_level = visual.get(id(block), 0)
            match = _section_match(text, strong=block.is_bold or bool(visual_level)) if candidate_text is not None else None
            valid_heading_text = (
                candidate_text is not None and len(text) >= 4
                and not _FIGURE_REFERENCE.match(text) and not is_table_caption(text) and "=" not in text
                and any(c.isalpha() for c in text)
            )
            numbered = _NUMBERED_HEADING.match(text) if valid_heading_text else None
            structured_numbered = (
                (_ROMAN_HEADING.match(text) or _DOTTED_HEADING.match(text))
                if (valid_heading_text and options.detect_headings and len(block.lines) == 1)
                else None
            )
            lettered = None
            if appendix_context and options.detect_headings and candidate_text is not None:
                candidate = _LETTERED_HEADING.match(text)
                if candidate and (appendix_context == "appendix" or candidate["number"][0] == "A"):
                    numbered_letter = candidate["mark"] or "." in candidate["number"]
                    if visual_level or (numbered_letter and block.is_bold):
                        lettered = candidate
            bold_numbered = numbered and options.detect_headings and block.is_bold
            if appendix_context == "references" and not (match or lettered):
                # Bibliography entries can themselves be bold or enlarged.
                visual_level = 0
                bold_numbered = False
                structured_numbered = None
            if match or visual_level or bold_numbered or structured_numbered or lettered:
                heading = lettered or match or numbered or structured_numbered
                number = (heading["number"] or "") if heading else ""
                section = _section_key(match) if match else ""
                block_size = max(max(line.font_sizes) for line in block.lines)
                if heading:
                    level = min(6, 2 + number.count("."))
                    if level == 2:
                        active_h2_size = block_size
                else:
                    if active_h2_size is not None and block_size <= active_h2_size * 0.92:
                        level = 3
                    else:
                        level = visual_level
                        if level == 2:
                            active_h2_size = block_size
                appendix = lettered is not None or section in _APPENDICES
                if section in _REFERENCES:
                    appendix_context = "references"
                elif appendix:
                    appendix_context = "appendix"
                if options.exclude_appendix and appendix:
                    excluded_section = "appendix"
                elif excluded_section != "appendix":
                    if options.exclude_references and section in _REFERENCES:
                        excluded_section = "references"
                    elif appendix or (match and level == 2 and section not in _REFERENCES):
                        excluded_section = None
                        appendix_context = "appendix" if appendix else None
                block.heading_level = level
            if excluded_section is not None:
                skipped.add(block.index)
        sections.append(PageSections(starts_excluded, frozenset(skipped)))
    return title, sections
