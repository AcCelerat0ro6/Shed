"""学术 PDF 文本清洗、章节标题结构识别与图表区域分析模块（本地 PyMuPDF 路径）。

本模块面向中英文学术论文版面特征，在 ``TextLine`` / ``TextBlock`` 几何结构上提供四组能力：
1. **文本净化与断词恢复（``sanitize_block_text`` / ``wrapped_word_edits`` / ``merge_orphan_punctuation_lines``）**：
   剔除控制字符、在保护 Unicode 上下标数字的前提下执行 NFKC 归一化、拼接跨行/跨块连字符断词与孤立标点行；
2. **页面级噪声清洗（``clean_pages``）**：
   剥离印刷页码、arXiv 水印、跨页重复页眉页脚以及矢量图/折线图上方的坐标轴刻度与短标签碎片；
3. **学术章节结构与裁剪（``format_sections``）**：
   合并 LaTeX 拆分编号标题、提取首页主标题并隔离作者/机构前置块，识别 H1~H6 章节层级并按配置裁剪参考文献与附录；
4. **图表与分栏几何判定（``figure_region`` / ``classify_column`` / ``is_prose_paragraph`` 等）**：
   为 ``pdf_parser`` 与 ``image_filters`` 提供通栏图表窗口、多子图面板连通分量与散文行判别原语。"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from statistics import median
from typing import TYPE_CHECKING

from .models import BBox, PDFParseOptions
from .source_remap import TextEdit, rewrite_markdown

if TYPE_CHECKING:
    from .pdf_parser import _ParsedPage


@dataclass(frozen=True, slots=True)
class TextRun:
    """单行内具有统一字号与基线的水平可见字形片段（供公式几何重建使用）。"""

    text: str
    bbox: BBox
    baseline: float
    size: float


@dataclass(slots=True)
class TextLine:
    """带页面边界框、字号分布、粗体标记与可选坐标轴刻度的单条视觉文本行。"""

    text: str
    bbox: BBox
    font_sizes: tuple[float, ...]
    is_bold: bool
    height: float | None = None
    axis_ticks: tuple[BBox, ...] = ()
    dominant_size: float | None = None
    vertical: bool = False
    baseline: float | None = None
    runs: tuple[TextRun, ...] = ()

    @property
    def visual_height(self) -> float:
        return self.height if self.height is not None else self.main_font_size

    @property
    def main_font_size(self) -> float:
        return self.dominant_size if self.dominant_size is not None else median(self.font_sizes)


@dataclass(slots=True)
class TextBlock:
    """由多条连续视觉行组成的文本块，承载标题层级、表格标记与公式编号等语义属性。"""

    index: int
    lines: list[TextLine]
    bbox: BBox
    heading_level: int = 0
    is_table: bool = False
    equation_number: str | None = None

    @property
    def raw_text(self) -> str:
        text = "\n".join(line.text for line in self.lines)
        return text if self.is_table else _join_wrapped_words(text)

    @property
    def text(self) -> str:
        text = self.raw_text
        if self.heading_level:
            text = " ".join(part.strip() for part in text.splitlines() if part.strip())
            return f"{'#' * self.heading_level} {text}"
        # 对非标题块行首的 '#' 进行转义，防止表格中的 '# params'、'# layers' 被识别为 Markdown 一级标题
        return rewrite_markdown(text, literal_heading_edits(text))

    @property
    def is_bold(self) -> bool:
        return any(line.is_bold for line in self.lines)


@dataclass(frozen=True, slots=True)
class FigureRegion:
    """围绕单条图注推导出的矢量图搜索窗口、绘图底界、向量框及关联多子图面板。"""

    window: BBox
    drawing_floor: float
    vector_box: BBox | None
    panels: tuple[BBox, ...] = ()


@dataclass(frozen=True, slots=True)
class PageSections:
    """单页在章节裁剪状态机下的排除结果（是否从页首即处于排除区 + 排除块索引集合）。"""

    starts_excluded: bool = False
    excluded: frozenset[int] = frozenset()


def clean_pages(pages: list[_ParsedPage], options: PDFParseOptions, metadata_title: str = "") -> None:
    """执行全篇文本页清洗：剔除印刷页码、arXiv 水印、图注上方图内文字碎片与跨页重复页眉页脚，并合并跨块连字符断词。"""
    page_numbers = _printed_page_numbers(pages) if options.strip_repeating_edges else set()
    page_lines = []
    for page in pages:
        visual = sorted(
            (line for block in page.blocks if not block.is_table for line in block.lines if line.text),
            key=lambda line: (line.bbox[1], line.bbox[0]),
        )
        lines = _strip_arxiv_and_page_num_lines([line for line in visual if id(line) not in page_numbers], page.bounds)
        if options.strip_chart_text_debris or options.render_vector_figures:
            lines = _strip_lines_above_figure_captions(lines, page, options)
        page_lines.append(lines)
    without_repeated = page_lines
    if options.strip_repeating_edges and len(pages) >= 4:
        protected = set()
        if pages[0].number == 1:
            heights = [line.main_font_size for lines in page_lines for line in lines]
            _, group = _title_candidate(pages[0].blocks, pages[0].bounds, median(heights) if heights else 1.0, options, metadata_title)
            protected = {id(line) for block in group for line in block.lines}
        without_repeated = _strip_repeating_lines(page_lines, protected)
    vocabulary = {word.casefold() for lines in without_repeated for line in lines for word in _WORD.findall(line.text)}
    for page, lines in zip(pages, without_repeated, strict=True):
        kept = {id(line) for line in lines}
        for block in page.blocks:
            if block.is_table:
                continue
            block.lines = [line for line in block.lines if id(line) in kept]
            if block.lines:
                block.bbox = union_bbox([line.bbox for line in block.lines])
        page.blocks[:] = [block for block in page.blocks if block.lines]
        _merge_cross_block_wraps(page, vocabulary)


def format_sections(
    pages: list[list[TextBlock]], options: PDFParseOptions, metadata_title: str, first_bounds: BBox,
) -> tuple[str, list[PageSections]]:
    """识别全篇论文主标题与各级学术章节标题（H1~H6），并按 ``exclude_references`` / ``exclude_appendix`` 标记排除区。"""
    heights = [line.main_font_size for blocks in pages for block in blocks for line in block.lines]
    body = median(heights) if heights else 1.0
    for blocks in pages:
        blocks[:] = _merge_inline_section_numbers(blocks, body, first_bounds)
        blocks[:] = _split_at_headings(blocks, body, options.detect_headings)

    title = _find_title(pages[0], first_bounds, body, options, metadata_title) if pages else metadata_title
    front_matter = _first_page_front_matter_ids(pages[0], body) if pages else set()

    visual = {}
    if options.detect_headings:
        for blocks in pages:
            for block in blocks:
                if block.is_table or block.heading_level == 1 or id(block) in front_matter:
                    continue
                candidate = _block_heading_text(block)
                if candidate is None:
                    continue
                max_len = 80 if len(block.lines) == 1 else 100
                min_line_size = min(line.main_font_size for line in block.lines)
                level = _visual_level(candidate, min_line_size, body, max_len=max_len)
                if level:
                    visual[id(block)] = level
        if len(visual) > max(1, int(0.4 * len(heights))):
            visual.clear()

    sections = []
    excluded_section: str | None = None
    appendix_context: str | None = None
    active_h2_size: float | None = None
    for blocks in pages:
        starts_excluded = excluded_section is not None
        skipped: set[int] = set()
        for block in blocks:
            if block.is_table:
                if excluded_section is not None:
                    skipped.add(block.index)
                continue
            if block.heading_level == 1:
                if excluded_section is not None:
                    skipped.add(block.index)
                    title = metadata_title
                continue
            if id(block) in front_matter:
                if excluded_section is not None:
                    skipped.add(block.index)
                continue
            candidate_text = _block_heading_text(block)
            text = candidate_text if candidate_text is not None else block.raw_text
            visual_level = visual.get(id(block), 0)
            match = _section_match(text, strong=block.is_bold or bool(visual_level)) if candidate_text is not None else None
            if (
                match is not None
                and not match["number"]
                and _section_key(match) not in (_REFERENCES | _APPENDICES | {"abstract", "摘要"})
                and _is_table_header_cell(block, blocks, body)
            ):
                match = None
                visual_level = 0
            valid_heading_text = (
                candidate_text is not None and len(text) >= 4
                and not _FIGURE_REFERENCE.match(text) and not is_table_caption(text)
                and not _is_non_heading_artifact(text)
                and any(c.isalpha() for c in text)
            )
            numbered = _NUMBERED_HEADING.match(text) if valid_heading_text else None
            structured_numbered = (
                (_ROMAN_HEADING.match(text) or _DOTTED_HEADING.match(text))
                if (valid_heading_text and options.detect_headings and len(block.lines) == 1)
                else None
            )
            lettered = None
            if appendix_context and options.detect_headings and candidate_text is not None and not _is_non_heading_artifact(text):
                candidate = _LETTERED_HEADING.match(text)
                if candidate and (appendix_context == "appendix" or candidate["number"][0] == "A"):
                    numbered_letter = candidate["mark"] or "." in candidate["number"]
                    # 在附录或参考文献之后，兼容无点号的加粗字母附录标题（如 'A Extended Related Work'），但排除普通冠词文献标题
                    bold_unmarked_a = (
                        candidate["number"] == "A"
                        and block.is_bold
                        and len(text.split()) <= 8
                        and not re.match(r"^A\s+(?:Survey|Study|Review|Method|Model|Framework|System|New|Novel|Simple|Fast|Deep|Large)\b", text)
                    )
                    if visual_level or (numbered_letter and block.is_bold) or bold_unmarked_a:
                        lettered = candidate
            bold_numbered = numbered and options.detect_headings and block.is_bold
            if appendix_context == "references" and not (match or lettered):
                # 参考文献条目本身也可能局部加粗或放大，仅识别显式附录/章节标题。
                visual_level = 0
                bold_numbered = False
                structured_numbered = None
            if match or visual_level or bold_numbered or structured_numbered or lettered:
                heading = lettered or match or numbered or structured_numbered
                number = (heading["number"] or "") if heading else ""
                section = _section_key(match) if match else ""
                block_size = max(line.main_font_size for line in block.lines)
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
                if section in _REFERENCES:
                    excluded_section = "references" if options.exclude_references else None
                elif appendix:
                    excluded_section = "appendix" if options.exclude_appendix else None
                elif excluded_section != "appendix" and match and level == 2:
                    # 未标明附录的参考文献后章节沿用补充材料的过滤语义。
                    if appendix_context == "references" and options.exclude_appendix:
                        excluded_section = "appendix"
                    else:
                        excluded_section = None
                        appendix_context = None
                block.heading_level = level
            if excluded_section is not None:
                skipped.add(block.index)
        sections.append(PageSections(starts_excluded, frozenset(skipped)))
    return title, sections


def figure_region(
    caption: TextLine, blocks: Sequence[TextBlock], bounds: BBox, two_columns: bool,
    clusters: Sequence[BBox], options: PDFParseOptions,
) -> FigureRegion:
    """根据图注所在栏位、上方最近正文/前图注边界与矢量绘图簇，计算矢量图表的候选几何区域。"""
    left, top, right, bottom = bounds
    cap_top = caption.bbox[1]
    window_top = cap_top - (bottom - top) * options.max_figure_height_ratio
    column = classify_column(caption.bbox, bounds, options) if two_columns else "full"
    middle = (left + right) / 2
    if column == "left":
        if _spans_both_columns(caption, blocks, clusters, bounds, window_top, options):
            column = "full"
        else:
            linked = _linked_figure_panels(clusters, (left, window_top, right, cap_top), caption, blocks)
            if len(linked) >= 3:
                box = union_bbox(list(linked))
                if box[0] < middle < box[2]:
                    return FigureRegion((left, window_top, right, cap_top), box[1],
                                        (box[0], box[1], box[2], min(cap_top, box[3])), linked)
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
    if not panels and (linked := _linked_figure_panels(clusters, (left, top, right, cap_top), caption, blocks)):
        box = union_bbox(list(linked))
        return FigureRegion((left, top, right, cap_top), box[1], (box[0], box[1], box[2], min(cap_top, box[3])), linked)
    return FigureRegion((left, top, right, cap_top), drawing_floor, union_bbox(panels) if panels else None)


def merge_orphan_punctuation_lines(blocks: list[TextBlock], bounds: BBox, options: PDFParseOptions) -> list[TextBlock]:
    """将同一视觉栏内仅含 1~4 个标点符号的孤立碎片行回并至前一行末尾。"""
    result: list[TextBlock] = []
    for block in blocks:
        if block.is_table:
            result.append(block)
            continue
        joined: list[TextLine] = []
        for line in block.lines:
            preceding = joined[-1] if joined else (result[-1].lines[-1] if result and not result[-1].is_table else None)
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


def sanitize_block_text(text: str, *, normalize_nfkc: bool = True, preserve_trailing_soft_hyphen: bool = False) -> str:
    """清理非法控制字符、在保留上下标 Unicode 字符的前提下执行 NFKC 归一化，并还原行末连字符断词。"""
    text = _ARTIFACTS.sub("", text).replace("\r\n", "\n").replace("\r", "\n")
    if normalize_nfkc:
        parts = _SCRIPT_DIGITS.split(text)
        text = "".join(part if i % 2 else unicodedata.normalize("NFKC", part) for i, part in enumerate(parts))
    if preserve_trailing_soft_hyphen and text.rstrip().endswith("\u00ad"):
        return _join_wrapped_words(text.rstrip()[:-1]) + "\u00ad"
    return _join_wrapped_words(text)


def wrapped_word_edits(text: str) -> list[TextEdit]:
    """扫描跨行连字符与软连字符断词，生成保留专有名词/复合词连字符的精确 ``TextEdit`` 列表。"""
    edits = []
    for match in _LINE_WRAP.finditer(text):
        start, end = match.span()
        replacement = match[0].removeprefix("\u00ad")
        if match[1] and start and text[start - 1].isalpha() and text[end].isalpha():
            proper_name = text[end].isupper() and text[end + 1:end + 2].islower()
            if match[1] == "-" and (proper_name or _COMPOUND_CONTINUATION.match(text, end)):
                replacement = "-"
            else:
                replacement = ""
        if replacement != match[0]:
            edits.append(TextEdit(start, end, replacement))
    return edits


def literal_heading_edits(text: str) -> list[TextEdit]:
    """为非标题块行首的字面 ``#`` 号生成转义编辑（防止表格列头 ``# params`` 被误判为 Markdown 标题）。"""
    return [TextEdit(match.end() - 1, match.end(), "\\#") for match in _LEADING_HASH.finditer(text)]


def classify_column(box: BBox, bounds: BBox, options: PDFParseOptions) -> str:
    """依据边界框相对页面中轴线的位置与宽度占比，判定元素归属 ``left``、``right`` 或 ``full``。"""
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


def union_bbox(boxes: list[BBox]) -> BBox:
    """计算非空矩形框列表的最小轴对齐外包矩形。"""
    return (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))


def inside_figure(box: BBox, figure: BBox) -> bool:
    """判断矩形框 ``box`` 是否完全落于 ``figure`` 矩形框内部。"""
    return box[0] >= figure[0] and box[1] >= figure[1] and box[2] <= figure[2] and box[3] <= figure[3]


def is_table_caption(text: str) -> bool:
    """判断文本行是否以英文 ``Table N`` 或中文 ``表 N`` 开头。"""
    return bool(_TABLE_CAPTION.match(text))


def is_body_paragraph_line(text: str) -> bool:
    """判断单行文本长度与词数是否达到标准中英文正文散文行阈值。"""
    text = text.strip()
    return (len(text) >= 48 and len(text.split()) >= 8) or len(_CJK.findall(text)) >= 16


def is_column_prose(text: str) -> bool:
    """判断单行文本是否可视为单栏有效散文（放宽至短句与带句末标点的完结行）。"""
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
    """判断块级文本是否包含标点且长度达标，属于连续自然语言段落。"""
    stripped = text.strip()
    if not any(mark in stripped for mark in ".。!?！？,，;；:："):
        return False
    if len(stripped) >= 48 and len(stripped.split()) >= 8:
        return True
    cjk_count = len(_CJK.findall(stripped))
    return bool(cjk_count and 2 * cjk_count + sum(len(w) for w in _ALNUM_WORD.findall(stripped)) >= 24)


def is_chart_debris_line(line: str) -> bool:
    """判断短行是否属于图表坐标轴数字、迭代步数或误差曲线刻度碎片。"""
    text = line.strip()
    if not text:
        return False
    if _CHART_DEBRIS.fullmatch(text) or _CHART_LAYER.fullmatch(text):
        return True
    return bool(re.fullmatch(r"[\d\s.()-]+", text) and len(text) <= 24 and sum(c.isdigit() for c in text) >= 3)


def is_figure_interior_line(text: str) -> bool:
    """判断短文本行是否可能是流程图/架构图内部节点标签而非正文、章节标题或列表项。"""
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
    """判断上下两行文本的垂直行距是否足够紧凑，满足图内连续标签间距特征。"""
    return below.bbox[1] - above.bbox[3] <= 2.5 * max(above.visual_height, below.visual_height)


def is_in_figure_label_area(line: TextLine, drawing: BBox) -> bool:
    """判断文本行是否落在矢量绘图框内部或紧贴其下方的坐标刻度与子图标签带内。"""
    center = (line.bbox[0] + line.bbox[2]) / 2
    # 刻度行、坐标轴标题与子图标签可能位于矢量绘图框下方紧邻区域。
    return (
        drawing[0] <= center <= drawing[2]
        and drawing[1] <= line.bbox[3]
        and line.bbox[1] <= drawing[3] + 4.5 * max(line.font_sizes)
    )


def _merge_inline_section_numbers(blocks: list[TextBlock], body: float, bounds: BBox) -> list[TextBlock]:
    """合并 LaTeX 模板中位于同一视觉基线却被拆为两行或两块的章节编号与标题文本（如 ``1`` + ``Introduction``）。"""
    all_lines = [ln for b in blocks for ln in b.lines]
    max_col_gap = 0.22 * max(1.0, bounds[2] - bounds[0])

    def has_third_column_on_row(num_ln: TextLine, title_ln: TextLine) -> bool:
        h = max(num_ln.visual_height, title_ln.visual_height, 1.0)
        for other in all_lines:
            if other is num_ln or other is title_ln:
                continue
            # 仅当紧邻右侧（同一栏/同一表格宽度内）存在同基线第三列时才判定为表格行，避免右栏正文误伤左栏标题
            if (
                abs(other.bbox[3] - title_ln.bbox[3]) <= 0.55 * h
                and title_ln.bbox[2] - 1.0 <= other.bbox[0] <= title_ln.bbox[2] + max_col_gap
            ):
                return True
        return False

    # 1. 先合并同一 TextBlock 内部的同基线「编号行 + 标题行」（如 ICLR/LoRA 模板中的 '4.1' + 'METHOD'）
    for block in blocks:
        if block.is_table or len(block.lines) < 2:
            continue
        merged_lines: list[TextLine] = []
        idx = 0
        while idx < len(block.lines):
            cur = block.lines[idx]
            if idx + 1 < len(block.lines):
                nxt = block.lines[idx + 1]
                if _can_pair_section_number(cur, nxt, body) and not has_third_column_on_row(cur, nxt):
                    combined = TextLine(
                        f"{cur.text.strip()} {nxt.text.strip()}",
                        union_bbox([cur.bbox, nxt.bbox]),
                        (*cur.font_sizes, *nxt.font_sizes),
                        cur.is_bold or nxt.is_bold,
                        nxt.height if nxt.height is not None else cur.height,
                        (*cur.axis_ticks, *nxt.axis_ticks),
                        nxt.main_font_size,
                    )
                    merged_lines.append(combined)
                    idx += 2
                    continue
            merged_lines.append(cur)
            idx += 1
        if len(merged_lines) != len(block.lines):
            block.lines = merged_lines
            block.bbox = union_bbox([ln.bbox for ln in merged_lines])

    # 2. 再合并相邻两个独立 TextBlock 的同基线「单行编号块 + 标题块」（如 ACL 模板中的 '1' + 'Introduction'）
    merged_blocks: list[TextBlock] = []
    idx = 0
    while idx < len(blocks):
        cur_b = blocks[idx]
        if len(cur_b.lines) == 1 and idx + 1 < len(blocks):
            nxt_b = blocks[idx + 1]
            if not nxt_b.is_table and 1 <= len(nxt_b.lines) <= 3 and _block_heading_text(nxt_b) is not None:
                num_ln, title_ln = cur_b.lines[0], nxt_b.lines[0]
                if _can_pair_section_number(num_ln, title_ln, body) and not has_third_column_on_row(num_ln, title_ln):
                    nxt_b.lines[0] = TextLine(
                        f"{num_ln.text.strip()} {title_ln.text.strip()}",
                        union_bbox([num_ln.bbox, title_ln.bbox]),
                        (*num_ln.font_sizes, *title_ln.font_sizes),
                        num_ln.is_bold or title_ln.is_bold,
                        title_ln.height if title_ln.height is not None else num_ln.height,
                        (*num_ln.axis_ticks, *title_ln.axis_ticks),
                        title_ln.main_font_size,
                    )
                    nxt_b.bbox = union_bbox([ln.bbox for ln in nxt_b.lines])
                    merged_blocks.append(nxt_b)
                    idx += 2
                    continue
        merged_blocks.append(cur_b)
        idx += 1
    return merged_blocks


def _can_pair_section_number(num_line: TextLine, title_line: TextLine, body: float) -> bool:
    """校验孤立编号行与右侧紧邻标题行在字号、基线与横向间距上是否可安全配对合并。"""
    num_text = num_line.text.strip()
    title_text = title_line.text.strip()
    if not _STANDALONE_SECTION_NUM.fullmatch(num_text) or not title_text:
        return False
    # 单个无标点大写字母（如 'A'）必须具备加粗或放大排版特征，避免误拼接图表标签
    if len(num_text) == 1 and num_text.isalpha():
        if not ((num_line.is_bold and title_line.is_bold) or min(num_line.main_font_size, title_line.main_font_size) >= 1.12 * body):
            return False
    if not re.match(r"^[A-Za-z\u3400-\u9fff]", title_text):
        return False
    if not _short_heading(title_text, max_len=95) or _FIGURE_REFERENCE.match(title_text) or is_table_caption(title_text):
        return False
    if _is_non_heading_artifact(title_text):
        return False
    if abs(num_line.main_font_size - title_line.main_font_size) > 1.5:
        return False
    h = max(num_line.visual_height, title_line.visual_height, 1.0)
    same_baseline = abs(num_line.bbox[3] - title_line.bbox[3]) <= 0.55 * h or abs(num_line.bbox[1] - title_line.bbox[1]) <= 0.55 * h
    adjacent_x = -2.0 <= title_line.bbox[0] - num_line.bbox[2] <= 4.5 * h
    return same_baseline and adjacent_x


def _split_at_headings(blocks: list[TextBlock], body: float, detect_headings: bool) -> list[TextBlock]:
    # 带冒号描述的章节标题即使独占整块，也须具备加粗或放大字号等排版证据。
    """将与正文粘连在同一块内的章节标题行与显著视觉标题拆分为独立 ``TextBlock``。"""
    next_index = max((block.index for block in blocks), default=0) + 1
    result = []
    for block in blocks:
        if block.is_table:
            result.append(block)
            continue
        groups: list[list[TextLine]] = [[]]
        index = 0
        while index < len(block.lines):
            line = block.lines[index]
            strong = line.is_bold or (detect_headings and bool(_visual_level(line.text, line.main_font_size, body)))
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
                    not _FIGURE_REFERENCE.match(candidate) and not is_table_caption(candidate)
                    and not _is_non_heading_artifact(candidate)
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


def _title_candidate(
    blocks: list[TextBlock], bounds: BBox, body: float, options: PDFParseOptions, metadata: str,
) -> tuple[str, list[TextBlock]]:
    """在首页顶部区域综合 PDF 元数据标题匹配与大字号视觉特征遴选论文主标题候选块组。"""
    _, top, _, bottom = bounds
    ordered = sorted(blocks, key=lambda block: (block.bbox[1], block.bbox[0]))[:10]
    match_title = " ".join(metadata.split()).casefold()
    candidates: list[tuple[bool, bool, float, float, str, list[TextBlock]]] = []
    preceding_prose = False
    consumed_ids: set[int] = set()
    for idx, block in enumerate(ordered):
        if id(block) in consumed_ids:
            continue
        raw = " ".join(block.raw_text.split())
        if block.bbox[1] > top + 0.35 * (bottom - top):
            continue
        if _section_match(raw, strong=True):
            break
        if (_FIGURE_REFERENCE.match(raw) or _NUMBERED_HEADING.match(raw)
                or is_table_caption(raw) or "=" in raw or _AUTHOR_MARKERS.search(raw)):
            continue
        height = median(line.main_font_size for line in block.lines)
        group = [block]
        total_lines = len(block.lines)
        look = idx + 1
        while look < len(ordered) and total_lines < 4:
            nxt = ordered[look]
            if nxt.bbox[1] > top + 0.38 * (bottom - top):
                break
            if _can_merge_title_continuation(group[-1], nxt, height, bounds, options):
                group.append(nxt)
                total_lines += len(nxt.lines)
                look += 1
            else:
                break
        text = " ".join(" ".join(b.raw_text.split()) for b in group)
        matches_metadata = bool(match_title and text.casefold() == match_title)
        minimum = 4 if _CJK.search(text) else 8
        # 11pt LaTeX \Large 主标题字号为 14.4pt（14.4 / 11 = 1.309），使用 1.25 倍阈值避免漏提 ACL/JMLR 标题
        visual_title = (not preceding_prose and options.detect_headings and height >= 1.25 * body
                        and minimum <= len(text) <= 240 and total_lines <= 4
                        and not text.endswith(tuple(".。,，;；:：-–—")) and any(c.isalpha() for c in text))
        if matches_metadata or visual_title:
            union = union_bbox([b.bbox for b in group])
            full = classify_column(union, bounds, options) == "full"
            candidates.append((matches_metadata, full, round(height, 2), -group[0].bbox[1], text, group))
            consumed_ids.update(id(extra) for extra in group[1:])
        preceding_prose |= is_body_paragraph_line(raw) and raw.endswith((".", "。", "!", "！", "?", "？"))
    if not candidates:
        return metadata, []
    *_, title, winner = max(candidates, key=lambda candidate: candidate[:4])
    return title, winner


def _can_merge_title_continuation(prev: TextBlock, nxt: TextBlock, prev_height: float, bounds: BBox, options: PDFParseOptions) -> bool:
    """判断相邻块是否为同一多行论文主标题的视觉续行块。"""
    nxt_text = " ".join(nxt.raw_text.split())
    if not nxt_text or len(nxt.lines) > 2 or _AUTHOR_MARKERS.search(nxt_text):
        return False
    if (_section_match(nxt_text, strong=True) or _FIGURE_REFERENCE.match(nxt_text)
            or _NUMBERED_HEADING.match(nxt_text) or is_table_caption(nxt_text) or "=" in nxt_text):
        return False
    nxt_height = median(line.main_font_size for line in nxt.lines)
    if abs(prev_height - nxt_height) > 1.0 or prev.is_bold != nxt.is_bold:
        return False
    line_h = max(prev.lines[-1].visual_height, nxt.lines[0].visual_height, 1.0)
    gap = nxt.bbox[1] - prev.bbox[3]
    # 大字号紧凑双行主标题的上下行松散框常有 2~4pt 轻微重叠，需保证下一行真实下移且间距合理
    if nxt.bbox[1] <= prev.bbox[1] + 0.45 * line_h or not (-0.35 * line_h <= gap <= 1.8 * line_h):
        return False
    width = bounds[2] - bounds[0]
    mid_x = (bounds[0] + bounds[2]) / 2
    both_centered = (
        abs((prev.bbox[0] + prev.bbox[2]) / 2 - mid_x) <= 0.2 * width
        and abs((nxt.bbox[0] + nxt.bbox[2]) / 2 - mid_x) <= 0.2 * width
    )
    same_left = abs(prev.bbox[0] - nxt.bbox[0]) <= 12.0
    return both_centered or same_left or classify_column(prev.bbox, bounds, options) == classify_column(nxt.bbox, bounds, options)


def _find_title(blocks: list[TextBlock], bounds: BBox, body: float, options: PDFParseOptions, metadata: str) -> str:
    """识别首页主标题并将多行主标题块就地合并、标记为一级标题（H1）。"""
    title, group = _title_candidate(blocks, bounds, body, options, metadata)
    if group:
        _apply_merged_title(blocks, group)
    return title


def _apply_merged_title(blocks: list[TextBlock], group: list[TextBlock]) -> None:
    """将多行主标题续行块合并入主块并设置 ``heading_level = 1``。"""
    primary = group[0]
    if len(group) > 1:
        for extra in group[1:]:
            primary.lines.extend(extra.lines)
        primary.bbox = union_bbox([ln.bbox for ln in primary.lines])
        remove_ids = {id(extra) for extra in group[1:]}
        blocks[:] = [b for b in blocks if id(b) not in remove_ids]
    primary.heading_level = 1


def _first_page_front_matter_ids(blocks: list[TextBlock], body: float) -> set[int]:
    """识别首页首个正文章节（如 Abstract / Introduction）上方的作者、单位与日期等前置元数据块。"""
    if not blocks:
        return set()
    anchor_block: TextBlock | None = None
    for b in blocks:
        if b.heading_level == 1:
            continue
        candidate = _block_heading_text(b)
        if candidate is not None and (
            _section_match(candidate, strong=True) is not None
            or bool(_NUMBERED_HEADING.match(candidate))
            or bool(_ROMAN_HEADING.match(candidate))
        ):
            anchor_block = b
            break
        if len(b.lines) >= 3 and is_prose_paragraph(b.raw_text):
            anchor_block = b
            break
    if anchor_block is None:
        return set()
    bottom_ceil = anchor_block.bbox[1] + 2.0
    front_ids: set[int] = set()
    for b in blocks:
        if b.heading_level == 1 or b is anchor_block:
            continue
        if b.bbox[3] <= bottom_ceil:
            # 仅拦截首个正文章节上方的非散文短块（实验室抬头、作者、学校、邮箱、日期），不拦截真正的章节
            if not is_prose_paragraph(b.raw_text) and median(ln.main_font_size for ln in b.lines) < 1.35 * body:
                front_ids.add(id(b))
    return front_ids


def _is_table_header_cell(block: TextBlock, page_blocks: list[TextBlock], body: float) -> bool:
    """识别表格左上角孤立的无编号表头单元格（如 ``Method`` | ``Params``），避免误标为章节标题。"""
    if len(block.lines) != 1:
        return False
    ln = block.lines[0]
    if ln.main_font_size < 0.94 * body and not ln.is_bold:
        return True
    h = max(ln.visual_height, 1.0)
    peers = sum(
        1 for other in page_blocks
        if other is not block
        and any(
            abs(oln.bbox[3] - ln.bbox[3]) <= 0.5 * h and oln.bbox[0] > ln.bbox[2] + 2.0
            and abs(oln.main_font_size - ln.main_font_size) <= 1.2
            and len(oln.text.strip()) <= 35
            for oln in other.lines
        )
    )
    # 同一水平行右侧紧邻至少 2 个短表头列（或 1 个同样式短列且自身字号未放大），判定为表格列头
    return peers >= 2 or (peers == 1 and ln.main_font_size <= 1.05 * body)


def _section_match(text: str, *, strong: bool = False) -> re.Match[str] | None:
    """匹配常见学术章节关键词（Abstract/Introduction/Method/References/Appendix 及其中文对应词）并过滤表格表头误报。"""
    if not _short_heading(text, max_len=100) or not (match := SECTION_PATTERN.fullmatch(text)):
        return None
    # 全小写单词（如表格表头 'method'、'results'）不是学术章节标题
    if any("a" <= c <= "z" for c in text) and text == text.lower():
        return None
    appendix = _section_key(match) in _APPENDICES
    if match["suffix"] and not appendix:
        return None
    if match["appendix_name"] and not (appendix and (match["suffix"] or "").endswith((".", ")"))):
        return None
    if match["description"] and not (strong or (appendix and match["suffix"])):
        return None
    return match


def _section_key(match: re.Match[str]) -> str:
    """将匹配到的章节核心词归一化为小写单空格键名。"""
    return " ".join(match["section"].casefold().split())


def _block_heading_text(block: TextBlock) -> str | None:
    """提取适合作为单行或 2~3 行同样式多行标题的紧凑文本（超长或含句末标点返回 ``None``）。"""
    raw = block.raw_text
    if len(block.lines) == 1:
        return raw if _short_heading(raw) else None
    if 2 <= len(block.lines) <= 3 and all(_same_heading_style(block.lines[0], line) for line in block.lines[1:]):
        flat = " ".join(part.strip() for part in raw.splitlines() if part.strip())
        if _short_heading(flat, max_len=100):
            return flat
    return None


def _visual_level(text: str, height: float, body: float, *, max_len: int = 80) -> int:
    """仅依据相对正文中位字号的放大倍率（>= 1.15x）判定候选块是否构成视觉二级标题。"""
    minimum = 4 if _CJK.search(text) or _NUMBERED_HEADING.match(text) else 8
    if (len(text) < minimum or not _short_heading(text, max_len=max_len) or _FIGURE_REFERENCE.match(text)
            or is_table_caption(text) or _is_non_heading_artifact(text) or not any(c.isalpha() for c in text)):
        return 0
    return 2 if height >= 1.15 * body else 0


def _is_distinct_heading_line(line: TextLine, body: float, detect_headings: bool) -> bool:
    """判断块内单行是否具备显著字号放大或加粗编号标题排版特征。"""
    if not detect_headings:
        return False
    if _visual_level(line.text, line.main_font_size, body):
        return True
    return (
        line.is_bold and _short_heading(line.text) and len(line.text) >= 4
        and bool(_NUMBERED_HEADING.match(line.text))
        and not _FIGURE_REFERENCE.match(line.text) and not is_table_caption(line.text)
        and not _is_non_heading_artifact(line.text)
    )


def _is_non_heading_artifact(text: str) -> bool:
    """拦截公式、伪代码、实验数值表格行、段首引导句与作者联系信息，防止误标为视觉标题。"""
    if any(ch in _MATH_OR_CODE_SYMBOLS for ch in text) or not _has_balanced_delimiters(text):
        return True
    if _AUTHOR_MARKERS.search(text) or _PROSE_LEAD.match(text) or ". . ." in text or "…" in text:
        return True
    unnumbered_body = _HEADING_NUMBER_LEAD.sub("", text, count=1)
    if _MID_SENTENCE_PERIOD.search(unnumbered_body):
        return True
    if _PSEUDOCODE_HEAD.match(text) and not SECTION_PATTERN.fullmatch(text):
        return True
    if not _CJK.search(text) and not _LATIN_WORD_3.search(text):
        return True
    has_section_prefix = bool(_NUMBERED_HEADING.match(text) or _ROMAN_HEADING.match(text) or _LETTERED_HEADING.match(text))
    if not has_section_prefix and len(_STANDALONE_METRIC_NUM.findall(text)) >= 2:
        return True
    return False


def _has_balanced_delimiters(text: str) -> bool:
    # 剥离合法的 '1) ' 或 'A) ' 章节前缀后再检查括号配对，过滤跨行截断的公式碎片
    """剥离合法章节序号前缀后检查圆/方括号是否配对，过滤跨行截断的公式碎片。"""
    body = re.sub(r"^(?:[A-Z0-9]{1,3})\)[ \t]+", "", text)
    return body.count("(") == body.count(")") and body.count("[") == body.count("]")


def _same_heading_style(first: TextLine, second: TextLine) -> bool:
    """判断相邻两行是否具有一致的加粗状态与相近主导字号（容差 0.5pt）。"""
    return first.is_bold == second.is_bold and abs(first.main_font_size - second.main_font_size) <= 0.5


def _short_heading(text: str, *, max_len: int = 80) -> bool:
    """校验候选标题文本长度在上限内、无换行且不以非法标点起止。"""
    return (
        len(text) <= max_len
        and "\n" not in text
        and not text.startswith((",", ";", ":", ")"))
        and not text.endswith(tuple(".。!！?？,，;；:：-–—"))
    )


def _strip_lines_above_figure_captions(
    lines: list[TextLine], page: _ParsedPage, options: PDFParseOptions,
) -> list[TextLine]:
    """扫描每条图注上方的图内标签、多子图面板与旋转标签图，记录待渲染标签并按配置剥离图表文字碎片。"""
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
        if options.render_vector_figures and region.panels and region.vector_box is not None:
            page.panel_figures[id(caption)] = (region.vector_box, region.panels)
            continue
        if options.render_vector_figures and (box := _rotated_label_figure(caption, visual, page, region, options)):
            page.rotated_figures[id(caption)] = box
            # 在实际裁剪渲染出图片之前先保留这些旋转标签文字，避免渲染失败丢失信息。
            continue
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


def _strip_chart_text_debris(
    lines: list[TextLine], max_height: float, bitmaps: Sequence[BBox], *, caption: TextLine | None = None,
) -> set[int]:
    """剥离连续 3 行以上且紧邻图注或图表上下文词的数字刻度碎片（保护末尾数值表格）。"""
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
            end = j + 1 if j < len(lines) and connected(lines[j - 1], lines[j]) else j
            has_context = any(
                line is caption
                or (caption is None and bool(FIGURE_CAPTION.match(line.text)))
                or (not _FIGURE_REFERENCE.match(line.text) and _CHART_CONTEXT.search(line.text))
                for line in lines[start:end]
            )
            # 坐标刻度行与图注之间偶有单行解释文本，若刻度行全为多列纯数字仍视为图内碎片。
            if caption and j + 1 < len(lines) and lines[j + 1] is caption and is_body_paragraph_line(lines[j].text):
                rows = [line.text.split() for line in lines[i:j]]
                has_context |= all(len(row) >= 2 and all(_NUMERIC_VALUE.fullmatch(n) for n in row) for row in rows)
            if has_context:
                removed.update(id(line) for line in lines[i:j])
        i = j
    return removed


def _vector_chart_labels(lines: list[TextLine], region: FigureRegion, clusters: Sequence[BBox]) -> set[int]:
    """识别矢量图框内呈错位分布的图例与坐标刻度，以及分散在多个子绘图框内的重复编号图节点。"""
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

    # 图例与坐标轴刻度通常在垂直方向错开分布；同一基线对齐的单元格则更可能是对齐表格列。
    # 因此仅将非同基线错位配对的刻度与短标签纳入矢量图内文本集合。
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

    # 分散在不同子绘图框中重复出现的编号标签属于架构图节点（与节点命名无关）。
    # 同一标签模式出现在至少两个独立绘图子框内即视为图内标签。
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


def _tail_looks_like_numeric_table(lines: list[TextLine]) -> bool:
    """检测行序列尾部是否构成“文本标签 + 数值”结构化表格，避免被图表碎片过滤器误删。"""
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


def _structured_numeric_rows(lines: list[str]) -> list[int]:
    """匹配文本行列表中的“短标签 + 数值”结构化行索引。"""
    rows = []
    for index, line in enumerate(lines):
        match = _NUMERIC_ROW.fullmatch(line.strip())
        if not match:
            continue
        label = match["label"].strip()
        if label and len(label) <= 60 and len(label.split()) <= 4 and label[-1] not in ".,;:!?" and any(c.isalpha() for c in label):
            rows.append(index)
    return rows if any(second - first <= 3 for first, second in zip(rows, rows[1:])) else []


def _rotated_label_figure(caption: TextLine, lines: list[TextLine], page: _ParsedPage, region: FigureRegion,
                          options: PDFParseOptions) -> BBox | None:
    """利用重复多列竖排旋转标签与绘图簇的几何特征恢复高幅热力图/柱状图区域。"""
    left, _, right, cap_top = region.window
    height = caption.visual_height
    bounds = page.bounds
    page_area = (bounds[2] - bounds[0]) * (bounds[3] - bounds[1])
    if page_area <= 0:
        return None
    candidates: list[BBox] = []
    for x0, y0, x1, y1 in page.drawing_clusters:
        if not 0 <= cap_top - min(cap_top, y1) <= 4 * height or y0 >= cap_top - 6 * height:
            continue
        if x0 < left - height or x1 > right + height or x1 - x0 < 0.25 * (right - left):
            continue
        figure = (max(left, x0 - height), max(bounds[1], y0 - height), min(right, x1 + height), cap_top)
        ratio = (figure[2] - figure[0]) * (figure[3] - figure[1]) / page_area
        if not options.min_chart_area_ratio <= ratio <= options.max_chart_area_ratio:
            continue
        labels = [line for line in lines if line.vertical and inside_figure(line.bbox, figure)]
        if len(labels) < 12:
            continue
        # 多行旋转标签在多个 X 列重复对齐，借此与单条坐标轴或孤立边栏标签区分。
        labels.sort(key=lambda line: line.bbox[0])
        columns: list[list[TextLine]] = []
        for line in labels:
            if not columns or line.bbox[0] - columns[-1][0].bbox[0] > 0.35 * height:
                columns.append([])
            columns[-1].append(line)
        repeated = sum(
            max(line.bbox[1] for line in column) - min(line.bbox[3] for line in column) > 2 * height
            for column in columns
        )
        if repeated < 6 or any(
            not line.vertical and line is not caption and line.bbox[1] < cap_top
            and line.bbox[3] > figure[1] and _in_lane(line.bbox, figure[0], figure[2])
            and (is_body_paragraph_line(line.text) or FIGURE_CAPTION.match(line.text) or is_table_caption(line.text))
            for line in lines
        ):
            continue
        candidates.append(figure)
    return candidates[0] if len(candidates) == 1 else None


def _linked_figure_panels(
    clusters: Sequence[BBox], window: BBox, caption: TextLine, blocks: Sequence[TextBlock],
) -> tuple[BBox, ...]:
    """自图注正上方种子绘图框出发，按邻近连通分量聚合多子图面板并校验中间无正文/其他图注阻断。"""
    left, top, right, bottom = window
    height = caption.visual_height
    candidates = [
        box for box in clusters if top <= box[1] < box[3] <= bottom + 1.0
        and left - 2.0 <= box[0] < box[2] <= right + 2.0
    ]
    panels = [
        box for box in candidates if box[2] - box[0] >= 4 * height and box[3] - box[1] >= 2 * height
    ]
    seeds = [
        box for box in panels if bottom - box[3] <= 2.5 * height
        and min(box[2], caption.bbox[2]) > max(box[0], caption.bbox[0])
    ]
    if not seeds:
        return ()
    component = [max(seeds, key=lambda box: box[3])]
    remaining = [box for box in candidates if box not in component]
    for parent in component:
        connected = [
            box for box in remaining
            if max(parent[0], box[0]) - min(parent[2], box[2]) <= 1.35 * height
            and max(parent[1], box[1]) - min(parent[3], box[3]) <= 1.35 * height
        ]
        component.extend(connected)
        remaining = [box for box in remaining if box not in connected]
    if sum(box in component for box in panels) < 2:
        return ()
    envelope = union_bbox(component)
    if any(
        line is not caption and line.bbox[1] < bottom + 1.5 * height and line.bbox[3] > envelope[1]
        and _in_lane(line.bbox, envelope[0], envelope[2])
        and (
            FIGURE_CAPTION.match(line.text) or is_table_caption(line.text)
            or (line.bbox[1] < bottom and is_body_paragraph_line(line.text) and not any(
                inside_figure(line.bbox, (x0 - 2, y0 - 2, x1 + 2, y1 + 2))
                for x0, y0, x1, y1 in component
            ))
        )
        for block in blocks for line in block.lines
    ):
        return ()
    return tuple(component)


def _spans_both_columns(
    caption: TextLine, blocks: Sequence[TextBlock], clusters: Sequence[BBox],
    bounds: BBox, window_top: float, options: PDFParseOptions,
) -> bool:
    """判断左栏图注上方的矢量绘图簇是否横跨页面中轴线构成通栏图表。"""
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
    # 右栏独立图表与正文段落均构成右边界，即使左栏短图注恰好与绘图高度对齐也不视为通栏。
    # 仅当右栏内容位于图注下方安全距离之外时，才确认图表横跨双栏。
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


def _strip_repeating_lines(pages: list[list[TextLine]], protected: set[int]) -> list[list[TextLine]]:
    """在不少于 4 页的文档中剔除出现在 >= 60% 页面上下边缘的重复页眉与页脚行（保护首页主标题）。"""
    if len(pages) < 4:
        return pages
    edges: Counter[str] = Counter()
    page_edges = [_visual_edge_indices(lines) for lines in pages]
    for lines, indices in zip(pages, page_edges, strict=True):
        edges.update({lines[i].text for i in indices if len(lines[i].text) <= 80 and not _section_match(lines[i].text)})
    threshold = max(2, len(pages) * 3 // 5)
    repeating = {text for text, count in edges.items() if count >= threshold}
    return [
        [line for i, line in enumerate(lines) if i not in indices or line.text not in repeating or id(line) in protected]
        for lines, indices in zip(pages, page_edges, strict=True)
    ]


def _strip_arxiv_and_page_num_lines(lines: list[TextLine], bounds: BBox) -> list[TextLine]:
    """剥离页面边缘的 arXiv 预印本时间戳水印、紧邻水印的孤立页码与边缘 ``Page N of M`` 标签。"""
    edges = _visual_edge_indices(lines)
    margin = 0.1 * (bounds[3] - bounds[1])

    def watermark(line: TextLine) -> bool:
        if not _ARXIV_LINE.match(line.text):
            return False
        near_edge = line.bbox[1] < bounds[1] + 0.15 * (bounds[3] - bounds[1]) or line.bbox[3] > bounds[3] - margin
        footer = line.bbox[3] > bounds[3] - margin / 2
        return line.vertical or (near_edge and bool(_ARXIV_STAMP.fullmatch(line.text))) or (
            footer and bool(_ARXIV_ID_ONLY.fullmatch(line.text))
        )

    kept = []
    for index, line in enumerate(lines):
        text = line.text
        if watermark(line):
            continue
        if _PAGE_NUMBER.fullmatch(text):
            neighbors = lines[max(0, index - 1):index] + lines[index + 1:index + 2]
            if any(watermark(other) for other in neighbors):
                continue
            if index in edges and any(_PAGE_CONTEXT.search(other.text) for other in neighbors):
                continue
        kept.append(line)
    edges = _visual_edge_indices(kept)
    return [
        line for i, line in enumerate(kept) if not _PAGE_LABEL.fullmatch(line.text)
        or (i not in edges and bounds[1] + margin < line.bbox[1] and line.bbox[3] < bounds[3] - margin)
    ]


def _printed_page_numbers(pages: list[_ParsedPage]) -> set[int]:
    """通过相邻页底部同一水平位置（含奇偶页镜像位置）的递增数字序列识别真实印刷页码。"""
    candidates: dict[int, list[tuple[TextLine, str, float, float]]] = defaultdict(list)
    for page in pages:
        x0, y0, x1, y1 = page.bounds
        for block in page.blocks:
            if block.is_table or len(block.lines) != 1:
                continue
            line = block.lines[0]
            match = _FOOTER_NUMBER.fullmatch(line.text)
            if match and line.bbox[1] > y1 - 0.08 * (y1 - y0):
                x = ((line.bbox[0] + line.bbox[2]) / 2 - x0) / max(x1 - x0, 1)
                y = (line.bbox[3] - y0) / max(y1 - y0, 1)
                candidates[page.number].append((line, match[1], x, y))
    removals = set()
    for page, entries in candidates.items():
        for line, number, x, y in entries:
            matches, suffixes = set(), set()
            for nearby in (page - 2, page - 1, page + 1, page + 2):
                for _, other, nx, ny in candidates.get(nearby, ()):
                    if abs(y - ny) > 0.02 or min(abs(x - nx), abs(x + nx - 1)) > 0.045:
                        continue
                    expected = str(int(other) + page - nearby)
                    if int(number) == int(expected):
                        matches.add(nearby)
                    elif len(expected) >= 2 and number.endswith(expected):
                        suffixes.add(nearby)
            if matches or len(suffixes) >= 2:
                removals.add(id(line))
    return removals


def _visual_edge_indices(lines: list[TextLine], tolerance: float = 4) -> set[int]:
    """返回位于单页最顶边或最底边容差带内的视觉行索引集合。"""
    if not lines:
        return set()
    top = min(line.bbox[1] for line in lines)
    bottom = max(line.bbox[3] for line in lines)
    return {i for i, line in enumerate(lines) if line.bbox[1] <= top + tolerance or line.bbox[3] >= bottom - tolerance}


def _merge_cross_block_wraps(page: _ParsedPage, vocabulary: set[str]) -> None:
    """借助全篇词表与对齐几何条件，合并因跨块连字符断词被拆开的相邻正文块。"""
    blocks: list[TextBlock] = []
    for block in page.blocks:
        previous = blocks[-1] if blocks else None
        if previous is not None and not previous.is_table and not block.is_table:
            last, first = previous.lines[-1], block.lines[0]
            prefix = re.search(r"([^\W\d_]{2,})([-\u00ad])\Z", last.text)
            suffix = _WORD.match(first.text)
            if prefix and suffix and suffix[0][0].islower() and len(last.text) >= 24 and len(first.text) >= 16:
                joined = (prefix[1] + suffix[0]).casefold()
                compound = (prefix[1] + "-" + suffix[0]).casefold()
                height = max(last.visual_height, first.visual_height)
                if (
                    -0.35 * height <= first.bbox[1] - last.bbox[3] <= 0.65 * height
                    and abs(last.bbox[0] - first.bbox[0]) <= 0.55 * height
                    and abs(last.main_font_size - first.main_font_size) <= 0.18 * height
                    and not last.is_bold and not first.is_bold
                    and (prefix[2] == "\u00ad" or (joined in vocabulary and compound not in vocabulary))
                ):
                    previous.lines.extend(block.lines)
                    previous.bbox = union_bbox([previous.bbox, block.bbox])
                    continue
        blocks.append(block)
    page.blocks[:] = blocks


def _join_wrapped_words(text: str) -> str:
    """应用 ``wrapped_word_edits`` 将跨行连字符断词还原为完整单词。"""
    return rewrite_markdown(text, wrapped_word_edits(text))


def _bitmap_between(upper: TextLine, lower: TextLine, bitmaps: Sequence[BBox]) -> bool:
    # 字形框底边可能轻微侵入图片顶边 1pt 以内，给予小容差判定。
    """判断上下两行文本之间是否夹有位图阻隔。"""
    return any(upper.bbox[3] <= box[1] + 1 and box[3] <= lower.bbox[1] + 3 for box in bitmaps)


def _in_lane(box: BBox, left: float, right: float) -> bool:
    """判断矩形框水平中心是否落在 ``[left, right]`` 栏道范围内。"""
    return left <= (box[0] + box[2]) / 2 <= right


_ARTIFACTS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200b-\u200f\ud800-\udfff\ufeff\ufffe\uffff]")

_LINE_WRAP = re.compile(r"([-\u00ad])\n(?=.)|\u00ad")

_COMPOUND_CONTINUATION = re.compile(r"[^\W\d_]+-[^\W\d_]", re.UNICODE)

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

_ARXIV_ID = r"arXiv:\s*(?:\d{4}\.\d{4,5}|[a-z.-]+/\d{7})(?:v\d+)?"

_ARXIV_STAMP = re.compile(rf"{_ARXIV_ID}\s+\[[^\]]+\](?:\s+\d{{1,2}}\s+[A-Za-z]{{3}}\s+\d{{4}})?\Z", re.I)

_ARXIV_ID_ONLY = re.compile(_ARXIV_ID + r"\Z", re.I)

_PAGE_NUMBER = re.compile(r"\d{1,3}\Z")

_FOOTER_NUMBER = re.compile(r"(\d{1,6})(?:\s*/\s*\d{1,4})?\Z")

_WORD = re.compile(r"[^\W\d_]+(?:-[^\W\d_]+)*", re.UNICODE)

_PROSE_LEAD = re.compile(r"^In (?:this|our) (?:work|paper|study|article)\b", re.I)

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
    r"Appendix|Appendices|(?:Supplementary|Supplemental)(?:\s+Materials?)?|(?:NeurIPS\s+)?Paper\s+Checklist|"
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
    "paper checklist", "neurips paper checklist",
    "附录",
}

_LEADING_HASH = re.compile(r"^( {0,3})#", re.M)

_STANDALONE_SECTION_NUM = re.compile(
    r"^(?:\d{1,2}(?:\.\d{1,2}){0,3}|(?-i:[A-Z])(?:\.\d{1,2}){1,3}|(?-i:I{1,3}|IV|VI{0,3}|IX|XI{0,3}))\.?$"
    r"|^(?-i:[A-Z])[.)]$|^(?-i:[A-Z])$"
)

_MATH_OR_CODE_SYMBOLS = frozenset("=≤≥≠≈∼∈∉⊂⊆←→↔⇒±∑∏∫")

_PSEUDOCODE_HEAD = re.compile(
    r"^(?:\d+\s*:\s*)?(?:for|while|if|elif|else|return|repeat|until|do|end|write|read|require|ensure)\b",
    re.I,
)

_MID_SENTENCE_PERIOD = re.compile(
    r"\b(?!(?i:vs|et\s+al|fig|figs|eq|eqs|sec|secs|tab|tabs|app|cf|dr|mr|mrs|prof|inc|ltd|no))[A-Za-z]{2,}\.\s+[A-Z]"
)

_HEADING_NUMBER_LEAD = re.compile(rf"^{_SECTION_PREFIX}", re.I)

_STANDALONE_METRIC_NUM = re.compile(r"(?<![A-Za-z0-9.-])[+-]?\d+(?:\.\d+)?%?(?![A-Za-z0-9.])")

_LATIN_WORD_3 = re.compile(r"[A-Za-z]{3,}")

_AUTHOR_MARKERS = re.compile(r"[@†‡∗⇤§¶]|https?://", re.I)

_SCRIPT_DIGITS = re.compile(r"([⁰¹²³⁴⁵⁶⁷⁸⁹⁺⁻⁼⁽⁾₀₁₂₃₄₅₆₇₈₉₊₋₌₍₎])")
