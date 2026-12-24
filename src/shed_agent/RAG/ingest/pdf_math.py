"""基于 PDF 可见字形几何关系的块级数学公式重建模块（本地 PyMuPDF 路径）。

学术论文 PDF 经本地 PyMuPDF 提取后，独立展示公式（分式、上下标、带编号方程）经常被拆散为
多个零碎文本块且丢失 LaTeX 结构。本模块在 Markdown 源码定位赋值之前介入，利用字形基线、
字号缩放与矢量分数线几何关系执行三级保守重建：
1. **编号分式重建（``rebuild_numbered_fractions``）**：结合水平绘图细线与分子/分母基线恢复 ``\\frac{...}{...}``；
2. **基线上下标赋值重建（``rebuild_display_equations``）**：识别居中或带编号的赋值方程，按基线偏移还原
   上标/下标与连带 ``where ...`` 约束行并封装为 ``$$...$$``；
3. **复杂编号公式保真分组（``_group_unresolved_numbered_displays``）**：当 LaTeX 结构存在歧义时
   绝不强行编造公式，而是将全部碎片聚合进同一代码块并标注 ``equation_number`` 供后续可选切图渲染。
"""

from __future__ import annotations

import re
import unicodedata
from bisect import bisect_right
from statistics import median
from typing import TYPE_CHECKING

from .models import BBox
from .text_cleaner import (
    FIGURE_CAPTION,
    TextBlock,
    TextLine,
    TextRun,
    inside_figure,
    is_prose_paragraph,
    is_table_caption,
    union_bbox,
)

if TYPE_CHECKING:
    from pymupdf import Page


def rebuild_display_equations(
    page: Page, blocks: list[TextBlock], bounds: BBox, *, two_columns: bool, figure_boxes: tuple[BBox, ...] = (),
) -> dict[int, TextBlock | None]:
    """在分配 Markdown 源码区间前执行全页块级公式重建。

    Returns:
        块索引映射表：值为新的合并 ``TextBlock`` 表示替换为重建块，值为 ``None`` 表示该碎片块已被吸收删除。
    """
    replacements = rebuild_numbered_fractions(page, blocks, bounds, two_columns=two_columns)
    middle = (bounds[0] + bounds[2]) / 2
    previous_display: tuple[int, TextBlock, str] | None = None
    for index, block in enumerate(blocks):
        if block.index in replacements or block.is_table or block.heading_level:
            continue
        anchors = [line for line in block.lines if line.baseline is not None and _ASSIGNMENT.match(line.text)]
        if len(anchors) != 1:
            continue
        anchor = anchors[0]
        axis = anchor.baseline
        assert axis is not None
        same_baseline = [run.size for run in anchor.runs if abs(run.baseline - axis) <= 0.08 * run.size]
        size = median(same_baseline) if same_baseline else anchor.main_font_size
        lane_left, lane_right = bounds[0], bounds[2]
        if two_columns:
            if anchor.bbox[2] <= middle + 4:
                lane_right = middle
            elif anchor.bbox[0] >= middle - 4:
                lane_left = middle
            else:
                continue

        def eligible(candidate: TextBlock) -> bool:
            return (
                candidate.index not in replacements and lane_left - 3 <= candidate.bbox[0]
                and candidate.bbox[2] <= lane_right + 3 and _display_fragment(candidate, axis, size)
            )

        if not eligible(block):
            continue
        first = last = index
        while first > 0 and eligible(blocks[first - 1]) and "=" not in blocks[first - 1].raw_text:
            first -= 1
        while last + 1 < len(blocks) and eligible(blocks[last + 1]) and "=" not in blocks[last + 1].raw_text:
            last += 1
        group = blocks[first:last + 1]
        lines = [line for item in group for line in item.lines]
        labels = [(line, match[1]) for line in lines if (match := _EQUATION_ID.fullmatch(line.text))]
        if len(labels) > 1:
            continue
        expression = [line for line in lines if not labels or line is not labels[0][0]]
        x0, _, x1, _ = union_bbox([line.bbox for line in expression])
        if labels:
            label, number = labels[0]
            if label.bbox[0] < x1 + size or abs((label.baseline or 0) - axis) > 0.2 * size:
                continue
        else:
            number = None
            lane_width = lane_right - lane_left
            if abs((x0 + x1) / 2 - (lane_left + lane_right) / 2) > 0.16 * lane_width or x1 - x0 > 0.76 * lane_width:
                continue
            neighbors = [blocks[i] for i in (first - 1, last + 1) if 0 <= i < len(blocks)]
            if any(
                line.baseline is not None and abs(line.baseline - axis) <= 0.28 * size
                and line.bbox[0] >= lane_left - 3 and line.bbox[2] <= lane_right + 3
                for neighbor in neighbors for line in neighbor.lines
            ):
                continue
        runs = [run for line in expression for run in line.runs]
        # 无编号展示赋值式须额外具备较小字号上下标等几何数学特征，避免误抓普通居中文本。
        if number is None and not any(run.size < 0.85 * size for run in runs):
            continue
        tex = _script_tex(runs, axis, size)
        if not tex or not _complete_assignment(tex, runs):
            continue
        # 若水平区间内还夹杂独立块（如分式、求和或极限上下标）未被纳入，放弃转 LaTeX 以保真。
        included = {item.index for item in group}
        if any(
            line.baseline is not None and abs(line.baseline - axis) <= 1.1 * size
            and x0 - 0.15 * size <= line.bbox[0] and line.bbox[2] <= x1 + 0.15 * size
            for item in blocks if item.index not in included for line in item.lines
        ):
            continue

        bbox = union_bbox([item.bbox for item in group])
        start = group[0].index
        if tex.startswith("where ") and number is None and previous_display:
            previous_last, previous, preceding_tex = previous_display
            if previous_last == first - 1 and 0 <= bbox[1] - previous.bbox[3] <= size:
                tex = r"\begin{gathered}" + preceding_tex + r" \\ " + _WHERE + tex[6:] + r"\end{gathered}"
                replacements.update((item.index, None) for item in group)
                start = previous.index
                bbox = union_bbox([previous.bbox, bbox])
            else:
                continue
        elif tex.startswith("where "):
            continue
        if number is not None:
            tex += rf" \tag{{{number}}}"
        result = TextBlock(start, [TextLine(f"$$\n{tex}\n$$", bbox, (size,), False)], bbox)
        replacements.update((item.index, None) for item in group)
        replacements[start] = result
        previous_display = (last, result, tex) if number is None else None
    _group_unresolved_numbered_displays(blocks, bounds, two_columns, figure_boxes, replacements)
    return replacements


def rebuild_numbered_fractions(
    page: Page, blocks: list[TextBlock], bounds: BBox, *, two_columns: bool,
) -> dict[int, TextBlock | None]:
    """结合页面短水平绘图线（分数线）与方程编号，将连续分式碎片合并为单一 LaTeX 源码块。"""
    numbered = [
        (i, line, m[1])
        for i, block in enumerate(blocks) if not block.is_table and not block.heading_level
        for line in block.lines
        if line.baseline is not None and (m := _EQUATION_ID.fullmatch(line.text))
    ]
    if not numbered:
        return {}
    width = bounds[2] - bounds[0]
    try:
        rules = [
            (rect.x0, (rect.y0 + rect.y1) / 2, rect.x1)
            for item in page.get_drawings() if (rect := item.get("rect")) is not None
            and rect.height <= 1.5 and 7 <= rect.width <= 0.22 * width
        ]
    except (RuntimeError, ValueError):
        return {}

    replacements: dict[int, TextBlock | None] = {}
    for index, label, number in numbered:
        size = label.main_font_size
        axis = label.baseline
        assert axis is not None
        left_limit = label.bbox[2] - 0.60 * width
        middle = bounds[0] + width / 2
        if two_columns and label.bbox[0] > middle:
            left_limit = max(left_limit, middle)
        eligible_rules = [
            (left, bar, right) for left, bar, right in rules
            if size * 0.12 <= axis - bar <= size * 0.64 and right < label.bbox[0] - size
        ]
        if not eligible_rules:
            continue

        def on_equation(block: TextBlock) -> bool:
            return (
                block.index not in replacements and not block.is_table and not block.heading_level
                and not FIGURE_CAPTION.match(block.lines[0].text) and not is_table_caption(block.lines[0].text)
                and not is_prose_paragraph(block.raw_text) and block.bbox[0] >= left_limit
                and block.bbox[2] <= label.bbox[2] + size * 0.7
                and all(line.baseline is not None and abs(line.baseline - axis) <= size * 1.45 for line in block.lines)
            )

        if not on_equation(blocks[index]):
            continue
        first = last = index
        while first > 0 and on_equation(blocks[first - 1]):
            first -= 1
        while last + 1 < len(blocks) and on_equation(blocks[last + 1]):
            last += 1
        group = blocks[first:last + 1]
        lines = [line for b in group for line in b.lines]
        expression = [line for line in lines if line is not label]
        if not expression or not any("=" in line.text for line in expression) or any(not line.runs for line in expression):
            continue
        if any(line is not label and _EQUATION_ID.fullmatch(line.text) for line in lines):
            continue
        # 文本清洗阶段可能向行尾附加了孤立标点；若原始字形串已无法还原整行文本则保留原块。
        if any(not _line_runs_agree(line) for line in expression):
            continue
        runs = [run for line in expression for run in line.runs]
        found = {
            tex for left, bar, right in eligible_rules
            if (tex := _fraction_tex(runs, left, bar, right, axis, size)) is not None
        }
        bbox = union_bbox([b.bbox for b in group])
        if len(found) == 1 and "" not in found:
            tex = next(iter(found))
            lines = [TextLine(f"$$\n{tex} \\tag{{{number}}}\n$$", bbox, (size,), False)]
        elif not found or len(group) == 1:
            continue
        replacements[group[0].index] = TextBlock(group[0].index, lines, bbox)
        replacements.update((b.index, None) for b in group[1:])
    return replacements


def _group_unresolved_numbered_displays(
    blocks: list[TextBlock], bounds: BBox, two_columns: bool, figure_boxes: tuple[BBox, ...],
    replacements: dict[int, TextBlock | None],
) -> None:
    """对 LaTeX 存在歧义但几何边界明确的编号展示公式，聚合其全部碎片为单块并保留编号元数据。"""
    middle = (bounds[0] + bounds[2]) / 2
    for label_block in blocks:
        if label_block.index in replacements or label_block.heading_level or label_block.is_table:
            continue
        labels = [
            (line, match[1]) for line in label_block.lines
            if line.baseline is not None and (match := _EQUATION_ID.fullmatch(line.text))
        ]
        if len(labels) != 1:
            continue
        label, number = labels[0]
        axis = label.baseline
        assert axis is not None
        size = label.main_font_size
        lane_left = middle if two_columns and label.bbox[0] >= middle else bounds[0]
        if label.bbox[0] - lane_left < size * 7:
            continue
        candidates = [
            block for block in blocks if block.index not in replacements and not block.heading_level
            and not block.is_table and lane_left - 3 <= block.bbox[0] and block.bbox[2] <= label.bbox[2] + 2
            and not FIGURE_CAPTION.match(block.lines[0].text) and not is_table_caption(block.lines[0].text)
            and all(
                line.baseline is not None and abs(line.baseline - axis) <= 1.65 * size
                and (line is label or (not is_prose_paragraph(line.text) and bool(line.runs)))
                for line in block.lines
            )
        ]
        if len(candidates) < 2 or label_block not in candidates:
            continue
        expression = [line for block in candidates for line in block.lines if line is not label]
        if any(_EQUATION_ID.fullmatch(line.text) for line in expression):
            continue
        starts = [
            line for line in expression
            if line.baseline is not None and abs(line.baseline - axis) <= 0.35 * size and _DISPLAY_START.match(line.text)
        ]
        if len(starts) != 1:
            continue
        pivot = starts[0]
        if len(expression) < 3 or not any(line.bbox[2] > pivot.bbox[2] for line in expression):
            continue
        bbox = union_bbox([b.bbox for b in candidates])
        if any(inside_figure(bbox, figure) for figure in figure_boxes):
            continue
        selected = {b.index for b in candidates}
        if any(
            min(line.bbox[2], bbox[2]) - max(line.bbox[0], bbox[0]) > 1.0
            and min(line.bbox[3], bbox[3]) - max(line.bbox[1], bbox[1]) > 1.0
            and (line.baseline is None or bbox[1] <= line.baseline <= bbox[3])
            for block in blocks if block.index not in selected for line in block.lines
        ):
            continue
        # 将赋值主干置于首行、公式编号置于末尾，确保纯文本兜底展示仍具可读性。
        stub = sorted(
            (line for line in expression if line is pivot or line.bbox[2] <= pivot.bbox[0] + 1),
            key=lambda line: line.bbox[0],
        )
        rest = sorted(
            (line for line in expression if line not in stub), key=lambda line: (line.bbox[1], line.bbox[0]),
        )
        fragments = [" ".join(line.text for line in stub), *(line.text for line in rest), label.text]
        fence = "`" * max(3, 1 + max((len(run) for text in fragments for run in re.findall(r"`+", text)), default=0))
        text = f"{fence}text\n" + "\n".join(fragments) + f"\n{fence}"
        start = candidates[0].index
        replacements.update((item.index, None) for item in candidates)
        replacements[start] = TextBlock(start, [TextLine(text, bbox, (size,), False)], bbox, equation_number=number)


def _display_fragment(block: TextBlock, axis: float, size: float) -> bool:
    """判断单个文本块是否满足基线对齐公式碎片的几何与非散文约束。"""
    return (
        not block.is_table and not block.heading_level
        and (not is_prose_paragraph(block.raw_text) or any(_ASSIGNMENT.match(line.text) for line in block.lines))
        and not FIGURE_CAPTION.match(block.lines[0].text) and not is_table_caption(block.lines[0].text)
        and all(
            line.baseline is not None and abs(line.baseline - axis) <= 0.68 * size and _line_runs_agree(line)
            for line in block.lines
        )
    )


def _fraction_tex(runs: list[TextRun], left: float, bar: float, right: float, axis: float, size: float) -> str | None:
    """围绕单条水平分数线将字形组划分为左前缀、分子、分母与右后缀并拼接为 ``\\frac`` 表达式。"""
    prefix: list[TextRun] = []
    suffix: list[TextRun] = []
    top: list[TextRun] = []
    bottom: list[TextRun] = []
    slack = size * 0.22
    for run in runs:
        x0, _, x1, _ = run.bbox
        at_axis = abs(run.baseline - axis) <= size * 0.22
        if at_axis and x1 <= left + slack and x0 < left:
            prefix.append(run)
        elif at_axis and x0 >= right - slack and x1 > right:
            suffix.append(run)
        elif x0 >= left - slack and x1 <= right + slack and abs(run.baseline - bar) > size * 0.06:
            (top if run.baseline < bar else bottom).append(run)
        else:
            return None
    if not top or not bottom or not any("=" in run.text for run in prefix):
        return None
    lhs = _linear_tex("".join(r.text for r in sorted(prefix, key=lambda r: r.bbox[0])))
    rhs = _linear_tex("".join(r.text for r in sorted(suffix, key=lambda r: r.bbox[0])))
    num, denom = _term_tex(top), _term_tex(bottom)
    if lhs is None or rhs is None or not num or not denom:
        return ""
    return rf"{lhs}\frac{{{num}}}{{{denom}}}{rhs}"


def _term_tex(runs: list[TextRun]) -> str | None:
    """将分子或分母中的字形组转换为含简单根号及上下标的 LaTeX 项。"""
    runs.sort(key=lambda r: r.bbox[0])
    radical = runs[0].text.strip() == "√"
    if radical:
        runs = runs[1:]
    if not runs:
        return None
    base = max(runs, key=lambda r: r.size)
    parts = []
    for run in runs:
        value = _linear_tex(run.text)
        if value is None:
            return None
        shift = (run.baseline - base.baseline) / base.size
        if run.size < 0.88 * base.size and abs(shift) >= 0.12:
            if not parts or not _ATOM.fullmatch(value):
                return None
            parts.append(("^" if shift < 0 else "_") + "{" + value + "}")
        else:
            parts.append(value)
    term = "".join(parts)
    if radical:
        if len([part for part in parts if not part.startswith(("^", "_"))]) != 1 or not _ATOM.fullmatch(parts[0]):
            return None
        return rf"\sqrt{{{term}}}"
    return term


def _script_tex(runs: list[TextRun], axis: float, size: float, depth: int = 0) -> str | None:
    """依据水平区间与基线垂直偏移，递归将小字号字形挂载为其左侧基底的上下标 LaTeX。"""
    if depth > 3:
        return None
    bases = sorted(
        (run for run in runs if 0.85 * size <= run.size <= 1.17 * size and abs(run.baseline - axis) <= 0.19 * size),
        key=lambda run: run.bbox[0],
    )
    if not bases:
        return None
    starts = [run.bbox[0] for run in bases]
    scripts: dict[tuple[int, str], list[TextRun]] = {}
    base_ids = {id(run) for run in bases}
    for run in sorted(runs, key=lambda run: run.bbox[0]):
        if id(run) in base_ids:
            continue
        dx = run.bbox[0]
        index = bisect_right(starts, dx) - 1
        dy = (run.baseline - axis) / size
        if index < 0 or run.size >= 0.9 * size or not 0.09 <= abs(dy) <= 0.85:
            return None
        side = "^" if dy < 0 else "_"
        group = scripts.setdefault((index, side), [])
        previous_right = group[-1].bbox[2] if group else bases[index].bbox[2]
        if not -0.28 * size <= dx - previous_right <= 0.48 * size:
            return None
        if index + 1 < len(starts) and run.bbox[2] > starts[index + 1] + 0.26 * size:
            return None
        group.append(run)

    result: list[str] = []
    linear: list[str] = []
    for index, run in enumerate(bases):
        linear.append(run.text)
        groups = [(side, scripts[index, side]) for side in ("_", "^") if (index, side) in scripts]
        if not groups:
            continue
        value = _linear_tex("".join(linear))
        if not value or not re.search(r"[A-Za-z0-9})\]]$", value):
            return None
        result.append(value)
        linear.clear()
        for side, group in groups:
            child_size = max(run.size for run in group)
            child_axis = median(run.baseline for run in group if run.size >= 0.90 * child_size)
            child = _script_tex(group, child_axis, child_size, depth + 1)
            if not child:
                return None
            result.append(side + "{" + child + "}")
    tail = _linear_tex("".join(linear))
    if tail is None:
        return None
    result.append(tail)
    return "".join(result)


def _complete_assignment(tex: str, runs: list[TextRun]) -> bool:
    """核验还原后的 LaTeX 具备完整的单等号赋值结构、平衡括号且不含连续自然语言词组。"""
    source = "".join(run.text for run in sorted(runs, key=lambda run: run.bbox[0])).strip()
    if not _ASSIGNMENT.match(source.lstrip("-−")) or _PROSE_WORDS.search(source):
        return False
    right = tex.partition("=")[2].strip().rstrip(".,").rstrip()
    return (
        tex.count("=") == 1 and tex.count("(") == tex.count(")")
        and any(c.isalnum() for c in right) and not right.endswith(("+", "-", "*", "/", "(", "_", "^"))
    )


def _linear_tex(text: str) -> str | None:
    """将安全字符集内的线性数学片段转换为标准 LaTeX 运算符与函数名表示。"""
    normalized = unicodedata.normalize("NFKC", text.strip())
    if normalized and not _SIMPLE_MATH.fullmatch(normalized):
        return None
    return _FUNCTION.sub(
        lambda match: "\\" + match[1] if match[1] in _TEX_FUNCTIONS else rf"\operatorname{{{match[1]}}}",
        normalized.translate(_OPERATORS),
    )


def _line_runs_agree(line: TextLine) -> bool:
    """校验 ``TextLine`` 携带的底层字形串拼接结果与清洗后的行文本一致。"""
    return bool(line.runs) and _comparable(line.text) == _comparable("".join(run.text for run in line.runs))


def _comparable(text: str) -> str:
    """执行 NFKC 归一化并去除所有空白，用于字形一致性比对。"""
    return "".join(unicodedata.normalize("NFKC", text).split())


_EQUATION_ID = re.compile(r"\(([A-Za-z]?\d{1,3}(?:\.\d+)?[a-z]?)\)\Z")
_SIMPLE_MATH = re.compile(r"[A-Za-z0-9_.,:;+\-*/=()| <>\u2212×·±]+\Z")
_ATOM = re.compile(r"[A-Za-z0-9]+\Z")
_FUNCTION = re.compile(r"\b([A-Za-z]{2,})(?=\s*\()")
_TEX_FUNCTIONS = frozenset({"cos", "exp", "ln", "log", "max", "min", "sin", "tan"})
_OPERATORS = str.maketrans({"−": "-", "×": r"\times ", "·": r"\cdot ", "±": r"\pm ", "_": r"\_"})
_ASSIGNMENT = re.compile(r"^(?:where\s+)?[A-Za-z][A-Za-z0-9_]*\s*(?:\([^=]+\)\s*)?=")
_DISPLAY_START = re.compile(r"^(?:[^\W\d_][\w−+\-]*\s*(?:\([^=]{1,38}\)\s*)?)?=")
_PROSE_WORDS = re.compile(r"\b[A-Za-z]{2,}(?:[ \t]+[A-Za-z]{2,}){2,}\b")
_WHERE = r"\text{where }"
