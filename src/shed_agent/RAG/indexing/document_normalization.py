"""文献解析后的 Markdown 与 HTML 表格预处理模块。

在 MinerU / PyMuPDF 完成文档转换后、内联 data URI 图片转储与自适应分块之前执行：
1. **HTML 表格规范化**（``normalize_html_tables``）：忽略围栏代码与行内代码中的示例标签，
   将规整的简单 HTML 表格无损转为 GFM Markdown 表格；遇到 ``rowspan`` / ``colspan`` 或复杂
   嵌套标签时剥离样式布局属性并按 ``<tr>`` 分行降级保留原 HTML 结构，确保分块器与检索端可读；
2. **源码定位精确重映射**（``normalize_document``）：在规范化换行符与改写表格的同时，
   保持原件偏移并重新计算每个 ``SourceBlock`` 在改写后正文中的精确起止位置，确保学术引文
   页码定位不因文本改写而漂移。
"""

from __future__ import annotations

import html
import re
from dataclasses import replace
from html.parser import HTMLParser

from ..chunker import normalize_line_endings
from ..ingest.doc_reader import ReadResult
from ..ingest.inline_images import without_code_literals
from ..ingest.models import PDFParseError
from ..ingest.source_remap import TextEdit, remap_blocks_by_lines, remap_source_blocks, rewrite_markdown


# ---------------------------------------------------------------------------
# 1. 公开归一化入口
# ---------------------------------------------------------------------------
def normalize_document(result: ReadResult, source_hash: str) -> ReadResult:
    """对文档解析结果执行换行符与表格归一化，并同步重映射源码定位块偏移。

    顺序不可调换：表格归一化必须先于 data URI 转储，确保表格内 ``<img>`` 先转为标准
    Markdown 图片语法后统一由后续图片解析器托管；若块级偏移重映射失败，自动按行对齐兜底。
    """
    original = result.markdown_content
    text = normalize_line_endings(original)
    blocks = result.source_blocks
    if source_hash:
        blocks = tuple(replace(b, locator=replace(b.locator, source_hash=source_hash)) for b in blocks)
    if original != text and blocks:
        edits = [TextEdit(m.start(), m.end(), "" if original[m.end():m.end()+1] == "\n" else "\n")
                 for m in re.finditer("\r", original)]
        blocks = remap_source_blocks(blocks, edits)
    edits = _table_edits(text)
    if edits:
        final = rewrite_markdown(text, edits)
        try:
            blocks = remap_source_blocks(blocks, edits)
        except PDFParseError:
            blocks = remap_blocks_by_lines(blocks, text, final)
        text = final
    return replace(result, markdown_content=text, source_blocks=blocks)


def normalize_html_tables(markdown: str) -> str:
    """将正文中的 HTML 表格规范化为 GFM 或精简分行 HTML。

    自动跳过代码块中的示例代码，保证每个表格两侧仅保留一行空白，且重复执行结果幂等一致。
    """
    return rewrite_markdown(markdown, _table_edits(markdown))


# ---------------------------------------------------------------------------
# 2. 内部 HTML 表格扫描与状态机解析器
# ---------------------------------------------------------------------------
def _table_edits(markdown: str) -> list[TextEdit]:
    """扫描非代码区域中的全部 ``<table>...</table>`` 块并生成非重叠 ``TextEdit`` 列表。"""
    if "<table" not in markdown.lower():
        return []
    visible = without_code_literals(markdown)
    edits = []
    last = 0
    for match in _TABLE.finditer(visible):
        start, end = match.span()
        block = markdown[start:end]
        table = _Table(block)
        table.feed(block)
        table.close()
        while start > last and markdown[start - 1] == "\n":
            start -= 1
        prefix = "" if edits and start == last else "\n\n"
        last = end
        while last < len(markdown) and markdown[last] == "\n":
            last += 1
        edits.append(TextEdit(start, last, prefix + table.render() + "\n\n"))
    return edits


class _Table(HTMLParser):
    """单表双轨解析器：同步收集 GFM 单元格数据与去布局属性的 HTML 降级编辑集。"""

    def __init__(self, block: str) -> None:
        super().__init__()
        self.block = block
        self.lines = [0, *(m.end() for m in re.finditer("\n", block))]
        self.edits: list[TextEdit] = []
        self.href = ""
        self.rows: list[list[str]] = []
        self.cell: list[str] | None = None
        self.fallback = False

    def handle_starttag(self, tag, attrs):
        line, col = self.getpos()
        at = self.lines[line - 1] + col
        original = raw = self.get_starttag_text()
        if any(k in _LAYOUT for k, _ in attrs):
            kept = "".join(
                f" {k}" if v is None else f' {k}="{html.escape(v)}"' for k, v in attrs if k not in _LAYOUT
            )
            raw = f"<{tag}{kept}" + ("/>" if raw.endswith("/>") else ">")
        if tag == "tr" and at and self.block[at - 1] != "\n":
            raw = "\n" + raw
        if raw != original:
            self.edits.append(TextEdit(at, at + len(original), raw))
        props = dict(attrs)
        if tag in {"br", "ul", "ol", "li", "pre", "caption", "script", "style"}:
            self.fallback = True
        if tag == "tr":
            self.rows.append([])
        elif tag in {"th", "td"}:
            if not self.rows or self.cell is not None or any(
                re.match(r"(?:[2-9]|\d{2,})", props.get(k) or "") for k in ("rowspan", "colspan")
            ):
                self.fallback = True
            self.cell = []
        elif self.cell is not None:
            if tag == "img" and props.get("src"):
                self.cell.append(f"![{props.get('alt') or ''}]({props['src']})")
            elif tag in ("b", "strong"):
                self.cell.append("**")
            elif tag in ("em", "i"):
                self.cell.append("*")
            elif tag == "a" and props.get("href"):
                self.cell.append("[")
                self.href = props["href"]

    handle_startendtag = handle_starttag

    def handle_endtag(self, tag):
        if self.cell is None:
            return
        if tag in ("th", "td"):
            if self.rows:
                text = re.sub(r"\s+", " ", "".join(self.cell)).strip()
                self.rows[-1].append(re.sub(r"(?<!\\)\|", r"\\|", text))
            self.cell = None
        elif tag in ("strong", "b"):
            self.cell.append("**")
        elif tag in ("em", "i"):
            self.cell.append("*")
        elif tag == "a" and self.href:
            self.cell.append(f"]({self.href})")
            self.href = ""

    def handle_data(self, data):
        if self.cell is not None:
            self.cell.append(data)
        elif data.strip():
            self.fallback = True

    def render(self) -> str:
        """输出规范化后的 GFM 表格；若存在合并单元格、列数不等或复杂标签则输出精简分行 HTML。"""
        if (self.fallback or self.cell is not None or not self.rows or not self.rows[0]
                or any(len(row) != len(self.rows[0]) for row in self.rows)):
            return rewrite_markdown(self.block, self.edits).strip()
        rows = ["| " + " | ".join(row) + " |" for row in self.rows]
        rows.insert(1, "| " + " | ".join(["---"] * len(self.rows[0])) + " |")
        return "\n".join(rows)


# ---------------------------------------------------------------------------
# 3. 表格匹配正则与需剥离的纯布局属性集合
# ---------------------------------------------------------------------------
_TABLE = re.compile(r"<table\b[^>]*>.*?</table>", re.I | re.S)
_LAYOUT = {"style", "class", "align", "valign", "width", "height", "bgcolor"}
