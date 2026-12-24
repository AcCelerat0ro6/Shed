"""待分块 Markdown 的代码字面量屏蔽与残留内联图片 Base64 守卫模块。

学术文献与技术报告常在代码块（围栏代码块、缩进代码块、行内反引号或 HTML ``<pre>``/``<code>``）
中展示包含 ``data:image/...;base64,...`` 的代码示例，同时正文也可能残留未转储的真实 Base64 图片。
本模块提供：
1. ``without_code_literals``：严格遵循 Markdown/HTML 块级与行内嵌套规则（并兼容 PDF 提取残留的
   TeX 单/双反引号引号），以等长空格遮蔽全部代码字面量，保持行号与字符偏移 100% 不变；
2. ``decode_base64_flexible`` / ``sniff_image_mime`` / ``sniff_inline_image_mime``：
   兼容标准与 URL 安全 Base64 编码及光栅图魔数 + SVG 词法根元素嗅探；
3. ``has_unresolved_inline_image``：分块前最后一道防线，拦截正文区残留的真实图片 Base64 载荷，
   防止巨型二进制文本块污染向量检索与上下文窗口。
"""

from __future__ import annotations

import base64
import binascii
import re
from collections.abc import Iterator
from typing import NamedTuple

# 单张内联/远程图片允许解码的最大原始字节数（10 MiB）。
MAX_REMOTE_IMAGE_SIZE = 10 * 1024 * 1024


def has_unresolved_inline_image(markdown: str, *, plain_pdf: bool = False) -> bool:
    """检测 Markdown 正文（排除代码字面量后）是否仍残留未处理的内联图片 Base64 载荷。

    默认按标准 Markdown 入库语义执行；仅纯文本 PDF 路径启用 ``plain_pdf=True`` 对跨段 ``<code>``
    标签采取保守判定，防止误将 PDF 正文中的碎片标签当作代码块屏蔽。
    """
    if "base64," not in markdown.lower():
        return False
    visible = without_code_literals(markdown, plain_pdf=plain_pdf)
    return any(looks_like_image_base64(match[1]) for pattern in (_DATA_URI, _BARE) for match in pattern.finditer(visible))


def without_code_literals(text: str, *, plain_pdf: bool = False) -> str:
    """以等长空格遮蔽全部块级与行内代码字面量（保留换行符），返回与原文同长度的可见视图。

    按文档顺序先识别块级代码区间（围栏、缩进与块级 ``<pre>``/``<code>``），
    再在相邻块级区间之间的普通正文内配对行内反引号与行内 HTML 代码标签。
    """
    blocks = _block_code_spans(text, plain_pdf)
    if "</" not in text and "`" not in text:
        return _mask_spans(text, blocks)
    spans = []
    offset = 0
    for start, end in [*blocks, (len(text), len(text))]:
        if offset < start:
            spans.extend((offset + lo, offset + hi) for lo, hi in _inline_spans(text[offset:start], plain_pdf))
        if start < end:
            spans.append((start, end))
        offset = end
    return _mask_spans(text, spans)


def looks_like_image_base64(payload: str) -> bool:
    """快速探测 Base64 字符串解码前缀是否命中常见光栅图魔数或完整 SVG 根元素。"""
    if sniff_image_mime(decode_base64_flexible(payload[:64])):
        return True
    return bool(sniff_inline_image_mime(decode_base64_flexible(payload[:_MAX_ENCODED_IMAGE])))


def sniff_inline_image_mime(data: bytes) -> str:
    """识别内联图片 MIME 类型：先检测光栅图魔数，未命中时词法探测是否为 ``image/svg+xml``。"""
    return sniff_image_mime(data) or ("image/svg+xml" if _has_svg_root(data) else "")


def sniff_image_mime(data: bytes) -> str:
    """基于文件头魔数识别 PNG / JPEG / GIF / BMP / WEBP 光栅图 MIME 类型。"""
    if len(data) >= 4:
        for magic, mime in ((b"\x89PNG", "image/png"), (b"\xff\xd8\xff", "image/jpeg"),
                            (b"GIF", "image/gif"), (b"BM", "image/bmp")):
            if data.startswith(magic):
                return mime
        if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
            return "image/webp"
    return ""


def decode_base64_flexible(payload: str) -> bytes:
    """解码标准或 URL 安全 Base64 字符串，允许省略尾随 ``=`` 填充但禁止混用两套字符集。"""
    if ("=" in payload and len(payload) % 4) or (
        ("-" in payload or "_" in payload) and ("+" in payload or "/" in payload)
    ):
        return b""
    try:
        return base64.b64decode(payload + "=" * (-len(payload) % 4), altchars=b"-_", validate=True)
    except (ValueError, binascii.Error):
        return b""


class _Fence(NamedTuple):
    """活跃 Markdown 代码围栏的起点偏移、开启标记串与所在块引用深度。"""

    start: int
    marker: str
    depth: int


class _RawBlock(NamedTuple):
    """未闭合 HTML ``<pre>`` / ``<code>`` 原始块容器的栈帧状态。"""

    start: int
    name: str
    depth: int
    first_block: int
    paragraph: int
    owns_body: bool
    inline_prose: bool


# 前瞻记忆化缓存键：(扫描起点, 围栏标记, 引用深度, 未配对的待定闭合标记) -> 围栏是否可闭合。
_FenceCache = dict[tuple[int, str, int, str], bool]


class _LineTicks:
    """按段落惰性计算行内反引号配对区间，并切片投影至各物理行（允许跨行反引号配对）。"""

    def __init__(self, text: str):
        self.text = text
        self.limit = 0
        self.spans: list[tuple[int, int]] = []

    def crosses(self, offset: int) -> bool:
        """判断跨行反引号区间是否尚未在 ``offset`` 处结束（此时不可复用该行末的前瞻缓存）。"""
        return bool(self.spans and self.spans[-1][0] < offset < self.spans[-1][1])

    def in_line(self, start: int, end: int) -> list[tuple[int, int]]:
        """返回 ``[start, end)`` 物理行内被行内反引号覆盖的相对区间列表。"""
        if start >= self.limit and self.text.find("`", start, end) >= 0:
            self.limit = self._paragraph_end(start)
            self.spans = _backtick_spans(self.text[start:self.limit], start)
            self.spans.reverse()
        clipped = []
        while self.spans and self.spans[-1][0] < end:
            lo, hi = self.spans[-1]
            if hi > start:
                clipped.append((max(0, lo - start), min(hi, end) - start))
            if hi > end:
                break
            self.spans.pop()
        return clipped

    def _paragraph_end(self, start: int) -> int:
        """定位当前段落终点：空行或行首新开启的围栏（含引用块内）均会终止行内反引号配对。"""
        while start < len(self.text):
            end = self.text.find("\n", start)
            _, content = _quote_content(self.text[start:end if end >= 0 else None])
            if not content.strip() or _opens_fence(_FENCE.fullmatch(content)):
                return start
            if end < 0:
                break
            start = end + 1
        return len(self.text)


def _block_code_spans(text: str, plain_pdf: bool) -> list[tuple[int, int]]:
    """逐行扫描文档，提取所有块级代码区间（围栏代码块、缩进代码块与闭合的 HTML 原始块）。

    仅在物理行首识别围栏、引用前缀及缩进；当外层 HTML 原始块确认闭合时，其内部的标记归外层所有。
    """
    blocks: list[tuple[int, int]] = []
    fence: _Fence | None = None
    fence_cache: _FenceCache = {}
    html_stack: list[_RawBlock] = []
    confirmed_closers: set[tuple[int, int]] = set()
    in_paragraph = False
    list_indent = None
    previous_depth = 0
    blanks = offset = paragraph = 0
    confirmed_fence = False
    ticks = _LineTicks(text)

    for line in text.splitlines(keepends=True):
        start, offset = offset, offset + len(line)
        raw = line.rstrip("\r\n")
        depth, content = _quote_content(raw)
        stripped = content.lstrip(" \t")
        first = start + len(raw) - len(stripped)
        if depth != previous_depth:
            in_paragraph = False
            list_indent = None
            previous_depth = depth
        while html_stack and depth < html_stack[-1].depth:
            html_stack.pop()
        if fence and depth < fence.depth:
            blocks.append((fence.start, start))
            fence = None
        marker = _FENCE.fullmatch(content)
        if fence:
            if depth == fence.depth and _closes_fence(marker, fence.marker):
                blocks.append((fence.start, offset))
                fence = None
                continue
            if not html_stack or confirmed_fence:
                continue
        elif marker and _opens_fence(marker):
            fence = _Fence(start, marker["marker"], depth)
            confirmed_fence = False
            blanks = 0
            in_paragraph = False
            continue

        if not stripped.strip():
            if not blanks:
                paragraph += 1
            blanks += 1
            in_paragraph = False
            if blanks >= 2:
                list_indent = None
            continue
        indent = len(content[:len(content) - len(stripped)].expandtabs(4))
        if not fence and indent >= 4 and not in_paragraph and (list_indent is None or indent >= list_indent):
            blocks.append((start, offset))
            blanks = 0
            continue

        if not fence:
            # 行中嵌入的 HTML 开标签不得跨过另一段正文去借用后续代码块里的闭合标签。
            if html_stack and html_stack[-1].inline_prose and html_stack[-1].paragraph != paragraph:
                html_stack.pop()
            item = _LIST_ITEM.match(stripped)
            if item:
                list_indent = indent + item.end() + 4
            elif not indent:
                list_indent = None
            blanks = 0
            in_paragraph = not (_ATX.match(stripped) or _PRE_END.search(stripped))

        for tag in _unpaired_tags(line, ticks.in_line(start, offset)):
            at, end = start + tag.start(), start + tag.end()
            if tag["open"]:
                leading = at == first
                if fence or (html_stack and not leading):
                    continue
                name = tag["open"].lower()
                # 同段内重复出现的同名开标签视为示例文本；异名容器仍各自保留闭合边界。
                if html_stack and html_stack[-1].name == name and html_stack[-1].paragraph == paragraph:
                    continue
                trailing = not text[end:offset].strip()
                if name == "code" and (not leading or (plain_pdf and not trailing)):
                    continue
                html_stack.append(_RawBlock(
                    at, name, depth, len(blocks), paragraph,
                    owns_body=leading and trailing and _body_follows(text, offset),
                    inline_prose=not leading and not trailing,
                ))
                continue
            if not html_stack:
                continue
            name = tag["close"].lower()
            index = len(html_stack) - 1
            while index >= 0 and html_stack[index].name != name:
                index -= 1
            if index < 0:
                continue
            if fence and _fence_contains_tag(text, offset, fence, fence_cache):
                confirmed_fence = True
                break
            if index < len(html_stack) - 1:
                # 仅复用前瞻时确处于同一层的异名闭合标签，防止跨入围栏或嵌套示例代码块。
                inner = html_stack[-1]
                if (inner.start, end) in confirmed_closers:
                    continue
                peers: list[int] = []
                if _has_own_closer(text, end, inner, fence_cache, peers):
                    confirmed_closers.update((inner.start, pos) for pos in peers)
                    continue
            # 若存在独立闭合标签则逐层出栈；仅剩唯一闭合标签时，不向前跨过独占整段的开标签。
            outer = index
            while outer and html_stack[outer - 1].name == name and html_stack[outer - 1].owns_body:
                outer -= 1
            if outer < index and not _has_own_closer(text, end, html_stack[outer], fence_cache):
                index = outer
            # 闭合标签之后的同行尾部仍属行内内容，继续扫描后续标签而不重置行首判断。
            html = html_stack[index]
            del html_stack[index:]
            blocks[html.first_block:] = [(html.start, end)]
            fence = None
            in_paragraph = bool(text[end:offset].strip())
    if fence:
        blocks.append((fence.start, len(text)))
    return blocks


def _has_own_closer(
    text: str, offset: int, inner: _RawBlock, fence_cache: _FenceCache, peers: list[int] | None = None,
) -> bool:
    """前瞻判断内层 HTML 容器能否独立闭合，并收集可共享该判断的同层异名闭合标签位置。"""
    end = text.find("\n", offset)
    for tag in _unpaired_tags(text[offset:end if end >= 0 else None]):
        if (tag["close"] or "").lower() == inner.name:
            return True
        if peers is not None and tag["close"]:
            peers.append(offset + tag.end())
    if end < 0:
        return False
    fence: _Fence | None = None
    nested: list[str] = []
    candidate_depth = 0
    ticks = _LineTicks(text)
    for start, after, line in _following_lines(text, end + 1, inner.depth):
        marker = _FENCE.fullmatch(line)
        if fence:
            if _closes_fence(marker, fence.marker):
                fence = None
                continue
            if not nested:
                continue
        elif marker and _opens_fence(marker):
            fence = _Fence(start, marker["marker"], inner.depth)
            continue
        elif line[:4].expandtabs(4).startswith("    "):
            continue
        first = len(line) - len(line.lstrip(" \t"))
        for tag in _unpaired_tags(line, ticks.in_line(start, start + len(line))):
            if tag["open"]:
                if fence or tag.start() != first:
                    continue
                name = tag["open"].lower()
                if not nested and name == inner.name:
                    return False
                nested.append(name)
                continue
            name = tag["close"].lower()
            if fence:
                if name != nested[-1]:
                    continue
                if _fence_contains_tag(text, after, fence, fence_cache):
                    break
                fence = None
            if nested and name == nested[-1]:
                if candidate_depth == len(nested):
                    candidate_depth = 0
                nested.pop()
            elif name == inner.name:
                if not nested:
                    return True
                # 仅当外围嵌套块真正闭合后，才排除其中出现过的候选闭合标签。
                candidate_depth = candidate_depth or len(nested)
            elif peers is not None and not nested and not ticks.crosses(after):
                peers.append(start + tag.end())
    return bool(candidate_depth)


def _fence_contains_tag(text: str, offset: int, fence: _Fence, cache: _FenceCache) -> bool:
    """结合记忆化前瞻判断当前围栏后续是否真正闭合（从而将闭合标签留在围栏字面量内部）。

    剔除后续独立的 HTML 原始块与带信息串的独立围栏后，仅剩未配对的裸闭合标记才可关闭当前围栏。
    """
    key = (offset, fence.marker, fence.depth, "")
    if key in cache:
        return cache[key]
    checkpoints = [key]
    raw = at_open = separate = pending = ""
    ticks = _LineTicks(text)
    for start, end, line in _following_lines(text, offset, fence.depth):
        marker = _FENCE.fullmatch(line)
        if not marker:
            if raw or not separate:
                for tag in _unpaired_tags(line, ticks.in_line(start, start + len(line))):
                    if raw and (tag["close"] or "").lower() == raw:
                        # 仅当 HTML 原始块真实闭合时，才撤销其内部出现过的临时围栏状态。
                        raw, separate, pending = "", "", at_open
                    elif not raw and tag["open"]:
                        raw, at_open = tag["open"].lower(), pending
            if "</" not in line or ticks.crosses(end):
                continue
        elif separate:
            if _closes_fence(marker, separate):
                separate = ""
        elif not _opens_fence(marker):
            continue
        elif marker["rest"].strip() or marker["marker"][0] != fence.marker[0]:
            separate = marker["marker"]
        elif pending:
            if _closes_fence(marker, pending):
                pending = ""
        elif _closes_fence(marker, fence.marker):
            pending = marker["marker"]
        # 离开嵌套容器后，后续结果完全由 (当前位置, pending) 决定；命中缓存立即终止扫描。
        if raw or separate:
            continue
        key = (end, fence.marker, fence.depth, pending)
        if key in cache:
            result = cache[key]
            break
        checkpoints.append(key)
    else:
        result = bool(pending)
    for key in checkpoints:
        cache[key] = result
    return result


def _unpaired_tags(line: str, ticks: list[tuple[int, int]] | None = None) -> Iterator[re.Match[str]]:
    """先遮蔽反引号与同行已自闭合的 HTML 代码标签对，再迭代产出该行未配对的开/闭标签。"""
    if "<" not in line:
        return
    if ticks is None:
        ticks = _backtick_spans(line) if "`" in line else []
    visible = _mask_spans(line, ticks) if ticks else line
    if "</" in visible:
        visible = _mask_spans(visible, _outer_spans(_html_pairs(visible, False)))
    for tag in _HTML_CODE_TAG.finditer(visible):
        if not _escaped(visible, tag.start()):
            yield tag


def _following_lines(text: str, offset: int, depth: int) -> Iterator[tuple[int, int, str]]:
    """在闭合存在歧义时按同引用深度向前扫描后续行，离开当前引用块即终止。"""
    while offset < len(text):
        end = text.find("\n", offset)
        line = text[offset:end if end >= 0 else None].rstrip("\r")
        level, content = _quote_content(line)
        if level < depth:
            break
        start = offset + len(line) - len(content)
        offset = end + 1 if end >= 0 else len(text)
        if level == depth:
            yield start, offset, content


def _inline_spans(text: str, plain_pdf: bool) -> list[tuple[int, int]]:
    """提取普通正文切片中的行内反引号与行内 HTML ``<pre>``/``<code>`` 覆盖区间。"""
    ticks = _backtick_spans(text) if "`" in text else []
    if "</" not in text:
        return ticks
    return _outer_spans(ticks + _html_pairs(_mask_spans(text, ticks), plain_pdf))


def _backtick_spans(text: str, offset: int = 0) -> list[tuple[int, int]]:
    """在每个自然段内按同长度反引号序列配对行内代码区间。"""
    candidates = []
    for paragraph in _PARAGRAPH_BREAK.split(text):
        next_by_length: dict[int, int] = {}
        for run in reversed(_usable_backtick_runs(paragraph)):
            length = len(run[0])
            if length in next_by_length:
                candidates.append((offset + run.start(), next_by_length[length]))
            next_by_length[length] = offset + run.end()
        offset += len(paragraph)
    return _outer_spans(candidates)


def _usable_backtick_runs(paragraph: str) -> list[re.Match[str]]:
    """提取段落内非转义、非 TeX 引号风格的有效反引号序列。"""
    runs = []
    for run in _INLINE_FENCE.finditer(paragraph):
        if _escaped(paragraph, run.start()):
            continue
        # 纯文本 PDF 提取常保留 TeX 风格的 `word' 或 ``phrase'' 引号，不应误判为行内代码起止符。
        quote = _TEX_QUOTES.get(len(run[0]))
        if quote and quote.match(paragraph, run.end()):
            continue
        runs.append(run)
    return runs


def _html_pairs(text: str, plain_pdf: bool) -> list[tuple[int, int]]:
    """按栈顶同名匹配规则配对 HTML ``<pre>``/``<code>`` 标签，离开当前引用深度后自动弹栈。"""
    stack: list[tuple[int, re.Match[str]]] = []
    pairs = []
    offset = 0
    for line in text.splitlines(keepends=True):
        start, offset = offset, offset + len(line)
        depth, _ = _quote_content(line)
        while stack and stack[-1][0] > depth:
            stack.pop()
        for tag in _HTML_CODE_TAG.finditer(text, start, offset):
            if _escaped(text, tag.start()):
                continue
            if tag["open"]:
                stack.append((depth, tag))
            elif stack and stack[-1][1]["open"].lower() == tag["close"].lower():
                _, opening = stack.pop()
                if (plain_pdf and opening["open"].lower() == "code" and not _END_OF_LINE.match(text, opening.end())
                        and _PARAGRAPH_BREAK.search(text, opening.end(), tag.start())):
                    continue
                pairs.append((opening.start(), tag.end()))
    return pairs


def _outer_spans(candidates: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """按起点排序并贪心过滤被外层区间吞并的内层重叠区间。"""
    spans = []
    covered_until = 0
    for start, end in sorted(candidates):
        if start >= covered_until:
            spans.append((start, end))
            covered_until = end
    return spans


def _mask_spans(text: str, spans: list[tuple[int, int]]) -> str:
    """将指定区间内除 CR/LF 外的所有字符替换为空格，严格保持字符总数与行边界不变。"""
    parts = []
    offset = 0
    for start, end in spans:
        parts.extend((text[offset:start], re.sub(r"[^\r\n]", " ", text[start:end])))
        offset = end
    parts.append(text[offset:])
    return "".join(parts)


def _quote_content(line: str) -> tuple[int, str]:
    """剥离行首 Markdown 块引用前缀（``> ``），返回 ``(引用嵌套深度, 剩余行文本)``。"""
    depth = start = 0
    while quote := _QUOTE_PREFIX.match(line, start):
        start = quote.end()
        depth += 1
    return depth, line[start:]


def _closes_fence(marker: re.Match[str] | None, opening: str) -> bool:
    """判断当前围栏行是否合法闭合由 ``opening`` 开启的代码围栏。"""
    return bool(marker and marker["marker"].startswith(opening) and not marker["rest"].strip())


def _opens_fence(marker: re.Match[str] | None) -> bool:
    """判断当前围栏行是否符合 CommonMark 开启规范（反引号信息串内不可包含反引号）。"""
    return bool(marker and (marker["marker"][0] != "`" or "`" not in marker["rest"]))


def _body_follows(text: str, offset: int) -> bool:
    """判断紧随开标签之后的下一行是否直接包含非空块正文（决定重复开标签是否视为示例）。"""
    end = text.find("\n", offset)
    _, content = _quote_content(text[offset:end if end >= 0 else None])
    return bool(content.strip())


def _escaped(text: str, index: int) -> bool:
    """判断 ``text[index]`` 之前是否紧邻奇数个反斜杠转义符。"""
    start = index
    while start and text[start - 1] == "\\":
        start -= 1
    return (index - start) % 2 == 1


def _has_svg_root(data: bytes) -> bool:
    """纯词法跳过 UTF-8 BOM、XML 声明、注释与 DOCTYPE，识别根节点是否为 ``<svg>``（不展开实体）。"""
    offset = 3 if data.startswith(b"\xef\xbb\xbf") else 0
    while True:
        offset = _XML_SPACE.match(data, offset).end()
        if data.startswith(b"<?", offset) or data.startswith(b"<!--", offset):
            terminator = b"?>" if data.startswith(b"<?", offset) else b"-->"
            end = data.find(terminator, offset + 2)
            if end < 0:
                return False
            offset = end + len(terminator)
        elif data[offset:offset + 9].upper() == b"<!DOCTYPE" and data[offset + 9:offset + 10] in (b" ", b"\t", b"\r", b"\n"):
            end = _doctype_end(data, offset + 9)
            if end is None:
                return False
            offset = end
        else:
            return bool(_SVG_ROOT.match(data, offset))


def _doctype_end(data: bytes, offset: int) -> int | None:
    """扫描配对的 ``<!DOCTYPE ...>`` 内部子集方括号、引号与注释，定位声明结束位置。"""
    brackets = 0
    while token := _DOCTYPE_TOKEN.search(data, offset):
        marker = token[0]
        offset = token.end()
        if marker in (b"'", b'"', b"<!--"):
            terminator = b"-->" if marker == b"<!--" else marker
            end = data.find(terminator, offset)
            if end < 0:
                return None
            offset = end + len(terminator)
        elif marker == b"[":
            brackets += 1
        elif marker == b"]":
            if not brackets:
                return None
            brackets -= 1
        elif not brackets:
            return offset
    return None


_HTML_CODE_TAG = re.compile(r"<(?:(?P<open>pre|code)(?:\s[^<>]*)?(?<!/)|/(?P<close>pre|code)\s*)>", re.I | re.ASCII)
_END_OF_LINE = re.compile(r"[ \t\r]*\n")
_PRE_END = re.compile(r"</pre\s*>\s*$", re.I | re.ASCII)
_FENCE = re.compile(r"^ {0,3}(?P<marker>`{3,}|~{3,})(?P<rest>.*)", re.M)
_QUOTE_PREFIX = re.compile(r" {0,3}> ?")
_INLINE_FENCE = re.compile(r"`+")
_TEX_QUOTED_TEXT = r"(?=[\w(\[])[\w.,:/()\[\]%+=?! \t\r\n-]{1,80}"
_TEX_QUOTES = {n: re.compile(_TEX_QUOTED_TEXT + "'" * n + r"(?![\w`'])") for n in (1, 2)}
_PARAGRAPH_BREAK = re.compile(r"(\n[ \t\r]*\n)")
_LIST_ITEM = re.compile(r"^(?:[-*+]|[0-9]+[.)])[ \t]")
_ATX = re.compile(r"^#{1,6}(?:[ \t]|$)")
_DATA_URI = re.compile(r"data:image/[^;\s\"'<>)]*;base64,\s*([^\s\"'<>)]{1,})", re.I)
_BARE = re.compile(r"base64,([A-Za-z0-9+/_=-]{64,})", re.I)
_MAX_ENCODED_IMAGE = (MAX_REMOTE_IMAGE_SIZE // 3) * 4
_XML_SPACE = re.compile(rb"[ \t\r\n]*")
_DOCTYPE_TOKEN = re.compile(rb"<!--|[\[\]>\"']")
_SVG_ROOT = re.compile(rb"<(?:[A-Za-z_][\w.-]*:)?svg(?=[ \t\r\n/>])", re.I)
