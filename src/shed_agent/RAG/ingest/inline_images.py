"""WeKnora's unresolved image guard for prepared Markdown."""

from __future__ import annotations

import base64
import binascii
import re

_HTML_CODE_TAG = re.compile(r"<(?P<close>/)?code(?:\s[^<>]*)?>", re.I)
_PRE_OPEN = re.compile(r"<pre(?:\s[^<>]*)?>", re.I)
_PRE_CLOSE = re.compile(r"</pre\s*>", re.I)
_FENCE = re.compile(r" {0,3}(?P<marker>`{3,}|~{3,})(?P<rest>.*)")
_QUOTE_PREFIX = re.compile(r" {0,3}> ?")
_INLINE_FENCE = re.compile(r"`+")
_TEX_QUOTED_TEXT = r"(?=[\w(\[])[\w.,:/()\[\]%+=?! \t\r\n-]{1,80}"
_TEX_QUOTES = {n: re.compile(_TEX_QUOTED_TEXT + "'" * n + r"(?![\w`'])") for n in (1, 2)}
_PARAGRAPH_BREAK = re.compile(r"(\n[ \t\r]*\n)")
_LIST_ITEM = re.compile(r"^(?:[-*+]|[0-9]+[.)])[ \t]")
_ATX = re.compile(r"^#{1,6}(?:[ \t]|$)")
_DATA_URI = re.compile(r"data:image/[^;\s\"'<>)]*;base64,\s*([^\s\"'<>)]{1,})", re.I)
_BARE = re.compile(r"base64,([A-Za-z0-9+/_=-]{64,})", re.I)
_MAX_ENCODED_IMAGE = (32 * 1024 * 1024 // 3) * 4
_XML_SPACE = re.compile(rb"[ \t\r\n]*")
_DOCTYPE_TOKEN = re.compile(rb"<!--|[\[\]>\"']")
_SVG_ROOT = re.compile(rb"<(?:[A-Za-z_][\w.-]*:)?svg(?=[ \t\r\n/>])", re.I)


def _quote_content(line: str) -> tuple[int, str]:
    depth = start = 0
    while quote := _QUOTE_PREFIX.match(line, start):
        start = quote.end()
        depth += 1
    return depth, line[start:]


def _block_code_spans(text: str) -> list[tuple[int, int]]:
    spans = []
    fence = None
    pre = None
    in_paragraph = False
    list_indent = None
    previous_depth = 0
    blanks, offset = 0, 0
    for line in text.splitlines(keepends=True):
        start, offset = offset, offset + len(line)
        raw = line.rstrip("\r\n")
        depth, content = _quote_content(raw)
        if depth != previous_depth:
            in_paragraph = False
            list_indent = None
            previous_depth = depth
        if fence and depth < fence[2]:
            spans.append((fence[0], start))
            fence = None
        if pre and depth < pre[1]:
            pre = None
        if fence:
            marker = _FENCE.fullmatch(content)
            if depth == fence[2] and marker and marker["marker"].startswith(fence[1]) and not marker["rest"].strip():
                spans.append((fence[0], offset))
                fence = None
            continue
        stripped = content.lstrip(" \t")
        indent = len(content[:len(content) - len(stripped)].expandtabs(4))
        opening_pre = _PRE_OPEN.match(stripped) if pre is None and indent < 4 else None
        if pre or opening_pre:
            if pre is None:
                pre = (start, depth)
                in_paragraph = False
            if closing := _PRE_CLOSE.search(stripped, opening_pre.end() if opening_pre else 0):
                spans.append((pre[0], start + len(raw) - len(stripped) + closing.end()))
                pre = None
            continue
        marker = _FENCE.fullmatch(content)
        if marker and (marker["marker"][0] != "`" or "`" not in marker["rest"]):
            fence = (start, marker["marker"], depth)
            in_paragraph = False
            continue
        if not stripped.strip():
            blanks += 1
            in_paragraph = False
            if blanks >= 2:
                list_indent = None
        elif indent >= 4 and not in_paragraph and (list_indent is None or indent >= list_indent):
            spans.append((start, offset))
        else:
            item = _LIST_ITEM.match(stripped)
            if item:
                list_indent = indent + item.end() + 4
            elif not indent:
                list_indent = None
            blanks = 0
            in_paragraph = not _ATX.match(stripped)
    if fence:
        spans.append((fence[0], len(text)))
    return spans


def _mask_spans(text: str, spans: list[tuple[int, int]]) -> str:
    parts = []
    offset = 0
    for start, end in spans:
        parts.extend((text[offset:start], re.sub(r"[^\r\n]", " ", text[start:end])))
        offset = end
    parts.append(text[offset:])
    return "".join(parts)


def _escaped(text: str, index: int) -> bool:
    start = index
    while start and text[start - 1] == "\\":
        start -= 1
    return (index - start) % 2 == 1


def _usable_backtick_runs(paragraph: str) -> list[re.Match[str]]:
    runs = []
    for run in _INLINE_FENCE.finditer(paragraph):
        if _escaped(paragraph, run.start()):
            continue
        # Plain PDF extraction preserves both single and double TeX quotation marks.
        quote = _TEX_QUOTES.get(len(run[0]))
        if quote and quote.match(paragraph, run.end()):
            continue
        runs.append(run)
    return runs


def _mask_inline_code(paragraph: str) -> str:
    candidates = []
    next_by_length: dict[int, int] = {}
    for run in reversed(_usable_backtick_runs(paragraph)):
        length = len(run[0])
        if length in next_by_length:
            candidates.append((run.start(), next_by_length[length]))
        next_by_length[length] = run.end()

    close = None
    for tag in reversed(list(_HTML_CODE_TAG.finditer(paragraph))):
        if _escaped(paragraph, tag.start()):
            continue
        if tag["close"]:
            close = tag.end()
        elif close is not None:
            candidates.append((tag.start(), close))

    # Earlier delimiters own the characters they enclose, regardless of
    # whether those characters contain HTML tags or Markdown backticks.
    spans = []
    covered_until = 0
    for start, end in sorted(candidates):
        if start >= covered_until:
            spans.append((start, end))
            covered_until = end
    return _mask_spans(paragraph, spans)


def _without_code_literals(text: str) -> str:
    text = _mask_spans(text, _block_code_spans(text))
    return "".join(_mask_inline_code(paragraph) for paragraph in _PARAGRAPH_BREAK.split(text))


def _decode(payload: str) -> bytes:
    try:
        return base64.b64decode(payload + "=" * (-len(payload) % 4), altchars=b"-_", validate=True)
    except (ValueError, binascii.Error):
        return b""


def _has_image_signature(data: bytes) -> bool:
    return len(data) >= 4 and (
        data.startswith((b"\x89PNG", b"\xff\xd8\xff", b"GIF", b"BM"))
        or (data.startswith(b"RIFF") and data[8:12] == b"WEBP")
    )


def _doctype_end(data: bytes, offset: int) -> int | None:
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


def _has_svg_root(data: bytes) -> bool:
    """Identify the root lexically without evaluating declarations or entities."""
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


def _looks_like_image(payload: str) -> bool:
    if _has_image_signature(_decode(payload[:64])):
        return True
    data = _decode(payload[:_MAX_ENCODED_IMAGE])
    return _has_image_signature(data) or _has_svg_root(data)


def has_unresolved_inline_image(markdown: str) -> bool:
    if "base64," not in markdown.lower():
        return False
    visible = _without_code_literals(markdown)
    return any(_looks_like_image(match[1]) for pattern in (_DATA_URI, _BARE) for match in pattern.finditer(visible))
