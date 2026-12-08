"""WeKnora's unresolved image guard for prepared Markdown."""

from __future__ import annotations

import base64
import binascii
import re

_HTML_CODE = re.compile(r"<(pre|code)\b[^>]*>.*?</\1\s*>", re.I | re.S)
_FENCE = re.compile(r" {0,3}(?P<marker>`{3,}|~{3,})(?P<rest>.*)")
_QUOTE_PREFIX = re.compile(r" {0,3}> ?")
_INLINE_FENCE = re.compile(r"`+")
_TEX_QUOTED_TEXT = r"(?=[\w(])[\w.,:/() \t-]+"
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


def _fenced_spans(text: str) -> list[tuple[int, int]]:
    spans = []
    opened = None
    offset = 0
    for line in text.splitlines(keepends=True):
        quote_depth, content = _quote_content(line.rstrip("\r\n"))
        if opened and quote_depth < opened[2]:
            spans.append((opened[0], offset))
            opened = None
        fence = _FENCE.fullmatch(content)
        if fence:
            marker = fence["marker"]
            if opened is None:
                if marker[0] != "`" or "`" not in fence["rest"]:
                    opened = offset, marker, quote_depth
            elif quote_depth == opened[2] and marker.startswith(opened[1]) and not fence["rest"].strip():
                spans.append((opened[0], offset + len(line)))
                opened = None
        offset += len(line)
    if opened:
        spans.append((opened[0], len(text)))
    return spans


def _mask_spans(text: str, spans: list[tuple[int, int]]) -> str:
    parts = []
    offset = 0
    for start, end in sorted(spans):
        if end <= offset:
            continue
        start = max(offset, start)
        parts.extend((text[offset:start], re.sub(r"[^\r\n]", " ", text[start:end])))
        offset = end
    parts.append(text[offset:])
    return "".join(parts)


def _indented_spans(text: str) -> list[tuple[int, int]]:
    spans = []
    in_paragraph = False
    list_indent = None
    previous_depth = 0
    blanks, offset = 0, 0
    for line in text.splitlines(keepends=True):
        depth, content = _quote_content(line)
        if depth != previous_depth:
            in_paragraph = False
            list_indent = None
            previous_depth = depth
        stripped = content.lstrip(" \t")
        indent = len(content[:len(content) - len(stripped)].expandtabs(4))
        has_code_indent = indent >= 4
        if not stripped.strip():
            blanks += 1
            in_paragraph = False
            if blanks >= 2:
                list_indent = None
        elif has_code_indent and not in_paragraph and (list_indent is None or indent >= list_indent):
            spans.append((offset, offset + len(line)))
        else:
            item = _LIST_ITEM.match(stripped)
            if item:
                list_indent = indent + item.end() + 4
            elif not indent:
                list_indent = None
            blanks = 0
            in_paragraph = not _ATX.match(stripped)
        offset += len(line)
    return spans


def _usable_backtick_runs(paragraph: str) -> list[re.Match[str]]:
    runs = []
    for run in _INLINE_FENCE.finditer(paragraph):
        escape = run.start()
        while escape and paragraph[escape - 1] == "\\":
            escape -= 1
        if (run.start() - escape) % 2:
            continue
        # Plain PDF extraction preserves both single and double TeX quotation marks.
        quote = _TEX_QUOTES.get(len(run[0]))
        if quote and quote.match(paragraph, run.end()):
            continue
        runs.append(run)
    return runs


def _without_code_literals(text: str) -> str:
    spans = _fenced_spans(text) + [match.span() for match in _HTML_CODE.finditer(text)]
    text = _mask_spans(text, spans)
    text = _mask_spans(text, _indented_spans(text))
    inline = []
    for paragraph in _PARAGRAPH_BREAK.split(text):
        runs = _usable_backtick_runs(paragraph)
        matching_run: dict[int, int] = {}
        next_by_length: dict[int, int] = {}
        for index in range(len(runs) - 1, -1, -1):
            length = len(runs[index][0])
            if length in next_by_length:
                matching_run[index] = next_by_length[length]
            next_by_length[length] = index
        covered_until = 0
        ranges = []
        for index, run in enumerate(runs):
            if run.start() < covered_until or index not in matching_run:
                continue
            covered_until = runs[matching_run[index]].end()
            ranges.append((run.start(), covered_until))
        inline.append(_mask_spans(paragraph, ranges))
    return "".join(inline)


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
