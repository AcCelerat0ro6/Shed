"""Keep PDF source offsets exact across Markdown rewrites."""

from __future__ import annotations

import html
import re
from bisect import bisect_left
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace

from .models import BBox, PDFParseError, SourceBlock


def normalize_bbox(box: BBox, display: BBox) -> BBox:
    """Normalize a displayed, top-left-origin bounding box."""
    x0, y0, x1, y1 = box
    left, top, right, bottom = display
    width, height = right - left, bottom - top

    def clamp(value: float) -> float:
        return round(min(1.0, max(0.0, value)), 4)

    return clamp((x0 - left) / width), clamp((y0 - top) / height), clamp((x1 - left) / width), clamp((y1 - top) / height)


@dataclass(frozen=True, slots=True)
class TextEdit:
    start: int
    end: int
    replacement: str


def rewrite_markdown(markdown: str, edits: Sequence[TextEdit]) -> str:
    """Apply parser-generated URL edits at their recorded code point offsets."""
    parts = []
    offset = 0
    for edit in edits:
        if not offset <= edit.start < edit.end <= len(markdown):
            raise PDFParseError("invalid PDF image rewrite range")
        parts.extend((markdown[offset:edit.start], edit.replacement))
        offset = edit.end
    parts.append(markdown[offset:])
    return "".join(parts)


def remap_source_blocks(blocks: Sequence[SourceBlock], edits: Sequence[TextEdit]) -> tuple[SourceBlock, ...]:
    """Remap ordered, nonoverlapping blocks after ordered URL edits in one pass."""
    mapped = []
    index, delta = 0, 0
    for block in blocks:
        while index < len(edits) and edits[index].end <= block.start:
            edit = edits[index]
            delta += len(edit.replacement) - (edit.end - edit.start)
            index += 1
        start = block.start + delta
        while index < len(edits) and edits[index].start < block.end:
            edit = edits[index]
            if edit.start < block.start or edit.end > block.end:
                raise PDFParseError("image rewrite crosses a source block boundary")
            delta += len(edit.replacement) - (edit.end - edit.start)
            index += 1
        mapped.append(replace(block, start=start, end=block.end + delta))
    return tuple(mapped)


# WeKnora sourceloc.RemapBlocks/Align verifies complete normalized units and
# rejects ambiguous occurrences after markup changes. Preserve numeric symbols
# so, for example, 1.5, 15, -5 and 5% never share an alignment key.
_MARKUP = re.compile(r"<[A-Za-z/!](?:(?!\n[ \t\r]*\n)[^>]){0,4096}>|(?<=\])\(|&[^;\s]{1,30};")
_NUMERIC_ENTITY = re.compile(r"&#(?:[0-9]+|[xX][0-9a-fA-F]+);")
_SIMPLE_LINK_TARGET = re.compile(r"[^\\()<>\"'\r\n]*\)")
_NUMERIC_PUNCTUATION = ".,:/+−-%‰<>=≤≥≠"
_FULLWIDTH = {code: code - 0xFEE0 for code in range(0xFF01, 0xFF5F)}


def _link_destination_end(markdown: str, start: int) -> int | None:
    """Skip a complete inline link target, including nested and escaped parentheses."""
    simple = _SIMPLE_LINK_TARGET.match(markdown, start + 1)
    if simple:
        return simple.end()
    depth = 1
    offset = start + 1
    stop = min(len(markdown), start + 4096)
    while offset < stop and markdown[offset] in " \t":
        offset += 1
    delimited_by = ">" if offset < stop and markdown[offset] == "<" else ""
    offset += bool(delimited_by)
    while offset < stop:
        char = markdown[offset]
        if char in "\r\n":
            break
        if char == "\\" and offset + 1 < stop and markdown[offset + 1] in "\\()<>\"'":
            offset += 2
            continue
        if delimited_by:
            if char == delimited_by:
                delimited_by = ""
        elif char in "\"'" and depth == 1 and markdown[offset - 1] in " \t":
            delimited_by = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if not depth:
                return offset + 1
        offset += 1
    return None


def _normalized_markdown(markdown: str) -> tuple[str, list[int], list[int]]:
    characters: list[tuple[str, int, int]] = []
    offset = 0
    position = 0
    while match := _MARKUP.search(markdown, position):
        position = match.end()
        raw = match[0]
        decoded = ""
        if raw == "(":
            end = _link_destination_end(markdown, match.start())
            if end is None:
                continue
            position = end
        elif raw.startswith("&"):
            # Python's HTML parser also accepts prefixes of unknown names.
            if raw[1:] not in html.entities.html5 and not _NUMERIC_ENTITY.fullmatch(raw):
                continue
            decoded = html.unescape(raw)
            if decoded == raw:
                continue
        characters.extend((markdown[i], i, i + 1) for i in range(offset, match.start()))
        characters.extend((char, match.start(), match.end()) for char in decoded)
        offset = position
    characters.extend((markdown[i], i, i + 1) for i in range(offset, len(markdown)))
    text = "".join(char.translate(_FULLWIDTH) for char, _, _ in characters)
    keys, starts, ends = [], [], []
    for i, char in enumerate(text):
        if char in _NUMERIC_PUNCTUATION and char not in "<>=≤≥≠":
            left, right = i - 1, i + 1
            while left >= 0 and text[left] in " \t":
                left -= 1
            while right < len(text) and text[right] in " \t":
                right += 1
            before = left >= 0 and text[left].isdecimal()
            after = right < len(text) and text[right].isdecimal()
            if not ((char in ".,:/" and before and after) or (char in "-+−" and after) or (char in "%‰" and before)):
                continue
        elif not (char.isalpha() or char.isdecimal() or char in "<>=≤≥≠"):
            continue
        for folded in char.lower().replace("−", "-"):
            keys.append(folded)
            starts.append(characters[i][1])
            ends.append(characters[i][2])
    return "".join(keys), starts, ends


def remap_blocks_by_lines(
    blocks: Sequence[SourceBlock], old_md: str, new_md: str,
) -> tuple[SourceBlock, ...]:
    """Realign complete source units after external Markdown changes, dropping uncertain matches."""
    if old_md == new_md or not blocks:
        return tuple(blocks)
    units = [
        (_normalized_markdown(old_md[b.start:b.end])[0], b.locator)
        for b in blocks if 0 <= b.start < b.end <= len(old_md)
    ]
    counts = Counter(key for key, _ in units if len(key) >= 2)
    text, starts, ends = _normalized_markdown(new_md)
    short, long = defaultdict(list), defaultdict(list)
    for key in counts:
        if len(key) < 32:
            short[key[0]].append(key)
        else:
            long[key[:32]].append(key)
    positions = defaultdict(list)
    for at, first in enumerate(text):
        for candidates in (short.get(first, ()), long.get(text[at:at + 32], ())):
            for key in candidates:
                if not text.startswith(key, at):
                    continue
                end = at + len(key)
                if key[0].isdecimal() and at and (text[at - 1].isdecimal() or text[at - 1] in ".,:/+−-"):
                    continue
                if key[-1].isdecimal() and end < len(text) and (text[end].isdecimal() or text[end] in ".,:/%‰"):
                    continue
                positions[key].append(at)

    cursor, floor = 0, 0
    result = []
    for key, locator in units:
        hits = positions.get(key, ())
        if len(key) < 2 or len(hits) != counts[key]:
            continue
        index = bisect_left(hits, cursor)
        if index == len(hits):
            continue
        at = hits[index]
        end_key = at + len(key)
        start, end = starts[at], ends[end_key - 1]
        lead = max(floor, new_md.rfind("\n", 0, start) + 1)
        if start - lead <= 16 and not any(char.isalpha() for char in new_md[lead:start]):
            start = lead
        if end_key == len(text):
            end = len(new_md)
        else:
            next_lead = new_md.rfind("\n", 0, starts[end_key]) + 1
            if next_lead >= end:
                end = next_lead
        result.append(SourceBlock(start=start, end=end, locator=replace(locator, mapping="exact")))
        cursor, floor = end_key, end
    return tuple(result)
