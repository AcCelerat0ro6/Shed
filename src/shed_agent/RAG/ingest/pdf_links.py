"""Restore visible web URLs split over annotated PDF lines."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import replace

from .models import BBox
from .source_remap import TextEdit, rewrite_markdown
from .text_cleaner import TextBlock, TextLine

_URL_AT_END = re.compile(r"https?://[^\s<>]+\Z", re.I)
_TRAILING_PUNCTUATION = frozenset(" \t.,;:!?…)]}")


def _annotated(line: TextLine, boxes: tuple[BBox, ...]) -> bool:
    x0, y0, x1, y1 = line.bbox
    for left, top, right, bottom in boxes:
        x_overlap = min(x1, right) - max(x0, left)
        y_overlap = min(y1, bottom) - max(y0, top)
        if x_overlap >= 0.55 * min(x1 - x0, right - left) and y_overlap >= 0.5 * min(y1 - y0, bottom - top):
            return True
    return False


def _continuation_end(
    lines: list[TextLine], offsets: list[int], start_line: int, uri_suffix: str, boxes: tuple[BBox, ...],
) -> int | None:
    remaining = uri_suffix
    for i in range(start_line + 1, len(lines)):
        line = lines[i]
        previous = lines[i - 1]
        height = max(line.visual_height, previous.visual_height)
        # Join only contiguous lines in this same source block.
        step = line.bbox[1] - previous.bbox[1]
        if not 0.3 * height <= step <= 1.8 * height or not _annotated(line, boxes):
            return None
        fragment = line.text.lstrip()
        if not fragment:
            return None
        if fragment.startswith(remaining):
            tail = fragment[len(remaining):]
            if tail and tail[0] not in _TRAILING_PUNCTUATION:
                return None
            return offsets[i] + len(line.text) - len(fragment) + len(remaining)
        if not remaining.startswith(fragment):
            return None
        remaining = remaining[len(fragment):]
    return None


def restore_wrapped_web_links(block: TextBlock, links: Mapping[str, tuple[BBox, ...]]) -> str:
    if not links or len(block.lines) < 2 or block.is_table or block.heading_level:
        return block.text
    offsets: list[int] = []
    offset = 0
    for line in block.lines:
        offsets.append(offset)
        offset += len(line.text) + 1
    edits: list[TextEdit] = []
    for i, line in enumerate(block.lines[:-1]):
        match = _URL_AT_END.search(line.text)
        if not match:
            continue
        start = offsets[i] + match.start()
        if edits and start < edits[-1].end:
            continue
        prefix = match[0]
        matches = []
        for uri, boxes in links.items():
            if len(uri) <= len(prefix) or not uri.startswith(prefix) or not _annotated(line, boxes):
                continue
            end = _continuation_end(block.lines, offsets, i, uri[len(prefix):], boxes)
            if end is not None:
                matches.append(TextEdit(start, end, f"<{uri}>"))
        if len(matches) == 1:
            edits.append(matches[0])
    if not edits:
        return block.text
    raw = "\n".join(line.text for line in block.lines)
    linked = rewrite_markdown(raw, edits)
    return replace(block, lines=[replace(block.lines[0], text=linked)]).text
