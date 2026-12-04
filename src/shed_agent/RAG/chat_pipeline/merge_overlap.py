"""Coordinate-aware stitching and overlap deduplication from WeKnora."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field, replace
from enum import Enum, auto

from ..image_evidence import image_infos, inherit_image_evidence
from ..rerank_passage import tokenize_simple
from ..search import ImageSearchResult, SearchResult, merge_source_locators

logger = logging.getLogger(__name__)

_MIN_OVERLAP_RUNES = 12
_DEFAULT_SEARCH_SPAN = 400
_OVERLAP_THRESHOLD = 0.85
_MAX_OVERLAP_SIZE_RATIO = 3
_MAX_SHORTER_ONLY_FRACTION = 0.02


@dataclass(slots=True)
class MergeHit:
    """Keep grouping provenance separate until the citation pass marks the context rewritten."""

    row: SearchResult
    sub_chunk_ids: dict[str, None] = field(init=False)
    already_expanded: bool = field(init=False)
    verified_sources: dict[str, SearchResult] = field(init=False)
    pending_citation_ids: set[str] = field(init=False)

    def __post_init__(self) -> None:
        self.sub_chunk_ids = {} if self.row.sub_chunk_ids_are_matches else dict.fromkeys(self.row.sub_chunk_id or ())
        self.verified_sources = {source.id: source for source in self.row.citation_sources or ()}
        self.already_expanded = self.row.content_rewritten or bool(self.verified_sources)
        # An existing citation snapshot already accounts for any source it filtered out.
        self.pending_citation_ids = set() if self.verified_sources else {self.row.id, *self.sub_chunk_ids}


def contains_chunk_content(container: str, contained: str) -> bool:
    return bool(container and contained and
                (container == contained or (len(contained) >= _MIN_OVERLAP_RUNES and contained in container)))


def join_chunk_content(acc: str, next_content: str, separator: str) -> str:
    if not next_content or contains_chunk_content(acc, next_content):
        return acc
    if not acc or contains_chunk_content(next_content, acc):
        return next_content
    max_overlap = min(len(acc), len(next_content), _DEFAULT_SEARCH_SPAN)
    for overlap in range(max_overlap, _MIN_OVERLAP_RUNES - 1, -1):
        if acc[-overlap:] == next_content[:overlap]:
            return acc + next_content[overlap:]
    return acc + separator + next_content


def append_with_exact_overlap(acc: str, next_content: str, overlap: int) -> str | None:
    if not acc or not next_content or overlap == 0:
        return acc + next_content
    if 0 < overlap <= min(len(acc), len(next_content)) and acc[-overlap:] == next_content[:overlap]:
        return acc + next_content[overlap:]
    return None


def append_with_overlap(acc: str, next_content: str, position_overlap: int) -> str:
    if not acc or not next_content or position_overlap <= 0:
        return acc + next_content
    max_overlap = min(len(acc), len(next_content), max(position_overlap * 3, _DEFAULT_SEARCH_SPAN))
    head_slack = max(position_overlap * 2, 320)
    for overlap in range(max_overlap, _MIN_OVERLAP_RUNES - 1, -1):
        pos = next_content.find(acc[-overlap:], 0, head_slack + overlap)
        if pos >= 0:
            return acc + next_content[pos + overlap:]
    return acc + next_content


def append_trusted_content(acc: str, next_content: str, position_overlap: int) -> str:
    merged = append_with_exact_overlap(acc, next_content, position_overlap)
    return merged if merged is not None else append_with_overlap(acc, next_content, position_overlap)


def chunk_trusted(chunk: SearchResult) -> bool:
    return (chunk.content_revision == 0 and not chunk.content_rewritten
            and chunk.end_at > chunk.start_at and len(chunk.content) == chunk.end_at - chunk.start_at)


class MergeSituation(Enum):
    SEPARATE = auto()
    EXTEND = auto()
    SUBSUME = auto()
    JOIN_DISTINCT = auto()
    JOIN_TEXT = auto()


def classify_merge(last: SearchResult, last_index: int, current: SearchResult) -> MergeSituation:
    if chunk_trusted(last) and chunk_trusted(current) and current.start_at >= last.start_at:
        if current.start_at > last.end_at:
            return MergeSituation.SEPARATE
        if current.end_at > last.end_at:
            return MergeSituation.EXTEND
        if contains_chunk_content(last.content, current.content):
            return MergeSituation.SUBSUME
        return MergeSituation.JOIN_DISTINCT

    if (current.chunk_index == last_index + 1 or contains_chunk_content(last.content, current.content)
            or contains_chunk_content(current.content, last.content)):
        return MergeSituation.JOIN_TEXT
    return MergeSituation.SEPARATE


def merge_image_info(target: SearchResult, source: SearchResult) -> SearchResult:
    if not source.image_info:
        return target
    try:
        incoming = image_infos(source.image_info)
    except ValueError:
        logger.warning("Merge image_unmarshal_source chunk_id=%s", source.id, exc_info=True)
        raise
    if not incoming:
        return target
    try:
        existing = image_infos(target.image_info) if target.image_info else []
    except ValueError:
        logger.warning("Merge image_unmarshal_target chunk_id=%s", target.id, exc_info=True)
        return replace(ImageSearchResult.from_result(target), image_info=source.image_info)

    unique = {}
    for info in (*existing, *incoming):
        if info.url:
            unique.setdefault(info.url, info.to_dict())
    try:
        merged = json.dumps(list(unique.values()), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    except ValueError:
        logger.warning("Merge image_marshal chunk_id=%s", target.id, exc_info=True)
        raise
    logger.info("Merge image_merged image_refs=%d", len(unique))
    return replace(ImageSearchResult.from_result(target), image_info=merged)


def record_merged_child(target: MergeHit, source: MergeHit, warn_key: str) -> None:
    target.row = inherit_image_evidence(target.row, source.row)
    target.sub_chunk_ids.setdefault(source.row.id, None)
    # Regrouping can absorb a result that already represents several original chunks.
    target.sub_chunk_ids.update(source.sub_chunk_ids)
    target.pending_citation_ids.update(source.pending_citation_ids)
    for source_id, verified in source.verified_sources.items():
        target.verified_sources.setdefault(source_id, verified)
    target.already_expanded = target.already_expanded or source.already_expanded
    try:
        target.row = merge_image_info(target.row, source.row)
    except ValueError as exc:
        logger.warning("Merge %s knowledge_id=%s error=%s", warn_key, target.row.knowledge_id, exc)


def merge_sequential_chunks(chunks: list[MergeHit]) -> list[MergeHit]:
    """Merge one group in document order. A trusted span can grow across multiple hits."""
    if not chunks:
        return []
    groups = [chunks[0]]
    last_index = chunks[0].row.chunk_index
    for hit in chunks[1:]:
        group = groups[-1]
        last, current = group.row, hit.row
        situation = classify_merge(last, last_index, current)
        match situation:
            case MergeSituation.SEPARATE:
                groups.append(hit)
                last_index = current.chunk_index
                continue
            case MergeSituation.EXTEND:
                content = append_trusted_content(last.content, current.content, last.end_at - current.start_at)
                group.row = replace(last, content=content, end_at=current.end_at)
                warn_key = "image_merge"
            case MergeSituation.SUBSUME:
                warn_key = "image_merge_contained"
            case MergeSituation.JOIN_DISTINCT | MergeSituation.JOIN_TEXT:
                group.row = replace(last, content=join_chunk_content(last.content, current.content, "\n\n"))
                warn_key = "image_merge_contained" if situation is MergeSituation.JOIN_DISTINCT else "image_merge"

        record_merged_child(group, hit, warn_key)
        # The individual citations are held in verified_sources until finalization. Keeping the old
        # tuple on the row would make SearchResult rederive locators from only that tuple.
        group.row = replace(group.row, score=max(last.score, current.score),
                            source_locators=merge_source_locators(last.source_locators, current.source_locators),
                            citation_sources=None)
        last_index = max(last_index, current.chunk_index)

    return sorted(groups, key=lambda hit: hit.row.score, reverse=True)


@dataclass(slots=True)
class _OverlapEntry:
    hit: MergeHit
    normalized: str = field(init=False)
    byte_length: int = field(init=False)
    _tokens: set[str] | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        self.normalized = " ".join(self.hit.row.content.lower().split())
        self.byte_length = len(self.normalized.encode("utf-8"))

    def tokens(self) -> set[str]:
        if self._tokens is None:
            self._tokens = tokenize_simple(self.hit.row.content)
        return self._tokens


def token_overlap_ratio(left: set[str], right: set[str]) -> float:
    smallest = min(len(left), len(right))
    return len(left & right) / smallest if smallest else 0.0


def shorter_only_fraction(short: set[str], long: set[str]) -> float:
    return len(short - long) / len(short) if short else 1.0


def remove_partial_overlaps(results: list[MergeHit]) -> list[MergeHit]:
    if len(results) <= 1:
        return results
    entries = [_OverlapEntry(hit) for hit in results]
    removed: set[int] = set()
    for i, left in enumerate(entries):
        if i in removed:
            continue
        for j in range(i + 1, len(entries)):
            if j in removed:
                continue
            right = entries[j]
            short, long = (i, j) if left.byte_length <= right.byte_length else (j, i)
            short_entry, long_entry = entries[short], entries[long]
            contained = bool(short_entry.normalized and short_entry.normalized in long_entry.normalized)
            if not contained:
                short_tokens, long_tokens = short_entry.tokens(), long_entry.tokens()
                small, large = sorted((len(short_tokens), len(long_tokens)))
                if (small * _MAX_OVERLAP_SIZE_RATIO < large
                        or token_overlap_ratio(short_tokens, long_tokens) < _OVERLAP_THRESHOLD
                        or shorter_only_fraction(short_tokens, long_tokens) > _MAX_SHORTER_ONLY_FRACTION):
                    continue

            victim = long if short_entry.hit.row.score > long_entry.hit.row.score else short
            removed.add(victim)
            kept = entries[j if victim == i else i].hit
            dropped = entries[victim].hit
            kept.row = inherit_image_evidence(kept.row, dropped.row)
            logger.info("Merge partial_overlap_drop kept_id=%s dropped_id=%s contained=%s",
                        kept.row.id, dropped.row.id, contained)
            if victim == i:
                break
    return [entry.hit for i, entry in enumerate(entries) if i not in removed]
