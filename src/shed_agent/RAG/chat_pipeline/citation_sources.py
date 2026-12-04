"""Resolve original citation bodies after ranking and context expansion."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import replace

from ..image_evidence import filter_image_info_by_content_urls, prune_markdown_images_by_image_info
from ..search import ImageSearchResult, SearchResult
from ..search_result_repository import ChunkChildrenRepository, SearchChunk, SearchChunkRepository
from ..type.qa import ExecutionContext
from .merge_overlap import MergeHit

logger = logging.getLogger(__name__)

_RECOGNIZED_IMAGE_TYPES = frozenset({"image_ocr", "image_caption"})
_RESOURCE_REFERENCE = re.compile(r"resource://[A-Za-z0-9_-]{22}(?![A-Za-z0-9_-])")


async def attach_citation_sources(
    repo: SearchChunkRepository | None, results: list[MergeHit], ctx: ExecutionContext,
) -> list[SearchResult]:
    if repo is None:
        # For ordinary hits, writing sub-chunk IDs would infer a rewrite and suppress their citation fallback.
        return [_finalize(hit) if hit.already_expanded else hit.row for hit in results]

    ids = dict.fromkeys(chunk_id for hit in results if hit.row.content_rewritten or hit.sub_chunk_ids
                        for chunk_id in (hit.row.id, *hit.sub_chunk_ids))
    if not ids:
        return [hit.row for hit in results]

    ctx.check_cancelled()
    try:
        chunks = await repo.list_chunks_by_ids(list(ids))
    except Exception:
        ctx.check_cancelled()
        logger.warning("Merge citation_lookup_failed", exc_info=True)
        return [_finalize(hit) for hit in results]

    by_id = {chunk.source.chunk_id: chunk for chunk in chunks}
    parents = dict.fromkeys(chunk.source.parent_chunk_id for chunk in chunks if chunk.source.parent_chunk_id)
    # Image -> text -> parent_text: the intermediate text parent locates the other text children.
    if parents:
        ctx.check_cancelled()
        try:
            ancestors = await repo.list_chunks_by_ids(list(parents))
        except Exception:
            logger.warning("Merge citation_ancestor_lookup_failed", exc_info=True)
        else:
            for chunk in ancestors:
                by_id[chunk.source.chunk_id] = chunk
                if chunk.source.parent_chunk_id:
                    parents[chunk.source.parent_chunk_id] = None

    if isinstance(repo, ChunkChildrenRepository):
        if parents:
            ctx.check_cancelled()
            try:
                siblings = await repo.list_chunks_by_parent_ids(list(parents))
            except Exception:
                logger.warning("Merge citation_sibling_lookup_failed", exc_info=True)
            else:
                by_id.update((chunk.source.chunk_id, chunk) for chunk in siblings)

        # OCR and captions bundled into a text hit still belong to their own source IDs.
        text_ids = [chunk.source.chunk_id for chunk in by_id.values() if chunk.chunk_type == "text"]
        if text_ids:
            ctx.check_cancelled()
            try:
                images = await repo.list_chunks_by_parent_ids(text_ids)
            except Exception:
                logger.warning("Merge citation_image_lookup_failed", exc_info=True)
            else:
                by_id.update((chunk.source.chunk_id, chunk) for chunk in images
                             if chunk.chunk_type in _RECOGNIZED_IMAGE_TYPES)
    elif parents:
        logger.warning("Merge citation_sibling_lookup_unavailable: chunk repository lacks list_chunks_by_parent_ids; "
                       "sibling citations cannot be resolved for %d parent chunks", len(parents))

    ctx.check_cancelled()
    return [_finalize(hit, _citation_sources(hit, by_id))
            if hit.row.content_rewritten or hit.sub_chunk_ids else hit.row for hit in results]


def _finalize(hit: MergeHit, sources: tuple[SearchResult, ...] = ()) -> SearchResult:
    row = hit.row
    if not (row.content_rewritten or hit.sub_chunk_ids):
        return row
    citations = sources or None
    if hit.verified_sources:
        # Reusing a snapshot also requires coverage for any new chunks merged into its body.
        verified = dict(hit.verified_sources)
        for source in sources:
            verified.setdefault(source.id, source)
        citations = None
        if hit.pending_citation_ids.issubset(verified):
            citations = tuple(sorted(verified.values(), key=lambda source: (source.chunk_index, source.id)))
    sub_chunk_ids = tuple(hit.sub_chunk_ids) or (None if row.sub_chunk_ids_are_matches else row.sub_chunk_id)
    result = replace(row, content_rewritten=True, sub_chunk_id=sub_chunk_ids,
                     sub_chunk_ids_are_matches=False, citation_sources=citations)
    return record_citation_source_evidence(result) if citations else result


def _citation_sources(hit: MergeHit, by_id: dict[str, SearchChunk]) -> tuple[SearchResult, ...]:
    row = hit.row
    direct_ids = {row.id, *hit.sub_chunk_ids}
    allowed_parents = set()
    for chunk_id in direct_ids:
        if (chunk := by_id.get(chunk_id)) is not None:
            parent_id = chunk.source.parent_chunk_id or ""
            allowed_parents.add(parent_id)
            if (parent := by_id.get(parent_id)) is not None and parent.chunk_type == "text":
                allowed_parents.add(parent.source.parent_chunk_id or "")

    candidates = []
    for chunk in by_id.values():
        source = chunk.source
        if (not chunk.is_enabled or source.knowledge_id != row.knowledge_id or
                source.knowledge_base_id != row.knowledge_base_id or not source.text or chunk.chunk_type == "parent_text"):
            continue
        parent_id = source.parent_chunk_id or ""
        direct = source.chunk_id in direct_ids
        is_image = chunk.chunk_type in _RECOGNIZED_IMAGE_TYPES
        parent = by_id.get(parent_id)
        related = (direct or parent_id in allowed_parents or
                   (is_image and parent is not None and (parent.source.parent_chunk_id or "") in allowed_parents))
        if not related:
            continue
        body = prune_markdown_images_by_image_info(source.text, row.image_info)
        image_hit = is_image and bool(filter_image_info_by_content_urls(row.content, source.image_info))
        if direct or image_hit or (body.strip() and body in row.content):
            candidates.append(source)

    output = []
    for source in sorted(candidates, key=lambda source: (source.chunk_index, source.chunk_id)):
        original = replace(
            row, id=source.chunk_id, content=source.text, chunk_index=source.chunk_index, chunk_type=source.chunk_type,
            parent_chunk_id=source.parent_chunk_id or "", source_locators=source.source_locators,
            start_at=source.start_at or 0, end_at=source.end_at or 0, content_revision=source.content_revision,
            context_header=source.context_header, chunk_metadata=source.chunk_metadata, matched_content="",
            content_rewritten=False, sub_chunk_id=None, sub_chunk_ids_are_matches=False,
            citation_sources=None, primary_source=source,
        )
        if isinstance(original, ImageSearchResult):
            original = replace(original, image_info=source.image_info)
        output.append(original)
    return tuple(output)


def record_citation_source_evidence(row: SearchResult) -> SearchResult:
    retained = row.evidence_handles if isinstance(row, ImageSearchResult) else ()
    seen = set(retained)
    for text in (row.content, row.matched_content, row.image_info):
        seen.update(match[0] for match in _RESOURCE_REFERENCE.finditer(text))

    handles = list(retained)
    for source in row.citation_sources or ():
        for match in _RESOURCE_REFERENCE.finditer(source.content):
            if match[0] not in seen:
                seen.add(match[0])
                handles.append(match[0])
    return (replace(ImageSearchResult.from_result(row), evidence_handles=tuple(handles))
            if len(handles) != len(retained) else row)


def expand_citation_sources(results: Sequence[SearchResult]) -> list[SearchResult]:
    """Flatten verified evidence in relevance order, with each original chunk appearing once."""
    sources: dict[str, SearchResult] = {}
    for row in results:
        if row is not None:
            for source in row.citable_sources:
                sources.setdefault(source.id, source)
    return list(sources.values())
