"""Expand short text hits using the current bodies of their linked neighbors."""

from __future__ import annotations

import logging
from dataclasses import replace

from ..search_result_repository import SearchChunk, SearchChunkRepository
from ..type.qa import ExecutionContext
from .merge_overlap import MergeHit, join_chunk_content

logger = logging.getLogger(__name__)

_MIN_CONTEXT_RUNES = 350
_MAX_CONTEXT_RUNES = 850


def merge_ordered_content(prev: str, base: str, next_content: str, max_len: int) -> str:
    budget = max(max_len - len(base), 0)
    prev_keep = min(len(prev), budget // 2)
    next_keep = min(len(next_content), budget - prev_keep)
    prev_keep = min(len(prev), budget - next_keep)

    content = base
    if prev_keep:
        content = join_chunk_content(prev[-prev_keep:], content, "\n\n")
    if next_keep:
        content = join_chunk_content(content, next_content[:next_keep], "\n\n")
    return content


async def fetch_chunks_if_missing(
    repo: SearchChunkRepository, chunk_map: dict[str, SearchChunk | None], *chunk_ids: str, ctx: ExecutionContext,
) -> None:
    ctx.check_cancelled()
    missing = list(dict.fromkeys(chunk_id for chunk_id in chunk_ids if chunk_id and chunk_id not in chunk_map))
    if not missing:
        return
    try:
        chunks = await repo.list_chunks_by_ids(missing)
    except Exception:
        logger.warning("Merge expand_fetch_missing_failed missing_cnt=%d", len(missing), exc_info=True)
        chunks = ()
    chunk_map.update((chunk.source.chunk_id, chunk) for chunk in chunks)
    for chunk_id in missing:
        chunk_map.setdefault(chunk_id, None)


def _neighbor(chunk_map: dict[str, SearchChunk | None], base: SearchChunk, cursor: str,
              visited: set[str]) -> SearchChunk | None:
    chunk = chunk_map.get(cursor)
    if (chunk is None or cursor in visited or
            (chunk.source.knowledge_base_id, chunk.source.knowledge_id) !=
            (base.source.knowledge_base_id, base.source.knowledge_id)):
        return None
    visited.add(cursor)
    return chunk


async def expand_short_context_with_neighbors(
    repo: SearchChunkRepository | None, results: list[MergeHit], ctx: ExecutionContext,
) -> list[MergeHit]:
    if not results or repo is None:
        return results

    targets = [hit for hit in results if not hit.already_expanded and hit.row.id and hit.row.content and hit.row.chunk_type == "text"
               and len(hit.row.content) < _MIN_CONTEXT_RUNES]
    if not targets:
        return results
    for hit in targets:
        logger.info("Merge need_expand chunk_id=%s len=%d", hit.row.id, len(hit.row.content))

    base_ids = list(dict.fromkeys(hit.row.id for hit in targets))
    ctx.check_cancelled()
    try:
        bases = await repo.list_chunks_by_ids(base_ids)
    except Exception:
        logger.warning("Merge expand_list_base_failed", exc_info=True)
        return results
    chunk_map: dict[str, SearchChunk | None] = {chunk.source.chunk_id: chunk for chunk in bases}
    neighbor_ids = list(dict.fromkeys(
        chunk_id for chunk in bases for chunk_id in (chunk.previous_chunk_id, chunk.next_chunk_id)
        if chunk_id and chunk_id not in chunk_map
    ))
    if neighbor_ids:
        ctx.check_cancelled()
        try:
            neighbors = await repo.list_chunks_by_ids(neighbor_ids)
        except Exception:
            logger.warning("Merge expand_list_neighbor_failed", exc_info=True)
        else:
            for chunk in neighbors:
                chunk_map[chunk.source.chunk_id] = chunk
                logger.info("Merge expand_list_neighbor_success chunk_id=%s chunk_type=%s len=%d",
                            chunk.source.chunk_id, chunk.chunk_type, len(chunk.source.text))

    for hit in targets:
        row = hit.row
        await fetch_chunks_if_missing(repo, chunk_map, row.id, ctx=ctx)
        base = chunk_map[row.id]
        if (base is None or not base.source.text or base.chunk_type != "text" or
                (base.source.knowledge_base_id, base.source.knowledge_id) != (row.knowledge_base_id, row.knowledge_id)):
            continue

        prev_ids, next_ids = [], []
        prev_seen, next_seen = {row.id}, {row.id}
        prev_cursor, next_cursor = base.previous_chunk_id, base.next_chunk_id
        await fetch_chunks_if_missing(repo, chunk_map, prev_cursor, next_cursor, ctx=ctx)

        prev_content, next_content = "", ""
        prev = _neighbor(chunk_map, base, prev_cursor, prev_seen)
        if prev is not None:
            prev_content = prev.source.text
            prev_ids.append(prev.source.chunk_id)
        prev_cursor = prev.previous_chunk_id if prev is not None else ""

        following = _neighbor(chunk_map, base, next_cursor, next_seen)
        if following is not None:
            next_content = following.source.text
            next_ids.append(following.source.chunk_id)
        next_cursor = following.next_chunk_id if following is not None else ""

        while True:
            merged = merge_ordered_content(prev_content, base.source.text, next_content, _MAX_CONTEXT_RUNES)
            if not merged or len(merged) >= _MIN_CONTEXT_RUNES or not (prev_cursor or next_cursor):
                break

            expanded = False
            if prev_cursor:
                await fetch_chunks_if_missing(repo, chunk_map, prev_cursor, ctx=ctx)
                prev = _neighbor(chunk_map, base, prev_cursor, prev_seen)
                if prev is not None:
                    prev_content = join_chunk_content(prev.source.text, prev_content, "\n\n")
                    prev_ids.insert(0, prev.source.chunk_id)
                    expanded = True
                prev_cursor = prev.previous_chunk_id if prev is not None else ""

            merged = merge_ordered_content(prev_content, base.source.text, next_content, _MAX_CONTEXT_RUNES)
            if len(merged) >= _MIN_CONTEXT_RUNES:
                break

            if next_cursor:
                await fetch_chunks_if_missing(repo, chunk_map, next_cursor, ctx=ctx)
                following = _neighbor(chunk_map, base, next_cursor, next_seen)
                if following is not None:
                    next_content = join_chunk_content(next_content, following.source.text, "\n\n")
                    next_ids.append(following.source.chunk_id)
                    expanded = True
                next_cursor = following.next_chunk_id if following is not None else ""

            if not expanded:
                break

        if merged:
            hit.row = replace(row, content=merged, content_rewritten=True)
            added_ids = dict.fromkeys(chunk_id for chunk_id in (*prev_ids, *next_ids) if chunk_id)
            hit.sub_chunk_ids.update(added_ids)
            hit.pending_citation_ids.update(added_ids)
            logger.info("Merge expand_short_chunk chunk_id=%s prev_ids=%s next_ids=%s before_len=%d after_len=%d "
                        "remaining_prev=%s remaining_next=%s", row.id, prev_ids, next_ids, len(row.content), len(merged),
                        prev_cursor, next_cursor)
    return results
