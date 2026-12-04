"""The WeKnora CHUNK_MERGE stage and its standalone ContextMerger entry point."""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TypeGuard

from ..image_evidence import (
    IMAGE_CHILD_TYPES, capture_image_evidence, clear_image_info_text_matching_body, collect_scoped_image_info,
    filter_image_info_by_content_urls, prune_markdown_images_by_image_info,
)
from ..retriever import MatchType
from ..search import ContextMerger, ImageSearchResult, SearchResult
from ..search_result_repository import ChunkChildrenRepository, SearchChunk, SearchChunkRepository
from ..type.chatmanage import ChatManage, EventType, RetrievalStage
from ..type.qa import ExecutionContext
from .citation_sources import attach_citation_sources
from .events import Next, PluginError, StagePlugin
from .merge_expand import expand_short_context_with_neighbors
from .merge_overlap import MergeHit, join_chunk_content, merge_sequential_chunks, remove_partial_overlaps
from .search import remove_duplicate_results

logger = logging.getLogger(__name__)


@dataclass(kw_only=True)
class PluginMerge(StagePlugin):
    """Merge retrieval hits. Parent-expanded citations require a ChunkChildrenRepository."""

    chunk_repo: SearchChunkRepository | None = None
    # Preserve the existing plugin binding. Current parent and neighbor bodies come from chunk_repo.
    chunk_service: ContextMerger | None = None
    # Accept graph hits supplied by a host without requiring a graph retriever.
    fallback_keep_match_types: frozenset[MatchType] = frozenset({MatchType.GRAPH})

    events = (EventType.CHUNK_MERGE,)

    async def on_event(self, ctx: ExecutionContext, event: EventType, chat: ChatManage, next: Next) -> PluginError | None:
        ctx.check_cancelled()
        if not chat.needs_retrieval():
            return await next()
        logger.info("Merge input session_id=%s candidate_cnt=%d", chat.request.session_id, len(chat.state.rerank_result or ()))

        results = await self.merge(self.select_input_results(chat), ctx=ctx)
        ctx.check_cancelled()
        if results:
            chat.state.merge_result = results
        return await next()

    def select_input_results(self, chat: ChatManage) -> list[SearchResult]:
        reranked = [row for row in chat.state.rerank_result or () if row is not None]
        if reranked:
            return reranked

        results = sorted((row for row in chat.state.search_result or () if row is not None),
                         key=lambda row: row.score, reverse=True)
        top_k = chat.request.effective_rerank_top_k
        input_count = len(results)
        if 0 < top_k < input_count:
            results = results[:top_k] + [row for row in results[top_k:] if row.match_type in self.fallback_keep_match_types]
            if len(results) < input_count:
                chat.record_retrieval_cut(RetrievalStage.MERGE, input_count)
        logger.warning("Merge fallback reason=empty_rerank_result input_cnt=%d kept_cnt=%d", input_count, len(results))
        return results

    @staticmethod
    def dedup(label: str, results: Sequence[SearchResult]) -> list[SearchResult]:
        unique = remove_duplicate_results(results)
        if len(unique) < len(results):
            logger.info("Merge %s before=%d after=%d", label, len(results), len(unique))
        return unique

    async def merge(self, results: Sequence[SearchResult], *, ctx: ExecutionContext | None = None) -> list[SearchResult]:
        """Run the merge stages for already selected hits."""
        ctx = ctx if ctx is not None else ExecutionContext()
        ctx.check_cancelled()
        hits = [MergeHit(row) for row in self.dedup("dedup_summary", results)]
        logger.info("Merge candidate_ready chunk_cnt=%d", len(hits))
        if not hits:
            logger.warning("Merge output chunk_cnt=0 reason=no_candidates")
            return []

        hits = await self.resolve_parent_chunks(hits, ctx)
        ctx.check_cancelled()
        hits = await self.group_and_merge_current_content(hits)
        hits = await expand_short_context_with_neighbors(self.chunk_repo, hits, ctx)
        ctx.check_cancelled()
        hits = await self.group_and_merge_current_content(hits)
        ctx.check_cancelled()

        by_id: dict[str, MergeHit] = {}
        for hit in hits:
            by_id.setdefault(hit.row.id, hit)
        unique = self.dedup("final_dedup", [hit.row for hit in hits])
        hits = []
        for row in unique:
            hit = by_id[row.id]
            hit.row = row
            hits.append(hit)
        hits = remove_partial_overlaps(hits)
        ctx.check_cancelled()
        return await attach_citation_sources(self.chunk_repo, hits, ctx)

    @staticmethod
    async def group_and_merge_current_content(results: list[MergeHit]) -> list[MergeHit]:
        groups: dict[tuple[str, str, str], list[MergeHit]] = defaultdict(list)
        for hit in results:
            row = hit.row
            groups[row.knowledge_base_id, row.knowledge_id, row.chunk_type].append(hit)
        logger.info("Merge group_summary knowledge_cnt=%d", len({key[:2] for key in groups}))

        def merge_group(chunks: list[MergeHit]) -> list[MergeHit]:
            knowledge_id = chunks[0].row.knowledge_id
            logger.info("Merge group_process knowledge_id=%s chunk_cnt=%d", knowledge_id, len(chunks))
            chunks.sort(key=lambda hit: (hit.row.chunk_index, hit.row.id))
            merged = merge_sequential_chunks(chunks)
            logger.info("Merge group_output knowledge_id=%s merged_chunks=%d", knowledge_id, len(merged))
            return merged

        group_results = await asyncio.gather(*(asyncio.to_thread(merge_group, chunks) for chunks in groups.values()))
        merged = [hit for group in group_results for hit in group]
        merged.sort(key=lambda hit: (-hit.row.score, hit.row.knowledge_id, hit.row.chunk_type, hit.row.chunk_index, hit.row.id))
        logger.info("Merge output merged_total=%d", len(merged))
        return merged

    async def resolve_parent_chunks(self, results: list[MergeHit], ctx: ExecutionContext) -> list[MergeHit]:
        if not results or self.chunk_repo is None:
            return results
        targets = [hit for hit in results if not hit.already_expanded]
        ids = list(dict.fromkeys(hit.row.parent_chunk_id for hit in targets if hit.row.parent_chunk_id))
        if not ids:
            return results

        ctx.check_cancelled()
        try:
            parents = await self.chunk_repo.list_chunks_by_ids(ids)
        except Exception:
            logger.warning("Merge parent_resolve_failed", exc_info=True)
            return results
        parent_map = {chunk.source.chunk_id: chunk for chunk in parents}

        image_text_parent_ids = {hit.row.parent_chunk_id for hit in targets if hit.row.chunk_type in IMAGE_CHILD_TYPES}
        grandparent_ids = list(dict.fromkeys(
            parent.source.parent_chunk_id for parent in parents
            if parent.source.chunk_id in image_text_parent_ids and parent.chunk_type == "text"
            and parent.source.parent_chunk_id and parent.source.parent_chunk_id not in parent_map
        ))
        if grandparent_ids:
            ctx.check_cancelled()
            try:
                grandparents = await self.chunk_repo.list_chunks_by_ids(grandparent_ids)
            except Exception:
                logger.warning("Merge grandparent_fetch_failed", exc_info=True)
            else:
                parent_map.update((chunk.source.chunk_id, chunk) for chunk in grandparents)

        text_children = collect_scoped_text_child_ids(targets, parent_map)
        scoped = {}
        if isinstance(self.chunk_repo, ChunkChildrenRepository):
            scoped = await collect_scoped_image_info(self.chunk_repo, text_children, check_cancelled=ctx.check_cancelled)

        ctx.check_cancelled()
        for hit in targets:
            row = hit.row = capture_image_evidence(hit.row)
            if not row.parent_chunk_id:
                continue
            if row.chunk_type == "text":
                parent = parent_map.get(row.parent_chunk_id)
                if not _valid_parent(row, parent, "parent_text"):
                    continue
                logger.info("Merge parent_resolve child_id=%s parent_id=%s child_len=%d parent_len=%d scoped_img=true",
                            row.id, row.parent_chunk_id, len(row.content), len(parent.source.text))
                row = assign_scoped_image_info(row, scoped, row.id)
                parent_content = prune_markdown_images_by_image_info(parent.source.text, row.image_info)
                hit.row = replace(row, content=join_chunk_content(parent_content, row.content, "\n\n"), content_rewritten=True)
                hit.sub_chunk_ids.setdefault(row.id, None)

            elif row.chunk_type in IMAGE_CHILD_TYPES:
                text_parent = parent_map.get(row.parent_chunk_id)
                if not _valid_parent(row, text_parent, "text"):
                    continue
                text = text_parent.source
                hit_image_info, recognized = row.image_info, row.content
                grandparent = parent_map.get(text.parent_chunk_id or "")
                content_source = grandparent.source if _valid_parent(row, grandparent, "parent_text") else text

                row = replace(row, content=text.text, chunk_index=text.chunk_index, content_rewritten=True)
                row = assign_scoped_image_info(row, scoped, text.chunk_id)
                if not row.image_info and hit_image_info:
                    row = _with_image_info(row, filter_image_info_by_content_urls(text.text, hit_image_info))
                text_content = prune_markdown_images_by_image_info(text.text, row.image_info)
                parent_content = prune_markdown_images_by_image_info(content_source.text, row.image_info)
                content = join_chunk_content(parent_content, text_content, "\n\n")
                content = join_chunk_content(content, recognized, "\n\n")
                row = _with_image_info(row, clear_image_info_text_matching_body(row.image_info, recognized, row.chunk_type))
                hit.row = replace(row, content=content)
                hit.sub_chunk_ids.setdefault(row.id, None)
                logger.info("Merge image_parent_resolve child_id=%s child_type=%s text_id=%s parent_id=%s "
                            "match_len=%d parent_len=%d scoped=true", row.id, row.chunk_type, text.chunk_id,
                            content_source.chunk_id, len(content), len(content_source.text))
        return results


def _valid_parent(row: SearchResult, parent: SearchChunk | None, chunk_type: str) -> TypeGuard[SearchChunk]:
    return bool(parent is not None and parent.source.text and parent.chunk_type == chunk_type
                and (parent.source.knowledge_base_id, parent.source.knowledge_id) == (row.knowledge_base_id, row.knowledge_id))


def collect_scoped_text_child_ids(results: list[MergeHit], parent_map: dict[str, SearchChunk]) -> dict[tuple[str, str, str], None]:
    ids = {}
    for hit in results:
        row = hit.row
        if not row.parent_chunk_id:
            continue
        if row.chunk_type == "text":
            parent = parent_map.get(row.parent_chunk_id)
            if parent is not None and parent.chunk_type == "parent_text":
                ids[row.knowledge_base_id, row.knowledge_id, row.id] = None
        elif row.chunk_type in IMAGE_CHILD_TYPES:
            ids[row.knowledge_base_id, row.knowledge_id, row.parent_chunk_id] = None
    return ids


def assign_scoped_image_info(row: SearchResult, scoped: dict[tuple[str, str, str], str], text_child_id: str) -> SearchResult:
    info = scoped.get((row.knowledge_base_id, row.knowledge_id, text_child_id))
    if info:
        return _with_image_info(row, info)
    if row.image_info:
        return _with_image_info(row, filter_image_info_by_content_urls(row.content, row.image_info))
    return row


def _with_image_info(row: SearchResult, info: str) -> SearchResult:
    return replace(ImageSearchResult.from_result(row), image_info=info) if info != row.image_info else row
