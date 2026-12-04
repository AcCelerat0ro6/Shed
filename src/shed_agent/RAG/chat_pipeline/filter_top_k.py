"""WeKnora's final top-k stage for retrieval evidence."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from ..image_evidence import top_k_keeping_kept
from ..retriever import MatchType
from ..search import SearchResult, SearchResultList
from ..type.chatmanage import ChatManage, EventType, RetrievalStage
from ..type.qa import ExecutionContext
from .events import Next, PluginError, StagePlugin

logger = logging.getLogger(__name__)


class PluginFilterTopK(StagePlugin):
    events = (EventType.FILTER_TOP_K,)

    async def on_event(self, ctx: ExecutionContext, event: EventType, chat: ChatManage, next: Next) -> PluginError | None:
        ctx.check_cancelled()
        if not chat.needs_retrieval():
            return await next()
        request, state = chat.request, chat.state
        top_k = request.effective_rerank_top_k
        logger.info("FilterTopK input session_id=%s top_k=%d merge_cnt=%d rerank_cnt=%d search_cnt=%d",
                    request.session_id, top_k, len(state.merge_result or ()), len(state.rerank_result or ()),
                    len(state.search_result or ()))

        def filter_top_k(results: SearchResultList) -> SearchResultList:
            if request.parent_slot_aggregation:
                before = len(results)
                results = _collapse_parent_slots(results)
                if len(results) != before:
                    logger.info("FilterTopK parent_slot_aggregation before=%d after=%d", before, len(results))

            _sort_search_results_deterministically(results)
            if 0 < top_k < len(results):
                filtered = top_k_keeping_kept(results, top_k)
                logger.info("FilterTopK filter before=%d after=%d", len(results), len(filtered))
                if len(filtered) < len(results):
                    chat.record_retrieval_cut(RetrievalStage.FILTER_TOP_K, len(results))
                results = filtered
            return results

        if state.merge_result:
            state.merge_result = filter_top_k(state.merge_result)
        elif state.rerank_result:
            state.rerank_result = filter_top_k(state.rerank_result)
        elif state.search_result:
            state.search_result = filter_top_k(state.search_result)
        else:
            logger.warning("FilterTopK skip reason=no_results")

        logger.info("FilterTopK output merge_cnt=%d rerank_cnt=%d search_cnt=%d", len(state.merge_result or ()),
                    len(state.rerank_result or ()), len(state.search_result or ()))
        return await next()


def _sort_search_results_deterministically(results: SearchResultList) -> None:
    def sort_key(result: SearchResult | None) -> tuple[bool, float, str, str, int, str]:
        if result is None:
            return True, 0.0, "", "", 0, ""
        return False, -result.score, result.knowledge_id, result.chunk_type, result.chunk_index, result.id

    results.sort(key=sort_key)


@dataclass(slots=True)
class _ParentGroup:
    score: float
    parent: SearchResult | None = None
    best: SearchResult | None = None
    child_ids: list[str] = field(default_factory=list)


def _collapse_parent_slots(results: Sequence[SearchResult | None]) -> list[SearchResult]:
    """Use the resolved parent or the highest-scoring child for each parent slot."""
    groups: dict[str, _ParentGroup] = {}
    for result in results:
        if result is None:
            continue
        parent_id = result.parent_chunk_id or result.id
        group = groups.get(parent_id)
        if group is None:
            group = groups[parent_id] = _ParentGroup(score=result.score)
        elif result.score > group.score:
            group.score = result.score
        if result.match_type == MatchType.PARENT_CHUNK:
            if group.parent is None:
                group.parent = result
            group.child_ids.extend(child_id for child_id in result.sub_chunk_id or () if child_id and child_id != result.id)
            continue

        group.child_ids.append(result.id)
        if group.best is None or result.score > group.best.score:
            group.best = result

    collapsed = []
    for group in groups.values():
        chosen = group.parent or group.best
        if chosen is None:
            continue
        child_ids = tuple(dict.fromkeys(child_id for child_id in group.child_ids if child_id != chosen.id))
        if child_ids:
            chosen = replace(chosen, score=group.score, sub_chunk_id=child_ids,
                             sub_chunk_ids_are_matches=not chosen.content_rewritten)
        elif chosen.score != group.score:
            chosen = replace(chosen, score=group.score)
        collapsed.append(chosen)
    return collapsed
