"""文献检索流水线的最终证据预算与 Top-K 筛选阶段（``FILTER_TOP_K``）。

在召回、重排与上下文合并全部完成后，本阶段统一控制送入大模型上下文的证据条数上限，
核心保障包括：
- 父块槽位折叠（``parent_slot_aggregation``）：开启时将归属于同一父分块的多条子块合并为
  单个 Top-K 名额（取组内最高分，优先选用已解析父块，否则选用最高分子块），防止单篇长章节
  的密集子块独占全部预算；
- 确定性全序排列：同分条目按 ``(knowledge_id, chunk_type, chunk_index, id)`` 稳定排序；
- 保底图表保护：调用 ``top_k_keeping_kept`` 截断时保留所有带 ``kept_by`` 标记的纯图证据，
  并在发生缩减时通过 ``chat.record_retrieval_cut`` 记录截断统计。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass, field, replace

from ..retrieval.image_evidence import top_k_keeping_kept
from ..retrieval.retriever import MatchType
from ..retrieval.search import SearchResult, SearchResultList
from ..type.chatmanage import ChatManage, EventType, RetrievalStage
from ..type.qa import ExecutionContext
from .events import Next, PluginError, StagePlugin

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 核心最终 Top-K 筛选阶段插件
# ---------------------------------------------------------------------------


class PluginFilterTopK(StagePlugin):
    """检索与 QA 流水线的 ``FILTER_TOP_K`` 阶段插件。"""

    events = (EventType.FILTER_TOP_K,)

    async def on_event(self, ctx: ExecutionContext, event: EventType, chat: ChatManage, next: Next) -> PluginError | None:
        """按优先级对当前生效的结果列表（``merge_result`` > ``rerank_result`` > ``search_result``）执行最终 Top-K 截断。"""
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

        if state.merge_result is not None:
            state.merge_result = filter_top_k(state.merge_result)
        elif state.rerank_result is not None:
            state.rerank_result = filter_top_k(state.rerank_result)
        elif state.search_result:
            state.search_result = filter_top_k(state.search_result)
        else:
            logger.warning("FilterTopK skip reason=no_results")

        logger.info("FilterTopK output merge_cnt=%d rerank_cnt=%d search_cnt=%d", len(state.merge_result or ()),
                    len(state.rerank_result or ()), len(state.search_result or ()))
        return await next()


# ---------------------------------------------------------------------------
# 内部父块槽位折叠与确定性排序辅助实现
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class _ParentGroup:
    """记录单个父块槽位聚合过程中的最高分、父块代表、最优子块代表及命中子块 ID 列表。"""

    score: float
    parent: SearchResult | None = None
    best: SearchResult | None = None
    child_ids: list[str] = field(default_factory=list)


def _collapse_parent_slots(results: Sequence[SearchResult | None]) -> list[SearchResult]:
    """将共享同一 ``parent_chunk_id`` 的结果折叠为单个槽位，优先选用父块否则选用得分最高子块。"""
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


def _sort_search_results_deterministically(results: SearchResultList) -> None:
    """原地按得分降序排列结果列表（``None`` 占位排末尾），并以稳定字典序打破同分平局。"""
    def sort_key(result: SearchResult | None) -> tuple[bool, float, str, str, int, str]:
        if result is None:
            return True, 0.0, "", "", 0, ""
        return False, -result.score, result.knowledge_id, result.chunk_type, result.chunk_index, result.id

    results.sort(key=sort_key)
