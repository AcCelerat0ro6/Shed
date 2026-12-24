import asyncio
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from shed_agent.RAG import (
    ERR_SEARCH, METADATA_KEPT_BY, AgentConfig, ChatManage, ConversationConfig, EventManager, EventType,
    ExecutionContext, ImageSearchResult, KnowledgeSearchOptions, MatchType, MatchedImage, PipelinePlugins,
    PipelineRequest, PipelineRerankOptions, PipelineState, PluginFilterTopK, QueryIntent, RerankOptions,
    RetrievalStage, RetrievalTruncation, SearchParams, SearchResult, SourceLocator, is_kept_outside_top_k,
    top_k_keeping_kept,
)
from shed_agent.RAG.chat_pipeline.merge_overlap import MergeHit, chunk_trusted
from shed_agent.RAG.chat_pipeline.qa_config import apply_agent_overrides


STAGE = EventType.FILTER_TOP_K


@pytest.mark.parametrize("selected", ["merge_result", "rerank_result", "search_result"])
def test_registered_stage_filters_highest_available_result_set(selected):
    fields = ("merge_result", "rerank_result", "search_result")
    best = SearchResult(id="high", score=.9)
    rows = [SearchResult(id="low", score=.2), best]
    unchosen = [SearchResult(id="raw", score=0), SearchResult(id="raw-high", score=1)]
    # 尚未执行的阶段保持 None。空列表是有效的过滤结果。
    state = PipelineState()
    for name in fields[fields.index(selected) + 1:]:
        setattr(state, name, unchosen.copy())
    setattr(state, selected, rows)
    chat = ChatManage(request=PipelineRequest(rerank_top_k=1), state=state)
    manager = EventManager()
    PipelinePlugins().register(manager)

    class Following(PluginFilterTopK):
        async def on_event(self, ctx, event, chat, next):
            assert getattr(chat.state, selected) == [best]
            return ERR_SEARCH

    assert PluginFilterTopK().activation_events() == (STAGE,)
    manager.register(Following())
    assert asyncio.run(manager.trigger(ExecutionContext(), STAGE, chat)) is ERR_SEARCH
    assert getattr(state, selected)[0].id == "high"
    assert state.truncation == RetrievalTruncation(stage=RetrievalStage.FILTER_TOP_K, candidates=2)
    for name in fields[fields.index(selected) + 1:]:
        assert getattr(state, name) == unchosen


@pytest.mark.parametrize("selected", ["merge_result", "rerank_result"])
def test_empty_stage_preserves_raw_candidates_without_promoting_them(selected):
    raw = [SearchResult(id="low", score=.2), SearchResult(id="high", score=.9)]
    state = PipelineState(search_result=raw.copy(), rerank_result=raw.copy())
    setattr(state, selected, [])
    chat = ChatManage(request=PipelineRequest(rerank_top_k=1), state=state)
    asyncio.run(PluginFilterTopK().on_event(ExecutionContext(), STAGE, chat, AsyncMock(return_value=None)))
    assert state.effective_results == [] and state.truncation is None
    assert state.search_result == raw
    if selected == "merge_result":
        assert state.rerank_result == raw


@pytest.mark.parametrize("top_k", [-1, 0, 10])
def test_deterministic_sort_including_full_ties_without_a_cut(top_k):
    rows = [
        SearchResult(id="z", knowledge_id="v2", score=1),
        SearchResult(id="a", knowledge_id="v1", chunk_type="text", chunk_index=2, score=1),
        SearchResult(id="b", knowledge_id="v1", chunk_type="text", chunk_index=1, score=1),
        SearchResult(id="a", knowledge_id="v1", chunk_type="text", chunk_index=1, score=1, content="first"),
        SearchResult(id="a", knowledge_id="v1", chunk_type="text", chunk_index=1, score=1, content="second"),
        SearchResult(id="s", knowledge_id="v1", chunk_type="summary", score=1),
        SearchResult(id="best", knowledge_id="v2", score=2),
    ]
    ordered = [rows[index] for index in (6, 5, 3, 4, 2, 1, 0)] + [None]
    chat = ChatManage(request=PipelineRequest(rerank_top_k=top_k), state=PipelineState(merge_result=[None, *rows]))
    asyncio.run(PluginFilterTopK().on_event(ExecutionContext(), STAGE, chat, AsyncMock(return_value=None)))
    assert chat.state.merge_result == ordered
    assert chat.state.truncation is None


@pytest.mark.parametrize("intent", [QueryIntent.GREETING, QueryIntent.KB_SEARCH])
def test_nonretrieval_and_empty_retrieval_continue(intent):
    rows = [SearchResult(id="untouched", score=0), SearchResult(id="higher", score=1)] if intent == QueryIntent.GREETING else []
    chat = ChatManage(request=PipelineRequest(rerank_top_k=1), state=PipelineState(intent=intent, search_result=rows))
    following = AsyncMock(return_value=ERR_SEARCH)
    assert asyncio.run(PluginFilterTopK().on_event(ExecutionContext(), STAGE, chat, following)) is ERR_SEARCH
    assert chat.state.search_result is rows
    assert [row.id for row in rows] == (["untouched", "higher"] if rows else [])
    following.assert_awaited_once_with()


@pytest.mark.parametrize("intent", [QueryIntent.GREETING, QueryIntent.KB_SEARCH])
def test_cancelled_context_stops_before_continuing(intent):
    cancelled = asyncio.Event()
    cancelled.set()
    chat = ChatManage(state=PipelineState(intent=intent))
    following = AsyncMock()
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(PluginFilterTopK().on_event(ExecutionContext(cancelled=cancelled), STAGE, chat, following))
    following.assert_not_awaited()


def test_unconfigured_request_sorts_without_truncating():
    rows = [SearchResult(id=str(i), score=i) for i in range(20)]
    expected = rows[::-1]
    chat = ChatManage(state=PipelineState(merge_result=rows))
    asyncio.run(PluginFilterTopK().on_event(ExecutionContext(), STAGE, chat, AsyncMock(return_value=None)))
    assert chat.request.effective_rerank_top_k == 0
    assert chat.state.merge_result == expected and chat.state.truncation is None


@pytest.mark.parametrize(("agent_top_k", "expected"), [(3, 3), (0, 5), (-1, 10)])
def test_agent_override_updates_the_resolved_knowledge_search_budget(agent_top_k, expected):
    request = PipelineRequest.from_knowledge_search_options(SearchParams(), KnowledgeSearchOptions())
    request = apply_agent_overrides(request, AgentConfig(rerank_top_k=agent_top_k), ConversationConfig())
    assert request.search.rerank is not None
    assert request.search.rerank.top_k == request.rerank_top_k == request.effective_rerank_top_k == expected
    chat = ChatManage(request=request, state=PipelineState(search_result=[SearchResult(id=str(i)) for i in range(20)]))
    asyncio.run(PluginFilterTopK().on_event(ExecutionContext(), STAGE, chat, AsyncMock(return_value=None)))
    assert chat.state.search_result is not None and len(chat.state.search_result) == expected


@pytest.mark.parametrize("with_cut", [False, True])
def test_kept_images_extend_top_k_and_first_truncation_wins(with_cut):
    image = ImageSearchResult(id="image", score=2, metadata={METADATA_KEPT_BY: "text_rerank"},
                              matched_images=(MatchedImage(chunk_id="image", knowledge_base_id="kb", url="image.png"),))
    best = SearchResult(id="best", score=.9)
    earlier = RetrievalTruncation(stage=RetrievalStage.RERANK, candidates=40) if with_cut else None
    rows = [image, best, SearchResult(id="low", score=.1)] if with_cut else [image, best]
    chat = ChatManage(request=PipelineRequest(rerank_top_k=1), state=PipelineState(rerank_result=rows, truncation=earlier))

    asyncio.run(PluginFilterTopK().on_event(ExecutionContext(), STAGE, chat, AsyncMock(return_value=None)))
    assert chat.state.rerank_result == [best, image]
    assert chat.state.truncation is earlier


def test_kept_helper_handles_sparse_input_and_requires_a_nonempty_reason():
    kept = SearchResult(id="kept", metadata={METADATA_KEPT_BY: "another_recaller"})
    ordinary = SearchResult(id="ordinary", metadata={METADATA_KEPT_BY: ""})
    assert is_kept_outside_top_k(kept)
    assert not is_kept_outside_top_k(None) and not is_kept_outside_top_k(ordinary)
    assert top_k_keeping_kept([kept, None, ordinary], 1) == [None, kept]


@pytest.mark.parametrize("resolved", [False, True])
def test_parent_slots_preserve_original_evidence_and_ordered_child_ids(resolved):
    locator = SourceLocator(type="pdf", page=1)
    best = SearchResult(id="c1", parent_chunk_id="p1", score=.9, source_locators=(locator,))
    sibling = SearchResult(id="c2", parent_chunk_id="p1", score=.8)
    parent = SearchResult(id="p1", content="parent body", score=.1, match_type=MatchType.PARENT_CHUNK,
                          sub_chunk_id=("", "c2", "p1", "extra", "c2"), citation_sources=(best,))
    distinct = SearchResult(id="table-row", parent_chunk_id="p2", score=.7)
    rows = [sibling, best, sibling, distinct, SearchResult(id="below", score=.5), None]
    if resolved:
        rows.insert(0, parent)
    chat = ChatManage(request=PipelineRequest(rerank_top_k=2, parent_slot_aggregation=True),
                      state=PipelineState(merge_result=rows))

    asyncio.run(PluginFilterTopK().on_event(ExecutionContext(), STAGE, chat, AsyncMock(return_value=None)))
    representative, other = chat.state.merge_result
    assert (representative.id, representative.content) == (("p1", "parent body") if resolved else ("c1", ""))
    assert representative.score == .9 and other is distinct
    assert representative.sub_chunk_id == (("c2", "extra", "c1") if resolved else ("c2",))
    assert representative.content_rewritten is resolved
    assert representative.citation_sources == ((best,) if resolved else None)
    assert representative.citable_sources == ((best,) if resolved else (representative,))
    assert representative.source_locators == (locator,)
    assert chat.state.truncation == RetrievalTruncation(stage=RetrievalStage.FILTER_TOP_K, candidates=3)
    assert parent.score == .1 and best.sub_chunk_id is None


def test_parent_slot_ranking_preserves_negative_group_maxima():
    rows = [SearchResult(id="a", score=-.8), SearchResult(id="b", match_type=MatchType.PARENT_CHUNK, score=-.9),
            SearchResult(id="child", parent_chunk_id="b", score=-.2)]
    chat = ChatManage(request=PipelineRequest(rerank_top_k=1, parent_slot_aggregation=True),
                      state=PipelineState(merge_result=rows))
    asyncio.run(PluginFilterTopK().on_event(ExecutionContext(), STAGE, chat, AsyncMock(return_value=None)))
    representative, = chat.state.merge_result
    assert (representative.id, representative.score, representative.sub_chunk_id) == ("b", -.2, ("child",))
    assert representative.citation_sources is None and representative.citable_sources == (representative,)


@pytest.mark.parametrize("chunk_id", ["", "best"])
def test_match_ids_preserve_raw_locators_and_allow_later_position_merge(chunk_id):
    locators = (SourceLocator(type="pdf", page=2),)
    best = SearchResult(id=chunk_id, parent_chunk_id="p", content="raw", end_at=3, score=.9, source_locators=locators)
    sibling = SearchResult(id="sibling" if not chunk_id else "", parent_chunk_id="p", score=.8)
    chat = ChatManage(request=PipelineRequest(parent_slot_aggregation=True),
                      state=PipelineState(search_result=[best, sibling]))
    asyncio.run(PluginFilterTopK().on_event(ExecutionContext(), STAGE, chat, AsyncMock(return_value=None)))
    original, = chat.state.search_result
    representative = ImageSearchResult.from_result(replace(original, score=.7))
    assert representative.sub_chunk_id == (sibling.id,)
    assert not representative.content_rewritten and representative.citation_sources is None
    assert representative.source_locators == locators and chunk_trusted(representative)
    assert MergeHit(representative).sub_chunk_ids == {}
    assert representative.citable_sources == ((representative,) if chunk_id else ())


@pytest.mark.parametrize(("options", "depth", "top_k"), [
    (KnowledgeSearchOptions(), 50, 10),
    (KnowledgeSearchOptions(match_count=4), 50, 4),
    (KnowledgeSearchOptions(match_count=70), 70, 70),
    (KnowledgeSearchOptions(match_count=70, rerank=RerankOptions(enabled=False, top_k=5)), 50, 5),
    (KnowledgeSearchOptions(rerank=RerankOptions(enabled=False, top_k=80)), 80, 80),
    (KnowledgeSearchOptions(match_count=20, rerank=PipelineRerankOptions(enabled=False, top_k=0)), 50, 20),
    (KnowledgeSearchOptions(rerank=PipelineRerankOptions(enabled=False, top_k=0)), 50, 90),
])
def test_knowledge_search_depth_is_independent_of_final_top_k(options, depth, top_k):
    request = PipelineRequest.from_knowledge_search_options(SearchParams(), options)
    rows = [SearchResult(id=str(i), score=i, parent_chunk_id="same-parent") for i in range(90)]
    chat = ChatManage(request=request, state=PipelineState(search_result=rows))
    assert not request.parent_slot_aggregation
    assert chat.recall_params().match_count == depth

    asyncio.run(PluginFilterTopK().on_event(ExecutionContext(), STAGE, chat, AsyncMock(return_value=None)))
    assert len(chat.state.search_result) == top_k
