import asyncio
import json
import sys
from dataclasses import replace
from unittest.mock import AsyncMock

import pytest

from shed_agent.RAG import (
    ERR_SEARCH, ChatManage, ChunkChildrenRepository, CitationSource, EventManager, EventType, ExecutionContext,
    ImageSearchResult, KnowledgeSearchOptions, MatchType, PipelinePlugins, PipelineRequest, PipelineRerankOptions,
    PipelineState, PluginMerge, QueryIntent, RerankOptions, RetrievalStage, RetrievalTruncation, SearchChunk,
    SearchParams, SearchResult, SourceLocator,
)
from shed_agent.RAG.chat_pipeline import expand_citation_sources
from shed_agent.RAG.chat_pipeline.merge_expand import merge_ordered_content


class ChunkByIDRepository:
    def __init__(self, *chunks):
        self.chunks = {chunk.source.chunk_id: chunk for chunk in chunks}
        self.id_reads = []

    async def list_chunks_by_ids(self, ids):
        self.id_reads.append(set(ids))
        return [self.chunks[chunk_id] for chunk_id in ids if chunk_id in self.chunks]


class ChunkRepository(ChunkByIDRepository):
    def __init__(self, *chunks):
        super().__init__(*chunks)
        self.child_reads = []

    async def list_chunks_by_parent_ids(self, ids):
        self.child_reads.append(set(ids))
        return [chunk for chunk in self.chunks.values() if chunk.source.parent_chunk_id in ids]


def chunk(chunk_id, text, index=0, *, kind="text", parent=None, start=0, revision=0, previous="", following="",
          version="v1", library="kb", raw="", enabled=True):
    return SearchChunk(
        source=CitationSource(chunk_id=chunk_id, knowledge_id=version, knowledge_base_id=library, text=text,
                              chunk_index=index, chunk_type=kind, parent_chunk_id=parent, start_at=start,
                              end_at=start + len(text), content_revision=revision, image_info=raw,
                              context_header=f"Section {chunk_id}", chunk_metadata={"key": chunk_id},
                              source_locators=(SourceLocator(type="pdf", page=index + 1, quote=text[:20]),)),
        is_enabled=enabled, previous_chunk_id=previous, next_chunk_id=following,
    )


def hit(source, *, score=0.5):
    return ImageSearchResult(primary_source=source.source, score=score)


def test_event_dispatch_uses_rerank_or_stable_top_k_fallback():
    raw = [SearchResult(id="first", content="quartz", score=.5),
           SearchResult(id="second", content="topaz", score=.5),
           SearchResult(id="best", content="a garnet specimen", score=.9),
           SearchResult(id="fact", content="muscovite", match_type=MatchType.GRAPH)]
    manager = EventManager()
    PipelinePlugins(merge=PluginMerge()).register(manager)

    class Following:
        def activation_events(self):
            return (EventType.CHUNK_MERGE,)

        async def on_event(self, ctx, event, chat, next):
            assert chat.state.merge_result
            return ERR_SEARCH

    manager.register(Following())
    chat = ChatManage(request=PipelineRequest(search=SearchParams(rerank=PipelineRerankOptions(top_k=2))),
                      state=PipelineState(search_result=raw))
    assert asyncio.run(manager.trigger(ExecutionContext(), EventType.CHUNK_MERGE, chat)) is ERR_SEARCH
    assert [row.id for row in chat.state.merge_result] == ["best", "first", "fact"]
    assert chat.state.truncation == RetrievalTruncation(stage=RetrievalStage.MERGE, candidates=4)
    assert [row.id for row in chat.state.search_result] == ["first", "second", "best", "fact"]

    chat.state = PipelineState(search_result=raw, rerank_result=[raw[1], raw[3]])
    assert asyncio.run(manager.trigger(ExecutionContext(), EventType.CHUNK_MERGE, chat)) is ERR_SEARCH
    assert [row.id for row in chat.state.merge_result] == ["second", "fact"]
    assert chat.state.truncation is None


@pytest.mark.parametrize(("options", "expected"), [
    (KnowledgeSearchOptions(match_count=20), 20),
    (KnowledgeSearchOptions(match_count=20, rerank=RerankOptions(enabled=False)), 20),
    (KnowledgeSearchOptions(match_count=20, rerank=RerankOptions(enabled=False, top_k=8)), 8),
    (KnowledgeSearchOptions(), 10),
    (KnowledgeSearchOptions(rerank=RerankOptions(enabled=False)), 10),
    (KnowledgeSearchOptions(rerank=PipelineRerankOptions(enabled=False, top_k=0)), 25),
])
def test_knowledge_search_fallback_budget_is_independent_of_rerank_enabled(options, expected):
    request = PipelineRequest.from_knowledge_search_options(SearchParams(), options)
    rows = [SearchResult(id=str(i), score=i) for i in range(25)]
    chat = ChatManage(request=request, state=PipelineState(search_result=rows))
    assert PluginMerge().select_input_results(chat) == rows[::-1][:expected]
    assert chat.state.truncation == (RetrievalTruncation(stage=RetrievalStage.MERGE, candidates=25)
                                     if expected < 25 else None)


def test_empty_completed_stage_never_falls_back_to_recall():
    state = PipelineState(search_result=[SearchResult(id="raw")], rerank_result=[])
    chat = ChatManage(state=state)
    assert PluginMerge().select_input_results(chat) == []
    assert state.effective_results == []
    state.rerank_result = [SearchResult(id="ranked")]
    state.merge_result = []
    assert state.effective_results == []


@pytest.mark.parametrize("intent", [QueryIntent.GREETING, QueryIntent.KB_SEARCH])
def test_skip_and_empty_pass_through_without_storing_merge_result(intent):
    chat = ChatManage(state=PipelineState(intent=intent))
    repo = AsyncMock(ChunkRepository)
    following = AsyncMock(return_value=ERR_SEARCH)
    result = asyncio.run(PluginMerge(chunk_repo=repo).on_event(ExecutionContext(), EventType.CHUNK_MERGE, chat, following))
    assert result is ERR_SEARCH and chat.state.merge_result is None
    following.assert_awaited_once_with()
    repo.list_chunks_by_ids.assert_not_awaited()


def test_position_merge_keeps_exact_wide_overlap_and_original_source_coordinates():
    repeated = "| cell | cell |\n" * 34
    first = chunk("c1", "α" * 400 + repeated, 1)
    second = chunk("c2", repeated + "β" * 120, 2, start=400)
    third = chunk("c3", "β" * 120 + "γ" * 410, 3, start=400 + len(repeated))
    repo = ChunkRepository(first, second, third)
    plugin = PluginMerge(chunk_repo=repo)
    [merged] = asyncio.run(plugin.merge([hit(third), hit(second, score=.9), hit(first)]))
    assert merged.id == "c1" and merged.score == .9
    assert merged.content == "α" * 400 + repeated + "β" * 120 + "γ" * 410
    assert merged.end_at == third.source.end_at and merged.content_rewritten
    assert merged.sub_chunk_id == ("c2", "c3")
    assert merged.source_locators == tuple(loc for child in (first, second, third) for loc in child.source.source_locators)
    sources = expand_citation_sources([merged])
    assert [row.primary_source for row in sources] == [first.source, second.source, third.source]
    assert asyncio.run(plugin.merge([merged])) == [merged]


def test_merge_without_repository_keeps_combined_locators_and_remains_citable():
    a = chunk("a", "Alpha experiment. ", 1)
    b = chunk("b", "Beta replication.", 2, start=a.source.end_at)
    [merged] = asyncio.run(PluginMerge().merge([hit(a), hit(b)]))
    assert merged.content == a.source.text + b.source.text
    assert merged.source_locators == a.source.source_locators + b.source.source_locators
    assert not merged.content_rewritten
    assert merged.sub_chunk_id is None
    assert expand_citation_sources([merged]) == [merged]


@pytest.mark.parametrize("lookup", ["no_repository", "failed"])
def test_regrouping_verified_results_preserves_both_citations_without_lookup(lookup):
    a = hit(chunk("a", "Alpha experiment.", 1))
    b = hit(chunk("b", "Beta replication.", 2))
    first = a.with_context(a.content, sub_chunk_id=(a.id,), citation_sources=(a,))
    second = b.with_context(b.content, sub_chunk_id=(b.id,), citation_sources=(b,))
    repo = None
    if lookup == "failed":
        repo = AsyncMock(ChunkByIDRepository)
        repo.list_chunks_by_ids.side_effect = RuntimeError("lookup unavailable")

    [merged] = asyncio.run(PluginMerge(chunk_repo=repo).merge([first, second]))

    assert merged.content == a.content + "\n\n" + b.content
    assert merged.sub_chunk_id == (a.id, b.id)
    assert merged.source_locators == a.source_locators + b.source_locators
    assert merged.citation_sources == (a, b)
    assert expand_citation_sources([merged]) == [a, b]


@pytest.mark.parametrize("lookup", ["no_repository", "failed", "missing_new", "verified_new"])
def test_regrouping_with_a_new_hit_requires_all_direct_citations(lookup):
    a = chunk("a", "Alpha experiment.", 1)
    b = chunk("b", "Beta replication.", 2)
    first = hit(a).with_context(a.source.text, sub_chunk_id=(a.source.chunk_id,), citation_sources=(hit(a),))
    repo = None
    if lookup == "failed":
        repo = AsyncMock(ChunkByIDRepository)
        repo.list_chunks_by_ids.side_effect = RuntimeError("lookup unavailable")
    elif lookup == "missing_new":
        repo = ChunkByIDRepository(a)
    elif lookup == "verified_new":
        repo = ChunkByIDRepository(b)

    [merged] = asyncio.run(PluginMerge(chunk_repo=repo).merge([first, hit(b)]))

    assert merged.content == a.source.text + "\n\n" + b.source.text
    assert merged.content_rewritten and merged.sub_chunk_id == ("a", "b")
    assert merged.source_locators == a.source.source_locators + b.source.source_locators
    if lookup == "verified_new":
        assert [source.primary_source for source in expand_citation_sources([merged])] == [a.source, b.source]
    else:
        assert merged.citation_sources is None
        assert expand_citation_sources([merged]) == []


def test_short_context_uses_current_body_prefers_previous_then_regroups():
    earlier = chunk("earlier", "earlier evidence " * 21, 1, previous="cycle", following="prev")
    prev = chunk("prev", "local introduction " * 3, 2, previous="earlier", following="base")
    base = chunk("base", "current chunk text " * 4, 3, start=600, previous="prev", following="next", revision=2)
    following = chunk("next", "following conclusion " * 4, 4, start=800, previous="base", following="not-needed")
    repo = ChunkRepository(base, prev, following, earlier)
    stale_hit = replace(hit(base, score=.7), content="stale index text", content_revision=0)
    [merged] = asyncio.run(PluginMerge(chunk_repo=repo).merge([stale_hit]))
    assert merged.content == "\n\n".join(child.source.text for child in (earlier, prev, base, following))
    assert merged.sub_chunk_id == ("earlier", "prev", "next")
    assert [row.id for row in merged.citation_sources] == ["earlier", "prev", "base", "next"]
    assert merged.citation_sources[2].content_revision == 2
    assert repo.id_reads[:3] == [{"base"}, {"prev", "next"}, {"earlier"}]
    assert not any("not-needed" in ids for ids in repo.id_reads)

    partial = chunk("partial", "nearby result with its own body " * 12, 5, start=1000, previous="next")
    base = replace(base, next_chunk_id="partial")
    repo = ChunkRepository(base, prev, partial)
    [merged] = asyncio.run(PluginMerge(chunk_repo=repo).merge([hit(base), hit(partial, score=.9)]))
    assert merged.id == "base" and merged.score == .9
    assert set(merged.sub_chunk_id) == {"prev", "partial"}
    assert [row.id for row in merged.citation_sources] == ["prev", "base", "partial"]

    assert merge_ordered_content("左" * 500, "命" * 100, "右" * 500, 850) == (
        "左" * 375 + "\n\n" + "命" * 100 + "\n\n" + "右" * 375
    )


def test_image_parent_scoping_preserves_vector_identity_and_authoritative_citations():
    matched_url = "resource://" + "a" * 22
    sibling_url = "resource://" + "b" * 22
    matched_text = "Methods detail the calibration steps used in the trial."
    sibling_text = "The evaluation reports a separate control measurement."
    child_body = matched_text + f"\n\n![matched]({matched_url})"
    sibling_body = sibling_text + f"\n\n![other]({sibling_url})"
    recognized = "Readout bounds confirmed by the original diagram."
    caption = json.dumps([{"url": matched_url, "caption": recognized}])
    ocr = json.dumps([{"url": matched_url, "ocr_text": "instrument readout"}])
    parent = chunk("parent", child_body + "\n\n" + sibling_body, kind="parent_text")
    text = chunk("text", child_body, 2, parent="parent", revision=3)
    sibling = chunk("sibling", sibling_body, 5, parent="parent")
    image = chunk("vector", recognized, 99, kind="image_vector", parent="text", raw=caption)
    image_caption = chunk("caption", recognized, 3, kind="image_caption", parent="text", raw=caption)
    image_ocr = chunk("ocr", "instrument readout", 3, kind="image_ocr", parent="text", raw=ocr)
    disabled = chunk("disabled", recognized, 8, kind="image_caption", parent="text", raw=caption, enabled=False)
    repo = ChunkRepository(parent, text, sibling, image, image_caption, image_ocr, disabled)
    plugin = PluginMerge(chunk_repo=repo)
    [merged] = asyncio.run(plugin.merge([hit(image)]))

    assert merged.chunk_index == 2 and merged.parent_chunk_id == "text"
    assert merged.content.count(recognized) == 1
    assert sibling_text in merged.content and sibling_url not in merged.content
    assert merged.matched_images[0].chunk_id == "vector" and merged.matched_images[0].url == matched_url
    info, = json.loads(merged.image_info)
    assert (info["url"], info["caption"], info["ocr_text"]) == (matched_url, "", "instrument readout")
    assert merged.evidence_handles == (sibling_url,)
    assert [row.id for row in merged.citation_sources] == ["text", "caption", "ocr", "sibling", "vector"]
    assert next(row for row in merged.citation_sources if row.id == "sibling").content == sibling_body
    assert repo.id_reads[:2] == [{"text"}, {"parent"}]
    assert asyncio.run(plugin.merge([merged])) == [merged]
    del repo.chunks["sibling"]
    assert asyncio.run(plugin.merge([merged])) == [merged]
    repo.chunks.clear()
    assert asyncio.run(plugin.merge([merged])) == [merged]


@pytest.mark.parametrize("children_supported", [True, False])
def test_text_parent_sibling_citations_use_general_child_lookup(children_supported, caplog):
    a_text = "Alpha series records the first measurement. " * 5
    b_text = "Beta series describes a different outcome. " * 5
    parent = chunk("parent", a_text + "\n\n" + b_text, kind="parent_text")
    a = chunk("a", a_text, 1, parent="parent")
    b = chunk("b", b_text, 2, parent="parent")
    repo_type = ChunkRepository if children_supported else ChunkByIDRepository
    repo = repo_type(parent, a, b)
    assert isinstance(repo, ChunkChildrenRepository) == children_supported
    [merged] = asyncio.run(PluginMerge(chunk_repo=repo).merge([hit(a)]))
    assert b_text.strip() in merged.content
    assert [row.id for row in expand_citation_sources([merged])] == (["a", "b"] if children_supported else ["a"])
    assert ("citation_sibling_lookup_unavailable" in caplog.text) != children_supported


def test_partial_overlap_keeps_distinct_facts_and_transfers_image_identity():
    boilerplate = " ".join(f"word{i}" for i in range(45))
    text = SearchResult(id="text", score=.9, content=boilerplate + " calibrated")
    image = ImageSearchResult(id="image", score=.7, chunk_type="image_vector", knowledge_id="v2",
                              content="calibrated " + boilerplate, image_info='[{"url":"figure.png"}]')
    different = SearchResult(id="distinct", score=.8, knowledge_id="v3", content=boilerplate + " uncalibrated")
    result = asyncio.run(PluginMerge().merge([text, different, image]))
    assert [row.id for row in result] == ["text", "distinct"]
    assert result[0].matched_images[0].chunk_id == "image"


def test_discarded_left_overlap_cannot_absorb_image_evidence():
    left = SearchResult(id="h0", content="alpha beta", score=.8)
    longer = SearchResult(id="h1", content="alpha beta gamma", score=.8)
    image = ImageSearchResult(id="h2", content="alpha", chunk_type="image_vector", score=.5,
                              image_info='[{"url":"figure.png"}]')
    [winner] = asyncio.run(PluginMerge().merge([left, longer, image]))
    assert winner.id == "h1"
    assert [match.chunk_id for match in winner.matched_images] == ["h2"]


def test_chinese_token_overlap_compares_words_across_different_orderings():
    pytest.importorskip("jieba")
    before = SearchResult(id="first", content="文献检索 模型重排 来源核验", score=.9)
    after = SearchResult(id="second", content="来源核验 文献检索 模型重排", score=.3)
    assert asyncio.run(PluginMerge().merge([after, before])) == [before]


def test_merge_with_no_optional_segmenter_handles_chinese_pairs(monkeypatch):
    monkeypatch.setitem(sys.modules, "jieba", None)
    before = SearchResult(id="first", content="检索与父块回查", score=.9)
    after = SearchResult(id="second", content="引用和邻块扩展", score=.3)
    assert asyncio.run(PluginMerge().merge([after, before])) == [before, after]


def test_neighbor_expansion_stops_at_cycles_and_library_boundaries():
    base = chunk("base", "base supported evidence", previous="prev", following="foreign")
    prev = chunk("prev", "nearby original evidence", previous="base")
    foreign = chunk("foreign", "belongs to a different library", library="another-kb")
    [merged] = asyncio.run(PluginMerge(chunk_repo=ChunkRepository(base, prev, foreign)).merge([hit(base)]))
    assert merged.content == prev.source.text + "\n\n" + base.source.text
    assert merged.sub_chunk_id == ("prev",)
    assert {source.id for source in merged.citation_sources} == {"base", "prev"}


def test_disabled_neighbor_does_not_suppress_the_enabled_citation():
    base = chunk("base", "Primary experiment reports the measured value.", 1, previous="prev")
    prev = chunk("prev", "Earlier discussion supplies background context.", 0, enabled=False)
    [merged] = asyncio.run(PluginMerge(chunk_repo=ChunkRepository(base, prev)).merge([hit(base)]))

    assert prev.source.text in merged.content
    assert merged.sub_chunk_id == ("prev",)
    assert [source.id for source in expand_citation_sources([merged])] == ["base"]
    assert asyncio.run(PluginMerge().merge([merged])) == [merged]

    new = chunk("new", "An independent replication reports improved precision.", 2)
    [regrouped] = asyncio.run(PluginMerge(chunk_repo=ChunkRepository(new)).merge([merged, hit(new)]))
    assert [source.id for source in expand_citation_sources([regrouped])] == ["base", "new"]


@pytest.mark.parametrize(("kind", "text", "enabled"), [
    ("image_vector", "Storage marks this image result disabled.", False),
    ("image_ocr", "", True),
])
def test_uncitable_image_hit_keeps_enabled_parent_and_sibling_citations(kind, text, enabled):
    parent = chunk("text", "The report describes the test procedure in detail.", 1, parent="parent")
    sibling = chunk("sibling", "The appendix records the calibration settings.", 2, parent="parent")
    ancestor = chunk("parent", parent.source.text + "\n\n" + sibling.source.text, kind="parent_text")
    image = chunk("image", text, 3, kind=kind, parent="text", enabled=enabled)
    repo = ChunkRepository(parent, sibling, ancestor, image)

    [merged] = asyncio.run(PluginMerge(chunk_repo=repo).merge([hit(image)]))

    assert merged.sub_chunk_id == ("image",)
    assert [source.id for source in expand_citation_sources([merged])] == ["text", "sibling"]


def test_failed_source_lookup_does_not_cite_rewritten_context():
    a = chunk("a", "alpha text " * 40, 1, revision=1)
    b = chunk("b", "beta text " * 40, 2, revision=1)
    repo = AsyncMock(ChunkRepository)
    repo.list_chunks_by_ids.side_effect = RuntimeError("lookup unavailable")
    [merged] = asyncio.run(PluginMerge(chunk_repo=repo).merge([hit(a), hit(b)]))
    assert merged.content_rewritten and merged.sub_chunk_id == ("b",)
    assert merged.source_locators == a.source.source_locators + b.source.source_locators
    assert merged.citation_sources is None and expand_citation_sources([merged]) == []


def test_parent_rewrites_keep_locators_through_grouping_when_citation_reads_are_empty():
    a = chunk("a", "first body " * 34, 1, parent="p1")
    b = chunk("b", "second body " * 34, 2, parent="p2")
    p1 = chunk("p1", "parent A context " + a.source.text, kind="parent_text")
    p2 = chunk("p2", "parent B context " + b.source.text, kind="parent_text")
    repo = ChunkRepository(p1, p2)
    [merged] = asyncio.run(PluginMerge(chunk_repo=repo).merge([hit(a), hit(b)]))
    assert "parent A context" in merged.content and "parent B context" in merged.content
    assert merged.content_rewritten and merged.citation_sources is None
    assert merged.source_locators == a.source.source_locators + b.source.source_locators


def test_merge_event_checks_cancellation_before_next_repository_read():
    async def run():
        cancelled = asyncio.Event()

        class CancellingRepository(ChunkRepository):
            async def list_chunks_by_ids(self, ids):
                results = await super().list_chunks_by_ids(ids)
                cancelled.set()
                return results

        image = chunk("image", "recognized text", kind="image_ocr", parent="text")
        parent = chunk("text", "image section", parent="parent")
        repo = CancellingRepository(image, parent)
        chat = ChatManage(state=PipelineState(rerank_result=[hit(image)]))
        following = AsyncMock(return_value=None)
        with pytest.raises(asyncio.CancelledError):
            await PluginMerge(chunk_repo=repo).on_event(ExecutionContext(cancelled=cancelled), EventType.CHUNK_MERGE,
                                                        chat, following)
        assert repo.id_reads == [{"text"}]
        assert not repo.child_reads and chat.state.merge_result is None
        following.assert_not_awaited()

    asyncio.run(run())
