"""检索工具跨阶段、模型配置和知识库通道边界。"""

from unittest.mock import AsyncMock, Mock

import pytest

from shed_agent.RAG import (
    CitationSource, HybridSearchService, KnowledgeBase, KnowledgeBaseNotFoundError,
    PostgresKnowledgeBaseRepository, RankResult, RetrievalConfig, SearchKnowledgeBase, SearchResult,
)
from shed_agent.RAG.retrieval.knowledgebase_search import get_query_embedding, get_query_image_embedding
from shed_agent.RAG.retrieval.knowledgebase_search_rerank import RerankModel
from shed_agent.tools.search_papers import SearchPapersConfig, make_search_papers_tool


@pytest.fixture
def anyio_backend():
    return "asyncio"


def _service(*kbs, model_id="rank"):
    repo = Mock(get_knowledge_bases_by_ids=AsyncMock(return_value=kbs))
    recall = Mock(get_query_embedding=AsyncMock(return_value=(1.0, 0.0)))
    ranker = Mock(spec=["rerank"], rerank=AsyncMock(return_value=[
        RankResult(index=i, relevance_score=.001) for i in range(10)
    ]))
    models = Mock(get_rerank_model=AsyncMock(return_value=ranker))
    service = HybridSearchService(
        recall=recall, repo=repo, results=Mock(), rerank_models=models,
        config=RetrievalConfig(rerank_model_id=model_id, rerank_threshold=.41),
    )
    service.hybrid_search = AsyncMock(return_value=[
        SearchResult(primary_source=CitationSource(
            chunk_id=f"chunk-{i}", knowledge_base_id="kb", knowledge_id=f"paper-{i}",
            text=f"distinct evidence number {i}", chunk_index=0, chunk_type="text",
        ), score=.9 - i / 100)
        for i in range(10)
    ])
    return service, recall, ranker


@pytest.mark.anyio
@pytest.mark.parametrize("case,outcome,expected", [
    ("inherited", "all_below_threshold", 0), ("injected", "all_below_threshold", 0),
    ("zero", "ok", 1), ("failed", "model_error", 1), ("disabled", "disabled", 1),
])
async def test_tool_rerank_outcomes(case, outcome, expected):
    service, _, ranker = _service(SearchKnowledgeBase(id="kb", embedding_model_id="emb"))
    injected = None
    if case == "injected":
        injected = Mock(get_rerank_model=AsyncMock(return_value=ranker))
    if case == "failed":
        ranker.rerank.side_effect = TimeoutError()
    tool = make_search_papers_tool(
        search_service=service, rerank_models=injected,
        config=SearchPapersConfig(default_kb_ids=("kb",), rerank_top_k=1, enable_rerank=case != "disabled",
                                  rerank_threshold=0.0 if case == "zero" else None),
    )
    result = await tool.execute({"query": "evidence"})
    assert result.ok
    diag = result.meta["diagnostics"]
    assert diag["rerank_outcome"] == outcome
    if case != "disabled":
        assert diag["rerank_threshold"] == (0.0 if case == "zero" else .41)
    assert diag["hit_count"] == len(result.meta["citations"]) == expected
    if expected == 0:
        assert diag["rerank_candidate_count"] == 10
        assert "distinct evidence" not in result.data and "[c1]" not in result.data
    if injected:
        injected.get_rerank_model.assert_awaited_once_with("rank")
        service.rerank_models.get_rerank_model.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize("requested,configured,selected", [
    ("override", "tenant", "override"), ("", "tenant", "tenant"), ("", "", "default"),
])
async def test_model_id_priority_is_independent_of_threshold_and_service(requested, configured, selected):
    service, _, ranker = _service(SearchKnowledgeBase(id="kb", vector_enabled=False), model_id=configured)
    injected = Mock(
        get_rerank_model=AsyncMock(return_value=ranker), list_models=AsyncMock(return_value=[RerankModel(id="default")]),
    )
    tool = make_search_papers_tool(
        search_service=service, rerank_models=injected,
        config=SearchPapersConfig(default_kb_ids=("kb",), rerank_model_id=requested, rerank_threshold=0.0),
    )
    result = await tool.execute({"query": "evidence"})
    assert result.ok and result.meta["diagnostics"]["rerank_threshold"] == 0.0
    injected.get_rerank_model.assert_awaited_once_with(selected)
    assert injected.list_models.await_count == int(selected == "default")


@pytest.mark.anyio
async def test_direct_embedding_helpers_refuse_disabled_vector_channel():
    kb = SearchKnowledgeBase(id="kb", vector_enabled=False, embedding_model_id="stale")
    repo = Mock(get_knowledge_base_by_id=AsyncMock(return_value=kb))
    models = Mock(get_embedding_model=AsyncMock())
    with pytest.raises(ValueError, match="disabled"):
        await get_query_embedding("kb", "query", repo=repo, model_service=models)
    with pytest.raises(ValueError, match="disabled"):
        await get_query_image_embedding("kb", b"picture", repo=repo, model_service=models)
    models.get_embedding_model.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize("bilingual", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
async def test_query_embeddings_only_use_vector_targets(bilingual, mixed):
    kbs = [SearchKnowledgeBase(id="kb", vector_enabled=False, embedding_model_id="stale")]
    if mixed:
        kbs.append(SearchKnowledgeBase(id="vectors", embedding_model_id="active"))
    service, recall, _ = _service(*kbs)
    tool = make_search_papers_tool(
        search_service=service,
        config=SearchPapersConfig(default_kb_ids=tuple(kb.id for kb in kbs), enable_rerank=False),
    )
    args = {"query": "证据", "keyword_query_en": "evidence"} if bilingual else {"query": "evidence"}
    result = await tool.execute(args)
    assert result.ok and result.meta["diagnostics"]["hit_count"]
    assert result.meta["bilingual_embedding_precomputed"] is (mixed and bilingual)
    if mixed:
        recall.get_query_embedding.assert_awaited_once_with("vectors", args["query"])
    else:
        recall.get_query_embedding.assert_not_awaited()
    assert service.hybrid_search.await_args.args[1].query_text == "evidence"


@pytest.mark.anyio
async def test_save_deleted_knowledge_base_is_reported():
    db = Mock(fetchval=AsyncMock(side_effect=["kb", None]), execute=AsyncMock())
    repo = PostgresKnowledgeBaseRepository(db)
    kb = KnowledgeBase(id="kb")
    await repo.save_knowledge_base(kb)
    with pytest.raises(KnowledgeBaseNotFoundError, match="deleted"):
        await repo.save_knowledge_base(kb)
    sql = db.fetchval.await_args.args[0]
    assert "deleted_at IS NULL" in sql and "RETURNING id" in sql
