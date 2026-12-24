"""`search_papers` 工具、引文侧信道（CitationRegistry）与阅读器作用域（PaperScopeHook）测试。"""

from __future__ import annotations

import asyncio
import base64
import io
import json
import struct
import zlib
from collections.abc import Sequence
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from shed_core.context import ContextManager, budget_tool_results
from shed_core.events import AgentEnd, MessageEnd, MessageUpdate
from shed_core.hooks import HookRegistry, ToolCallHook, ToolResultHook, UserInputHook
from shed_core.loop import CancellationToken, run_agent_loop
from shed_core.registry import ToolRegistry
from shed_core.session import Session
from shed_core.tools import ToolResult
from shed_core.tools.core import DEFAULT_TOOL_MAX_BYTES, DEFAULT_TOOL_MAX_LINES
from shed_llm import Config, Message, StreamChunk, ToolCall
from shed_llm.providers.openai import OpenAIProvider

from shed_agent import (
    CitationEntry,
    CitationRegistry,
    PaperReferenceParser,
    PaperScopeHook,
    PermissionGate,
    ReaderContext,
    SEARCH_PAPERS_TOOL_DESCRIPTION,
    SearchPapersConfig,
    SearchPapersRuntime,
    ShedAgent,
    make_search_papers_tool,
)
from shed_agent.rpc_server import RpcServer
from shed_agent.tools.search_papers import _EvidenceText, _ExtractedContextImage
from shed_agent.RAG.chat_pipeline import PluginMerge, PluginWebFetch, convert_web_search_results
from shed_agent.RAG.chat_pipeline.web_search import WebSearchResult
from shed_agent.RAG.retrieval.imageprep import PreparedImage
from shed_agent.RAG.type.rerank import RerankDiagnostics, RerankOutcome
from shed_agent.RAG import (
    CitationSource,
    ImageSearchResult,
    MatchType,
    MatchedImage,
    RankResult,
    SearchChunk,
    SearchKnowledge,
    SearchKnowledgeBase,
    SearchParams,
    SearchResult,
    SourceLocator,
)


def _make_tiny_png(width: int = 1, height: int = 1) -> bytes:
    """构造可通过 `prepare_image` 校验的合法 1x1 PNG 字节流。"""

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack("!I", len(data)) + tag + data + struct.pack("!I", crc)

    ihdr = struct.pack("!IIBBBBB", width, height, 8, 2, 0, 0, 0)
    raw = b"\x00" + b"\xff\x00\x00" * width
    idat = zlib.compress(raw * height)
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


class _FakeSearchService:
    """实现 TargetSearchService 与 ChunkImageReader 的最小内存检索桩，记录传入参数。"""

    def __init__(
        self,
        hits: list[SearchResult],
        *,
        kbs: Sequence[SearchKnowledgeBase] = (),
        image_bytes: bytes | None = None,
    ) -> None:
        self._hits = list(hits)
        self._kbs = list(kbs) or [SearchKnowledgeBase(id="kb_papers", embedding_model_id="embed-m3")]
        self._image_bytes = image_bytes or _make_tiny_png()
        self.embedded_queries: list[tuple[str, str]] = []
        self.hybrid_calls: list[tuple[str, SearchParams]] = []

    async def get_knowledge_bases_by_ids(self, kb_ids: Sequence[str]) -> Sequence[SearchKnowledgeBase]:
        wanted = set(kb_ids)
        return [kb for kb in self._kbs if kb.id in wanted]

    async def get_query_embedding(self, kb_id: str, query_text: str) -> Sequence[float]:
        self.embedded_queries.append((kb_id, query_text))
        return (0.25, 0.5, 0.75)

    async def hybrid_search(self, kb_id: str, params: SearchParams) -> list[SearchResult]:
        self.hybrid_calls.append((kb_id, params))
        out = []
        for hit in self._hits:
            if params.knowledge_ids and hit.knowledge_id not in set(params.knowledge_ids):
                continue
            out.append(hit)
        return out

    async def read_chunk_image(self, result: SearchResult) -> bytes:
        return self._image_bytes


class _FakeChunkRepo:
    """实现 SearchChunkRepository 与 ChunkChildrenRepository，用于验证真实 PluginMerge 回查。"""

    def __init__(self, chunks: Sequence[SearchChunk]) -> None:
        self._by_id = {c.source.chunk_id: c for c in chunks}

    async def list_chunks_by_ids(self, chunk_ids: Sequence[str]) -> Sequence[SearchChunk]:
        return [self._by_id[cid] for cid in chunk_ids if cid in self._by_id]

    async def list_chunks_by_parent_ids(self, parent_ids: Sequence[str]) -> Sequence[SearchChunk]:
        wanted = set(parent_ids)
        return [c for c in self._by_id.values() if c.source.parent_chunk_id in wanted]


class _FakeKnowledgeRepo:
    """支持 get_knowledge_by_ids 与 list_knowledge_by_knowledge_base_id 的内存文献仓储。"""

    def __init__(self, docs: Sequence[SearchKnowledge]) -> None:
        self._docs = list(docs)

    async def get_knowledge_by_ids(self, knowledge_ids: Sequence[str]) -> Sequence[SearchKnowledge]:
        wanted = set(knowledge_ids)
        return [d for d in self._docs if d.id in wanted]

    async def list_knowledge_by_knowledge_base_id(self, kb_id: str) -> Sequence[SearchKnowledge]:
        return [d for d in self._docs if d.knowledge_base_id == kb_id]


class _FakeRerankModel:
    def __init__(self, scores: list[float]) -> None:
        self._scores = scores
        self.queries: list[str] = []

    async def rerank(self, query: str, documents: Sequence[str]) -> list[RankResult]:
        self.queries.append(query)
        return [RankResult(index=i, relevance_score=self._scores[i]) for i in range(min(len(documents), len(self._scores)))]


class _FakeRerankModelService:
    def __init__(self, model: _FakeRerankModel) -> None:
        self._model = model

    async def get_rerank_model(self, model_id: str) -> _FakeRerankModel:
        return self._model


def test_search_papers_schema_and_readonly_permission():
    """验证 OpenAI JSON Schema 完整暴露双语与过滤参数，且 PermissionGate 自动免批。"""
    service = _FakeSearchService([])
    tool = make_search_papers_tool(search_service=service, config=SearchPapersConfig(default_kb_ids=("kb_papers",)))

    assert tool.name == "search_papers"
    assert tool.is_parallel_safe is True
    assert tool.description == SEARCH_PAPERS_TOOL_DESCRIPTION

    schema = tool.to_openai_schema()
    fn = schema["function"]
    props = fn["parameters"]["properties"]
    assert {"query", "keyword_query_en", "paper_ids", "tags", "year_range", "use_web"} <= set(props)
    assert fn["parameters"]["additionalProperties"] is False
    assert "original language" in props["query"]["description"]
    assert "BM25" in props["keyword_query_en"]["description"]

    # 权限门禁在 review 与 readonly 模式下均应视 search_papers 为只读免批工具（直接放行且不触发人工确认）
    async def _check_gate() -> None:
        def _must_not_ask(_req: Any) -> bool:
            raise AssertionError("search_papers should not trigger confirmation prompt")

        for mode in ("review", "readonly"):
            gate = PermissionGate(mode=mode, confirm_callback=_must_not_ask)
            decision = await gate(ToolCallHook(tool_call_id="tc-perm", tool_name="search_papers", args={"query": "RAG"}))
            assert decision is None or decision.block is False

    asyncio.run(_check_gate())


def test_search_papers_rejects_invalid_bilingual_contract_as_soft_error():
    """中文检索缺失英文关键词或丢失专有技术标识时，应返回可读软错误且不触发底层查询。"""

    async def _run() -> None:
        service = _FakeSearchService([])
        tool = make_search_papers_tool(search_service=service, config=SearchPapersConfig(default_kb_ids=("kb_papers",)))

        res_missing_en = await tool.execute({"query": "Self-RAG 70B 的反思令牌有什么作用？"})
        assert res_missing_en.ok is False
        assert "query contract" in (res_missing_en.error or "")
        assert service.hybrid_calls == []

        res_dropped_id = await tool.execute(
            {
                "query": "Self-RAG 70B 相比 bge-m3 的提升",
                "keyword_query_en": "Retrieval improvement over baseline",
            }
        )
        assert res_dropped_id.ok is False
        assert "missing identifiers" in (res_dropped_id.error or "")
        assert service.hybrid_calls == []

    asyncio.run(_run())


def test_search_papers_zero_mod_bilingual_embedding_and_full_5_stage_pipeline():
    """验证零改动双语混合检索（中文预算向量 + 英文 BM25）、PG 父子合并、Rerank 降级提示与引文脱敏。"""

    async def _run() -> None:
        child_1 = SearchChunk(
            source=CitationSource(
                chunk_id="chunk-sr-1",
                knowledge_id="paper-self-rag",
                knowledge_base_id="kb_papers",
                text=(
                    "Reflection tokens guide adaptive retrieval and improve citation precision on PopQA and "
                    "long-form biography generation benchmarks by critiquing each retrieved passage."
                ),
                chunk_index=1,
                chunk_type="text",
                parent_chunk_id="parent-sr-1",
                source_url="https://arxiv.org/abs/2310.11511",
                context_header="Section 3.2 Reflection Tokens",
                source_locators=(
                    SourceLocator(type="pdf", page=4, bbox=(0.1, 0.2, 0.9, 0.4), title="3.2 Reflection Tokens"),
                ),
            ),
            next_chunk_id="chunk-sr-2",
        )
        child_2 = SearchChunk(
            source=CitationSource(
                chunk_id="chunk-sr-2",
                knowledge_id="paper-self-rag",
                knowledge_base_id="kb_papers",
                text=(
                    "On PubHealth and ARC-Challenge, Self-RAG achieves 72.4% accuracy with a 7B Llama2 backbone, "
                    "outperforming standard retrieval-augmented baselines by a substantial margin across evaluations."
                ),
                chunk_index=2,
                chunk_type="text",
                parent_chunk_id="parent-sr-1",
                source_url="https://arxiv.org/abs/2310.11511",
                context_header="Section 4.1 Main Results",
                source_locators=(SourceLocator(type="pdf", page=6, bbox=(0.1, 0.5, 0.9, 0.7), title="4.1 Main Results"),),
            ),
            previous_chunk_id="chunk-sr-1",
        )
        parent = SearchChunk(
            source=CitationSource(
                chunk_id="parent-sr-1",
                knowledge_id="paper-self-rag",
                knowledge_base_id="kb_papers",
                text=f"{child_1.source.text}\n\n{child_2.source.text}",
                chunk_index=1,
                chunk_type="parent_text",
            )
        )

        hit = SearchResult(
            primary_source=child_1.source,
            knowledge_title="Self-RAG",
            knowledge_source="arxiv",
            score=0.72,
            match_type=MatchType.EMBEDDING,
        )
        service = _FakeSearchService([hit])
        chunk_repo = _FakeChunkRepo([child_1, child_2, parent])
        # 故意设置略低于阈值的分数，验证 Rerank 降级（FALLBACK_TOP1 / THRESHOLD_DEGRADED）信号传递
        rerank_model = _FakeRerankModel(scores=[0.22])
        rerank_service = _FakeRerankModelService(rerank_model)

        progress_stages: list[str] = []
        tool = make_search_papers_tool(
            search_service=service,
            chunk_repo=chunk_repo,
            rerank_models=rerank_service,
            config=SearchPapersConfig(
                default_kb_ids=("kb_papers",),
                rerank_model_id="bge-reranker-v2-m3",
                rerank_threshold=0.5,
                rerank_top_k=5,
            ),
        )

        res = await tool.execute(
            {
                "query": "Self-RAG 中的反思令牌如何提升引用准确率？",
                "keyword_query_en": "How do reflection tokens in Self-RAG improve citation precision?",
            },
            on_update=lambda payload: progress_stages.append(payload["stage"]),
            tool_call_id="tc-1",
        )

        assert res.ok is True
        assert isinstance(res.data, str)
        # 1. 验证零改动双语检索：预计算向量用中文 query，传给 HybridSearch 的 query_text 是英文且复用了预计算向量
        assert service.embedded_queries == [("kb_papers", "Self-RAG 中的反思令牌如何提升引用准确率？")]
        assert len(service.hybrid_calls) == 1
        _, passed_params = service.hybrid_calls[0]
        assert passed_params.query_text == "How do reflection tokens in Self-RAG improve citation precision?"
        assert passed_params.query_embedding == (0.25, 0.5, 0.75)
        # 2. 验证 5 阶段管线按顺序触发（跳过 QUERY_UNDERSTAND）
        assert progress_stages == ["chunk_search_parallel", "chunk_rerank", "chunk_merge", "filter_top_k"]
        # 3. 验证父块合并回溯出两个独立子块句柄 [c1]、[c2]，文本不泄露原始 chunk_id，完整坐标落在 meta
        assert "[c1]" in res.data and "[c2]" in res.data
        assert "chunk-sr-1" not in res.data
        assert "p.4" in res.data and "p.6" in res.data
        assert "Relevance degraded" in res.data
        citations = res.meta["citations"]
        assert set(citations.keys()) == {"c1", "c2"}
        assert citations["c1"]["chunk_id"] == "chunk-sr-1"
        assert citations["c1"]["source_locators"][0]["page"] == 4
        assert citations["c1"]["source_locators"][0]["bbox"] == [0.1, 0.2, 0.9, 0.4]
        assert citations["c2"]["chunk_id"] == "chunk-sr-2"
        assert res.meta["bilingual_embedding_precomputed"] is True

    asyncio.run(_run())


def test_search_papers_returns_multimodal_images_via_context_images():
    """验证接合点 ①：命中图表块时通过 context_images() 封装 Shed 原生多模态 ToolResult。"""

    async def _run() -> None:
        png_bytes = _make_tiny_png(2, 2)
        img_info = json.dumps([{"url": "fig://self-rag-fig1.png", "caption": "Figure 1: Overview of Self-RAG"}])
        img_hit = ImageSearchResult(
            id="chunk-fig-1",
            knowledge_id="paper-self-rag",
            knowledge_base_id="kb_papers",
            knowledge_title="Self-RAG",
            content="![Figure 1](fig://self-rag-fig1.png)\nArchitecture overview of reflection tokens.",
            chunk_index=3,
            chunk_type="image_vector",
            score=0.91,
            match_type=MatchType.EMBEDDING,
            image_info=img_info,
            matched_images=(
                MatchedImage(chunk_id="chunk-fig-1", knowledge_base_id="kb_papers", url="fig://self-rag-fig1.png"),
            ),
            source_locators=(SourceLocator(type="pdf", page=2, title="Figure 1"),),
        )

        service = _FakeSearchService([img_hit], image_bytes=png_bytes)
        tool = make_search_papers_tool(
            search_service=service,
            config=SearchPapersConfig(default_kb_ids=("kb_papers",), enable_rerank=False),
        )

        res = await tool.execute({"query": "Self-RAG architecture figure"})
        assert res.ok is True
        assert isinstance(res.data, list)
        assert res.data[0]["type"] == "text"
        assert "Figure 1 corresponds to [c1]" in res.data[0]["text"]
        assert "**Image caption:** Figure 1: Overview of Self-RAG" in res.data[0]["text"]
        assert res.meta["citations"]["c1"]["text"] == ""
        original, notes = res.data[0]["text"].split("[Unverified Context — do not cite]")
        assert "Image caption" not in original and "Image caption" in notes
        assert res.data[1]["type"] == "image"
        assert res.data[1]["mime_type"] == "image/png"
        assert base64.b64decode(res.data[1]["data"]).startswith(b"\x89PNG")
        # ToolResult.serialize() 原样保留多模态列表不被字符串截断破坏
        assert res.serialize() == res.data
        assert res.meta["image_count"] == 1

        service._image_bytes = b"invalid"
        failed = await tool.execute({"query": "Self-RAG architecture figure"})
        assert failed.ok and failed.meta["citations"] == {} and not failed.meta["images"]
        assert "No citable passage" in failed.data and "[c1]" not in failed.data

    asyncio.run(_run())


def test_search_papers_scope_filtering_paper_ids_tags_and_year_range():
    """验证 paper_ids 严格限定文档目标（不被整库覆盖），以及 tags 与 year_range 收敛过滤。"""

    async def _run() -> None:
        docs = [
            SearchKnowledge(
                id="paper-2023",
                knowledge_base_id="kb_papers",
                title="Self-RAG",
                custom_metadata={"year": 2023, "tags": ["RAG", "ICLR-2024"]},
            ),
            SearchKnowledge(
                id="paper-2025",
                knowledge_base_id="kb_papers",
                title="GraphRAG-2025",
                custom_metadata={"year": 2025, "tags": ["GraphRAG"]},
            ),
        ]
        hits = [
            SearchResult(
                id="c-2023",
                knowledge_id="paper-2023",
                knowledge_base_id="kb_papers",
                knowledge_title="Self-RAG",
                content="Self-RAG content from 2023.",
                score=0.88,
            ),
            SearchResult(
                id="c-2025",
                knowledge_id="paper-2025",
                knowledge_base_id="kb_papers",
                knowledge_title="GraphRAG-2025",
                content="GraphRAG content from 2025.",
                score=0.85,
            ),
        ]
        service = _FakeSearchService(hits)
        knowledge_repo = _FakeKnowledgeRepo(docs)
        tool = make_search_papers_tool(
            search_service=service,
            knowledge_repo=knowledge_repo,
            config=SearchPapersConfig(default_kb_ids=("kb_papers",), enable_rerank=False),
        )

        # 1. paper_ids 必须严格只查指定论文，不回退整库
        res_paper = await tool.execute({"query": "RAG overview", "paper_ids": ["paper-2023"]})
        assert res_paper.ok is True
        assert "Self-RAG content" in res_paper.data
        assert "GraphRAG content" not in res_paper.data
        assert service.hybrid_calls[-1][1].knowledge_ids == ("paper-2023",)

        # 2. year_range 前置收敛只保留 2024-2026 论文
        res_year = await tool.execute({"query": "RAG overview", "year_range": [2024, 2026]})
        assert res_year.ok is True
        assert "GraphRAG content" in res_year.data
        assert "Self-RAG content" not in res_year.data

        # 3. tags 与 year_range 交集为空时短路返回友好空结果
        res_empty = await tool.execute({"query": "RAG overview", "tags": ["RAG"], "year_range": [2025, 2026]})
        assert res_empty.ok is True
        assert "No matching passages" in res_empty.data
        assert res_empty.meta["diagnostics"]["filtered_empty"] is True

    asyncio.run(_run())


def test_agent_loop_side_channel_citation_registry_parallel_and_render():
    """验证接合点 ② 全链路：run_agent_loop 并行调用 search_papers -> ToolResultHook 登记 -> 确定性校验渲染。"""

    async def _run() -> None:
        hits = [
            SearchResult(
                id="chunk-a",
                knowledge_id="paper-a",
                knowledge_base_id="kb_papers",
                knowledge_title="Self-RAG",
                content="Self-RAG introduces reflection tokens.",
                score=0.9,
                source_locators=(SourceLocator(type="pdf", page=3),),
            ),
            SearchResult(
                id="chunk-b",
                knowledge_id="paper-b",
                knowledge_base_id="kb_papers",
                knowledge_title="CRAG",
                content="CRAG introduces a lightweight retrieval evaluator.",
                score=0.89,
                source_locators=(SourceLocator(type="pdf", page=5),),
            ),
        ]
        service = _FakeSearchService(hits)
        knowledge_repo = _FakeKnowledgeRepo(
            [
                SearchKnowledge(id="paper-a", knowledge_base_id="kb_papers", title="Self-RAG"),
                SearchKnowledge(id="paper-b", knowledge_base_id="kb_papers", title="CRAG"),
            ]
        )

        pushed_events: list[tuple[tuple[str, ...], str]] = []
        registry = CitationRegistry(
            on_citations=lambda entries, tc_id: pushed_events.append((tuple(e.handle for e in entries), tc_id))
        )
        tool = make_search_papers_tool(
            search_service=service,
            knowledge_repo=knowledge_repo,
            citation_registry=registry,
            config=SearchPapersConfig(default_kb_ids=("kb_papers",), enable_rerank=False),
        )

        tool_registry = ToolRegistry()
        tool_registry.register(tool)
        hooks = HookRegistry()
        hooks.register(ToolResultHook, registry.as_tool_result_hook())

        class _StubLLM:
            def __init__(self) -> None:
                self.turn = 0

            async def achat_stream(self, messages: Sequence[Message], **kwargs: Any):
                self.turn += 1
                if self.turn == 1:
                    yield StreamChunk(
                        content="",
                        tool_calls=[
                            ToolCall(
                                id="call-1",
                                name="search_papers",
                                args={"query": "Self-RAG method", "paper_ids": ["paper-a"]},
                            ),
                            ToolCall(
                                id="call-2",
                                name="search_papers",
                                args={"query": "CRAG method", "paper_ids": ["paper-b"]},
                            ),
                        ],
                    )
                else:
                    yield StreamChunk(
                        content="CRAG 引入轻量评估器 [c2]，Self-RAG 引入反思令牌 [c1]，幻觉引用 [c99]，再次确认 [c2]。"
                    )

        final_answer = ""
        async for ev in run_agent_loop(
            llm=_StubLLM(),
            messages=[Message(role="user", content="对比 Self-RAG 和 CRAG")],
            tools=tool_registry,
            after_tool_call=hooks.emit,
        ):
            if getattr(ev, "final_text", None):
                final_answer = ev.final_text

        # 1. 并行两次 search_papers 分配了互不冲突的 c1、c2，并通过 ToolResultHook 侧信道推送
        assert set(registry.snapshot().keys()) == {"c1", "c2"}
        assert len(pushed_events) == 2

        # 2. 确定性校验与重编号：按首次出现顺序重排为 [1]、[2]，并剥离编造的 [c99]
        rendered = registry.validate_and_render(final_answer)
        assert rendered.text == "CRAG 引入轻量评估器 [1]，Self-RAG 引入反思令牌 [2]，幻觉引用，再次确认 [1]。"
        assert rendered.invalid_handles == ("c99",)
        assert [(c.display_index, c.handle, c.entry.chunk_id) for c in rendered.citations] == [
            (1, "c2", "chunk-b"),
            (2, "c1", "chunk-a"),
        ]

    asyncio.run(_run())


def test_paper_scope_hook_parses_mentions_and_reader_context():
    """验证接合点 ③：UserInputHook 解析 @论文/#专题（避开邮箱与源码文件）并注入划词上下文。"""
    mentions = PaperReferenceParser.parse_paper_mentions(
        '对比 @Self-RAG 和 @"CRAG Paper"，别管 @src/main.py 或 test@example.com'
    )
    assert mentions == ("Self-RAG", "CRAG Paper")

    tags = PaperReferenceParser.parse_tag_mentions("# 标题不算\n请查 #ICLR-2024 和 #精读 书架")
    assert tags == ("ICLR-2024", "精读")

    scope_hook = PaperScopeHook(
        paper_aliases={"Self-RAG": "paper-self-rag"},
        tag_aliases={"ICLR-2024": "tag-iclr24"},
        reader_context=ReaderContext(
            active_paper_id="paper-active",
            active_paper_title="Active Paper",
            active_page=7,
            selected_text="Table 2 shows a 4.74% gain on PopQA.",
            default_kb_ids=("kb_papers",),
        ),
    )

    # 1. 显式 @论文 + #专题 时优先使用显式论文而非 active_paper
    res = scope_hook(UserInputHook(input_text="结合 #ICLR-2024 解释 @Self-RAG 选中表格"))
    assert res is not None and res.updated_input is not None
    assert "paper_ids: paper-self-rag" in res.updated_input
    assert "tags: tag-iclr24" in res.updated_input
    assert "active_page: 7" in res.updated_input
    assert "Table 2 shows a 4.74% gain" in res.updated_input

    # 2. 未显式 @论文 时自动继承阅读器当前打开的 active_paper
    res_active = scope_hook(UserInputHook(input_text="这一页的公式怎么推导？"))
    assert res_active is not None and res_active.updated_input is not None
    assert "paper_ids: paper-active (Active Paper)" in res_active.updated_input


def test_search_papers_respects_cancellation_and_empty_search():
    """验证取消令牌即时中断，以及空召回返回诚实提示而不报错崩溃。"""

    async def _run() -> None:
        service = _FakeSearchService([])
        runtime = SearchPapersRuntime(
            search_service=service,
            config=SearchPapersConfig(default_kb_ids=("kb_papers",), enable_rerank=False),
        )

        token = CancellationToken()
        token.cancel()
        cancelled = await runtime.execute(query="Self-RAG overview", signal=token)
        assert cancelled.ok is False
        assert "interrupted" in (cancelled.error or "").lower()

        empty = await runtime.execute(query="Nonexistent exotic paper method", use_web=True)
        assert empty.ok is True
        assert "No matching passages" in empty.data
        assert "Inline web search is not configured" in empty.data

    asyncio.run(_run())


def test_scope_filtering_rejects_cross_kb_and_distinguishes_no_matches_vs_unsupported():
    """复现并验证缺陷 2：严禁跨库查询、无元数据时 fail-closed，且清晰区分 no_matches 与 unsupported。"""

    async def _run() -> None:
        # 场景 A：显式限定 kb_a，但 paper_id 属于 kb_b -> 严禁查询 kb_b
        docs = [
            SearchKnowledge(id="paper-in-b", knowledge_base_id="kb_b", title="Foreign Paper"),
            SearchKnowledge(id="paper-in-a", knowledge_base_id="kb_a", title="Local Paper"),
        ]
        hits = [
            SearchResult(
                id="c-b",
                knowledge_id="paper-in-b",
                knowledge_base_id="kb_b",
                knowledge_title="Foreign Paper",
                content="Should never leak from kb_b.",
                score=0.95,
            )
        ]
        service = _FakeSearchService(
            hits,
            kbs=[
                SearchKnowledgeBase(id="kb_a", embedding_model_id="embed-m3"),
                SearchKnowledgeBase(id="kb_b", embedding_model_id="embed-m3"),
            ],
        )
        repo = _FakeKnowledgeRepo(docs)
        runtime = SearchPapersRuntime(
            search_service=service,
            knowledge_repo=repo,
            config=SearchPapersConfig(default_kb_ids=("kb_a",), enable_rerank=False),
        )

        cross_kb = await runtime.execute(query="Foreign method", paper_ids=("paper-in-b",), kb_ids=("kb_a",))
        assert cross_kb.ok is True
        assert service.hybrid_calls == []
        assert cross_kb.meta["diagnostics"]["hit_count"] == 0
        assert cross_kb.meta["diagnostics"]["filter_status"] == "no_matches"
        assert cross_kb.meta["diagnostics"]["out_of_scope_paper_ids"] == ["paper-in-b"]

        # 场景 B：库内论文完全缺少 tags 和 year 元数据 -> 必须 fail-closed 报 unsupported，绝不返回范围外结果
        res_unsupported = await runtime.execute(
            query="Local method",
            tags=("nonexistent-tag",),
            year_range=(2024, 2025),
        )
        assert res_unsupported.ok is False
        assert service.hybrid_calls == []
        assert res_unsupported.meta["diagnostics"]["filter_status"] == "unsupported"
        assert set(res_unsupported.meta["diagnostics"]["unsupported_filters"]) == {"tags", "year_range"}

        # 场景 C：仅传 year_range 且论文与命中块均无年份元数据 -> 后置 fail-closed，绝不返回未过滤结果
        service_a = _FakeSearchService(
            [
                SearchResult(
                    id="c-a",
                    knowledge_id="paper-in-a",
                    knowledge_base_id="kb_a",
                    knowledge_title="Local Paper",
                    content="Unfiltered chunk without year metadata.",
                    score=0.88,
                )
            ],
            kbs=[SearchKnowledgeBase(id="kb_a", embedding_model_id="embed-m3")],
        )
        runtime_year_only = SearchPapersRuntime(
            search_service=service_a,
            knowledge_repo=repo,
            config=SearchPapersConfig(default_kb_ids=("kb_a",), enable_rerank=False),
        )
        res_year_unsupported = await runtime_year_only.execute(query="Local method", year_range=(2024, 2025))
        assert res_year_unsupported.ok is False
        assert res_year_unsupported.meta["diagnostics"]["filter_status"] == "unsupported"
        assert res_year_unsupported.meta["diagnostics"]["unsupported_filters"] == ["year_range"]
        assert "Unfiltered chunk" not in str(res_year_unsupported.data or "")

        # 场景 D：库内有 tags 元数据但查不存在的 tag -> 返回 ok=True + filter_status="no_matches"
        tagged_repo = _FakeKnowledgeRepo(
            [SearchKnowledge(id="paper-in-a", knowledge_base_id="kb_a", title="Local", custom_metadata={"tags": ["RAG"]})]
        )
        runtime_tagged = SearchPapersRuntime(
            search_service=service_a,
            knowledge_repo=tagged_repo,
            config=SearchPapersConfig(default_kb_ids=("kb_a",), enable_rerank=False),
        )
        res_no_match = await runtime_tagged.execute(query="Local method", tags=("does-not-exist",))
        assert res_no_match.ok is True
        assert res_no_match.meta["diagnostics"]["filter_status"] == "no_matches"
        assert res_no_match.meta["diagnostics"]["hit_count"] == 0

    asyncio.run(_run())


def test_openai_provider_appends_user_image_message_after_parallel_tool_batch():
    """复现并验证缺陷 3：OpenAI 适配器在并行工具批次后追加 user 补图消息，图片完整到达请求载荷。"""

    async def _run() -> None:
        png_a = base64.b64encode(_make_tiny_png(1, 1)).decode("ascii")
        png_b = base64.b64encode(_make_tiny_png(2, 2)).decode("ascii")

        captured_payloads: list[dict[str, Any]] = []

        class _FakeCompletions:
            async def create(self, **kwargs: Any) -> Any:
                captured_payloads.append(kwargs)
                msg = SimpleNamespace(content="Synthesized answer [c1] [c2]", tool_calls=None)
                choice = SimpleNamespace(message=msg, finish_reason="stop")
                return SimpleNamespace(choices=[choice], model="gpt-4o", usage=None)

        fake_client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
        provider = OpenAIProvider(Config(provider="openai", api_key="test-key", model="gpt-4o"), async_client=fake_client)

        messages = [
            Message(role="user", content="对比两篇论文的架构图"),
            Message(
                role="assistant",
                content="",
                metadata={
                    "tool_calls": [
                        ToolCall(id="call-a", name="search_papers", args={"query": "Paper A figure"}),
                        ToolCall(id="call-b", name="search_papers", args={"query": "Paper B figure"}),
                    ]
                },
            ),
            Message(
                role="tool",
                content=[
                    {"type": "text", "text": "[c1] | Paper A\nOverview.\n\nAttached figure images:\n- Figure 1 corresponds to [c1] (Paper A)"},
                    {"type": "image", "data": png_a, "mime_type": "image/png", "label": "检索图表，对应 [c1]（Paper A）"},
                ],
                metadata={"tool_call_id": "call-a", "tool_name": "search_papers"},
            ),
            Message(
                role="tool",
                content=[
                    {"type": "text", "text": "[c2] | Paper B\nArchitecture.\n\nAttached figure images:\n- Figure 1 corresponds to [c2] (Paper B)"},
                    {"type": "image", "data": png_b, "mime_type": "image/png", "label": "检索图表，对应 [c2]（Paper B）"},
                ],
                metadata={"tool_call_id": "call-b", "tool_name": "search_papers"},
            ),
        ]

        await provider.achat(messages, model="gpt-4o")
        assert len(captured_payloads) == 1
        wire_msgs = captured_payloads[0]["messages"]
        assert [m["role"] for m in wire_msgs] == ["user", "assistant", "tool", "tool", "user"]
        # 连续保留两条 tool 消息的文本和原 tool_call_id
        assert wire_msgs[2]["tool_call_id"] == "call-a" and "[c1] | Paper A" in wire_msgs[2]["content"]
        assert wire_msgs[3]["tool_call_id"] == "call-b" and "[c2] | Paper B" in wire_msgs[3]["content"]
        # 紧随并行工具批次的 user 补图消息交替包含标签和 image_url
        supplement = wire_msgs[4]["content"]
        assert len(supplement) == 4
        assert supplement[0] == {"type": "text", "text": "检索图表，对应 [c1]（Paper A）"}
        assert supplement[1] == {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_a}"}}
        assert supplement[2] == {"type": "text", "text": "检索图表，对应 [c2]（Paper B）"}
        assert supplement[3] == {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b}"}}
        # 原始 Session Message 内容保持多模态原样未被改写
        assert isinstance(messages[2].content, list) and messages[2].content[1]["type"] == "image"

    asyncio.run(_run())


def test_citation_registry_prevents_cross_turn_misbinding_and_blocks_unverified():
    """复现并验证缺陷 4：跨轮句柄单调递增防错绑、历史恢复防撞号，以及拒绝为 verified=False 编号。"""
    registry = CitationRegistry()

    # Turn 1：论文 A 拿到 c1
    hit_a = SearchResult(id="chunk-a", knowledge_id="paper-a", knowledge_base_id="kb", knowledge_title="Paper A", content="A")
    h1 = registry.reserve_handle(hit_a)
    assert h1 == "c1"
    registry.register_entries([CitationEntry.from_search_result(h1, hit_a, verified=True)])

    # Turn 2：reset/begin_turn 后，论文 B 必须拿到 c2（不能复用 c1），且旧 [c1] 记入 expired/invalid
    registry.reset()
    hit_b = SearchResult(id="chunk-b", knowledge_id="paper-b", knowledge_base_id="kb", knowledge_title="Paper B", content="B")
    h2 = registry.reserve_handle(hit_b)
    assert h2 == "c2"
    registry.register_entries([CitationEntry.from_search_result(h2, hit_b, verified=True)])

    # 同时登记一条未核实条目 verified=False
    hit_u = SearchResult(id="chunk-u", knowledge_id="paper-u", knowledge_base_id="kb", knowledge_title="Unverified", content="U")
    h3 = registry.reserve_handle(hit_u)
    assert h3 == "c3"
    registry.register_entries([CitationEntry.from_search_result(h3, hit_u, verified=False)])

    rendered = registry.validate_and_render("旧轮论文 [c1]，未核实 [c3]，本轮有效论文 [c2]。")
    assert rendered.text == "旧轮论文，未核实，本轮有效论文 [1]。"
    assert [c.entry.knowledge_id for c in rendered.citations] == ["paper-b"]
    assert rendered.invalid_handles == ("c1", "c3")
    assert rendered.expired_handles == ("c1",)
    assert rendered.unverified_handles == ("c3",)

    # 会话恢复同步：跳过 system 提示词示例 [c1]，遇到历史 tool/assistant 的 [c7] 时新分配从 c8 起
    resumed = CitationRegistry()
    resumed.sync_from_messages(
        [
            Message(role="system", content="Cite paper claims inline with exact tool handles (e.g. [c1])."),
            Message(role="tool", content="[c7] | Old Paper\nOld excerpt."),
        ]
    )
    assert resumed.reserve_handle(hit_b) == "c8"
    assert "c7" in resumed.expired_handles
    assert "c1" not in resumed.expired_handles


def test_citation_verified_requires_an_explicit_boolean():
    source = SearchResult(id="t", knowledge_id="doc", knowledge_base_id="kb", content="Original")
    entry = CitationEntry.from_search_result("c1", source)
    assert entry.verified is False
    assert CitationEntry(handle="c1", chunk_id="t", knowledge_id="doc", knowledge_base_id="kb").verified is False
    assert CitationEntry.from_dict({}).verified is False
    for value in (False, "false", "true", 1, 0, None, True):
        registry = CitationRegistry()
        registry.register_from_meta({"citations": {"c1": {**entry.to_dict(), "verified": value}}})
        rendered = registry.validate_and_render("Answer [c1]")
        assert bool(rendered.citations) is (value is True)
        assert rendered.unverified_handles == (() if value is True else ("c1",))


def test_generated_sources_remain_uncitable_even_with_ids_and_a_first_paragraph_parent():
    runtime = SearchPapersRuntime(search_service=_FakeSearchService([]))
    source = CitationSource(
        chunk_id="t", knowledge_id="p", knowledge_base_id="kb", chunk_type="text", chunk_index=0,
        text="# Summary\nAuthor abstract. ![plot](fig://a)", source_locators=(SourceLocator(type="pdf", page=1),),
        image_info=json.dumps([{"url": "fig://a", "caption": "Model caption", "ocr_text": "OCR 99"}]),
    )
    text = ImageSearchResult(primary_source=source, matched_content="Generated question?")
    enriched = replace(text, source_locators=(SourceLocator(type="pdf", page=1, quote="OCR 99"),))
    derived = tuple(SearchResult(
        id=kind, knowledge_id="p", knowledge_base_id="kb", chunk_type=kind,
        content=f"Generated {kind}", parent_chunk_id="t",
    ) for kind in ("summary", "table_summary", "image_ocr", "image_caption", "image_vector"))
    clues, meta, _ = runtime._format_evidence_and_citations(derived)
    assert not meta and "[c1]" not in clues and "No citable passage" in clues

    merged = text.with_context("Mixed text", citation_sources=(enriched, *derived))
    for row in (enriched, merged):
        output, meta, _ = runtime._format_evidence_and_citations([row])
        assert list(meta) == ["c1"] and meta["c1"]["verified"] is True
        assert meta["c1"]["text"] == source.text and meta["c1"]["source_locators"] == [{"type": "pdf", "page": 1}]
        body, notes = output.split("[Unverified Context — do not cite]")
        assert source.text in body and "Generated" not in body and "Generated question" not in output
        for note in ("Model caption", "OCR 99"):
            assert note in notes and note not in body


@pytest.mark.parametrize("long_text", ["行\n" * 1980, "字" * 17000], ids=["line-limit", "utf8-limit"])
def test_citations_follow_complete_serialized_blocks(long_text):
    registry = CitationRegistry()
    runtime = SearchPapersRuntime(search_service=_FakeSearchService([]), citation_registry=registry)
    first = SearchResult(id="first", knowledge_id="p", knowledge_base_id="kb", chunk_type="text",
                         knowledge_title="Title [c2]", content="Literal [c2] in the paper.\n" * 25)
    big = replace(first, id="big", content="oversized-start" + long_text)
    last = replace(first, id="last", content="Short passage after the cut.")
    merged = first.with_context("merged", citation_sources=(first, big, last))
    text, meta, _ = runtime._format_evidence_and_citations([merged])
    assert ToolResult(ok=True, data=text).serialize() == text
    assert "Output truncated" in text and "oversized-start" not in text
    assert "Title [c2]" in text and list(meta) == ["c1", "c3"]
    assert first.content in text and last.content in text
    assert [item["chunk_id"] for item in meta.values()] == ["first", "last"]
    assert not registry.snapshot()
    registry.register_from_meta({"citations": meta})
    assert registry.get("c2") is None
    assert registry.validate_and_render("[c2]").invalid_handles == ("c2",)

    # 同轮重试可以引用新保留的块，但不能让前一次被跳过的编号复活。
    retry, second, _ = runtime._format_evidence_and_citations([big, last])
    assert big.content in retry and list(second) == ["c4", "c3"]
    registry.register_from_meta({"citations": second})
    assert registry.validate_and_render("[c2] [c4]").invalid_handles == ("c2",)
    assert registry.get("c4").chunk_id == "big"


def test_abandoned_local_handle_is_not_reused_and_late_registration_is_rejected():
    src = SearchResult(id="s", knowledge_id="p", knowledge_base_id="kb", chunk_type="text", content="Full text")
    runtime = SearchPapersRuntime(search_service=_FakeSearchService([]))
    bad_header = replace(src, knowledge_title="超" * 18000)
    _, meta, _ = runtime._format_evidence_and_citations([bad_header, src])
    assert list(meta) == ["c2"]

    registry = CitationRegistry()
    reserved = registry.reserve_handle(src)
    registry.begin_turn()
    assert not registry.register_entries([CitationEntry.from_search_result(reserved, src, verified=True)])
    assert registry.get(reserved) is None


def test_unverified_nonempty_content_is_retained_as_clues():
    runtime = SearchPapersRuntime(search_service=_FakeSearchService([]))
    src = SearchResult(id="faq", knowledge_id="p", knowledge_base_id="kb", chunk_type="faq", content="FAQ content")
    rows = [src, replace(src, id="col", chunk_type="table_column", content="Column content"),
            replace(src, id="", chunk_type="", content="Missing ID"),
            replace(src, id="t", chunk_type="text", knowledge_base_id="", content="Missing library"),
            replace(src, id="", knowledge_title="Empty row", content="  \n")]
    text, meta, _ = runtime._format_evidence_and_citations(rows)
    assert not meta and "No citable passage" in text and "Empty row" not in text
    for row in rows[:-1]:
        assert f"{row.chunk_type or 'unverified'}: {row.content}" in text


class _FakeWebSearch:
    def __init__(self, results):
        self.results = results
        self.queries = []

    async def resolve(self, provider_id):
        assert provider_id == "mock"
        return self

    async def search(self, request):
        self.queries.append(request.query)
        return self.results


@pytest.mark.parametrize("parallel", [False, True])
def test_web_search_hit_survives_the_pipeline_without_a_paper_handle(parallel):
    web = _FakeWebSearch([WebSearchResult(title="Online article", url="https://example.org", snippet="Online clue")])
    config = SearchPapersConfig(default_kb_ids=("kb_papers",), enable_rerank=False,
                                web_search_provider_id="mock", use_parallel_search=parallel)
    runtime = SearchPapersRuntime(search_service=_FakeSearchService([]), web_search_service=web, config=config)
    local = asyncio.run(runtime.execute(query="local only"))
    assert local.ok and not web.queries
    result = asyncio.run(runtime.execute(query="diagram", use_web=True))
    assert web.queries == ["diagram"]
    assert result.ok and result.meta["citations"] == {}
    assert "web_search:" in result.data and "Online clue" in result.data and "do not cite" in result.data


@pytest.mark.parametrize("parallel", [False, True])
@pytest.mark.parametrize("local_year", [2024, None, 2018])
def test_web_publication_year_is_filtered_before_top_k_even_with_local_prefilter(parallel, local_year):
    doc = SearchKnowledge(id="p", knowledge_base_id="kb_papers", title="Local",
                          metadata={"year": local_year, "tags": ["research"]})
    hit = SearchResult(id="s", knowledge_id="p", knowledge_base_id="kb_papers", chunk_type="text",
                       score=.9, content="Local paragraph")
    web = _FakeWebSearch([
        WebSearchResult(title="Outdated", url="https://example.org/1", published_at=datetime(2018, 1, 1)),
        WebSearchResult(title="Undated", url="https://example.org/2"),
        WebSearchResult(title="Recent", url="https://example.org/3",
                        published_at=datetime(2025, 5, 1, tzinfo=timezone.utc)),
    ])
    keep_local = local_year == 2024
    service = _FakeSearchService([hit])
    config = SearchPapersConfig(default_kb_ids=("kb_papers",), enable_rerank=False, rerank_top_k=2 if keep_local else 1,
                                web_search_provider_id="mock", use_parallel_search=parallel)
    runtime = SearchPapersRuntime(search_service=service, knowledge_repo=_FakeKnowledgeRepo([doc]),
                                  web_search_service=web, config=config)
    result = asyncio.run(runtime.execute(query="recent", use_web=True, year_range=(2024, 2026)))
    assert result.ok and result.meta["diagnostics"]["filter_status"] == "applied"
    assert "Outdated" not in result.data and "Undated" not in result.data
    assert "web_search: Recent" in result.data
    assert ("Local paragraph" in result.data) == keep_local
    assert list(result.meta["citations"]) == (["c1"] if keep_local else [])
    if local_year == 2018:
        for scope in ({"paper_ids": ["p"]}, {"tags": ["research"]}):
            scoped = asyncio.run(runtime.execute(query="restricted", use_web=True, year_range=(2024, 2026), **scope))
            assert scoped.ok and scoped.meta["diagnostics"]["filter_status"] == "no_matches"
        assert not service.hybrid_calls
        assert web.queries == ["recent"]


def test_undated_web_hit_does_not_inherit_a_year_from_a_local_document_id():
    url = "https://example.org/no-date"
    doc = SearchKnowledge(id=url, knowledge_base_id="other", title="Unrelated", metadata={"year": 2025})
    runtime = SearchPapersRuntime(
        search_service=_FakeSearchService([]), knowledge_repo=_FakeKnowledgeRepo([doc]),
        web_search_service=_FakeWebSearch([WebSearchResult(title="Undated", url=url)]),
        config=SearchPapersConfig(default_kb_ids=("kb_papers",), enable_rerank=False, web_search_provider_id="mock"),
    )
    result = asyncio.run(runtime.execute(query="test", use_web=True, year_range=(2024, 2026)))
    assert not result.ok and result.meta["diagnostics"]["filter_status"] == "unsupported"


def test_web_rows_added_after_recall_must_pass_the_year_filter_before_merge():
    class Fetch(PluginWebFetch):
        async def on_event(self, ctx, event, chat, next):
            chat.state.search_result.extend(convert_web_search_results([
                WebSearchResult(title="Expired", url="https://example.org/old", published_at=datetime(2018, 1, 1)),
                WebSearchResult(title="Current", url="https://example.org/new", published_at=datetime(2026, 1, 1)),
            ]))
            return await next()

    doc = SearchKnowledge(id="p", knowledge_base_id="kb_papers", title="Local", metadata={"year": 2024})
    hit = SearchResult(id="s", knowledge_id="p", knowledge_base_id="kb_papers", content="Local paragraph")
    web = _FakeWebSearch([])
    runtime = SearchPapersRuntime(
        search_service=_FakeSearchService([hit]), knowledge_repo=_FakeKnowledgeRepo([doc]),
        web_search_service=web, web_fetch_plugin=Fetch(web_search=web),
        config=SearchPapersConfig(default_kb_ids=("kb_papers",), enable_rerank=False,
                                  web_search_provider_id="mock", rerank_top_k=2),
    )
    result = asyncio.run(runtime.execute(query="test", use_web=True, year_range=(2024, 2026)))
    assert result.ok and "Local paragraph" in result.data and "Current" in result.data
    assert "Expired" not in result.data


def _figure(row_index=0, *, chunk_id="vec", kb="kb", url="local://plot.png"):
    return _ExtractedContextImage(
        image=PreparedImage(_make_tiny_png(), "image/png"), row_index=row_index,
        chunk_id=chunk_id, knowledge_base_id=kb, url=url,
    )


def test_merge_inherits_image_and_binds_pg_markdown_despite_ocr_and_caption():
    async def run():
        url = "local://plot.png"
        info = json.dumps([{"url": url, "caption": "Caption ABC", "ocr_text": "OCR XYZ"}])
        text = CitationSource(chunk_id="text", knowledge_id="p", knowledge_base_id="kb_papers",
                              text=f"Original paragraph. ![plot]({url})", chunk_index=1, chunk_type="text",
                              parent_chunk_id="parent")
        parent = replace(text, chunk_id="parent", chunk_type="parent_text", parent_chunk_id=None)
        vec = replace(text, chunk_id="vec", chunk_type="image_vector", text="Caption ABC",
                      parent_chunk_id="text", image_info=info)
        cap = replace(vec, chunk_id="cap", chunk_type="image_caption")
        ocr = replace(vec, chunk_id="ocr", chunk_type="image_ocr", text="OCR XYZ")
        repo = _FakeChunkRepo([SearchChunk(source=s) for s in (parent, text, vec, cap, ocr)])
        hits = [SearchResult(primary_source=text, score=.96), ImageSearchResult(primary_source=vec, score=.8)]
        merged, = await PluginMerge(chunk_repo=repo).merge(hits)
        assert merged.id == "text" and merged.matched_images[0].chunk_id == "vec"
        assert {s.id for s in merged.citable_sources} == {"text", "cap", "ocr"}
        assert not next(s for s in merged.citable_sources if s.id == "text").image_info

        runtime = SearchPapersRuntime(search_service=_FakeSearchService(hits), chunk_repo=repo,
                                      config=SearchPapersConfig(default_kb_ids=("kb_papers",), enable_rerank=False))
        result = await runtime.execute(query="plot")
        output, image = result.serialize()
        assert list(result.meta["citations"]) == ["c1"] and result.meta["citations"]["c1"]["text"] == text.text
        assert result.meta["images"][0]["handles"] == ["c1"] and result.meta["images"][0]["verified"]
        assert "[c1]" in image["label"] and "Figure 1 corresponds to [c1]" in output["text"]
        assert output["text"].count("Caption ABC") == output["text"].count("OCR XYZ") == 1

    asyncio.run(run())


def test_binding_only_considers_eligible_sources_before_budget_and_requires_a_library():
    runtime = SearchPapersRuntime(search_service=_FakeSearchService([]))
    url = "local://plot(1).png"
    info = json.dumps([{"url": url}])
    a = ImageSearchResult(id="a", knowledge_id="p", knowledge_base_id="kb", chunk_type="text",
                          content=f'![plot]({url} "A title")')
    b = replace(a, id="b", content="Oversized " + "A" * DEFAULT_TOOL_MAX_BYTES, image_info=info)
    ocr = replace(a, id="ocr", content="OCR data", chunk_type="image_ocr", image_info=info)
    hidden = replace(a, id="code", content=f"`![code]({url})`")
    row = a.with_context("merged", citation_sources=(a, ocr, hidden))
    images = [_figure(url=url), _figure(url=url, kb="", chunk_id="a"), _figure(url=url, kb="other")]
    _, _, bindings = runtime._format_evidence_bundle([row], extracted_images=images)
    assert [img.handles for img in bindings] == [("c1",), (), ()]
    _, _, positions = runtime._format_evidence_bundle([row], image_positions=[0])
    assert positions[0].handles == () and "未核实来源" in positions[0].label

    ambiguous = replace(row, citation_sources=(a, b, ocr))
    output, meta, bindings = runtime._format_evidence_bundle([ambiguous], extracted_images=[images[0]])
    assert "Output truncated" in output and list(meta) == ["c1"]
    assert not bindings[0].handles and "Figure 1 corresponds to 未核实来源" in output


def test_direct_text_figure_binding_requires_matching_url():
    runtime = SearchPapersRuntime(search_service=_FakeSearchService([]))
    src = SearchResult(id="t1", knowledge_id="p", knowledge_base_id="kb", chunk_type="text",
                       content="Plain text without a figure.")
    image = _figure(chunk_id="t1", url="local://unrelated-page9.png")
    output, meta, bindings = runtime._format_evidence_bundle([src], extracted_images=[image])
    assert list(meta) == ["c1"] and bindings[0].handles == ()
    assert "Figure 1 corresponds to 未核实来源" in output


@pytest.mark.parametrize("url, suffix", [
    ("local://images/doc/fig (1)", ""),
    ('local://images/doc/fig "1"', ""),
    ("local://images/doc/plot.png", ' "title"'),
])
def test_markdown_image_binding_preserves_known_paths_and_optional_titles(url, suffix):
    runtime = SearchPapersRuntime(search_service=_FakeSearchService([]))
    src = SearchResult(id="s", knowledge_id="p", knowledge_base_id="kb", chunk_type="text",
                       content=f"![plot]({url}{suffix})")
    for chunk_id in ("s", "vec"):
        image = _figure(chunk_id=chunk_id, url=url)
        _, _, bindings = runtime._format_evidence_bundle([src], extracted_images=[image])
        assert bindings[0].handles == ("c1",)


@pytest.mark.parametrize("image_row", [0, 1])
def test_repeated_image_vector_uses_attached_figure_without_leaking_proxy_text(image_row):
    runtime = SearchPapersRuntime(search_service=_FakeSearchService([]))
    image = _figure(image_row)
    src = ImageSearchResult(id="vec", knowledge_id="p", knowledge_base_id="kb", chunk_type="image_vector",
                            image_info=json.dumps([{"url": image.url}]), content="Vector proxy description")
    rows = [src.with_context(title, citation_sources=(src,)) for title in ("first window", "next window")]
    output, meta, bindings = runtime._format_evidence_bundle(rows, extracted_images=[image])
    assert output.count("Attached figure 1") == 1 and bindings[0].handles == ("c1",)
    assert list(meta) == ["c1"] and meta["c1"]["text"] == ""
    assert src.content not in output and "Unverified Context" not in output


@pytest.mark.parametrize("shared_registry", [True, False])
def test_repeated_source_is_emitted_once_and_can_bind_a_later_figure(shared_registry):
    runtime = SearchPapersRuntime(search_service=_FakeSearchService([]),
                                  citation_registry=CitationRegistry() if shared_registry else None)
    src = SearchResult(id="s", knowledge_id="p", knowledge_base_id="kb", chunk_type="text",
                       content="Original " + "B" * 27000 + " ![plot](local://plot.png)", score=.9)
    first = src.with_context("First window", citation_sources=(src,))
    later = replace(first, id="another", score=.5, citation_sources=(replace(src, score=.5),))
    text, meta, bindings = runtime._format_evidence_bundle([first, later], extracted_images=[_figure(1)])
    assert text.count("Original") == 1 and "Output truncated" not in text
    assert list(meta) == ["c1"] and meta["c1"]["score"] == .9
    assert bindings[0].handles == ("c1",) and "Figure 1 corresponds to [c1]" in text


@pytest.mark.parametrize("by_lines", [True, False])
def test_budget_prioritizes_notices_and_figure_lines_over_body_and_hints(monkeypatch, by_lines):
    runtime = SearchPapersRuntime(search_service=_FakeSearchService([]))
    src = ImageSearchResult(id="s", knowledge_id="p", knowledge_base_id="kb", chunk_type="text", content="See plot.",
                            image_info=json.dumps([{"url": "local://plot.png"}]))
    padding = "A\n" * 1989 if by_lines else "A" * 51010
    large = replace(src, id="more", content="Additional " + padding)
    note = replace(src, id="note", chunk_type="summary", content="N" * DEFAULT_TOOL_MAX_BYTES)
    monkeypatch.setattr(_EvidenceText, "_NOTICE", "[已截断]" * 4)
    output, meta, bindings = runtime._format_evidence_bundle(
        [src, large, note], extracted_images=[_figure(chunk_id="s")],
        notices=["Excluded paper_ids outside selected knowledge bases."],
        diagnostics=RerankDiagnostics(outcome=RerankOutcome.THRESHOLD_DEGRADED, top_score=.1),
    )
    assert "Retrieval notices:" in output and "Relevance degraded" in output and "Excluded paper_ids" in output
    assert bindings[0].handles == ("c1",) and "Figure 1 corresponds to [c1]" in output
    assert "Additional" not in output and list(meta) == ["c1"]
    assert _EvidenceText._NOTICE in output and ToolResult(ok=True, data=output).serialize() == output
    assert len(output.splitlines()) <= DEFAULT_TOOL_MAX_LINES and len(output.encode()) <= DEFAULT_TOOL_MAX_BYTES


def test_utf8_truncation_notice_fits_exactly_and_an_oversized_first_block_stays_out():
    class Budget(_EvidenceText):
        _NOTICE = "[内容已截断]"

    limit = DEFAULT_TOOL_MAX_BYTES - len(Budget._NOTICE.encode()) - 2
    budget = Budget()
    assert not budget.append("a" * (limit + 1))
    assert budget.append("a" * limit)
    output = budget.render()
    assert len(output.encode()) == DEFAULT_TOOL_MAX_BYTES
    assert output.endswith(Budget._NOTICE) and ToolResult(ok=True, data=output).serialize() == output


def test_long_scope_notice_below_total_limit_leaves_room_for_a_complete_passage():
    doc = SearchKnowledge(id="p", knowledge_base_id="kb_papers", title="Local")
    src = SearchResult(id="s", knowledge_id="p", knowledge_base_id="kb_papers", chunk_type="text", content="文" * 2000)
    runtime = SearchPapersRuntime(
        search_service=_FakeSearchService([src]), knowledge_repo=_FakeKnowledgeRepo([doc]),
        config=SearchPapersConfig(default_kb_ids=("kb_papers",), enable_rerank=False),
    )
    # 越界 ID 列表约 47 KiB，本身未超限，但加上正文就超过 50 KiB。
    excluded = [f"outside-{idx:04d}" for idx in range(3000)]
    result = asyncio.run(runtime.execute(query="test", paper_ids=["p", *excluded]))
    output = result.serialize()
    assert result.ok and output == result.data and src.content in output
    assert list(result.meta["citations"]) == ["c1"]
    assert result.meta["diagnostics"]["out_of_scope_paper_ids"] == excluded
    assert "Excluded paper_ids" in output and excluded[-1] not in output and "Output truncated" in output


def test_oversize_scope_notice_does_not_hide_figure_or_no_citation_message():
    runtime = SearchPapersRuntime(search_service=_FakeSearchService([]))
    src = SearchResult(id="faq", knowledge_id="p", knowledge_base_id="kb", chunk_type="faq", content="FAQ")
    output, meta, bindings = runtime._format_evidence_bundle(
        [src], extracted_images=[_figure()], notices=["Excluded paper_ids " + "x" * DEFAULT_TOOL_MAX_BYTES],
        diagnostics=RerankDiagnostics(outcome=RerankOutcome.THRESHOLD_DEGRADED, top_score=.1),
    )
    assert "Excluded paper_ids" in output and "Relevance degraded" in output and "Output truncated" in output
    assert "Figure 1 corresponds to 未核实来源" in output and "No citable passage" in output
    assert not meta and not bindings[0].handles and len(output.encode()) <= DEFAULT_TOOL_MAX_BYTES


def test_truncated_multimodal_source_does_not_leave_an_image_handle():
    async def run():
        url = "https://img.local/figure.png"
        src = ImageSearchResult(
            id="t", knowledge_id="p", knowledge_base_id="kb_papers", chunk_type="text",
            content="Too long " + "文" * 18000, image_info=json.dumps([{"url": url}]),
            matched_images=(MatchedImage(chunk_id="t", knowledge_base_id="kb_papers", url=url),),
        )
        runtime = SearchPapersRuntime(search_service=_FakeSearchService([src]),
                                      config=SearchPapersConfig(default_kb_ids=("kb_papers",), enable_rerank=False))
        result = await runtime.execute(query="figure")
        output, image = result.serialize()
        assert "Output truncated" in output["text"] and "[c1]" not in output["text"]
        assert image["type"] == "image" and "[c1]" not in image["label"]
        assert result.meta["citations"] == {}
        assert not result.meta["images"][0]["handles"] and not result.meta["images"][0]["verified"]

    asyncio.run(run())


def test_merged_single_citable_source_strictly_matches_handle_body():
    """复现并验证缺陷 5：当合并结果仅有 1 个可引用子块时，[c1] 正文绝不混入超出子块的父块文字。"""
    child_src = SearchResult(
        id="child-1",
        knowledge_id="paper-1",
        knowledge_base_id="kb_papers",
        knowledge_title="Self-RAG",
        content="Only the verified child chunk statement.",
        chunk_index=2,
        chunk_type="text",
        source_locators=(SourceLocator(type="pdf", page=4, bbox=(0.1, 0.2, 0.8, 0.3)),),
        score=0.9,
    )
    merged_row = SearchResult(
        id="child-1",
        knowledge_id="paper-1",
        knowledge_base_id="kb_papers",
        knowledge_title="Self-RAG",
        content="EXTRA PARENT CONTEXT OUTSIDE CHILD.\n\nOnly the verified child chunk statement.",
        chunk_index=2,
        chunk_type="text",
        content_rewritten=True,
        citation_sources=(child_src,),
        score=0.9,
    )
    unverified_row = SearchResult(
        id="rewritten-no-sources",
        knowledge_id="paper-2",
        knowledge_base_id="kb_papers",
        knowledge_title="Paper 2",
        content="Expanded text without verified child sources.",
        content_rewritten=True,
        citation_sources=None,
        score=0.8,
    )

    runtime = SearchPapersRuntime(
        search_service=_FakeSearchService([]),
        config=SearchPapersConfig(default_kb_ids=("kb_papers",)),
    )
    text, citations_meta, _ = runtime._format_evidence_and_citations([merged_row, unverified_row])

    # [c1] 严格只含子块正文，绝不出现父块外溢文本
    assert "[c1]" in text
    assert "Only the verified child chunk statement." in text
    assert "EXTRA PARENT CONTEXT OUTSIDE CHILD." not in text
    assert citations_meta["c1"]["text"] == "Only the verified child chunk statement."
    # 无已核实子块的重写结果不得分配 [c2]，必须标注不可引用
    assert "[c2]" not in text
    assert "[Unverified Context — do not cite]" in text
    assert set(citations_meta.keys()) == {"c1"}


def test_multimodal_tool_result_offloaded_by_free_budget_layer(tmp_path: Path):
    """验证缺陷 2 修复：本轮未阅多模态证据在模型首次看图前完整保留图片，回复成为历史后再按历史规则整体落盘。"""
    png_b64 = base64.b64encode(_make_tiny_png(2, 2)).decode("ascii")
    normal_text = "[c1] | Self-RAG | p.4\nSee Figure 1 for PopQA accuracy."
    huge_text = ("A" * 12000) + "\nMIDDLE\n" + ("Z" * 12000)

    current_mm_msg = Message(
        role="tool",
        content=[
            {"type": "text", "text": normal_text},
            {"type": "image", "data": png_b64, "mime_type": "image/png", "label": "检索图表，对应 [c1]（Self-RAG）"},
        ],
        metadata={"tool_call_id": "tc-mm-cur", "tool_name": "search_papers"},
    )
    old_huge_mm_msg = Message(
        role="tool",
        content=[
            {"type": "text", "text": huge_text},
            {"type": "image", "data": png_b64, "mime_type": "image/png", "label": "检索图表，对应 [c0]（Old Paper）"},
        ],
        metadata={"tool_call_id": "tc-mm-old", "tool_name": "search_papers"},
    )

    # 1. 仅含本轮未阅超大文本+图片时：图片必须保留给模型首次看图，仅超大文本本身落盘
    unseen_only = budget_tool_results([old_huge_mm_msg], max_chars=20000, results_dir=tmp_path / "unseen")
    assert isinstance(unseen_only[0].content, list)
    assert unseen_only[0].content[0]["type"] == "text" and "<persisted-output>" in unseen_only[0].content[0]["text"]
    assert unseen_only[0].content[1]["type"] == "image" and unseen_only[0].content[1]["data"] == png_b64

    # 2. 当旧轮多模态结果已被模型看过（其后已有 assistant 回复），而本轮刚返回新的图文证据时：
    #    ContextManager.prepare() 仅落盘历史轮图文，绝不移除本轮未阅图表，OpenAI 转换仍能收到 user(图表) 补图消息！
    async def _check_ctx_and_openai() -> None:
        cm = ContextManager(budget=8000, llm=None, results_dir=tmp_path / "ctx")
        msgs = [
            Message(role="system", content="You are a research assistant."),
            Message(role="user", content="Turn 1"),
            Message(
                role="assistant",
                content="",
                metadata={"tool_calls": [ToolCall(id="tc-mm-old", name="search_papers", args={"query": "old"})]},
            ),
            old_huge_mm_msg,
            Message(role="assistant", content="Turn 1 answered after seeing old figure."),
            Message(role="user", content="Turn 2: inspect Figure 1 in Self-RAG"),
            Message(
                role="assistant",
                content="",
                metadata={"tool_calls": [ToolCall(id="tc-mm-cur", name="search_papers", args={"query": "Self-RAG"})]},
            ),
            current_mm_msg,
        ]
        view = await cm.prepare(msgs)
        assert cm.pending_compaction is not None
        assert cm.pending_compaction.kind == "tool_output"
        # 历史轮 tool(idx=3) 已被整体落盘为纯文本预览 + 图片落盘文件
        assert isinstance(view[3].content, str) and "<persisted-output>" in view[3].content
        assert "Images offloaded: 1" in view[3].content
        assert (tmp_path / "ctx" / "tc-mm-old.txt").is_file()
        assert (tmp_path / "ctx" / "tc-mm-old_img_1.png").is_file()
        # 本轮未阅 tool(idx=7) 完整保留文本与图片块
        assert isinstance(view[7].content, list)
        assert any(p.get("type") == "image" and p.get("data") == png_b64 for p in view[7].content)

        # 经 OpenAI Chat Completions 适配器转换后，本轮图表确实生成 user(图表) 补图消息
        provider = OpenAIProvider(Config(provider="openai", model="gpt-4o", api_key="sk-test"))
        wire = provider._convert_messages(view)
        assert wire[-2]["role"] == "tool" and wire[-2]["tool_call_id"] == "tc-mm-cur"
        assert wire[-1]["role"] == "user" and isinstance(wire[-1]["content"], list)
        assert wire[-1]["content"][0] == {"type": "text", "text": "检索图表，对应 [c1]（Self-RAG）"}
        assert wire[-1]["content"][1] == {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}}

        # 3. 当模型回复完本轮后，current_mm_msg 成为历史结果，再触发 budget_tool_results 会按历史规则连图一起落盘
        after_reply = [*msgs, Message(role="assistant", content="Turn 2 answered [1].")]
        offloaded_hist = budget_tool_results(after_reply, max_chars=2000, results_dir=tmp_path / "hist")
        assert isinstance(offloaded_hist[7].content, str)
        assert "<persisted-output>" in offloaded_hist[7].content
        assert "Images offloaded: 1" in offloaded_hist[7].content
        assert (tmp_path / "hist" / "tc-mm-cur_img_1.png").is_file()
        # 原始消息始终未被就地破坏
        assert isinstance(current_mm_msg.content, list) and len(current_mm_msg.content) == 2

    asyncio.run(_check_ctx_and_openai())


def test_shed_agent_and_rpc_research_profile_end_to_end_streaming_citations(tmp_path: Path):
    """复现并验证缺陷 1：ShedAgent 与 RpcServer 文献模式开箱装配全部组件并执行流式与终态引用渲染。"""

    async def _run() -> None:
        hit = SearchResult(
            id="chunk-rpc-1",
            knowledge_id="paper-sr",
            knowledge_base_id="kb_papers",
            knowledge_title="Self-RAG",
            content="Self-RAG improves factual accuracy on PopQA.",
            score=0.92,
            source_locators=(SourceLocator(type="pdf", page=5, bbox=(0.1, 0.2, 0.8, 0.3)),),
        )
        service = _FakeSearchService([hit])
        knowledge_repo = _FakeKnowledgeRepo(
            [SearchKnowledge(id="paper-sr", knowledge_base_id="kb_papers", title="Self-RAG")]
        )
        runtime = SearchPapersRuntime(
            search_service=service,
            knowledge_repo=knowledge_repo,
            config=SearchPapersConfig(default_kb_ids=("kb_papers",), enable_rerank=False),
        )

        class _SplitCitationLLM:
            def __init__(self) -> None:
                self.calls = 0

            async def achat_stream(self, messages: Sequence[Message], **kwargs: Any):
                self.calls += 1
                if self.calls == 1:
                    # 校验 UserInputHook 注入的 <reader_scope> 已送达模型
                    assert any("<reader_scope>" in m.text_content and "paper-sr" in m.text_content for m in messages if m.role == "user")
                    yield StreamChunk(
                        content="",
                        tool_calls=[
                            ToolCall(
                                id="call-rpc-1",
                                name="search_papers",
                                args={"query": "Self-RAG PopQA accuracy", "paper_ids": ["paper-sr"]},
                            )
                        ],
                    )
                else:
                    # 故意把 [c1] 与无效句柄 [c99] 跨多个增量分片拆断，验证流式引用渲染器
                    for piece in ("Self-RAG 提升了 PopQA 准确率 [", "c", "1] 并验证完毕 [", "c9", "9]。"):
                        yield StreamChunk(content=piece)

        # 1. 验证 ShedAgent.create_research_agent 批处理与流式入口
        session = Session(path=tmp_path / "research.jsonl", cwd=str(tmp_path))
        agent = ShedAgent.create_research_agent(
            workspace=tmp_path,
            llm=_SplitCitationLLM(),
            session=session,
            search_papers_runtime=runtime,
            paper_aliases={"Self-RAG": "paper-sr"},
            auto_load_mcp=False,
        )
        assert "search_papers" in agent.registry._tools
        assert "bash" not in agent.registry._tools
        assert "Intent routing" in (agent.system_prompt or "")

        streamed_deltas: list[str] = []
        final_msg_end: MessageEnd | None = None
        final_agent_end: AgentEnd | None = None
        async for ev in agent.run_stream("查看 @Self-RAG 在 PopQA 上的表现"):
            if isinstance(ev, MessageUpdate) and ev.message.role == "assistant" and ev.chunk and ev.chunk.content:
                streamed_deltas.append(ev.chunk.content)
            elif isinstance(ev, MessageEnd) and ev.message.role == "assistant":
                final_msg_end = ev
            elif isinstance(ev, AgentEnd):
                final_agent_end = ev

        assert "".join(streamed_deltas) == "Self-RAG 提升了 PopQA 准确率 [1] 并验证完毕。"
        assert final_msg_end is not None
        assert final_msg_end.message.content == "Self-RAG 提升了 PopQA 准确率 [1] 并验证完毕。"
        assert final_msg_end.message.metadata["citations"][0]["chunk_id"] == "chunk-rpc-1"
        assert final_msg_end.message.metadata["invalid_citations"] == ["c99"]
        assert final_agent_end is not None
        assert final_agent_end.final_text == "Self-RAG 提升了 PopQA 准确率 [1] 并验证完毕。"

        # 2. 验证 RpcServer 通过 initialize(profile="research") + prompt(readerContext=...) 完整跑通产品入口
        out_buf = io.StringIO()
        rpc_runtime = SearchPapersRuntime(
            search_service=_FakeSearchService([hit]),
            knowledge_repo=knowledge_repo,
            config=SearchPapersConfig(default_kb_ids=("kb_papers",), enable_rerank=False),
        )
        server = RpcServer(
            stdin=io.StringIO(),
            stdout=out_buf,
            stderr=io.StringIO(),
            llm=_SplitCitationLLM(),
            search_papers_runtime=rpc_runtime,
        )
        init_res = await server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {
                    "workspace": str(tmp_path),
                    "profile": "research",
                    "paperAliases": {"Self-RAG": "paper-sr"},
                    "no_session": True,
                },
            }
        )
        assert init_res["result"]["profile"] == "research"
        assert "search_papers" in init_res["result"]["tools"]

        prompt_res = await server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "prompt",
                "params": {
                    "text": "解释这页内容",
                    "readerContext": {"activePaperId": "paper-sr", "activePaperTitle": "Self-RAG", "activePage": 5},
                },
            }
        )
        assert prompt_res["result"]["status"] == "completed"

        events = [
            json.loads(line)["params"]
            for line in out_buf.getvalue().splitlines()
            if json.loads(line).get("method") == "event"
        ]
        event_types = [e["type"] for e in events]
        assert "citations_updated" in event_types
        rpc_deltas = "".join(e["delta"] for e in events if e["type"] == "message_update" and e["message"]["role"] == "assistant")
        assert rpc_deltas == "Self-RAG 提升了 PopQA 准确率 [1] 并验证完毕。"
        rpc_agent_end = next(e for e in events if e["type"] == "agent_end")
        assert rpc_agent_end["final_text"] == "Self-RAG 提升了 PopQA 准确率 [1] 并验证完毕。"
        assert rpc_agent_end["citations"][0]["chunk_id"] == "chunk-rpc-1"
        assert rpc_agent_end["invalidCitations"] == ["c99"]

    asyncio.run(_run())


def test_cli_research_profile_mounts_search_papers_without_manual_runtime(tmp_path: Path, monkeypatch):
    """复现并验证缺陷 1（第二批）：按 CLI 真实入口初始化 RpcServer(default_profile='research') 开箱即挂载 search_papers。"""
    monkeypatch.setenv("MY_AGENT_HOME", str(tmp_path / "home"))
    monkeypatch.delenv("SHED_RESEARCH_RUNTIME_FACTORY", raising=False)
    monkeypatch.delenv("SHED_RESEARCH_KB_IDS", raising=False)

    async def _run() -> None:
        class _DummyLLM:
            config = Config(provider="openai", model="gpt-4o", api_key="sk-test")

            async def achat_stream(self, messages: Sequence[Message], **kwargs: Any):
                yield StreamChunk(content="ok")

        # 与 rpc_server.py:main() 完全一致：仅传 default_profile="research"，不手动注入运行时或工厂
        server = RpcServer(
            stdin=io.StringIO(),
            stdout=io.StringIO(),
            stderr=io.StringIO(),
            llm=_DummyLLM(),
            default_profile="research",
        )
        init_res = await server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"workspace": str(tmp_path), "profile": "research", "no_session": True},
            }
        )
        assert init_res["result"]["profile"] == "research"
        assert "search_papers" in init_res["result"]["tools"]
        assert "bash" not in init_res["result"]["tools"]
        assert server.agent is not None
        assert "parallel focused `search_papers` calls" in (server.agent.system_prompt or "")

        # 校验无检索范围时的错误提示，无需连接数据库。
        tool = server.agent.registry._tools["search_papers"]
        bad_contract = await tool.execute({"query": "中文查询缺少英文关键词"})
        assert not bad_contract.ok
        assert "keyword_query_en" in (bad_contract.error or "")

        unconfigured = await tool.execute({"query": "Self-RAG accuracy", "keyword_query_en": "Self-RAG accuracy"})
        assert not unconfigured.ok
        assert unconfigured.meta["diagnostics"]["configured"] is False
        assert unconfigured.meta["diagnostics"]["error_code"] == "missing_scope"
        assert "SHED_RESEARCH_KB_IDS" in (unconfigured.error or "")

        # 通过环境变量 SHED_RESEARCH_RUNTIME_FACTORY 动态挂载后端检索运行时即可直接返回真实证据
        import sys
        import types

        fake_hit = SearchResult(
            id="env-chunk-1",
            knowledge_id="env-paper-1",
            knowledge_base_id="kb_env",
            knowledge_title="Env Wired Paper",
            content="Loaded via SHED_RESEARCH_RUNTIME_FACTORY.",
            score=0.95,
        )
        fake_mod = types.ModuleType("_shed_test_env_research_factory")

        def _make_env_runtime(workspace: Path, settings: Any, params: dict[str, Any]) -> SearchPapersRuntime:
            return SearchPapersRuntime(
                search_service=_FakeSearchService([fake_hit]),
                config=SearchPapersConfig(default_kb_ids=("kb_env",), enable_rerank=False),
            )

        fake_mod.build_runtime = _make_env_runtime  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "_shed_test_env_research_factory", fake_mod)
        monkeypatch.setenv("SHED_RESEARCH_RUNTIME_FACTORY", "_shed_test_env_research_factory:build_runtime")

        env_ok = await tool.execute({"query": "Env Wired Paper", "keyword_query_en": "Env Wired Paper"})
        assert env_ok.ok
        assert "Loaded via SHED_RESEARCH_RUNTIME_FACTORY." in str(env_ok.data)

        # session_new 与 session_resume 均自动保持 research profile 与 search_papers 工具装配
        new_res = await server.handle_request({"jsonrpc": "2.0", "id": 2, "method": "session_new", "params": {}})
        assert new_res["result"]["profile"] == "research"
        assert "search_papers" in new_res["result"]["tools"]
        assert "bash" not in new_res["result"]["tools"]
        await server.aclose()

    asyncio.run(_run())


def test_reader_context_default_kb_ids_routes_retrieval_to_selected_kb(tmp_path: Path):
    """复现并验证缺陷 3（第二批）：RPC 切换 readerContext.defaultKbIds 实际将检索路由到目标知识库而非默认库。"""

    async def _run() -> None:
        hit_b = SearchResult(
            id="chunk-b1",
            knowledge_id="paper-b",
            knowledge_base_id="reader-b",
            knowledge_title="Reader B Paper",
            content="Evidence exclusively in reader-b.",
            score=0.91,
        )
        service = _FakeSearchService([hit_b])
        runtime = SearchPapersRuntime(
            search_service=service,
            config=SearchPapersConfig(default_kb_ids=("default-a",), enable_rerank=False),
        )

        class _SearchWithoutExplicitKbLLM:
            def __init__(self) -> None:
                self.calls = 0

            async def achat_stream(self, messages: Sequence[Message], **kwargs: Any):
                self.calls += 1
                if self.calls % 2 == 1:
                    # 模型只传 query，不手填 kb_ids / paper_ids，验证运行时自动沿用 readerContext.defaultKbIds
                    yield StreamChunk(
                        content="",
                        tool_calls=[
                            ToolCall(
                                id=f"call-kb-{self.calls}",
                                name="search_papers",
                                args={"query": "Reader B evidence"},
                            )
                        ],
                    )
                else:
                    yield StreamChunk(content="Found [c1].")

        server = RpcServer(
            stdin=io.StringIO(),
            stdout=io.StringIO(),
            stderr=io.StringIO(),
            llm=_SearchWithoutExplicitKbLLM(),
            search_papers_runtime=runtime,
        )
        await server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"workspace": str(tmp_path), "profile": "research", "no_session": True},
            }
        )

        # Turn 1：阅读器切换到 reader-b，假后端必须只查 reader-b 而非 default-a
        await server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "prompt",
                "params": {
                    "text": "查一下方法结论",
                    "readerContext": {"defaultKbIds": ["reader-b"]},
                },
            }
        )
        assert [kb for kb, _ in service.hybrid_calls] == ["reader-b"]

        # Turn 2：阅读器切到 reader-c
        service.hybrid_calls.clear()
        await server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "prompt",
                "params": {
                    "text": "再查一次",
                    "readerContext": {"defaultKbIds": ["reader-c"]},
                },
            }
        )
        assert [kb for kb, _ in service.hybrid_calls] == ["reader-c"]

        # 工具显式传入 kb_ids 参数也应透传并优先覆盖阅读器默认库
        service.hybrid_calls.clear()
        tool = server.agent.registry._tools["search_papers"]
        await tool.execute({"query": "Explicit KB lookup", "kb_ids": ["explicit-d"]})
        assert [kb for kb, _ in service.hybrid_calls] == ["explicit-d"]

    asyncio.run(_run())


def test_year_filter_runs_before_top_k_truncation_and_postgres_tag_filter():
    """复现并验证缺陷 4（第二批）：年份筛选早于 Top-K 截断（K=1 命中 2025 而非被 2020 挤掉），且 PG 仓储直通全库标签筛选。"""

    async def _run() -> None:
        # 场景 A：无前置元数据，K=1，2020 年候选分更高(0.95)且排第一，2025 年候选(0.80)排第二
        hit_2020 = SearchResult(
            id="chunk-2020",
            knowledge_id="paper-2020",
            knowledge_base_id="kb_papers",
            knowledge_title="Legacy 2020 Paper",
            content="Old 2020 result.",
            score=0.95,
            metadata={"year": 2020},
        )
        hit_2025 = SearchResult(
            id="chunk-2025",
            knowledge_id="paper-2025",
            knowledge_base_id="kb_papers",
            knowledge_title="Recent 2025 Paper",
            content="Fresh 2025 breakthrough.",
            score=0.80,
            metadata={"year": 2025},
        )
        runtime_chunk_year = SearchPapersRuntime(
            search_service=_FakeSearchService([hit_2020, hit_2025]),
            config=SearchPapersConfig(default_kb_ids=("kb_papers",), rerank_top_k=1, enable_rerank=False),
        )
        res_a = await runtime_chunk_year.execute(query="breakthrough", year_range=(2024, 2026))
        assert res_a.ok
        assert res_a.meta["diagnostics"]["hit_count"] == 1
        assert res_a.meta["diagnostics"]["filter_status"] == "applied"
        assert "Recent 2025 Paper" in str(res_a.data)
        assert "Legacy 2020 Paper" not in str(res_a.data)

        # 场景 B：chunk 上不带年份，knowledge_repo 仅支持 get_knowledge_by_ids（不支持全库枚举），同样在 Top-K 前回查过滤
        hit_doc_2020 = SearchResult(
            id="c-d-2020",
            knowledge_id="paper-2020",
            knowledge_base_id="kb_papers",
            knowledge_title="Legacy 2020 Paper",
            content="Old 2020 body.",
            score=0.96,
        )
        hit_doc_2025 = SearchResult(
            id="c-d-2025",
            knowledge_id="paper-2025",
            knowledge_base_id="kb_papers",
            knowledge_title="Recent 2025 Paper",
            content="Fresh 2025 body.",
            score=0.75,
        )
        class _BatchOnlyKnowledgeRepo:
            def __init__(self, docs: Sequence[SearchKnowledge]) -> None:
                self._by_id = {d.id: d for d in docs}

            async def get_knowledge_by_ids(self, ids: Sequence[str]) -> list[SearchKnowledge]:
                return [self._by_id[i] for i in ids if i in self._by_id]

        repo_batch_only = _BatchOnlyKnowledgeRepo(
            [
                SearchKnowledge(id="paper-2020", knowledge_base_id="kb_papers", title="Legacy 2020 Paper", metadata={"year": 2020}),
                SearchKnowledge(id="paper-2025", knowledge_base_id="kb_papers", title="Recent 2025 Paper", metadata={"year": 2025}),
            ]
        )
        runtime_doc_year = SearchPapersRuntime(
            search_service=_FakeSearchService([hit_doc_2020, hit_doc_2025]),
            knowledge_repo=repo_batch_only,
            config=SearchPapersConfig(default_kb_ids=("kb_papers",), rerank_top_k=1, enable_rerank=False),
        )
        res_b = await runtime_doc_year.execute(query="fresh body", year_range=(2024, 2026))
        assert res_b.ok
        assert res_b.meta["diagnostics"]["hit_count"] == 1
        assert res_b.meta["diagnostics"]["filter_status"] == "applied"
        assert "Recent 2025 Paper" in str(res_b.data)

        # 场景 C：真实 PostgresSearchResultRepository（模拟 asyncpg Pool）无需外部 tag_resolver 即支持全库标签与年份前置筛选
        from unittest.mock import AsyncMock, Mock
        from shed_agent.RAG.retrieval.postgres_search_result_repository import PostgresSearchResultRepository

        pg_rows = [
            {
                "id": "pg-paper-1",
                "knowledge_base_id": "kb_pg",
                "title": "PG RAG 2025",
                "source": "pdf",
                "parse_status": "completed",
                "metadata": '{"year": 2025}',
                "file_name": "pg_rag.pdf",
                "channel": "web",
                "description": "",
                "custom_metadata": '{"tags": ["rag", "iclr2025"]}',
                "enable_status": "enabled",
                "file_type": "pdf",
            },
            {
                "id": "pg-paper-2",
                "knowledge_base_id": "kb_pg",
                "title": "PG Vision 2021",
                "source": "pdf",
                "parse_status": "completed",
                "metadata": '{"year": 2021}',
                "file_name": "pg_vis.pdf",
                "channel": "web",
                "description": "",
                "custom_metadata": '{"tags": ["vision"]}',
                "enable_status": "enabled",
                "file_type": "pdf",
            },
        ]

        async def _fake_fetch(sql: str, arg: Any) -> list[dict[str, Any]]:
            if "knowledge_base_id = $1" in sql:
                return [r for r in pg_rows if r["knowledge_base_id"] == arg]
            if "id = ANY($1" in sql:
                wanted = set(arg)
                return [
                    {k: v for k, v in r.items() if k not in ("enable_status", "file_type")}
                    for r in pg_rows
                    if r["id"] in wanted
                ]
            return []

        pg_pool = Mock(fetch=AsyncMock(side_effect=_fake_fetch))
        pg_repo = PostgresSearchResultRepository(pg_pool)
        pg_hit = SearchResult(
            id="pg-c1",
            knowledge_id="pg-paper-1",
            knowledge_base_id="kb_pg",
            knowledge_title="PG RAG 2025",
            content="PostgreSQL tag-scoped evidence.",
            score=0.9,
        )
        pg_service = _FakeSearchService([pg_hit])
        pg_runtime = SearchPapersRuntime(
            search_service=pg_service,
            knowledge_repo=pg_repo,
            config=SearchPapersConfig(default_kb_ids=("kb_pg",), rerank_top_k=1, enable_rerank=False),
        )

        # 全库标签命中（无需 tag_resolver）
        tag_ok = await pg_runtime.execute(query="tag scoped evidence", tags=["rag"])
        assert tag_ok.ok
        assert tag_ok.meta["diagnostics"]["filter_status"] == "applied"
        assert tag_ok.meta["diagnostics"]["hit_count"] == 1
        assert pg_service.hybrid_calls[-1][1].knowledge_ids == ("pg-paper-1",)

        # 全库不存在的标签返回 no_matches 而非 unsupported
        tag_miss = await pg_runtime.execute(query="tag scoped evidence", tags=["nonexistent-tag"])
        assert tag_miss.ok
        assert tag_miss.meta["diagnostics"]["filter_status"] == "no_matches"
        assert tag_miss.meta["diagnostics"]["hit_count"] == 0

    asyncio.run(_run())


def test_session_history_and_resume_preserve_rendered_citations_and_locators(tmp_path: Path):
    """复现并验证缺陷 5（第二批）：实时渲染后的 [1] 与结构化 citations 坐标在 session_history 与 session_resume 后完整保留。"""

    async def _run() -> None:
        from shed_agent.paths import AgentPaths

        paths = AgentPaths(home=tmp_path / ".shed-home")
        paths.ensure_directories()

        hit_1 = SearchResult(
            id="chunk-persist-1",
            knowledge_id="paper-p1",
            knowledge_base_id="kb_papers",
            knowledge_title="Self-RAG",
            content="Self-RAG uses reflection tokens to boost citation precision.",
            score=0.93,
            source_locators=(SourceLocator(type="pdf", page=7, bbox=(0.12, 0.25, 0.88, 0.34)),),
        )
        hit_2 = SearchResult(
            id="chunk-persist-2",
            knowledge_id="paper-p2",
            knowledge_base_id="kb_papers",
            knowledge_title="CRAG",
            content="CRAG triggers web fallback on ambiguous retrievals.",
            score=0.91,
            source_locators=(SourceLocator(type="pdf", page=3, bbox=(0.1, 0.2, 0.8, 0.3)),),
        )
        kb_repo = _FakeKnowledgeRepo(
            [
                SearchKnowledge(id="paper-p1", knowledge_base_id="kb_papers", title="Self-RAG"),
                SearchKnowledge(id="paper-p2", knowledge_base_id="kb_papers", title="CRAG"),
            ]
        )

        class _TurnLLM:
            def __init__(self, expected_handle: str, query_text: str) -> None:
                self.calls = 0
                self.expected_handle = expected_handle
                self.query_text = query_text

            async def achat_stream(self, messages: Sequence[Message], **kwargs: Any):
                self.calls += 1
                if self.calls == 1:
                    yield StreamChunk(
                        content="",
                        tool_calls=[
                            ToolCall(
                                id=f"tc-{self.expected_handle}",
                                name="search_papers",
                                args={"query": self.query_text},
                            )
                        ],
                    )
                else:
                    yield StreamChunk(content=f"结论来自论文 [{self.expected_handle}]。")

        # 1. 第一轮在真实落盘的 Session 中完成带引文回答
        runtime_1 = SearchPapersRuntime(
            search_service=_FakeSearchService([hit_1]),
            knowledge_repo=kb_repo,
            config=SearchPapersConfig(default_kb_ids=("kb_papers",), enable_rerank=False),
        )
        server_1 = RpcServer(
            stdin=io.StringIO(),
            stdout=io.StringIO(),
            stderr=io.StringIO(),
            llm=_TurnLLM("c1", "Self-RAG reflection tokens"),
            paths=paths,
            search_papers_runtime=runtime_1,
        )
        init_res = await server_1.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"workspace": str(tmp_path), "profile": "research"},
            }
        )
        session_id = init_res["result"]["session_id"]

        await server_1.handle_request(
            {"jsonrpc": "2.0", "id": 2, "method": "prompt", "params": {"text": "总结 Self-RAG"}}
        )

        # 2. 紧接着调用 session_history：必须展示渲染后的 [1] 与完整 citations 坐标（而非裸 [c1]）
        hist_res = await server_1.handle_request(
            {"jsonrpc": "2.0", "id": 3, "method": "session_history", "params": {}}
        )
        assistant_msgs = [m for m in hist_res["result"]["messages"] if m["role"] == "assistant" and m["content"]]
        assert assistant_msgs[-1]["content"] == "结论来自论文 [1]。"
        hist_cits = assistant_msgs[-1]["metadata"]["citations"]
        assert len(hist_cits) == 1
        assert hist_cits[0]["display_index"] == 1
        assert hist_cits[0]["handle"] == "c1"
        assert hist_cits[0]["chunk_id"] == "chunk-persist-1"
        assert hist_cits[0]["source_locators"] == [{"type": "pdf", "page": 7, "bbox": [0.12, 0.25, 0.88, 0.34]}]

        # 3. 模拟进程重启：新建 RpcServer 通过 session_resume 从 JSONL 恢复会话，验证 [1] 与坐标均完好
        runtime_2 = SearchPapersRuntime(
            search_service=_FakeSearchService([hit_2]),
            knowledge_repo=kb_repo,
            config=SearchPapersConfig(default_kb_ids=("kb_papers",), enable_rerank=False),
        )
        server_2 = RpcServer(
            stdin=io.StringIO(),
            stdout=io.StringIO(),
            stderr=io.StringIO(),
            llm=_TurnLLM("c2", "CRAG web fallback"),
            paths=paths,
            default_profile="research",
            search_papers_runtime=runtime_2,
        )
        resume_res = await server_2.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "session_resume",
                "params": {"session_id": session_id, "workspace": str(tmp_path)},
            }
        )
        assert resume_res["result"]["profile"] == "research"
        assert "search_papers" in resume_res["result"]["tools"]
        resumed_assistants = [m for m in resume_res["result"]["messages"] if m["role"] == "assistant" and m["content"]]
        assert resumed_assistants[-1]["content"] == "结论来自论文 [1]。"
        resumed_cits = resumed_assistants[-1]["metadata"]["citations"]
        assert resumed_cits[0]["display_index"] == 1
        assert resumed_cits[0]["chunk_id"] == "chunk-persist-1"
        assert resumed_cits[0]["source_locators"][0]["page"] == 7

        # 4. 恢复后再发起新回合：旧 c1 已同步记入过期集，新检索必须从 c2 起分配且能正确渲染为新 [1]
        assert server_2.agent is not None and server_2.agent.citation_registry is not None
        assert "c1" in server_2.agent.citation_registry.expired_handles
        await server_2.handle_request(
            {"jsonrpc": "2.0", "id": 5, "method": "prompt", "params": {"text": "再查 CRAG"}}
        )
        hist_after = await server_2.handle_request(
            {"jsonrpc": "2.0", "id": 6, "method": "session_history", "params": {}}
        )
        final_assistants = [m for m in hist_after["result"]["messages"] if m["role"] == "assistant" and m["content"]]
        assert final_assistants[-1]["content"] == "结论来自论文 [1]。"
        assert final_assistants[-1]["metadata"]["citations"][0]["handle"] == "c2"
        assert final_assistants[-1]["metadata"]["citations"][0]["chunk_id"] == "chunk-persist-2"

    asyncio.run(_run())


def test_streaming_citation_renderer_byte_exact_parity_across_all_splits():
    """复现并验证缺陷 6（第二批）：任意分片切分下流式增量拼接与终态渲染严格逐字节一致。"""
    registry = CitationRegistry()
    hit = SearchResult(
        id="c-stream-1",
        knowledge_id="paper-1",
        knowledge_base_id="kb",
        knowledge_title="Self-RAG",
        content="Verified excerpt.",
    )
    h1 = registry.reserve_handle(hit)
    assert h1 == "c1"
    registry.register_entries([CitationEntry.from_search_result(h1, hit, verified=True)])

    def _run_chunks(chunks: Sequence[str]) -> tuple[str, str]:
        renderer = registry.create_stream_renderer()
        emitted = [renderer.feed(piece) for piece in chunks]
        emitted.append(renderer.flush())
        final = renderer.finalize()
        return "".join(emitted), final.text

    # 直接复现报告中的精确反例：["X ", "[c99]", " Y"]
    streamed, final_text = _run_chunks(["X ", "[c99]", " Y"])
    assert streamed == "X Y"
    assert final_text == "X Y"
    assert streamed == registry.validate_and_render("X [c99] Y").text

    # 覆盖多类边界文本，对逐字符切分与所有 2 段/3 段切分点穷举校验字节级一致
    cases = [
        ("X [c99] Y", "X Y"),
        ("X [c99]。", "X。"),
        ("X [c99] [c98] Y", "X Y"),
        ("X [c1] [c99] Y", "X [1] Y"),
        ("X [c99] [c1] Y", "X [1] Y"),
        ("[c99] Y", "Y"),
        ("X [c99]", "X"),
        ("X [c99]\nY", "X\nY"),
        ("X\n[c99] Y", "X\nY"),
        ("X  Y [c99]", "X  Y"),  # 远离剥离点的合法双空格保持原样
        ("X [c99] [not_a_handle]", "X [not_a_handle]"),
    ]
    for sample, expected in cases:
        baseline = registry.validate_and_render(sample).text
        assert baseline == expected, f"sample={sample!r} expected={expected!r} got={baseline!r}"

        # 1. 逐字符流式切分
        char_streamed, char_final = _run_chunks(list(sample))
        assert char_streamed == expected and char_final == expected

        # 2. 穷举全部双切分点 (i, j)
        n = len(sample)
        for i in range(1, n):
            for j in range(i + 1, n):
                s_out, f_out = _run_chunks([sample[:i], sample[i:j], sample[j:]])
                assert s_out == expected and f_out == expected, (
                    f"split mismatch on {sample!r} at ({i}, {j}): streamed={s_out!r} final={f_out!r}"
                )


def test_queued_followup_does_not_mutate_inflight_reader_scope(tmp_path: Path):
    """复现并验证第三批缺陷 1：正在执行的轮次固定自身阅读器作用域，排队 followUp 在出队时才切换至新库。"""

    async def _run() -> None:
        hit_a = SearchResult(
            id="chunk-a",
            knowledge_id="paper-a",
            knowledge_base_id="kb-A",
            knowledge_title="Paper A",
            content="Result from kb-A.",
            score=0.92,
        )
        hit_b = SearchResult(
            id="chunk-b",
            knowledge_id="paper-b",
            knowledge_base_id="kb-B",
            knowledge_title="Paper B",
            content="Result from kb-B.",
            score=0.91,
        )
        service = _FakeSearchService([hit_a, hit_b])
        runtime = SearchPapersRuntime(
            search_service=service,
            config=SearchPapersConfig(default_kb_ids=("default-kb",), enable_rerank=False),
        )

        turn1_started = asyncio.Event()
        release_turn1 = asyncio.Event()
        seen_user_messages: list[str] = []

        class _CoordinatedLLM:
            def __init__(self) -> None:
                self.calls = 0

            async def achat_stream(self, messages: Sequence[Message], **kwargs: Any):
                self.calls += 1
                user_texts = [m.text_content for m in messages if m.role == "user"]
                if user_texts:
                    seen_user_messages.append(user_texts[-1])
                if self.calls == 1:
                    # 通知外部测试：第一轮已进入模型推理，此时并发插入 followUp(kb-B)
                    turn1_started.set()
                    await release_turn1.wait()
                    yield StreamChunk(
                        content="",
                        tool_calls=[
                            ToolCall(id="tc-turn1", name="search_papers", args={"query": "first turn query"})
                        ],
                    )
                elif self.calls == 2:
                    yield StreamChunk(content="Turn 1 done [c1].")
                elif self.calls == 3:
                    # 第二轮 followUp 出队后的首次模型调用
                    yield StreamChunk(
                        content="",
                        tool_calls=[
                            ToolCall(id="tc-turn2", name="search_papers", args={"query": "second turn followup"})
                        ],
                    )
                else:
                    yield StreamChunk(content="Turn 2 done [c2].")

        server = RpcServer(
            stdin=io.StringIO(),
            stdout=io.StringIO(),
            stderr=io.StringIO(),
            llm=_CoordinatedLLM(),
            search_papers_runtime=runtime,
        )
        await server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"workspace": str(tmp_path), "profile": "research", "no_session": True},
            }
        )

        # 启动第一轮（限定 kb-A）
        turn1_task = asyncio.create_task(
            server.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "prompt",
                    "params": {
                        "text": "第一轮检索",
                        "readerContext": {"defaultKbIds": ["kb-A"]},
                    },
                }
            )
        )
        await turn1_started.wait()

        # 在第一轮执行期间以 followUp 排队第二轮并切换至 kb-B
        queued_res = await server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "prompt",
                "params": {
                    "text": "第二轮追问",
                    "streamingBehavior": "followUp",
                    "readerContext": {"defaultKbIds": ["kb-B"]},
                },
            }
        )
        assert queued_res["result"]["action"] == "queued"

        # 放行第一轮，等待两轮依次执行结束
        release_turn1.set()
        turn1_res = await turn1_task
        assert turn1_res["result"]["status"] == "completed"

        # 第一轮必须查 kb-A，第二轮 followUp 出队后必须查 kb-B
        assert [kb for kb, _ in service.hybrid_calls] == ["kb-A", "kb-B"]
        # 第二轮出队消息中也正确注入了指向 kb-B 的 <reader_scope>
        assert any("第二轮追问" in text and "kb-B" in text for text in seen_user_messages)

    asyncio.run(_run())


def test_steering_message_after_tool_result_preserves_unseen_multimodal_images(tmp_path: Path):
    """复现并验证第三批缺陷 2：在未阅工具图文结果后插入 steering 用户消息时，免费压缩层绝不移除未阅图表。"""

    async def _run() -> None:
        png_b64 = base64.b64encode(_make_tiny_png(2, 2)).decode("ascii")
        huge_old_text = ("A" * 12000) + "\nOLD\n" + ("Z" * 12000)
        old_mm_tool = Message(
            role="tool",
            content=[
                {"type": "text", "text": huge_old_text},
                {"type": "image", "data": png_b64, "mime_type": "image/png", "label": "检索图表，对应 [c0]（Old）"},
            ],
            metadata={"tool_call_id": "tc-old", "tool_name": "search_papers"},
        )
        cur_mm_tool = Message(
            role="tool",
            content=[
                {"type": "text", "text": "[c1] | Self-RAG | p.4\nFigure 1 shows accuracy."},
                {"type": "image", "data": png_b64, "mime_type": "image/png", "label": "检索图表，对应 [c1]（Self-RAG）"},
            ],
            metadata={"tool_call_id": "tc-cur", "tool_name": "search_papers"},
        )
        steering_user_msg = Message(role="user", content="顺便重点对比一下图 1 的横轴范围。")

        cm = ContextManager(budget=8000, llm=None, results_dir=tmp_path / "steer_ctx")
        msgs = [
            Message(role="system", content="You are a research assistant."),
            Message(role="user", content="Turn 1"),
            Message(
                role="assistant",
                content="",
                metadata={"tool_calls": [ToolCall(id="tc-old", name="search_papers", args={"query": "old"})]},
            ),
            old_mm_tool,
            Message(role="assistant", content="Turn 1 answered."),
            Message(role="user", content="Turn 2: inspect Figure 1"),
            Message(
                role="assistant",
                content="",
                metadata={"tool_calls": [ToolCall(id="tc-cur", name="search_papers", args={"query": "Self-RAG"})]},
            ),
            cur_mm_tool,
            steering_user_msg,
        ]
        view = await cm.prepare(msgs)
        assert cm.pending_compaction is not None
        assert cm.pending_compaction.kind == "tool_output"
        # 历史已阅（位于 assistant 之前）的 old_mm_tool 被整体落盘
        assert isinstance(view[3].content, str) and "<persisted-output>" in view[3].content
        # 尚未送交模型的 cur_mm_tool 虽然紧跟 steering 用户消息，但仍位于最后一条 assistant 之后，必须保留图片
        assert isinstance(view[7].content, list)
        assert any(p.get("type") == "image" and p.get("data") == png_b64 for p in view[7].content)
        assert view[8].role == "user" and "横轴范围" in view[8].text_content

        # OpenAI 适配器转换后必须同时保留 tool 文本、user(图表) 补图消息与随后的 steering user 消息
        provider = OpenAIProvider(Config(provider="openai", model="gpt-4o", api_key="sk-test"))
        wire = provider._convert_messages(view)
        assert wire[-3]["role"] == "tool" and wire[-3]["tool_call_id"] == "tc-cur"
        assert wire[-2]["role"] == "user" and isinstance(wire[-2]["content"], list)
        assert wire[-2]["content"][0] == {"type": "text", "text": "检索图表，对应 [c1]（Self-RAG）"}
        assert wire[-2]["content"][1] == {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{png_b64}"}}
        assert wire[-1] == {"role": "user", "content": "顺便重点对比一下图 1 的横轴范围。"}

        # 一旦模型看完图表并回复了 assistant，后续再触发预算落盘则按历史结果整体落盘
        after_reply = [*msgs, Message(role="assistant", content="已结合图 1 与横轴范围回答 [1]。")]
        offloaded = budget_tool_results(after_reply, max_chars=2000, results_dir=tmp_path / "after")
        assert isinstance(offloaded[7].content, str) and "Images offloaded: 1" in offloaded[7].content

    asyncio.run(_run())


def test_lazy_runtime_concurrent_parallel_calls_initialize_backend_once():
    """复现并验证第三批缺陷 3：首次并行调用 search_papers 共享同一次异步后端初始化，绝不重复建连或覆盖实例。"""
    from shed_agent.tools.search_papers import LazySearchPapersRuntime

    async def _run() -> None:
        init_calls = 0
        created_instances: list[SearchPapersRuntime] = []

        async def _slow_loader() -> SearchPapersRuntime:
            nonlocal init_calls
            init_calls += 1
            await asyncio.sleep(0.05)
            hit = SearchResult(
                id="chunk-p1",
                knowledge_id="paper-p1",
                knowledge_base_id="kb_shared",
                knowledge_title="Shared Paper",
                content="Shared backend evidence.",
                score=0.9,
            )
            rt = SearchPapersRuntime(
                search_service=_FakeSearchService([hit]),
                config=SearchPapersConfig(default_kb_ids=("kb_shared",), enable_rerank=False),
            )
            created_instances.append(rt)
            return rt

        lazy = LazySearchPapersRuntime(loader=_slow_loader)
        r1, r2, r3 = await asyncio.gather(
            lazy.execute(query="parallel query one", keyword_query_en="parallel query one"),
            lazy.execute(query="parallel query two", keyword_query_en="parallel query two"),
            lazy.execute(query="parallel query three", keyword_query_en="parallel query three"),
        )
        assert r1.ok and r2.ok and r3.ok
        assert init_calls == 1
        assert len(created_instances) == 1
        assert lazy._delegate is created_instances[0]

    asyncio.run(_run())


def test_merged_result_multiple_figures_bind_individual_chunk_handles():
    """复现并验证第三批缺陷 4：同一合并结果中的多张跨页图表各自按原始 chunk_id 绑定对应单个句柄。"""

    async def _run() -> None:
        png_p1 = _make_tiny_png(2, 2)
        png_p2 = _make_tiny_png(3, 3)
        b64_p1 = base64.b64encode(png_p1).decode("ascii")
        b64_p2 = base64.b64encode(png_p2).decode("ascii")

        src_p1 = ImageSearchResult(
            id="chunk-fig-p1",
            knowledge_id="paper-multi",
            knowledge_base_id="kb_papers",
            knowledge_title="Multi-Figure Paper",
            content="Page 1 architecture overview figure.",
            chunk_index=1,
            chunk_type="image_vector",
            image_info=json.dumps([{"url": "https://img.local/fig1.png", "caption": "Fig 1 on page 1"}]),
            source_locators=(SourceLocator(type="pdf", page=1, bbox=(0.1, 0.1, 0.9, 0.4)),),
            score=0.92,
        )
        src_p2 = ImageSearchResult(
            id="chunk-fig-p2",
            knowledge_id="paper-multi",
            knowledge_base_id="kb_papers",
            knowledge_title="Multi-Figure Paper",
            content="Page 2 ablation curves figure.",
            chunk_index=2,
            chunk_type="image_vector",
            image_info=json.dumps([{"url": "https://img.local/fig2.png", "caption": "Fig 2 on page 2"}]),
            source_locators=(SourceLocator(type="pdf", page=2, bbox=(0.1, 0.2, 0.9, 0.5)),),
            score=0.89,
        )
        # 同时通过真实 PluginMerge + chunk_repo 合并两个连续跨页图块（chunk_index=1 & 2），
        # 验证真实合并管线 attach_citation_sources 拆分出 [c1] (p.1) 与 [c2] (p.2) 后，两张图各自精准绑定！
        chunk_repo = _FakeChunkRepo(
            [
                SearchChunk(
                    source=CitationSource(
                        chunk_id="chunk-fig-p1",
                        knowledge_id="paper-multi",
                        knowledge_base_id="kb_papers",
                        text="Page 1 architecture overview figure.",
                        chunk_index=1,
                        chunk_type="image_vector",
                        image_info=json.dumps([{"url": "https://img.local/fig1.png", "caption": "Fig 1 on page 1"}]),
                        source_locators=(SourceLocator(type="pdf", page=1, bbox=(0.1, 0.1, 0.9, 0.4)),),
                    )
                ),
                SearchChunk(
                    source=CitationSource(
                        chunk_id="chunk-fig-p2",
                        knowledge_id="paper-multi",
                        knowledge_base_id="kb_papers",
                        text="Page 2 ablation curves figure.",
                        chunk_index=2,
                        chunk_type="image_vector",
                        image_info=json.dumps([{"url": "https://img.local/fig2.png", "caption": "Fig 2 on page 2"}]),
                        source_locators=(SourceLocator(type="pdf", page=2, bbox=(0.1, 0.2, 0.9, 0.5)),),
                    )
                ),
            ]
        )

        async def _read_image(row: SearchResult) -> bytes:
            if row.id == "chunk-fig-p1":
                return png_p1
            return png_p2

        runtime_merge = SearchPapersRuntime(
            search_service=_FakeSearchService([src_p1, src_p2]),
            chunk_repo=chunk_repo,
            image_reader=_read_image,
            config=SearchPapersConfig(default_kb_ids=("kb_papers",), enable_rerank=False),
        )
        res_merged_pipeline = await runtime_merge.execute(query="compare page 1 and page 2 figures via merge")
        assert res_merged_pipeline.ok and isinstance(res_merged_pipeline.data, list)
        merged_text = res_merged_pipeline.data[0]["text"]
        assert "- Figure 1 corresponds to [c1] (Multi-Figure Paper)" in merged_text
        assert "- Figure 2 corresponds to [c2] (Multi-Figure Paper)" in merged_text
        assert "[c1], [c2]" not in merged_text

        merged_hit = ImageSearchResult(
            id="chunk-fig-p1",
            knowledge_id="paper-multi",
            knowledge_base_id="kb_papers",
            knowledge_title="Multi-Figure Paper",
            content="Merged page 1 + page 2 figures.",
            chunk_index=1,
            chunk_type="image_vector",
            content_rewritten=True,
            citation_sources=(src_p1, src_p2),
            matched_images=(
                MatchedImage(chunk_id="chunk-fig-p1", knowledge_base_id="kb_papers", url="https://img.local/fig1.png"),
                MatchedImage(chunk_id="chunk-fig-p2", knowledge_base_id="kb_papers", url="https://img.local/fig2.png"),
            ),
            score=0.92,
        )

        runtime = SearchPapersRuntime(
            search_service=_FakeSearchService([merged_hit]),
            image_reader=_read_image,
            config=SearchPapersConfig(default_kb_ids=("kb_papers",), enable_rerank=False),
        )
        res = await runtime.execute(query="compare page 1 and page 2 figures")
        assert res.ok
        assert isinstance(res.data, list)
        text_part = res.data[0]["text"]
        img_parts = [p for p in res.data[1:] if p.get("type") == "image"]
        assert len(img_parts) == 2

        # 图 1 只绑 [c1]（第 1 页），图 2 只绑 [c2]（第 2 页），绝不把 [c1], [c2] 同时绑给两张图
        assert "- Figure 1 corresponds to [c1] (Multi-Figure Paper)" in text_part
        assert "- Figure 2 corresponds to [c2] (Multi-Figure Paper)" in text_part
        assert "[c1], [c2]" not in text_part
        assert img_parts[0]["label"] == "检索图表，对应 [c1]（Multi-Figure Paper）"
        assert img_parts[1]["label"] == "检索图表，对应 [c2]（Multi-Figure Paper）"
        assert res.meta["images"][0]["chunk_id"] == "chunk-fig-p1"
        assert res.meta["images"][1]["chunk_id"] == "chunk-fig-p2"

        # 确认经 OpenAI 适配器转换后的补图消息也精准一对一绑定
        provider = OpenAIProvider(Config(provider="openai", model="gpt-4o", api_key="sk-test"))
        wire = provider._convert_messages(
            [
                Message(role="user", content="Compare figures"),
                Message(
                    role="assistant",
                    content="",
                    metadata={"tool_calls": [ToolCall(id="tc-fig", name="search_papers", args={"query": "figures"})]},
                ),
                Message(role="tool", content=res.data, metadata={"tool_call_id": "tc-fig", "tool_name": "search_papers"}),
            ]
        )
        supplement = wire[-1]["content"]
        assert supplement[0] == {"type": "text", "text": "检索图表，对应 [c1]（Multi-Figure Paper）"}
        assert supplement[1]["image_url"]["url"] == f"data:image/png;base64,{b64_p1}"
        assert supplement[2] == {"type": "text", "text": "检索图表，对应 [c2]（Multi-Figure Paper）"}
        assert supplement[3]["image_url"]["url"] == f"data:image/png;base64,{b64_p2}"

    asyncio.run(_run())


def test_display_only_citation_metadata_excluded_from_context_budget(tmp_path: Path):
    """复现并验证第三批缺陷 5：仅用于展示和历史恢复的 citations 元数据不计入模型上下文预算，不会误触发压缩。"""
    from shed_core.context import _chars_of, estimate_tokens

    plain_assistant = Message(role="assistant", content="Self-RAG 显著提升了引用准确率 [1]。")
    cited_assistant = Message(
        role="assistant",
        content="Self-RAG 显著提升了引用准确率 [1]。",
        metadata={
            "citations": [
                {
                    "display_index": 1,
                    "handle": "c1",
                    "chunk_id": "chunk-long-1",
                    "paper_id": "paper-sr",
                    "knowledge_id": "paper-sr",
                    "knowledge_base_id": "kb_papers",
                    "title": "Self-RAG",
                    "text": "VERY LONG EVIDENCE PASSAGE " * 800,
                    "source_locators": [{"type": "pdf", "page": 4, "bbox": [0.1, 0.2, 0.8, 0.3]}],
                }
            ],
            "invalid_citations": ["c99"],
            "expired_citations": ["c0"],
        },
    )

    # 1. OpenAI 实际出站消息完全一致，且 Token 与字符预算估算必须严格相等（绝不虚增数千 tokens）
    provider = OpenAIProvider(Config(provider="openai", model="gpt-4o", api_key="sk-test"))
    assert provider._convert_messages([plain_assistant]) == provider._convert_messages([cited_assistant])
    assert _chars_of([cited_assistant]) == _chars_of([plain_assistant])
    assert estimate_tokens([cited_assistant]) == estimate_tokens([plain_assistant])
    assert estimate_tokens([cited_assistant]) < 100

    # 2. 在 500 token 预算下，带长证据 citations 的历史回答不会误触 80% 压缩门控
    async def _check_no_spurious_compaction() -> None:
        cm = ContextManager(budget=500, llm=None, results_dir=tmp_path / "budget")
        msgs = [
            Message(role="system", content="You are a research assistant."),
            Message(role="user", content="Self-RAG 表现如何？"),
            cited_assistant,
        ]
        view = await cm.prepare(msgs)
        assert cm.pending_compaction is None
        assert len(view) == 3

    asyncio.run(_check_no_spurious_compaction())


def test_summary_compaction_preserves_unseen_multimodal_images_with_steering(tmp_path: Path):
    """复现并验证第四批缺陷 1：3 张未阅图表 + steering 消息在 5000/8000 token 窗口下，摘要压缩切点绝不越过未阅工具组。"""
    from shed_llm import Response

    async def _run() -> None:
        png_1 = base64.b64encode(_make_tiny_png(2, 2)).decode("ascii")
        png_2 = base64.b64encode(_make_tiny_png(3, 2)).decode("ascii")
        png_3 = base64.b64encode(_make_tiny_png(2, 3)).decode("ascii")

        class _FakeSummarizerLLM:
            async def achat(self, messages: Sequence[Message], **kwargs: Any) -> Response:
                return Response(
                    content="<analysis>ok</analysis><summary>## Goal\nShort history summary.</summary>",
                    model="fake-summarizer",
                    usage={"prompt_tokens": 50, "completion_tokens": 20},
                )

        unseen_3_img_tool = Message(
            role="tool",
            content=[
                {"type": "text", "text": "[c1] | Paper\nSee Figures 1-3."},
                {"type": "image", "data": png_1, "mime_type": "image/png", "label": "检索图表，对应 [c1]（Fig 1）"},
                {"type": "image", "data": png_2, "mime_type": "image/png", "label": "检索图表，对应 [c1]（Fig 2）"},
                {"type": "image", "data": png_3, "mime_type": "image/png", "label": "检索图表，对应 [c1]（Fig 3）"},
            ],
            metadata={"tool_call_id": "tc-3img", "tool_name": "search_papers"},
        )
        base_msgs = [
            Message(role="system", content="You are a research assistant."),
            Message(role="user", content="Turn 1 history " + ("H" * 3000)),
            Message(role="assistant", content="Turn 1 reply " + ("R" * 3000)),
            Message(role="user", content="Turn 2: inspect figures"),
            Message(
                role="assistant",
                content="",
                metadata={"tool_calls": [ToolCall(id="tc-3img", name="search_papers", args={"query": "figures"})]},
            ),
            unseen_3_img_tool,
            Message(role="user", content="请结合三张图比较趋势"),  # steering 消息排在工具结果后
        ]

        provider = OpenAIProvider(Config(provider="openai", model="gpt-4o", api_key="sk-test"))

        # 场景 A：5000 token 窗口（compaction_target=3000），原始历史 + 3 张未阅图总计 > 9000 tokens；
        # 3 张未阅图本身占 ~3600 tokens（>60% 目标但 <=5000 窗口）：必须折叠旧历史并提交可放进窗口的兜底摘要，
        # 既保住全部 3 张未阅图与 steering，又不退回超预算完整历史！
        from shed_core.context import estimate_tokens

        huge_history_msgs = [
            Message(role="system", content="You are a research assistant."),
            Message(role="user", content="Turn 1 history " + ("H" * 12000)),
            Message(role="assistant", content="Turn 1 reply " + ("R" * 12000)),
            Message(role="user", content="Turn 2: inspect figures"),
            Message(
                role="assistant",
                content="",
                metadata={"tool_calls": [ToolCall(id="tc-3img", name="search_papers", args={"query": "figures"})]},
            ),
            unseen_3_img_tool,
            Message(role="user", content="请结合三张图比较趋势"),  # steering 消息排在工具结果后
        ]
        assert estimate_tokens(huge_history_msgs) > 9000

        cm_5k = ContextManager(
            budget=5000,
            keep_recent_tokens=1000,
            llm=_FakeSummarizerLLM(),
            results_dir=tmp_path / "ctx5k",
        )
        view_5k = await cm_5k.prepare(huge_history_msgs)
        assert cm_5k.pending_compaction is not None
        assert cm_5k.pending_compaction.kind == "llm_summary"
        assert estimate_tokens(view_5k) <= 5000
        wire_5k = provider._convert_messages(view_5k)
        img_urls_5k = [
            part["image_url"]["url"]
            for m in wire_5k
            if isinstance(m.get("content"), list)
            for part in m["content"]
            if isinstance(part, dict) and part.get("type") == "image_url"
        ]
        assert len(img_urls_5k) == 3
        assert wire_5k[-1] == {"role": "user", "content": "请结合三张图比较趋势"}

        # 场景 A2：3500 token 窗口连 3 张未阅图自身（~3600）都放不下时，依然保护未阅图不被切掉
        cm_tiny = ContextManager(
            budget=3500,
            keep_recent_tokens=1000,
            llm=_FakeSummarizerLLM(),
            results_dir=tmp_path / "ctx3500",
        )
        view_tiny = await cm_tiny.prepare(base_msgs)
        assert cm_tiny.pending_compaction is None
        wire_tiny = provider._convert_messages(view_tiny)
        img_urls_tiny = [
            part["image_url"]["url"]
            for m in wire_tiny
            if isinstance(m.get("content"), list)
            for part in m["content"]
            if isinstance(part, dict) and part.get("type") == "image_url"
        ]
        assert len(img_urls_tiny) == 3

        # 场景 A3：首次摘要已产出 ~4000 tokens 的窗口内候选（保留 3 图），因存在可继续推进的前置历史而触发重试，
        # 第二次摘要抛错或返回空文本时均须采用已通过窗口校验的候选，绝不退回 ~10000 tokens 原始历史！
        multi_turn_huge_msgs = [
            Message(role="system", content="You are a research assistant."),
            Message(role="user", content="Turn 1 history " + ("H" * 12000)),
            Message(role="assistant", content="Turn 1 reply " + ("R" * 12000)),
            Message(role="user", content="Turn 2 middle " + ("M" * 800)),
            Message(role="assistant", content="Turn 2 reply " + ("N" * 800)),
            Message(role="user", content="Turn 3: inspect figures"),
            Message(
                role="assistant",
                content="",
                metadata={"tool_calls": [ToolCall(id="tc-3img", name="search_papers", args={"query": "figures"})]},
            ),
            unseen_3_img_tool,
            Message(role="user", content="请结合三张图比较趋势"),
        ]
        assert estimate_tokens(multi_turn_huge_msgs) > 9500

        for retry_failure_mode in ("error", "empty"):
            class _FailOnSecondAttemptLLM:
                def __init__(self, mode: str) -> None:
                    self.calls = 0
                    self.mode = mode

                async def achat(self, messages: Sequence[Message], **kwargs: Any) -> Response:
                    self.calls += 1
                    if self.calls == 1:
                        return Response(
                            content="<summary>## Goal\nCompact first summary.</summary>",
                            model="fake-summarizer",
                            usage={"prompt_tokens": 50, "completion_tokens": 20},
                        )
                    if self.mode == "error":
                        raise RuntimeError("transient summarizer error")
                    return Response(content="   ", model="fake-summarizer", usage={"prompt_tokens": 10, "completion_tokens": 0})

            flaky_llm = _FailOnSecondAttemptLLM(retry_failure_mode)
            cm_retry = ContextManager(
                budget=5000,
                keep_recent_tokens=3800,
                llm=flaky_llm,
                results_dir=tmp_path / f"ctx_retry_{retry_failure_mode}",
            )
            view_retry = await cm_retry.prepare(multi_turn_huge_msgs)
            assert flaky_llm.calls == 2, f"expected retry attempt in mode={retry_failure_mode}"
            assert cm_retry.pending_compaction is not None
            assert cm_retry.pending_compaction.kind == "llm_summary"
            assert estimate_tokens(view_retry) <= 5000
            wire_retry = provider._convert_messages(view_retry)
            img_urls_retry = [
                part["image_url"]["url"]
                for m in wire_retry
                if isinstance(m.get("content"), list)
                for part in m["content"]
                if isinstance(part, dict) and part.get("type") == "image_url"
            ]
            assert len(img_urls_retry) == 3

        # 场景 A4：免费压缩层已将历史超长工具输出压到 <=5000 窗口内（>60% 目标 3000）并保留 3 张未阅图；
        # 当 prepare 继续请求 LLM 摘要但首次摘要抛错或返回空文本时，必须回落采用该免费压缩候选，
        # 绝不丢弃免费压缩成果退回 >10000 tokens 原始历史！
        free_fallback_msgs = [
            Message(role="system", content="You are a research assistant."),
            Message(role="user", content="Turn 1: read huge log"),
            Message(
                role="assistant",
                content="",
                metadata={"tool_calls": [ToolCall(id="tc-old-log", name="search_papers", args={"query": "old log"})]},
            ),
            Message(
                role="tool",
                content=("LOG_HEAD\n" + ("L" * 26000) + "\nLOG_TAIL"),
                metadata={"tool_call_id": "tc-old-log", "tool_name": "search_papers"},
            ),
            Message(role="assistant", content="Turn 1 summarized."),
            Message(role="user", content="Turn 2: inspect figures"),
            Message(
                role="assistant",
                content="",
                metadata={"tool_calls": [ToolCall(id="tc-3img", name="search_papers", args={"query": "figures"})]},
            ),
            unseen_3_img_tool,
            Message(role="user", content="请结合三张图比较趋势"),
        ]
        assert estimate_tokens(free_fallback_msgs) > 10000

        for first_failure_mode in ("error", "empty"):
            class _FailImmediatelyLLM:
                def __init__(self, mode: str) -> None:
                    self.calls = 0
                    self.mode = mode

                async def achat(self, messages: Sequence[Message], **kwargs: Any) -> Response:
                    self.calls += 1
                    if self.mode == "error":
                        raise RuntimeError("summarizer unavailable on first attempt")
                    return Response(content="", model="fake-summarizer", usage={"prompt_tokens": 10, "completion_tokens": 0})

            fail_llm = _FailImmediatelyLLM(first_failure_mode)
            cm_free_fb = ContextManager(
                budget=5000,
                keep_recent_tokens=1000,
                llm=fail_llm,
                results_dir=tmp_path / f"ctx_free_fb_{first_failure_mode}",
            )
            view_free_fb = await cm_free_fb.prepare(free_fallback_msgs)
            assert fail_llm.calls >= 1
            assert cm_free_fb.pending_compaction is not None
            assert cm_free_fb.pending_compaction.kind == "tool_output"
            assert estimate_tokens(view_free_fb) <= 5000
            assert "<persisted-output>" in view_free_fb[3].text_content
            wire_free_fb = provider._convert_messages(view_free_fb)
            img_urls_free_fb = [
                part["image_url"]["url"]
                for m in wire_free_fb
                if isinstance(m.get("content"), list)
                for part in m["content"]
                if isinstance(part, dict) and part.get("type") == "image_url"
            ]
            assert len(img_urls_free_fb) == 3

        # 场景 B：8000 token 窗口（compaction_target=4800），历史部分可被摘要折叠，但 3 张未阅图与 steering 必须完整保留
        long_history_msgs = [
            Message(role="system", content="You are a research assistant."),
            Message(role="user", content="Old turn 1 " + ("H" * 8000)),
            Message(role="assistant", content="Old reply 1 " + ("R" * 8000)),
            Message(role="user", content="Turn 2: inspect figures"),
            Message(
                role="assistant",
                content="",
                metadata={"tool_calls": [ToolCall(id="tc-3img", name="search_papers", args={"query": "figures"})]},
            ),
            unseen_3_img_tool,
            Message(role="user", content="请结合三张图比较趋势"),
        ]
        cm_8k = ContextManager(
            budget=8000,
            keep_recent_tokens=1000,
            llm=_FakeSummarizerLLM(),
            results_dir=tmp_path / "ctx8k",
        )
        view_8k = await cm_8k.prepare(long_history_msgs)
        assert cm_8k.pending_compaction is not None
        assert cm_8k.pending_compaction.kind == "llm_summary"
        wire_8k = provider._convert_messages(view_8k)
        img_urls_8k = [
            part["image_url"]["url"]
            for m in wire_8k
            if isinstance(m.get("content"), list)
            for part in m["content"]
            if isinstance(part, dict) and part.get("type") == "image_url"
        ]
        assert len(img_urls_8k) == 3
        assert wire_8k[-1] == {"role": "user", "content": "请结合三张图比较趋势"}

        # 场景 C：模型回复后 3 张图已成为已阅历史，再触发压缩即可正常按历史规则落盘
        after_seen = [*base_msgs, Message(role="assistant", content="三张图均呈上升趋势 [1]。")]
        cm_after = ContextManager(
            budget=5000,
            keep_recent_tokens=1000,
            llm=_FakeSummarizerLLM(),
            results_dir=tmp_path / "ctx_after",
        )
        view_after = await cm_after.prepare(after_seen)
        assert cm_after.pending_compaction is not None
        wire_after = provider._convert_messages(view_after)
        img_urls_after = [
            part["image_url"]["url"]
            for m in wire_after
            if isinstance(m.get("content"), list)
            for part in m["content"]
            if isinstance(part, dict) and part.get("type") == "image_url"
        ]
        assert len(img_urls_after) == 0

    asyncio.run(_run())


def test_followup_mode_all_isolates_distinct_reader_scopes_across_batched_followups(tmp_path: Path):
    """复现并验证第四批缺陷 2：followup_mode='all' 下不同库的排队追问自动按作用域分批隔离，同库追问仍合批出队。"""

    async def _run() -> None:
        hits = [
            SearchResult(id="c-a", knowledge_id="p-a", knowledge_base_id="kb-A", knowledge_title="Paper A", content="A", score=0.9),
            SearchResult(id="c-b", knowledge_id="p-b", knowledge_base_id="kb-B", knowledge_title="Paper B", content="B", score=0.9),
            SearchResult(id="c-c", knowledge_id="p-c", knowledge_base_id="kb-C", knowledge_title="Paper C", content="C", score=0.9),
        ]
        service = _FakeSearchService(hits)
        runtime = SearchPapersRuntime(
            search_service=service,
            config=SearchPapersConfig(default_kb_ids=("default-kb",), enable_rerank=False),
        )

        turn1_started = asyncio.Event()
        release_turn1 = asyncio.Event()
        user_batches_seen: list[list[str]] = []

        class _BatchFollowupLLM:
            def __init__(self) -> None:
                self.calls = 0

            async def achat_stream(self, messages: Sequence[Message], **kwargs: Any):
                self.calls += 1
                if self.calls == 1:
                    turn1_started.set()
                    await release_turn1.wait()
                    yield StreamChunk(
                        content="",
                        tool_calls=[ToolCall(id="tc-a", name="search_papers", args={"query": "query for A"})],
                    )
                elif self.calls == 2:
                    yield StreamChunk(content="Done A [c1].")
                elif self.calls == 3:
                    # 第二批：仅应包含 kb-B 的追问（不能被 kb-C 覆盖）
                    tail_users = [m.text_content for m in messages if m.role == "user"][-2:]
                    user_batches_seen.append(tail_users)
                    yield StreamChunk(
                        content="",
                        tool_calls=[ToolCall(id="tc-b", name="search_papers", args={"query": "query for B"})],
                    )
                elif self.calls == 4:
                    yield StreamChunk(content="Done B [c2].")
                elif self.calls == 5:
                    # 第三批：同属 kb-C 的两条追问应合批出队，并统一查询 kb-C
                    tail_users = [m.text_content for m in messages if m.role == "user"][-2:]
                    user_batches_seen.append(tail_users)
                    yield StreamChunk(
                        content="",
                        tool_calls=[ToolCall(id="tc-c", name="search_papers", args={"query": "query for C"})],
                    )
                else:
                    yield StreamChunk(content="Done C [c3].")

        server = RpcServer(
            stdin=io.StringIO(),
            stdout=io.StringIO(),
            stderr=io.StringIO(),
            llm=_BatchFollowupLLM(),
            search_papers_runtime=runtime,
        )
        await server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 1,
                "method": "initialize",
                "params": {"workspace": str(tmp_path), "profile": "research", "no_session": True},
            }
        )
        assert server.agent is not None
        # 显式开启 followup_mode="all" 复现批量出队场景
        server.agent.message_queue.followup_mode = "all"

        t1 = asyncio.create_task(
            server.handle_request(
                {
                    "jsonrpc": "2.0",
                    "id": 2,
                    "method": "prompt",
                    "params": {"text": "查库 A", "readerContext": {"defaultKbIds": ["kb-A"]}},
                }
            )
        )
        await turn1_started.wait()

        # 连续排队 3 条追问：库 B、库 C、再一条同属库 C
        r_b = await server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "prompt",
                "params": {"text": "追问库 B", "streamingBehavior": "followUp", "readerContext": {"defaultKbIds": ["kb-B"]}},
            }
        )
        r_c1 = await server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 4,
                "method": "prompt",
                "params": {"text": "追问库 C 第一问", "streamingBehavior": "followUp", "readerContext": {"defaultKbIds": ["kb-C"]}},
            }
        )
        r_c2 = await server.handle_request(
            {
                "jsonrpc": "2.0",
                "id": 5,
                "method": "prompt",
                "params": {"text": "追问库 C 第二问", "streamingBehavior": "followUp", "readerContext": {"defaultKbIds": ["kb-C"]}},
            }
        )
        assert r_b["result"]["action"] == "queued"
        assert r_c1["result"]["action"] == "queued"
        assert r_c2["result"]["action"] == "queued"

        release_turn1.set()
        res = await t1
        assert res["result"]["status"] == "completed"

        # 省略 kb_ids 的三次检索必须分别严格路由到 kb-A -> kb-B -> kb-C（绝不能两次都查 kb-C）
        assert [kb for kb, _ in service.hybrid_calls] == ["kb-A", "kb-B", "kb-C"]
        # 同属 kb-C 的两条追问在第三批中仍被合并批量出队
        assert len(user_batches_seen) == 2
        assert any("追问库 B" in text for text in user_batches_seen[0])
        assert not any("追问库 C" in text for text in user_batches_seen[0])
        assert any("追问库 C 第一问" in text for text in user_batches_seen[1])
        assert any("追问库 C 第二问" in text for text in user_batches_seen[1])

    asyncio.run(_run())


def test_unmatched_figure_never_binds_wrong_page_single_citation_handle():
    """复现并验证第四批缺陷 3：图块 ID 与唯一 URL 均未核实来源时，即使合并行只有 1 个句柄也不得误绑到另一页正文。"""

    async def _run() -> None:
        png = _make_tiny_png(2, 2)

        # 场景 A：合并行仅有第 1 页正文句柄 [c1]，而附图来自第 2 页不同图块与不同 URL -> 禁止绑成 [c1]
        page1_text = ImageSearchResult(
            id="chunk-page1-text",
            knowledge_id="paper-mismatch",
            knowledge_base_id="kb_papers",
            knowledge_title="Cross-Page Paper",
            content="Page 1 introduction text only.",
            chunk_index=1,
            chunk_type="text",
            source_locators=(SourceLocator(type="pdf", page=1, bbox=(0.1, 0.1, 0.9, 0.3)),),
            score=0.91,
        )
        merged_with_unverified_page2_fig = ImageSearchResult(
            id="chunk-page1-text",
            knowledge_id="paper-mismatch",
            knowledge_base_id="kb_papers",
            knowledge_title="Cross-Page Paper",
            content="Merged context across pages.",
            chunk_index=1,
            chunk_type="text",
            content_rewritten=True,
            citation_sources=(page1_text,),
            matched_images=(
                MatchedImage(
                    chunk_id="chunk-page2-fig",
                    knowledge_base_id="kb_papers",
                    url="https://img.local/page2-fig.png",
                ),
            ),
            score=0.91,
        )

        async def _read_image(_row: SearchResult) -> bytes:
            return png

        runtime_a = SearchPapersRuntime(
            search_service=_FakeSearchService([merged_with_unverified_page2_fig]),
            image_reader=_read_image,
            config=SearchPapersConfig(default_kb_ids=("kb_papers",), enable_rerank=False),
        )
        res_a = await runtime_a.execute(query="inspect cross-page figure")
        assert res_a.ok and isinstance(res_a.data, list)
        text_a = res_a.data[0]["text"]
        assert "- Figure 1 corresponds to 未核实来源 (Cross-Page Paper)" in text_a
        assert "Figure 1 corresponds to [c1]" not in text_a
        assert res_a.data[1]["label"] == "检索图表，对应 未核实来源（Cross-Page Paper）"
        assert res_a.meta["images"][0]["verified"] is False
        assert res_a.meta["images"][0]["handles"] == []

        # 场景 B：两个子块共享重复 URL（不唯一）且 chunk_id 未命中 -> 同样拒绝模糊绑定
        dup_url = "https://img.local/shared-logo.png"
        dup_s1 = ImageSearchResult(
            id="chunk-s1",
            knowledge_id="paper-dup",
            knowledge_base_id="kb_papers",
            knowledge_title="Dup URL Paper",
            content="Page 1 text.",
            chunk_index=1,
            chunk_type="text",
            image_info=json.dumps([{"url": dup_url}]),
            source_locators=(SourceLocator(type="pdf", page=1),),
            score=0.9,
        )
        dup_s2 = ImageSearchResult(
            id="chunk-s2",
            knowledge_id="paper-dup",
            knowledge_base_id="kb_papers",
            knowledge_title="Dup URL Paper",
            content="Page 2 text.",
            chunk_index=2,
            chunk_type="text",
            image_info=json.dumps([{"url": dup_url}]),
            source_locators=(SourceLocator(type="pdf", page=2),),
            score=0.88,
        )
        merged_dup = ImageSearchResult(
            id="chunk-s1",
            knowledge_id="paper-dup",
            knowledge_base_id="kb_papers",
            knowledge_title="Dup URL Paper",
            content="Merged dup URLs.",
            chunk_index=1,
            chunk_type="text",
            content_rewritten=True,
            citation_sources=(dup_s1, dup_s2),
            matched_images=(MatchedImage(chunk_id="chunk-img-other", knowledge_base_id="kb_papers", url=dup_url),),
            score=0.9,
        )
        runtime_b = SearchPapersRuntime(
            search_service=_FakeSearchService([merged_dup]),
            image_reader=_read_image,
            config=SearchPapersConfig(default_kb_ids=("kb_papers",), enable_rerank=False),
        )
        res_b = await runtime_b.execute(query="inspect duplicated url image")
        assert res_b.ok and isinstance(res_b.data, list)
        assert "- Figure 1 corresponds to 未核实来源 (Dup URL Paper)" in res_b.data[0]["text"]
        assert res_b.meta["images"][0]["verified"] is False
        assert res_b.meta["images"][0]["handles"] == []

        # 场景 C：chunk_id 为子图块但 URL 唯一命中子块 [c2] -> 精准核实并绑定 [c2]
        uniq_s1 = ImageSearchResult(
            id="chunk-u1",
            knowledge_id="paper-uniq",
            knowledge_base_id="kb_papers",
            knowledge_title="Unique URL Paper",
            content="Page 1 text without target figure.",
            chunk_index=1,
            chunk_type="text",
            source_locators=(SourceLocator(type="pdf", page=1),),
            score=0.9,
        )
        uniq_s2 = ImageSearchResult(
            id="chunk-u2",
            knowledge_id="paper-uniq",
            knowledge_base_id="kb_papers",
            knowledge_title="Unique URL Paper",
            content="Page 2 text owning Figure 2.",
            chunk_index=2,
            chunk_type="text",
            image_info=json.dumps([{"url": "https://img.local/unique-p2.png"}]),
            source_locators=(SourceLocator(type="pdf", page=2),),
            score=0.88,
        )
        merged_uniq = ImageSearchResult(
            id="chunk-u1",
            knowledge_id="paper-uniq",
            knowledge_base_id="kb_papers",
            knowledge_title="Unique URL Paper",
            content="Merged unique URL.",
            chunk_index=1,
            chunk_type="text",
            content_rewritten=True,
            citation_sources=(uniq_s1, uniq_s2),
            matched_images=(
                MatchedImage(
                    chunk_id="chunk-img-child-of-u2",
                    knowledge_base_id="kb_papers",
                    url="https://img.local/unique-p2.png",
                ),
            ),
            score=0.9,
        )
        runtime_c = SearchPapersRuntime(
            search_service=_FakeSearchService([merged_uniq]),
            image_reader=_read_image,
            config=SearchPapersConfig(default_kb_ids=("kb_papers",), enable_rerank=False),
        )
        res_c = await runtime_c.execute(query="inspect unique url image")
        assert res_c.ok and isinstance(res_c.data, list)
        assert "- Figure 1 corresponds to [c2] (Unique URL Paper)" in res_c.data[0]["text"]
        assert res_c.data[1]["label"] == "检索图表，对应 [c2]（Unique URL Paper）"
        assert res_c.meta["images"][0]["verified"] is True
        assert res_c.meta["images"][0]["handles"] == ["c2"]

        # 场景 D：论文标题本身包含 `[c1]`（如 "Paper [c1]"）而图块未核实来源 ->
        # 结构化元数据直接来自图块核实结果，不得从展示标签中反向解析出标题里的 `[c1]`
        titled_p1 = ImageSearchResult(
            id="chunk-titled-p1",
            knowledge_id="paper-titled",
            knowledge_base_id="kb_papers",
            knowledge_title="Paper [c1]",
            content="Page 1 text only.",
            chunk_index=1,
            chunk_type="text",
            source_locators=(SourceLocator(type="pdf", page=1),),
            score=0.92,
        )
        merged_titled = ImageSearchResult(
            id="chunk-titled-p1",
            knowledge_id="paper-titled",
            knowledge_base_id="kb_papers",
            knowledge_title="Paper [c1]",
            content="Merged context.",
            chunk_index=1,
            chunk_type="text",
            content_rewritten=True,
            citation_sources=(titled_p1,),
            matched_images=(
                MatchedImage(
                    chunk_id="chunk-titled-p2-fig",
                    knowledge_base_id="kb_papers",
                    url="https://img.local/titled-p2.png",
                ),
            ),
            score=0.92,
        )
        runtime_d = SearchPapersRuntime(
            search_service=_FakeSearchService([merged_titled]),
            image_reader=_read_image,
            config=SearchPapersConfig(default_kb_ids=("kb_papers",), enable_rerank=False),
        )
        res_d = await runtime_d.execute(query="inspect figure from Paper [c1]")
        assert res_d.ok and isinstance(res_d.data, list)
        assert "- Figure 1 corresponds to 未核实来源 (Paper [c1])" in res_d.data[0]["text"]
        assert res_d.data[1]["label"] == "检索图表，对应 未核实来源（Paper [c1]）"
        assert res_d.meta["images"][0]["verified"] is False
        assert res_d.meta["images"][0]["handles"] == []

    asyncio.run(_run())
