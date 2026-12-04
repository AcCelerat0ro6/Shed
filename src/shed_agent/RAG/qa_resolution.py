"""Resolve library/version scope and chat models before dispatching a turn."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from .knowledgebase_search_rerank import RerankModel, RerankModelService
from .knowledgebase_search_storegroup import SearchKnowledgeBase, SearchKnowledgeBaseRepository
from .search_result_repository import SearchKnowledge, SearchKnowledgeRepository
from .type.qa import AgentConfig, QARequest, SearchTarget

logger = logging.getLogger(__name__)
CHAT_MODEL = "KnowledgeQA"


@dataclass(frozen=True, slots=True, kw_only=True)
class QAModel(RerankModel):
    type: str = CHAT_MODEL
    source: str = ""
    supports_vision: bool = False


class QAModelService(RerankModelService, Protocol):
    async def get_model_by_id(self, model_id: str) -> QAModel | None: ...
    async def list_models(self) -> Sequence[QAModel]: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class QAKnowledgeBase(SearchKnowledgeBase):
    summary_model_id: str = ""
    additional_capabilities: frozenset[str] = frozenset()

    def supports_any(self, capabilities: set[str]) -> bool:
        return (not capabilities or (self.vector_enabled and "vector" in capabilities)
                or (self.keyword_enabled and "keyword" in capabilities)
                or not self.additional_capabilities.isdisjoint(capabilities))


class QAKnowledgeBaseRepository(SearchKnowledgeBaseRepository, Protocol):
    async def get_knowledge_base_by_id(self, kb_id: str) -> QAKnowledgeBase: ...

    async def list_knowledge_bases(self) -> Sequence[QAKnowledgeBase]:
        """Libraries available to the current caller."""
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class ListedKnowledge(SearchKnowledge):
    enable_status: str = ""
    file_type: str = ""


class QAKnowledgeRepository(SearchKnowledgeRepository, Protocol):
    async def list_knowledge_by_knowledge_base_id(self, kb_id: str) -> Sequence[ListedKnowledge]: ...


def unique_ids(ids: Sequence[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(value for value in ids if value.strip()))


def required_capabilities(agent: AgentConfig) -> set[str]:
    tools = set(agent.allowed_tools)
    required: set[str] = set()
    if tools.intersection(("search_knowledge", "database_query", "knowledge_search", "grep_chunks",
                           "list_knowledge_chunks", "get_document_info", "data_analysis", "data_schema")):
        required.update(("vector", "keyword"))
    if "query_knowledge_graph" in tools:
        required.add("graph")
    if tools.intersection(("wiki_search", "wiki_read_page", "wiki_flag_issue", "wiki_write_page", "wiki_replace_text",
                           "wiki_rename_page", "wiki_delete_page", "wiki_read_issue", "wiki_update_issue")):
        required.add("wiki")
    if not required and tools.intersection(("read_document", "list_documents", "wiki_read_source_doc")):
        required.update(("vector", "keyword", "wiki"))
    if agent.agent_mode == "quick-answer":
        required.update(("vector", "keyword"))
    return required


async def agent_libraries(agent: AgentConfig, libraries: QAKnowledgeBaseRepository) -> tuple[str, ...]:
    if agent.kb_selection_mode == "all":
        try:
            caps = required_capabilities(agent)
            rows = await libraries.list_knowledge_bases()
            return unique_ids([kb.id for kb in rows if kb and kb.supports_any(caps)])
        except Exception:
            logger.warning("Failed to list knowledge bases", exc_info=True)
            return ()
    return () if agent.kb_selection_mode == "none" else unique_ids(agent.knowledge_bases)


async def resolve_knowledge_bases(req: QARequest, libraries: QAKnowledgeBaseRepository) -> tuple[tuple[str, ...], tuple[str, ...]]:
    kb_ids = unique_ids(req.knowledge_base_ids)
    knowledge_ids = unique_ids(req.knowledge_ids)
    if kb_ids or knowledge_ids:
        return kb_ids, knowledge_ids
    agent = req.custom_agent
    if agent is None:
        return (), ()
    if agent.retrieve_kb_only_when_mentioned:
        anchor = req.question_origin_kb_id.strip()
        if anchor and anchor in await agent_libraries(agent, libraries):
            return (anchor,), ()
        return (), ()
    return await agent_libraries(agent, libraries), ()


async def build_search_targets(
    kb_ids: tuple[str, ...], knowledge_ids: tuple[str, ...], knowledge: SearchKnowledgeRepository | None,
) -> tuple[SearchTarget, ...]:
    kb_ids = unique_ids(kb_ids)
    knowledge_ids = unique_ids(knowledge_ids)
    full = set(kb_ids)
    targets = [SearchTarget("knowledge_base", kb) for kb in kb_ids]
    if knowledge_ids:
        if knowledge is None:
            raise ValueError("explicit knowledge IDs require a knowledge repository or resolved search targets")
        try:
            versions = await knowledge.get_knowledge_by_ids(knowledge_ids)
        except Exception:
            logger.warning("Failed to get versions for search targets", exc_info=True)
            return tuple(targets)
        requested = set(knowledge_ids)
        by_library: dict[str, dict[str, None]] = {}
        for version in versions:
            if (version and version.id in requested and version.knowledge_base_id.strip()
                    and version.knowledge_base_id not in full):
                by_library.setdefault(version.knowledge_base_id, {})[version.id] = None
        targets.extend(SearchTarget("knowledge", kb, tuple(ids), True) for kb, ids in by_library.items())
    return tuple(targets)


async def lookup_model(models: QAModelService, model_id: str) -> QAModel | None:
    try:
        return await models.get_model_by_id(model_id)
    except Exception:
        logger.warning("Failed to resolve model %s", model_id, exc_info=True)
        return None


async def resolve_chat_model_id(
    req: QARequest, kb_ids: tuple[str, ...], knowledge_ids: tuple[str, ...], libraries: QAKnowledgeBaseRepository,
    knowledge: SearchKnowledgeRepository, models: QAModelService,
) -> str:
    configured = req.custom_agent.model_id.strip() if req.custom_agent else ""
    if req.custom_agent and not configured and not req.custom_agent.use_workspace_model_fallback:
        raise ValueError("chat model is not configured: please set model_id on agent")
    if configured:
        model = await lookup_model(models, configured)
        if model is None or model.type != CHAT_MODEL:
            raise ValueError(f"configured chat model {configured} is unavailable for agent")
    requested = req.summary_model_id.strip()
    if requested:
        model = await lookup_model(models, requested)
        if model and model.type == CHAT_MODEL:
            return requested
    if configured:
        return configured
    if not kb_ids and knowledge_ids:
        versions = await knowledge.get_knowledge_by_ids(knowledge_ids)
        kb_ids = unique_ids([v.knowledge_base_id for v in versions if v])

    first = None
    for kb_id in kb_ids:
        try:
            kb = await libraries.get_knowledge_base_by_id(kb_id)
        except Exception:
            logger.warning("Failed to get knowledge base %s", kb_id, exc_info=True)
            continue
        if kb is None:
            continue
        if first is None:
            first = kb
        if kb.summary_model_id:
            model = await lookup_model(models, kb.summary_model_id)
            if model and model.source == "remote":
                return kb.summary_model_id
    if first and first.summary_model_id:
        return first.summary_model_id
    available = [m for m in await models.list_models() if m and m.type == CHAT_MODEL and m.active]
    for m in available:
        if CHAT_MODEL in m.default_for:
            return m.id
    if available:
        return next((m.id for m in available if m.is_default), available[0].id)
    raise LookupError("no chat model ID available: no accessible knowledge base model or available models")
