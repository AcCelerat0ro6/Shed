"""会话 QA 启动前的文献库作用域、检索目标与对话模型解析。

在分发一轮文献问答或执行 ``search_papers`` 工具前，本模块负责确定两类核心前置决策：
1. 检索范围解析：依据显式指定的知识库/文献 ID、阅读器划词锚点或自定义 Agent 的选库策略
   与工具能力需求，产出最终的 ``(knowledge_base_ids, knowledge_ids)`` 与结构化 ``SearchTarget``；
2. 对话模型路由：按“Agent 严格指定 -> 请求覆盖 -> 知识库首选远程摘要模型 -> 知识库本地模型
   -> 工作区默认/首个可用 ``KnowledgeQA`` 模型”的确定性优先级选择聊天模型。
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from ..retrieval.knowledgebase_search_rerank import RerankModel, RerankModelService
from ..retrieval.knowledgebase_search_storegroup import SearchKnowledgeBase, SearchKnowledgeBaseRepository
from ..retrieval.search_result_repository import SearchKnowledge, SearchKnowledgeRepository
from ..type.qa import AgentConfig, QARequest, SearchTarget

logger = logging.getLogger(__name__)

# 模型目录中标识用于知识问答对话生成模型的类型名称。
CHAT_MODEL = "KnowledgeQA"


# ---------------------------------------------------------------------------
# 核心公开作用域、检索目标与对话模型解析入口
# ---------------------------------------------------------------------------


async def resolve_knowledge_bases(req: QARequest, libraries: QAKnowledgeBaseRepository) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """解析本轮请求实际生效的目标知识库 ID 元组与指定文献 ID 元组。

    优先级：请求显式传入的库/文献 ID > Agent 按需提及锚点（``question_origin_kb_id``） >
    Agent 全局选库策略（``all`` / ``none`` / 显式列表）。
    """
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
    *, strict: bool = False,
) -> tuple[SearchTarget, ...]:
    """将知识库 ID 与精确文献 ID 组装为标准 ``SearchTarget`` 列表。

    对于已被整库覆盖（位于 ``kb_ids``）的文献不再重复拆出子目标；
    对跨库点选的特定文献按所属知识库分组，并开启 ``disable_recall_thresholds=True``
    以防精读指定论文时因严格召回阈值误丢证据。
    """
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
            if strict:
                raise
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


async def resolve_chat_model_id(
    req: QARequest, kb_ids: tuple[str, ...], knowledge_ids: tuple[str, ...], libraries: QAKnowledgeBaseRepository,
    knowledge: SearchKnowledgeRepository, models: QAModelService,
) -> str:
    """按确定性优先级解析本轮问答所使用的聊天生成模型 ID。

    Raises:
        ValueError: Agent 禁止回退工作区模型却未配置 ``model_id``，或所配模型不存在/非问答模型。
        LookupError: 所有候选路径均未找到任何可用的已激活 ``KnowledgeQA`` 模型。
    """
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


async def agent_libraries(agent: AgentConfig, libraries: QAKnowledgeBaseRepository) -> tuple[str, ...]:
    """根据 ``agent.kb_selection_mode``（``all`` / ``none`` / 显式列表）及能力需求筛选候选知识库 ID。"""
    if agent.kb_selection_mode == "all":
        try:
            caps = required_capabilities(agent)
            rows = await libraries.list_knowledge_bases()
            return unique_ids([kb.id for kb in rows if kb and kb.supports_any(caps)])
        except Exception:
            logger.warning("Failed to list knowledge bases", exc_info=True)
            return ()
    return () if agent.kb_selection_mode == "none" else unique_ids(agent.knowledge_bases)


def required_capabilities(agent: AgentConfig) -> set[str]:
    """依据 Agent 授权工具集与运行模式，推导其需要匹配的文献库索引能力标签（vector/keyword/graph/wiki）。"""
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


async def lookup_model(models: QAModelService, model_id: str) -> QAModel | None:
    """容错按 ID 查询模型元数据，底层异常记录告警并返回 ``None``。"""
    try:
        return await models.get_model_by_id(model_id)
    except Exception:
        logger.warning("Failed to resolve model %s", model_id, exc_info=True)
        return None


def unique_ids(ids: Sequence[str]) -> tuple[str, ...]:
    """过滤空白字符串并按首次出现顺序去重，返回不可变 ID 元组。"""
    return tuple(dict.fromkeys(value for value in ids if value.strip()))


# ---------------------------------------------------------------------------
# QA 模型、知识库与文献列表投影及仓储协议
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class QAModel(RerankModel):
    """问答模型元数据记录，扩展来源标识（远程/本地）及是否支持视觉原图输入。"""

    type: str = CHAT_MODEL
    source: str = ""
    supports_vision: bool = False


class QAModelService(RerankModelService, Protocol):
    """同时支持重排模型与问答模型目录查询的服务协议。"""

    async def get_model_by_id(self, model_id: str) -> QAModel | None:
        """按模型 ID 查询模型元数据。"""
        ...

    async def list_models(self) -> Sequence[QAModel]:
        """列举当前租户可见的全部模型记录。"""
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class QAKnowledgeBase(SearchKnowledgeBase):
    """问答路由所需的知识库投影，扩展默认摘要模型与图谱/Wiki 等附加能力集合。"""

    summary_model_id: str = ""
    additional_capabilities: frozenset[str] = frozenset()

    def supports_any(self, capabilities: set[str]) -> bool:
        """判断当前知识库是否满足所需能力集合中的任意一项（空集合视为无限制）。"""
        return (not capabilities or (self.vector_enabled and "vector" in capabilities)
                or (self.keyword_enabled and "keyword" in capabilities)
                or not self.additional_capabilities.isdisjoint(capabilities))


class QAKnowledgeBaseRepository(SearchKnowledgeBaseRepository, Protocol):
    """支持按 ID 精查与全量列举的知识库只读仓储协议。"""

    async def get_knowledge_base_by_id(self, kb_id: str) -> QAKnowledgeBase:
        """按知识库 ID 读取完整问答知识库元数据。"""
        ...

    async def list_knowledge_bases(self) -> Sequence[QAKnowledgeBase]:
        """列举当前调用方有权限访问的全部文献知识库。"""
        ...


@dataclass(frozen=True, slots=True, kw_only=True)
class ListedKnowledge(SearchKnowledge):
    """全库文献列举所需的扩展文献记录，附带启用状态与文件类型供目录盘点与前置筛选使用。"""

    enable_status: str = ""
    file_type: str = ""


class QAKnowledgeRepository(SearchKnowledgeRepository, Protocol):
    """支持按知识库枚举全部文献元数据的只读仓储协议。"""

    async def list_knowledge_by_knowledge_base_id(self, kb_id: str) -> Sequence[ListedKnowledge]:
        """按知识库 ID 列出全部未软删除文献元数据记录。"""
        ...
