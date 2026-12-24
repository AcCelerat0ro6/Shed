"""文献深度调研与通用 RAG 请求的查询意图契约。

供自然语言会话入口与显式检索工具调用共用：通过统一意图枚举 ``QueryIntent``、
信息来源集合 ``IntentSource`` 及决策对象 ``IntentDecision``，准确区分“必须检索文献库”、
“仅联网搜索”、“基于本轮文档/图片直答”以及“基础概念/寒暄免检索”等场景。
"""

from dataclasses import dataclass
from enum import StrEnum
from typing import Protocol


# ---------------------------------------------------------------------------
# 意图枚举、来源枚举与规范化入口
# ---------------------------------------------------------------------------


class QueryIntent(StrEnum):
    """自然语言请求的九种标准意图类别；未识别或空标签默认兜底进入文献知识库检索。"""

    GREETING = "greeting"
    SUMMARIZE = "summarize"  # 总结既有对话历史或已读内容。
    KB_SEARCH = "kb_search"
    WEB_SEARCH = "web_search"
    CLARIFICATION = "clarification"  # 优先检索文献库尝试消歧，证据仍不足时再追问。
    FOLLOW_UP = "follow_up"  # 仅凭上下文已有证据即可回答的追问。
    IMAGE_ONLY = "image_only"
    DOC_ONLY = "doc_only"  # 仅针对本轮直接上传的文档正文或附件作答。
    CHITCHAT = "chitchat"
    UNKNOWN = ""

    def needs_kb_retrieval(self) -> bool:
        """判断当前意图是否需要触发本地文献知识库召回流程。"""
        return self in (QueryIntent.KB_SEARCH, QueryIntent.CLARIFICATION, QueryIntent.UNKNOWN)


# 历史兼容意图类型别名。
IntentAction = QueryIntent


def normalize_query_intent(raw: object) -> QueryIntent:
    """将外部模型或接口返回的意图标签归一化为 ``QueryIntent``；非法或未知值统一回退至 ``UNKNOWN``。"""
    if not isinstance(raw, str):
        return QueryIntent.UNKNOWN
    label = raw.strip().lower().replace("-", "_").replace(" ", "_")
    try:
        return QueryIntent(label)
    except ValueError:
        return QueryIntent.UNKNOWN


class IntentSource(StrEnum):
    """回答单轮学术问题所需调用的信息来源标识（允许单轮组合多个来源）。"""

    HISTORY = "history"
    ATTACHMENT = "attachment"
    KNOWLEDGE_BASE = "knowledge_base"
    WEB = "web"


# ---------------------------------------------------------------------------
# 意图识别决策模型与异步识别协议
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class IntentDecision:
    """意图识别阶段产出的结构化路由决策；``sources`` 声明所需来源，实际访问权限由调用方裁决。"""

    action: QueryIntent = QueryIntent.UNKNOWN
    sources: frozenset[IntentSource] = frozenset()

    @property
    def needs_retrieval(self) -> bool:
        """依据最终动作与所需信息来源，判定本轮是否需要进入检索阶段。"""
        intent = normalize_query_intent(self.action)
        if intent == QueryIntent.WEB_SEARCH:
            return IntentSource.WEB in self.sources
        return intent.needs_kb_retrieval()


class IntentRecognizer(Protocol):
    """自然语言入口的异步意图识别器协议。``available_sources`` 由调用方按当前请求动态提供。"""

    async def recognize(
        self,
        query: str,
        *,
        available_sources: frozenset[IntentSource],
        context: str = "",
    ) -> IntentDecision:
        """结合可选对话上下文与可用来源集合，返回本轮查询的路由决策。"""
        ...


# 显式工具检索入口使用的预设知识库检索决策常量（保留既有导出名称以兼容调用方）。
MIGRATION_DOCS_INTENT = IntentDecision(
    action=QueryIntent.KB_SEARCH,
    sources=frozenset({IntentSource.KNOWLEDGE_BASE}),
)
