"""文献深度调研助手 RAG 领域契约类型子包。

集中存放跨检索（``retrieval``）、流水线编排（``chat_pipeline``）与工具层共用的数据契约：
- ``chatmanage``：流水线事件类型、查询意图、检索阶段状态与编排上下文模型；
- ``intent``：查询意图识别决策协议与动作契约；
- ``qa``：单轮/流式问答请求、事件总线与执行上下文模型；
- ``rerank``：图文重排配置选项、三级阈值降级诊断与最终检索元数据模型。

包顶层默认直接重导出意图识别相关公共契约，其余按需从具体子模块导入。
"""

from .intent import (
    MIGRATION_DOCS_INTENT,
    IntentAction,
    IntentDecision,
    IntentRecognizer,
    IntentSource,
    QueryIntent,
    normalize_query_intent,
)

__all__ = [
    "MIGRATION_DOCS_INTENT",
    "IntentAction",
    "IntentDecision",
    "IntentRecognizer",
    "IntentSource",
    "QueryIntent",
    "normalize_query_intent",
]
