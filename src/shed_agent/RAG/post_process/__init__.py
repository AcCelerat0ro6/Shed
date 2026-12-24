"""学术文献后处理增强（摘要、派生问题与知识库画像）子包。

本子包在单篇文献的正文分块与多模态图表均完成入库后被 ``knowledge:post_process`` 触发，
负责产出高检索价值的衍生语义索引并推进文献进入最终 ``completed`` 状态：
1. **后处理总协调器**（``knowledge_post_process``）：``KnowledgePostProcessService`` 负责
   消费四类后处理任务、规划摘要与按批派生问题槽位、通过事务发件箱或槽位回收收敛文献终态；
2. **摘要与派生问题生成**（``post_process_generation``）：``GenerationService`` 执行文献级
   摘要/结构化画像生成与按 20 块分批的派生问题生成，并复写至知识库绑定的检索引擎；
3. **正文重建与模型输出解析**（``post_process_content``）：执行去重叠正文拼接、图表描述富化、
   头中尾三段长文抽样、提示词拼装与结构化 JSON/列表输出容错解析；
4. **知识库统计画像刷新**（``knowledgebase_profile`` + ``generate_kb_description.yaml``）：
   基于去重聚合统计与抽样画像防抖刷新文档库整体描述，不向模型发送完整文献正文；
5. **模型契约与共享仓储**（``post_process_models`` / ``post_process_repository``）：定义跨入库
   与检索共用的 ``PostgresKnowledgeBaseRepository``、``PostgresPostProcessRepository`` 及
   ``ShedPostProcessModels`` 适配器。

本包采用按需延迟导出（PEP 562），避免与 ``indexing`` 子包之间的跨包初始化环。
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_EXPORTS: dict[str, str] = {
    # knowledge_post_process
    "KnowledgePostProcessService": ".knowledge_post_process",
    "decode_task": ".knowledge_post_process",
    "plan_subtasks": ".knowledge_post_process",
    "release_subtask_slot": ".knowledge_post_process",
    # post_process_generation
    "GenerationService": ".post_process_generation",
    "SkipPostProcessRetry": ".post_process_generation",
    "check_binding": ".post_process_generation",
    # post_process_models
    "KB_PROFILE": ".post_process_models",
    "POST_PROCESS": ".post_process_models",
    "PROFILE_DEBOUNCE": ".post_process_models",
    "QUESTION": ".post_process_models",
    "QUESTION_GEN_CHUNK_BATCH_SIZE": ".post_process_models",
    "ROUTES": ".post_process_models",
    "SUMMARY": ".post_process_models",
    "AutoTagConfig": ".post_process_models",
    "ChatModel": ".post_process_models",
    "FAQConfig": ".post_process_models",
    "KnowledgeBaseProfileConfig": ".post_process_models",
    "KnowledgeBaseProfilePayload": ".post_process_models",
    "PostProcessKnowledgeBase": ".post_process_models",
    "PostProcessKnowledgeBaseRepository": ".post_process_models",
    "PostProcessModelService": ".post_process_models",
    "PostProcessRepository": ".post_process_models",
    "QuestionGenerationPayload": ".post_process_models",
    "ShedPostProcessModels": ".post_process_models",
    "Subtask": ".post_process_models",
    "SummaryGenerationPayload": ".post_process_models",
    # post_process_repository
    "PostgresKnowledgeBaseRepository": ".post_process_repository",
    "PostgresPostProcessRepository": ".post_process_repository",
    # post_process_content
    "build_summary_chunk_content": ".post_process_content",
    "chunk_has_extractable_text": ".post_process_content",
    "compact": ".post_process_content",
    "completion_budget": ".post_process_content",
    "enrich_content": ".post_process_content",
    "extract_real_text": ".post_process_content",
    "merge_text_chunks": ".post_process_content",
    "normalize_list": ".post_process_content",
    "parse_document_summary": ".post_process_content",
    "parse_generated_questions": ".post_process_content",
    "parse_model_object": ".post_process_content",
    "question_count": ".post_process_content",
    "question_prompt": ".post_process_content",
    "sample_long_content": ".post_process_content",
    "summary_input": ".post_process_content",
    "topic_key": ".post_process_content",
    # knowledgebase_profile
    "build_profile_aggregate": ".knowledgebase_profile",
    "process_knowledge_base_profile": ".knowledgebase_profile",
    "render_profile_aggregate": ".knowledgebase_profile",
    "request_knowledge_base_profile_refresh": ".knowledgebase_profile",
}

__all__ = list(_EXPORTS)


def __getattr__(name: str) -> Any:
    """按需延迟加载子包导出符号，消除与 ``indexing`` 子包之间的跨包初始化环。"""
    module_name = _EXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = import_module(module_name, __name__)
    value = getattr(module, name)
    globals()[name] = value
    return value
