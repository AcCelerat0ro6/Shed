"""Conversation defaults from config/config.yaml and its selected prompt templates."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import cache

from .prompts import RagPrompts
from .type.chatmanage import PipelineRequest
from .type.qa import AgentConfig, SummaryConfig
from .type.rerank import PipelineRerankOptions


@cache
def qa_templates() -> Mapping[str, str]:
    return RagPrompts.load().templates


def default_summary() -> SummaryConfig:
    templates = qa_templates()
    return SummaryConfig(prompt=templates["default_kb"], context_template=templates["default_context"])


def template_group(group: str, default_id: str = "") -> dict[str, str]:
    templates = qa_templates()
    prefix = group + "."
    options = {key.removeprefix(prefix): body for key, body in templates.items() if key.startswith(prefix)}
    if default_id:
        options[default_id] = templates[default_id]
    return options


@dataclass(frozen=True, slots=True, kw_only=True)
class ConversationConfig:
    default_language: str = "zh-CN"
    max_rounds: int = 5
    keyword_threshold: float = 0.3
    embedding_top_k: int = 30
    vector_threshold: float = 0.2
    rerank_threshold: float = 0.3
    rerank_top_k: int = 30
    fallback_strategy: str = "model"
    fallback_response: str = "Sorry, I am unable to answer this question."
    fallback_prompt: str = field(default_factory=lambda: qa_templates()["default_fallback_prompt"])
    enable_rewrite: bool = True
    enable_query_expansion: bool = True
    enable_rerank: bool = True
    rewrite_prompt_system: str = field(default_factory=lambda: qa_templates()["rewrite.system"])
    rewrite_prompt_user: str = field(default_factory=lambda: qa_templates()["rewrite.user"])
    summary: SummaryConfig = field(default_factory=default_summary)
    system_prompts: Mapping[str, str] = field(default_factory=lambda: template_group("system_prompt", "default_kb"))
    agent_system_prompts: Mapping[str, str] = field(default_factory=lambda: template_group("agent_system_prompt"))
    context_templates: Mapping[str, str] = field(default_factory=lambda: template_group("context_template", "default_context"))
    intent_system_prompts: Mapping[str, str] = field(default_factory=lambda: template_group("intent"))


def language_name(language: str) -> str:
    locale = language.strip() or "zh-CN"
    groups = {
        "Chinese (Simplified)": ("zh-CN", "zh", "zh-Hans"), "Chinese (Traditional)": ("zh-TW", "zh-HK", "zh-Hant"),
        "English": ("en-US", "en", "en-GB"), "Korean": ("ko-KR", "ko"), "Japanese": ("ja-JP", "ja"),
        "Russian": ("ru-RU", "ru"), "French": ("fr-FR", "fr"), "German": ("de-DE", "de"),
        "Spanish": ("es-ES", "es"), "Portuguese": ("pt-BR", "pt"),
    }
    return next((name for name, aliases in groups.items() if locale in aliases), locale)


def reasoning_level(value: str) -> str:
    if value in ("off", "auto", "minimal", "low", "medium", "high", "xhigh", "max"):
        return value
    if value in ("none", "false", "disabled"):
        return "off"
    if value in ("true", "enabled", "default", "on"):
        return "auto"
    return ""


def apply_agent_overrides(request: PipelineRequest, agent: AgentConfig, config: ConversationConfig) -> PipelineRequest:
    def positive(value: float, when_zero: float, inherited: float) -> float:
        return when_zero if value == 0 else value if value > 0 else inherited

    summary = request.summary_config
    thinking = reasoning_level(agent.reasoning_effort)
    smart = agent.agent_mode == "smart-reasoning"
    system_prompts = config.agent_system_prompts if smart else config.system_prompts
    summary = replace(
        summary,
        prompt=agent.system_prompt or system_prompts.get(agent.system_prompt_id) or summary.prompt,
        context_template=agent.context_template or config.context_templates.get(agent.context_template_id) or summary.context_template,
        temperature=0.7 if agent.temperature < 0 else agent.temperature,
        max_completion_tokens=agent.max_completion_tokens if agent.max_completion_tokens > 0 else summary.max_completion_tokens,
        thinking=(thinking != "off") if thinking else bool(agent.thinking), reasoning_effort=agent.reasoning_effort,
    )
    search = request.search
    rerank = search.rerank or PipelineRerankOptions()
    rerank_top_k = max(0, int(positive(agent.rerank_top_k, 5, request.effective_rerank_top_k)))
    search = replace(
        search, match_count=int(positive(agent.embedding_top_k, 10, search.match_count)),
        keyword_threshold=positive(agent.keyword_threshold, 0.3, search.keyword_threshold),
        vector_threshold=positive(agent.vector_threshold, 0.5, search.vector_threshold),
        rerank=PipelineRerankOptions(enabled=rerank.enabled, model_id=agent.rerank_model_id or rerank.model_id,
                                     top_k=rerank_top_k, threshold=agent.rerank_threshold),
    )
    return replace(
        request, search=search, rerank_top_k=rerank_top_k, summary_config=summary,
        citation_enabled=agent.citation_enabled is not False,
        max_rounds=int(positive(agent.history_turns, 5, request.max_rounds)) if agent.multi_turn_enabled or smart else 0,
        enable_rewrite=agent.enable_rewrite, enable_query_expansion=agent.enable_query_expansion,
        rewrite_prompt_system=agent.rewrite_prompt_system or request.rewrite_prompt_system,
        rewrite_prompt_user=agent.rewrite_prompt_user or request.rewrite_prompt_user,
        query_understand_model_id=agent.query_understand_model_id or request.query_understand_model_id,
        fallback_strategy=agent.fallback_strategy or "model",
        fallback_response=agent.fallback_response or request.fallback_response,
        fallback_prompt=agent.fallback_prompt or request.fallback_prompt,
        web_search_max_results=int(positive(agent.web_search_max_results, 5, request.web_search_max_results)),
        faq_priority_enabled=agent.faq_priority_enabled, faq_direct_answer_threshold=agent.faq_direct_answer_threshold,
        faq_score_boost=agent.faq_score_boost,
        intent_prompt_overrides=dict(agent.intent_prompts) if agent.intent_prompts else request.intent_prompt_overrides,
    )
