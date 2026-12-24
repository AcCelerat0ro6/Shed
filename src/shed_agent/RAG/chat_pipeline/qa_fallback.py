"""检索零命中时的服务级兜底回复编排（流式模型兜底与固定话术降级）。

当检索或重排阶段返回 ``ERR_SEARCH_NOTHING``（目标文献库内未命中足够相关的证据）时，
本模块依据 ``fallback_strategy`` 执行优雅降级，避免模型无依据编造文献结论：
- ``model`` 策略：枚举当前知识库内已启用的前 50 篇文献目录拼入兜底系统提示词，
  通过 ``FallbackModelService`` 开启流式生成，并在后台任务中消费流、统计 ``usage``
  与处理零文本超长截断；若模型不可用或流中断，自动回退至固定兜底话术；
- ``fixed`` 策略：直接向前端发送配置的固定提示，若禁用了引用标注则自动剥离残留引文标签。
"""

from __future__ import annotations

import asyncio
import html
import json
import logging
import re
from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol
from uuid import uuid4

from ..prompts import _date_placeholders
from ..type.chatmanage import ChatManage
from ..type.qa import ChatMessage, ChatResponse, ExecutionContext
from .progress import emit
from .qa_config import qa_templates
from .qa_resolution import QAKnowledgeRepository

logger = logging.getLogger(__name__)

# 当流式兜底响应因输出 Token 上限截断且未产出任何正文时展示的友好提示。
EMPTY_TRUNCATED_ANSWER = ("Sorry, this answer hit the model's per-response output limit "
                          "before any text was produced. Try narrowing the question, or raise max_completion_tokens.")


# ---------------------------------------------------------------------------
# 兜底流式模型协议与数据契约
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True, kw_only=True)
class StreamResponse:
    """流式兜底回答的单个增量响应帧（文本片段、结束原因与 Token 用量）。"""

    content: str = ""
    done: bool = False
    response_type: str = "answer"
    finish_reason: str = ""
    usage: Mapping[str, object] | None = None


class FallbackModelService(Protocol):
    """宿主注入的兜底流式模型调用协议，封装引文协议追加、来源编码与流式解码。"""

    async def open_stream(
        self, ctx: ExecutionContext, model_id: str, messages: Sequence[ChatMessage], *,
        temperature: float, max_completion_tokens: int, thinking: bool, citations_enabled: bool,
    ) -> AsyncIterator[StreamResponse] | None:
        """解析模型并打开流式兜底回答迭代器；模型不可用时返回 ``None`` 触发固定话术降级。"""
        ...


# ---------------------------------------------------------------------------
# 核心公开兜底调度与流消费入口
# ---------------------------------------------------------------------------


async def handle_fallback(
    ctx: ExecutionContext, chat: ChatManage, knowledge: QAKnowledgeRepository, model: FallbackModelService | None,
) -> None:
    """零命中兜底主入口：优先尝试流式模型兜底，失败或未启用时降级发送固定兜底话术。"""
    req = chat.request
    if req.fallback_strategy == "model" and req.fallback_prompt:
        try:
            messages = await fallback_messages(chat, knowledge)
            if model is not None and chat.context.event_bus is not None:
                stream = await model.open_stream(
                    ctx, req.chat_model_id, messages, temperature=req.summary_config.temperature,
                    max_completion_tokens=req.summary_config.max_completion_tokens, thinking=False,
                    citations_enabled=req.citations_enabled(),
                )
                if stream is not None:
                    chat.context.stream_task = asyncio.create_task(consume_stream(ctx, chat, stream))
                    return
        except Exception:
            logger.warning("Cannot start model fallback, using fixed response", exc_info=True)
    ctx.check_cancelled()
    await fixed_fallback(ctx, chat)


async def consume_stream(ctx: ExecutionContext, chat: ChatManage, stream: AsyncIterator[StreamResponse]) -> None:
    """消费兜底回答流、逐帧向 ``event_bus`` 推送增量文本并上报最终 ``usage``；流异常中断时自动回退固定话术。"""
    answer_id = event_id("fallback")
    parts: list[str] = []
    done = truncated = False
    finish_reason = ""
    usage = None
    try:
        async for response in stream:
            ctx.check_cancelled()
            if response.usage is not None:
                usage = response.usage
            if done or response.response_type != "answer":
                continue
            content = response.content
            if response.done:
                done = True
                finish_reason = response.finish_reason
                truncated = finish_reason.strip().lower() in ("length", "max_tokens", "max_output_tokens")
                if truncated and not ("".join(parts) + content).strip():
                    content = EMPTY_TRUNCATED_ANSWER
            parts.append(content)
            if content or not response.done:
                await emit(ctx, chat, "final_answer", {"content": content, "is_fallback": True}, answer_id)
    except Exception:
        logger.warning("Fallback stream interrupted", exc_info=True)
    ctx.check_cancelled()
    if done:
        chat.state.chat_response = ChatResponse("".join(parts), finish_reason=finish_reason, usage=usage)
        data = {"done": True, "truncated": truncated, "is_fallback": True}
        if usage is not None:
            data["usage"] = usage
        await emit(ctx, chat, "final_answer", data, answer_id)
    else:
        await fixed_fallback(ctx, chat)


async def fallback_messages(chat: ChatManage, knowledge: QAKnowledgeRepository) -> list[ChatMessage]:
    """拼装模型兜底调用所需的完整消息列表（含文献目录、边界/出处约束、多轮历史与多模态附图）。"""
    request, state = chat.request, chat.state
    query = state.rewrite_query.strip() or request.search.query_text
    values = {**_date_placeholders(), "query": query, "language": request.language,
              "kb_documents": await document_listing(chat, knowledge)}
    prompt = re.sub(r"{{(\w+)}}", lambda m: values.get(m[1], m[0]), request.fallback_prompt)
    if state.image_description and not request.chat_model_supports_vision:
        prompt += "\n\n[用户上传图片内容]\n" + state.image_description
    if state.quoted_context:
        prompt += "\n\n" + state.quoted_context
    messages = []
    if prompt.strip():
        templates = qa_templates()
        system = "\n\n".join((prompt, templates["SourceDataBoundaryPrompt"], templates["SourcedAnswerOutputPrompt"]))
        messages.append(ChatMessage("system", system))
    for turn in state.history:
        messages.extend((ChatMessage("user", turn.query), ChatMessage("assistant", turn.answer)))
    images = (request.images or ()) if request.chat_model_supports_vision else ()
    messages.append(ChatMessage("user", query, images))
    return messages


async def fixed_fallback(ctx: ExecutionContext, chat: ChatManage) -> None:
    """将配置的固定兜底话术写入 ``chat.state.chat_response`` 并推送给前端。"""
    content = chat.request.fallback_response
    chat.state.chat_response = ChatResponse(content)
    await emit_fixed_answer(ctx, chat, content)


async def emit_fixed_answer(ctx: ExecutionContext, chat: ChatManage, content: str) -> None:
    """发送固定兜底终态回答事件；若当前请求禁用引用，则先清除文本中残留的引文协议标签。"""
    if not chat.request.citations_enabled():
        content = _without_citations(content)
    await emit(ctx, chat, "final_answer", {"content": content, "done": True, "is_fallback": True}, event_id("fallback"))


async def document_listing(chat: ChatManage, knowledge: QAKnowledgeRepository) -> str:
    """列出当前涉及文献库中已启用的前 50 篇文献标题与简介，供兜底提示词告知用户库内现有文献范围。"""
    req = chat.request
    kb_ids = dict.fromkeys([t.knowledge_base_id for t in req.search_targets] + list(req.search.knowledge_base_ids or ()))
    lines = []
    for kb in kb_ids:
        try:
            versions = await knowledge.list_knowledge_by_knowledge_base_id(kb)
        except Exception:
            logger.warning("Failed to list knowledge for %s", kb, exc_info=True)
            continue
        for version in versions:
            title = version.title or version.file_name
            if version.enable_status != "enabled" or not title:
                continue
            line = f"- {title}"
            if version.file_type:
                line += f" ({version.file_type})"
            if version.description:
                desc = version.description
                line += ": " + (desc[:100] + "..." if len(desc) > 100 else desc)
            lines.append(line + "\n")
            if len(lines) == 50:
                return "".join(lines) + "... (showing first 50 documents)\n"
    return "".join(lines)


def event_id(kind: str) -> str:
    """生成带随机短前缀与类型后缀的事件唯一标识（如 ``a1b2c3d4-fallback``）。"""
    return f"{uuid4().hex[:8]}-{kind}"


# ---------------------------------------------------------------------------
# 内部引文标签剥离辅助函数
# ---------------------------------------------------------------------------


def _without_citations(text: str) -> str:
    """在禁用引用标注且无引文注册表的固定回答中，安全剥离 ``<ref>``/``<kb>``/``<web>`` 及内部 URI 句柄。"""
    def literal_ref(match: re.Match[str]) -> str:
        raw = match[0]
        tag = raw
        if '\\"' in tag:
            try:
                tag = json.loads('"' + tag + '"')
            except ValueError:
                return ""
        if "://" in tag:
            return ""
        attr = re.search(r"""(?i)\bid\s*=\s*(["'])(.*?)\1""", tag)
        if attr is not None:
            value = html.unescape(attr[2]).strip()
            if not value or re.fullmatch(r"(?i)[cdbw][1-9][0-9]*", value):
                return ""
        return raw

    text = re.sub(r"res://[0-9]+", "", text)
    text = re.sub(r"(?is)<(?:kb|web)(?:\s|$)[^>]*(?:>|$)", "", text)
    text = re.sub(r"(?is)<ref(?:\s|$)[^>]*(?:>|$)", literal_ref, text)
    return re.sub(r"(?ai)\b(?:chunk|doc|kb|url)://[1-9][0-9]*(?![0-9a-z_-])", "", text)
