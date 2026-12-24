"""学术文献摘要生成与按批派生问题生成服务。

本模块复用入库侧多通道索引路由、模型协议及检索侧 ``DocumentChunkMetadata`` /
``GeneratedQuestion`` 元数据契约，负责执行两类 LLM 语义增强子任务：
1. **文献摘要与结构化画像**（``GenerationService.process_summary_generation``）：
   - 拼接去重正文、附挂图表描述与自定义元数据生成摘要提示输入；
   - 产出文献级摘要（写回 ``knowledges.description``）、结构化画像（``knowledges.profile``）
     以及基于确定性 UUIDv5 的 ``summary`` 分块并写入混合检索索引；
   - 若 PostgreSQL 已落库但 ES/队列确认失败，重投时原地复用已有摘要块直接补写索引，不重复计费；
   - 末次重试失败时以首块前 500 字符降级写回兜底描述，避免文献列表空白；
2. **按批派生问题生成**（``GenerationService.process_question_generation``）：
   - 携带前后相邻边界正文与图表富化上下文为每块生成多个学术检索问题；
   - 单块模型失败仅记录告警跳过，不拖累整批；重投时若修订号一致则复用已落库问题直接补写索引。
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from time import time_ns
from uuid import NAMESPACE_URL, uuid5

from ..chat_pipeline.qa_config import language_name
from ..chat_pipeline.qa_resolution import CHAT_MODEL
from ..indexing.chunk_index import (
    IndexEngineResolver,
    IndexWriter,
    resolve_index_embedder,
    resolve_index_engine_for_kb,
)
from ..indexing.chunk_models import Knowledge, StoredChunk
from ..ingest.knowledge_process import _process_overrides
from ..ingest.knowledge_process_config import KnowledgeBase, resolve_process_config
from ..prompts import RagPrompts
from ..retrieval.rerank_passage import DocumentChunkMetadata, GeneratedQuestion
from ..retrieval.retriever import IndexInfo, SourceType
from ..type.qa import ChatMessage
from .post_process_content import (
    build_summary_chunk_content,
    completion_budget,
    enrich_content,
    parse_document_summary,
    parse_generated_questions,
    question_count,
    question_prompt,
    summary_input,
)
from .post_process_models import (
    PostProcessModelService,
    PostProcessRepository,
    QuestionGenerationPayload,
    SummaryGenerationPayload,
)

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 1. 摘要与派生问题核心生成服务
# ---------------------------------------------------------------------------
@dataclass(slots=True, kw_only=True)
class GenerationService:
    """文献摘要与分块派生问题执行器，复用入库索引路由与只读提示词模板集。"""

    repo: PostProcessRepository
    prompts: RagPrompts
    models: PostProcessModelService | None = None
    index_engine: IndexWriter | None = None
    resolve_index_engine: IndexEngineResolver | None = None
    summary_max_input_chars: int = 8192
    summary_max_tokens: int = 1024

    async def process_summary_generation(
        self, payload: SummaryGenerationPayload, knowledge: Knowledge, kb: KnowledgeBase, *, final: bool,
    ) -> None:
        """为单篇文献生成结构化摘要与画像，条件落库并同步写入 ``summary`` 检索索引块。"""
        # PostgreSQL 已提交、ES 或队列确认失败时，原地重写同一条索引，避免再次计费。
        if knowledge.summary_status == "completed":
            if kb.vector_enabled or kb.keyword_enabled:
                saved = await self.repo.list_chunks_by_knowledge_id_and_types(knowledge.id, ("summary",))
                check_binding(knowledge, saved)
                if saved:
                    await self._index_summary(payload, knowledge, kb, saved[-1])
            return
        if not kb.summary_model_id:
            await self.repo.set_summary_status(payload, "failed")
            return
        await self.repo.set_summary_status(payload, "processing")
        texts = await self.repo.list_chunks_by_knowledge_id_and_types(knowledge.id, ("text",))
        check_binding(knowledge, texts)
        texts.sort(key=lambda c: c.chunk_index)
        images = await self.repo.image_info_by_parent(knowledge, [c.id for c in texts]) if texts else {}
        content = summary_input(knowledge, texts, images, self.summary_max_input_chars) if texts else ""
        if not content:
            if not await self.repo.save_summary(payload, knowledge, texts, "", None, None, failed=True):
                await self.repo.set_summary_status(payload, "failed")
            return
        if not await self.repo.subtask_pending(payload):
            return
        try:
            chat = await self.require_models().get_chat_model(kb.summary_model_id)
            prompt = self.prompts.render("generate_summary", language=language_name(payload.language))
            response = await chat.chat(
                [ChatMessage(role="system", content=prompt), ChatMessage(role="user", content=content)],
                temperature=0.3, max_tokens=self.summary_max_tokens, thinking=False,
            )
            summary, profile = parse_document_summary(response)
        except Exception:
            if final:
                await self.repo.save_summary(payload, knowledge, texts, texts[0].content.strip()[:500],
                                             None, None, failed=True)
            raise

        chunk = None
        if kb.vector_enabled or kb.keyword_enabled:
            # 保留既有幂等键。摘要属于整篇文献，第一段并非它的父块。
            chunk = StoredChunk(
                id=str(uuid5(NAMESPACE_URL, f"shed:summary:{knowledge.id}:{payload.attempt}:{texts[0].id}")),
                knowledge_id=knowledge.id, knowledge_base_id=kb.id, chunk_index=texts[-1].chunk_index + 1,
                content=build_summary_chunk_content(summary, profile), chunk_type="summary",
                start_at=0, end_at=0,
            )
        if not await self.repo.save_summary(payload, knowledge, texts, summary, profile, chunk):
            await self.repo.set_summary_status(payload, "failed")
            return
        if chunk:
            await self._index_summary(payload, knowledge, kb, chunk)

    async def process_question_generation(
        self, payload: QuestionGenerationPayload, knowledge: Knowledge, kb: KnowledgeBase, *, retry: bool,
    ) -> None:
        """为当前批次的每个正文分块生成派生检索问题，保存至分块元数据并批量写入索引。"""
        if not self.prompts.templates.get("generate_questions", "").strip():
            raise ValueError("generate questions prompt not configured")
        overrides = _process_overrides(knowledge)
        config = resolve_process_config(kb, overrides).question_generation_config
        models = self.require_models()
        if any(q and q.model_id.strip() for q in (
            kb.question_generation_config, overrides.question_generation_config if overrides else None,
        )):
            model = await models.get_model_by_id(config.model_id)
            if not model or model.type != CHAT_MODEL or not model.active:
                raise ValueError("question model must be an active chat model")
        chat = await models.get_chat_model(config.model_id)
        embedder = await resolve_index_embedder(kb, models)
        engine = await resolve_index_engine_for_kb(kb, self.index_engine, self.resolve_index_engine)
        count = question_count(payload.question_count)
        ids = (payload.prev_chunk_id, *payload.chunk_ids, payload.next_chunk_id)
        requested = [cid for cid in ids if cid]
        chunks = await self.repo.list_chunks_by_knowledge_id_and_types(knowledge.id, ("text",), requested)
        check_binding(knowledge, chunks)
        by_id = {c.id: c for c in chunks}
        images = await self.repo.image_info_by_parent(knowledge, requested)
        contents = {c.id: enrich_content(c.content, [images.get(c.id, "")]) for c in chunks}
        entries = []
        for i, cid in enumerate(payload.chunk_ids, start=1):
            chunk = by_id.get(cid)
            if not chunk or not chunk.content.strip():
                continue
            if not await self.repo.subtask_pending(payload):
                return
            # 索引调用失败后重投，同一修订沿用已经落库的问题和 source_id。
            generated: Sequence[GeneratedQuestion] = ()
            if retry and chunk.metadata:
                meta = DocumentChunkMetadata.from_chunk_metadata(chunk.metadata)
                if meta.generated_questions_revision == chunk.content_revision:
                    generated = meta.generated_questions
            if not generated:
                prompt = question_prompt(
                    self.prompts, contents[cid], contents.get(ids[i - 1], ""), contents.get(ids[i + 1], ""),
                    knowledge.title, count, payload.language, config.custom_instructions,
                )
                try:
                    response = await chat.chat(
                        [ChatMessage(role="user", content=prompt)], temperature=0.7,
                        max_tokens=completion_budget("GENERATE_QUESTIONS_MAX_TOKENS"), thinking=False,
                    )
                    questions = parse_generated_questions(response.content, count)
                except Exception as exc:
                    # 与批处理 worker 一致，单块请求失败不重跑整个批次。
                    logger.warning("Question generation failed for %s (%s)", cid, type(exc).__name__)
                    continue
                if not questions:
                    continue
                start = time_ns()
                generated = [GeneratedQuestion(id=f"q{start + j}", question=text,
                                               content_revision=chunk.content_revision)
                             for j, text in enumerate(questions)]
            if await self.repo.save_questions(payload, chunk, [asdict(q) for q in generated]):
                entries.extend(_index_info(knowledge, chunk, q) for q in generated)
        if entries and await self.repo.subtask_pending(payload):
            await engine.batch_index(embedder, entries)

    def require_models(self) -> PostProcessModelService:
        """校验后处理模型服务已注入，缺失时抛出明确运行时异常。"""
        if self.models is None:
            raise RuntimeError("no post-process model service configured")
        return self.models

    async def _index_summary(
        self, payload: SummaryGenerationPayload, knowledge: Knowledge, kb: KnowledgeBase, chunk: StoredChunk,
    ) -> None:
        """仅在槽位仍有效时将摘要分块写入知识库绑定的检索引擎。"""
        if await self.repo.subtask_pending(payload):
            engine = await resolve_index_engine_for_kb(kb, self.index_engine, self.resolve_index_engine)
            embedder = await resolve_index_embedder(kb, self.models)
            await engine.batch_index(embedder, [_index_info(knowledge, chunk)])


# ---------------------------------------------------------------------------
# 2. 公开不可重试异常、分块归属核验与索引条目构造辅助
# ---------------------------------------------------------------------------
class SkipPostProcessRetry(RuntimeError):
    """不可恢复的后处理消息格式或文献归属错误，队列应直接归档。"""


def check_binding(knowledge: Knowledge, chunks: Sequence[StoredChunk]) -> None:
    """校验查询返回的所有分块均严格归属于当前文献与知识库，防止跨文献/跨库串读。"""
    for c in chunks:
        if c is None or c.knowledge_id != knowledge.id or c.knowledge_base_id != knowledge.knowledge_base_id:
            raise SkipPostProcessRetry("post-process chunk binding changed")


def _index_info(knowledge: Knowledge, chunk: StoredChunk, question: GeneratedQuestion | None = None) -> IndexInfo:
    """为摘要分块或单条派生问题构建索引条目（超长问题 ``source_id`` 自动哈希截断至 64 字节以内）。"""
    source, content = chunk.id, chunk.content
    if question:
        source = f"{chunk.id}-{question.id}"
        if len(source.encode()) > 64:
            source = chunk.id + "-q" + hashlib.sha256(question.id.encode()).hexdigest()[:24]
        title = knowledge.title.strip()
        content = (title + "\n" if title else "") + question.question
    return IndexInfo(content=content, source_id=source, source_type=SourceType.CHUNK, chunk_id=chunk.id,
                     knowledge_id=knowledge.id, knowledge_base_id=knowledge.knowledge_base_id,
                     knowledge_type=knowledge.type, is_enabled=chunk.is_enabled)
