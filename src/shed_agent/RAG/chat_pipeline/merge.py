"""文献检索流水线的 ``CHUNK_MERGE`` 阶段与独立 ``ContextMerger`` 实现。

学术论文的方法论推导、实验设置与图表说明往往跨多个连续分块。本模块将重排入选的
零散片段重组为完整、低冗余且可精确溯源的上下文证据：
1. 输入选择与去重：优先消费 ``rerank_result``；重排跳过或失败时回退至 ``search_result`` 并
   按 ``top_k`` 截断（保底保留图谱命中）；
2. 父块回溯（``resolve_parent_chunks``）：对命中文本子块或图表子块回查父文本块及二级
   祖先块，同时按子块作用域精确剪裁父块内与本次命中无关的图片标记；
3. 连续块合并与短块邻块扩展：按 ``(knowledge_base_id, knowledge_id, chunk_type)`` 分组
   执行坐标感知顺序合并 -> 扩展过短文本块的前后邻块 -> 二次顺序合并；
4. 终态去重与权威引文挂载：执行全局部分重叠淘汰，并通过 ``attach_citation_sources``
   将每段合并正文回指至数据库中未改写的原始分块快照及 PDF ``source_locators``。
"""

from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import TypeGuard

from ..retrieval.image_evidence import (
    IMAGE_CHILD_TYPES, capture_image_evidence, clear_image_info_text_matching_body, collect_scoped_image_info,
    filter_image_info_by_content_urls, prune_markdown_images_by_image_info,
)
from ..retrieval.retriever import MatchType
from ..retrieval.search import ContextMerger, ImageSearchResult, SearchResult
from ..retrieval.search_result_repository import ChunkChildrenRepository, SearchChunk, SearchChunkRepository
from ..type.chatmanage import ChatManage, EventType, RetrievalStage
from ..type.qa import ExecutionContext
from .citation_sources import attach_citation_sources
from .events import Next, PluginError, StagePlugin
from .merge_expand import expand_short_context_with_neighbors
from .merge_overlap import MergeHit, join_chunk_content, merge_sequential_chunks, remove_partial_overlaps
from .search import remove_duplicate_results

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 核心上下文合并阶段插件与独立 ContextMerger 入口
# ---------------------------------------------------------------------------


@dataclass(kw_only=True)
class PluginMerge(StagePlugin):
    """检索流水线 ``CHUNK_MERGE`` 阶段插件，同时满足独立 ``ContextMerger`` 协议。

    父块扩展后的兄弟分块与图表引文回查需要 ``chunk_repo`` 同时实现 ``ChunkChildrenRepository``。
    """

    chunk_repo: SearchChunkRepository | None = None
    # 保留既有插件绑定字段；运行时当前父块与邻块正文统一从 chunk_repo 读取。
    chunk_service: ContextMerger | None = None
    # 允许在重排结果为空的回退路径下，额外保底保留宿主注入的图谱命中。
    fallback_keep_match_types: frozenset[MatchType] = frozenset({MatchType.GRAPH})

    events = (EventType.CHUNK_MERGE,)

    async def on_event(self, ctx: ExecutionContext, event: EventType, chat: ChatManage, next: Next) -> PluginError | None:
        """处理 ``CHUNK_MERGE`` 事件：选取输入候选、执行多步合并并将结果写入 ``chat.state.merge_result``。"""
        ctx.check_cancelled()
        if not chat.needs_retrieval():
            return await next()
        logger.info("Merge input session_id=%s candidate_cnt=%d", chat.request.session_id, len(chat.state.rerank_result or ()))

        candidates = self.select_input_results(chat)
        results = await self.merge(candidates, ctx=ctx)
        ctx.check_cancelled()
        if candidates or results:
            chat.state.merge_result = results
        return await next()

    async def merge(self, results: Sequence[SearchResult], *, ctx: ExecutionContext | None = None) -> list[SearchResult]:
        """对已入选的检索命中执行完整合并流水线（去重 -> 父块扩展 -> 顺序合并 -> 邻块扩展 -> 去重叠 -> 引文回查）。"""
        ctx = ctx if ctx is not None else ExecutionContext()
        ctx.check_cancelled()
        hits = [MergeHit(row) for row in self.dedup("dedup_summary", results)]
        logger.info("Merge candidate_ready chunk_cnt=%d", len(hits))
        if not hits:
            logger.warning("Merge output chunk_cnt=0 reason=no_candidates")
            return []

        hits = await self.resolve_parent_chunks(hits, ctx)
        ctx.check_cancelled()
        hits = await self.group_and_merge_current_content(hits)
        hits = await expand_short_context_with_neighbors(self.chunk_repo, hits, ctx)
        ctx.check_cancelled()
        hits = await self.group_and_merge_current_content(hits)
        ctx.check_cancelled()

        by_id: dict[str, MergeHit] = {}
        for hit in hits:
            by_id.setdefault(hit.row.id, hit)
        unique = self.dedup("final_dedup", [hit.row for hit in hits])
        hits = []
        for row in unique:
            hit = by_id[row.id]
            hit.row = row
            hits.append(hit)
        hits = remove_partial_overlaps(hits)
        ctx.check_cancelled()
        return await attach_citation_sources(self.chunk_repo, hits, ctx)

    def select_input_results(self, chat: ChatManage) -> list[SearchResult]:
        """重排已执行时保留其过滤结果。跳过或失败时才按原始召回分数截断。"""
        if chat.state.rerank_result is not None:
            return [row for row in chat.state.rerank_result if row is not None]

        results = sorted((row for row in chat.state.search_result or () if row is not None),
                         key=lambda row: row.score, reverse=True)
        top_k = chat.request.effective_rerank_top_k
        input_count = len(results)
        if 0 < top_k < input_count:
            results = results[:top_k] + [row for row in results[top_k:] if row.match_type in self.fallback_keep_match_types]
            if len(results) < input_count:
                chat.record_retrieval_cut(RetrievalStage.MERGE, input_count)
        logger.info("Merge fallback reason=rerank_not_applied input_cnt=%d kept_cnt=%d", input_count, len(results))
        return results

    async def resolve_parent_chunks(self, results: list[MergeHit], ctx: ExecutionContext) -> list[MergeHit]:
        """批量回查父块与图表子块的二级祖先父块，并在限定作用域内拼接完整上下文与剪裁无关图片。"""
        if not results or self.chunk_repo is None:
            return results
        targets = [hit for hit in results if not hit.already_expanded]
        ids = list(dict.fromkeys(hit.row.parent_chunk_id for hit in targets if hit.row.parent_chunk_id))
        if not ids:
            return results

        ctx.check_cancelled()
        try:
            parents = await self.chunk_repo.list_chunks_by_ids(ids)
        except Exception:
            logger.warning("Merge parent_resolve_failed", exc_info=True)
            return results
        parent_map = {chunk.source.chunk_id: chunk for chunk in parents}

        image_text_parent_ids = {hit.row.parent_chunk_id for hit in targets if hit.row.chunk_type in IMAGE_CHILD_TYPES}
        grandparent_ids = list(dict.fromkeys(
            parent.source.parent_chunk_id for parent in parents
            if parent.source.chunk_id in image_text_parent_ids and parent.chunk_type == "text"
            and parent.source.parent_chunk_id and parent.source.parent_chunk_id not in parent_map
        ))
        if grandparent_ids:
            ctx.check_cancelled()
            try:
                grandparents = await self.chunk_repo.list_chunks_by_ids(grandparent_ids)
            except Exception:
                logger.warning("Merge grandparent_fetch_failed", exc_info=True)
            else:
                parent_map.update((chunk.source.chunk_id, chunk) for chunk in grandparents)

        text_children = collect_scoped_text_child_ids(targets, parent_map)
        scoped = {}
        if isinstance(self.chunk_repo, ChunkChildrenRepository):
            scoped = await collect_scoped_image_info(self.chunk_repo, text_children, check_cancelled=ctx.check_cancelled)

        ctx.check_cancelled()
        for hit in targets:
            row = hit.row = capture_image_evidence(hit.row)
            if not row.parent_chunk_id:
                continue
            if row.chunk_type == "text":
                parent = parent_map.get(row.parent_chunk_id)
                if not _valid_parent(row, parent, "parent_text"):
                    continue
                logger.info("Merge parent_resolve child_id=%s parent_id=%s child_len=%d parent_len=%d scoped_img=true",
                            row.id, row.parent_chunk_id, len(row.content), len(parent.source.text))
                row = assign_scoped_image_info(row, scoped, row.id)
                parent_content = prune_markdown_images_by_image_info(parent.source.text, row.image_info)
                hit.row = replace(row, content=join_chunk_content(parent_content, row.content, "\n\n"), content_rewritten=True)
                hit.sub_chunk_ids.setdefault(row.id, None)

            elif row.chunk_type in IMAGE_CHILD_TYPES:
                text_parent = parent_map.get(row.parent_chunk_id)
                if not _valid_parent(row, text_parent, "text"):
                    continue
                text = text_parent.source
                hit_image_info, recognized = row.image_info, row.content
                grandparent = parent_map.get(text.parent_chunk_id or "")
                content_source = grandparent.source if _valid_parent(row, grandparent, "parent_text") else text

                row = replace(row, content=text.text, chunk_index=text.chunk_index, content_rewritten=True)
                row = assign_scoped_image_info(row, scoped, text.chunk_id)
                if not row.image_info and hit_image_info:
                    row = _with_image_info(row, filter_image_info_by_content_urls(text.text, hit_image_info))
                text_content = prune_markdown_images_by_image_info(text.text, row.image_info)
                parent_content = prune_markdown_images_by_image_info(content_source.text, row.image_info)
                content = join_chunk_content(parent_content, text_content, "\n\n")
                content = join_chunk_content(content, recognized, "\n\n")
                row = _with_image_info(row, clear_image_info_text_matching_body(row.image_info, recognized, row.chunk_type))
                hit.row = replace(row, content=content)
                hit.sub_chunk_ids.setdefault(row.id, None)
                logger.info("Merge image_parent_resolve child_id=%s child_type=%s text_id=%s parent_id=%s "
                            "match_len=%d parent_len=%d scoped=true", row.id, row.chunk_type, text.chunk_id,
                            content_source.chunk_id, len(content), len(content_source.text))
        return results

    @staticmethod
    async def group_and_merge_current_content(results: list[MergeHit]) -> list[MergeHit]:
        """按 ``(knowledge_base_id, knowledge_id, chunk_type)`` 分组并在工作线程并发执行文档序合并。"""
        groups: dict[tuple[str, str, str], list[MergeHit]] = defaultdict(list)
        for hit in results:
            row = hit.row
            groups[row.knowledge_base_id, row.knowledge_id, row.chunk_type].append(hit)
        logger.info("Merge group_summary knowledge_cnt=%d", len({key[:2] for key in groups}))

        def merge_group(chunks: list[MergeHit]) -> list[MergeHit]:
            knowledge_id = chunks[0].row.knowledge_id
            logger.info("Merge group_process knowledge_id=%s chunk_cnt=%d", knowledge_id, len(chunks))
            chunks.sort(key=lambda hit: (hit.row.chunk_index, hit.row.id))
            merged = merge_sequential_chunks(chunks)
            logger.info("Merge group_output knowledge_id=%s merged_chunks=%d", knowledge_id, len(merged))
            return merged

        group_results = await asyncio.gather(*(asyncio.to_thread(merge_group, chunks) for chunks in groups.values()))
        merged = [hit for group in group_results for hit in group]
        merged.sort(key=lambda hit: (-hit.row.score, hit.row.knowledge_id, hit.row.chunk_type, hit.row.chunk_index, hit.row.id))
        logger.info("Merge output merged_total=%d", len(merged))
        return merged

    @staticmethod
    def dedup(label: str, results: Sequence[SearchResult]) -> list[SearchResult]:
        """调用全局结果去重并在数量缩减时输出带阶段标签的审计日志。"""
        unique = remove_duplicate_results(results)
        if len(unique) < len(results):
            logger.info("Merge %s before=%d after=%d", label, len(results), len(unique))
        return unique


# ---------------------------------------------------------------------------
# 作用域图表元信息收集与私有校验辅助函数
# ---------------------------------------------------------------------------


def collect_scoped_text_child_ids(results: list[MergeHit], parent_map: dict[str, SearchChunk]) -> dict[tuple[str, str, str], None]:
    """收集需要进行作用域图片信息回查的文本子块三元组 ``(kb_id, knowledge_id, chunk_id)``。"""
    ids = {}
    for hit in results:
        row = hit.row
        if not row.parent_chunk_id:
            continue
        if row.chunk_type == "text":
            parent = parent_map.get(row.parent_chunk_id)
            if parent is not None and parent.chunk_type == "parent_text":
                ids[row.knowledge_base_id, row.knowledge_id, row.id] = None
        elif row.chunk_type in IMAGE_CHILD_TYPES:
            ids[row.knowledge_base_id, row.knowledge_id, row.parent_chunk_id] = None
    return ids


def assign_scoped_image_info(row: SearchResult, scoped: dict[tuple[str, str, str], str], text_child_id: str) -> SearchResult:
    """将按文本子块作用域聚合的 ``image_info`` 赋给当前命中；未命中作用域缓存时按正文 URL 剪裁原信息。"""
    info = scoped.get((row.knowledge_base_id, row.knowledge_id, text_child_id))
    if info:
        return _with_image_info(row, info)
    if row.image_info:
        return _with_image_info(row, filter_image_info_by_content_urls(row.content, row.image_info))
    return row


def _valid_parent(row: SearchResult, parent: SearchChunk | None, chunk_type: str) -> TypeGuard[SearchChunk]:
    """校验父分块存在、含非空正文、类型匹配且严格归属于同一知识库与同一篇文献。"""
    return bool(parent is not None and parent.source.text and parent.chunk_type == chunk_type
                and (parent.source.knowledge_base_id, parent.source.knowledge_id) == (row.knowledge_base_id, row.knowledge_id))


def _with_image_info(row: SearchResult, info: str) -> SearchResult:
    """仅当 ``image_info`` 发生变化时提升并拷贝生成新的 ``ImageSearchResult``。"""
    return replace(ImageSearchResult.from_result(row), image_info=info) if info != row.image_info else row
