"""重排与上下文合并后的权威引文分块回查与防幻觉溯源挂接。

在学术文献深度调研中，虽然送给大模型的段落可能由父块、相邻块或图表说明合并改写而成，
但前端点击 ``[1]`` 跳页高亮与防幻觉引文校验（``CitationRegistry``）必须精确指向数据库中
未改写的原始文献分块及其 PDF ``source_locators``。本模块负责：
1. ``attach_citation_sources``：针对全部被改写或包含子块的合并结果，批量回查直接关联块、
   父/祖先块、同父兄弟块以及挂载在文本块下的 ``image_ocr`` / ``image_caption`` 图像子块，
   按原文块序组装并校验 ``citation_sources``；
2. ``record_citation_source_evidence``：记录因正文剪裁后仅在原始引文正文暴露出的
   ``resource://`` 存储句柄至 ``evidence_handles``；
3. ``expand_citation_sources``：按相关度顺序将合并结果列表展平为去重后的原始可引用分块列表。
"""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from dataclasses import replace

from ..retrieval.image_evidence import filter_image_info_by_content_urls, prune_markdown_images_by_image_info
from ..retrieval.search import ImageSearchResult, SearchResult
from ..retrieval.search_result_repository import ChunkChildrenRepository, SearchChunk, SearchChunkRepository
from ..type.qa import ExecutionContext
from .merge_overlap import MergeHit

logger = logging.getLogger(__name__)

# 归属于合并正文中的图表识别文本（OCR 与 Caption）仍对应各自独立的权威引文源 ID。
_RECOGNIZED_IMAGE_TYPES = frozenset({"image_ocr", "image_caption"})
# 匹配 22 位 URL-safe Base64 标识的内部托管资源句柄（如 resource://...）。
_RESOURCE_REFERENCE = re.compile(r"resource://[A-Za-z0-9_-]{22}(?![A-Za-z0-9_-])")


# ---------------------------------------------------------------------------
# 公开权威引文挂接、资源句柄记录与引文展平入口
# ---------------------------------------------------------------------------


async def attach_citation_sources(
    repo: SearchChunkRepository | None, results: list[MergeHit], ctx: ExecutionContext,
) -> list[SearchResult]:
    """为合并与扩展后的 ``MergeHit`` 列表批量回查数据库原始分块并挂载已核实的 ``citation_sources``。

    容错策略：
        - 未注入 ``repo`` 时，仅对已标记扩展的结果执行终态收口，普通未扩展命中保持原样回退自引用；
        - 若仓储不支持 ``ChunkChildrenRepository``（缺失 ``list_chunks_by_parent_ids``），
          记录告警并跳过同父兄弟引文解析，其余直接引用仍正常组装。
    """
    if repo is None:
        # 对未扩展的普通命中不得写入 sub_chunk_id，否则会误触发改写推断并屏蔽其默认自引用回退。
        return [_finalize(hit) if hit.already_expanded else hit.row for hit in results]

    ids = dict.fromkeys(chunk_id for hit in results if hit.row.content_rewritten or hit.sub_chunk_ids
                        for chunk_id in (hit.row.id, *hit.sub_chunk_ids))
    if not ids:
        return [hit.row for hit in results]

    ctx.check_cancelled()
    try:
        chunks = await repo.list_chunks_by_ids(list(ids))
    except Exception:
        ctx.check_cancelled()
        logger.warning("Merge citation_lookup_failed", exc_info=True)
        return [_finalize(hit) for hit in results]

    by_id = {chunk.source.chunk_id: chunk for chunk in chunks}
    parents = dict.fromkeys(chunk.source.parent_chunk_id for chunk in chunks if chunk.source.parent_chunk_id)
    # 针对 image -> text -> parent_text 三层结构，通过中间 text 父块回查其祖先 parent_text 以定位兄弟文本子块。
    if parents:
        ctx.check_cancelled()
        try:
            ancestors = await repo.list_chunks_by_ids(list(parents))
        except Exception:
            logger.warning("Merge citation_ancestor_lookup_failed", exc_info=True)
        else:
            for chunk in ancestors:
                by_id[chunk.source.chunk_id] = chunk
                if chunk.source.parent_chunk_id:
                    parents[chunk.source.parent_chunk_id] = None

    if isinstance(repo, ChunkChildrenRepository):
        if parents:
            ctx.check_cancelled()
            try:
                siblings = await repo.list_chunks_by_parent_ids(list(parents))
            except Exception:
                logger.warning("Merge citation_sibling_lookup_failed", exc_info=True)
            else:
                by_id.update((chunk.source.chunk_id, chunk) for chunk in siblings)

        # 拼入文本上下文中的图表 OCR 与 Caption 文本依然保持各自独立的原始分块 ID。
        text_ids = [chunk.source.chunk_id for chunk in by_id.values() if chunk.chunk_type == "text"]
        if text_ids:
            ctx.check_cancelled()
            try:
                images = await repo.list_chunks_by_parent_ids(text_ids)
            except Exception:
                logger.warning("Merge citation_image_lookup_failed", exc_info=True)
            else:
                by_id.update((chunk.source.chunk_id, chunk) for chunk in images
                             if chunk.chunk_type in _RECOGNIZED_IMAGE_TYPES)
    elif parents:
        logger.warning("Merge citation_sibling_lookup_unavailable: chunk repository lacks list_chunks_by_parent_ids; "
                       "sibling citations cannot be resolved for %d parent chunks", len(parents))

    ctx.check_cancelled()
    return [_finalize(hit, _citation_sources(hit, by_id))
            if hit.row.content_rewritten or hit.sub_chunk_ids else hit.row for hit in results]


def expand_citation_sources(results: Sequence[SearchResult]) -> list[SearchResult]:
    """按相关度顺序展平检索结果中的全部已核实可引用分块（每条原始分块 ID 仅出现一次）。"""
    sources: dict[str, SearchResult] = {}
    for row in results:
        if row is not None:
            for source in row.citable_sources:
                sources.setdefault(source.id, source)
    return list(sources.values())


def record_citation_source_evidence(row: SearchResult) -> SearchResult:
    """收集原始 ``citation_sources`` 中暴露、但未出现在合并正文或 ``image_info`` 内的 ``resource://`` 存储句柄。"""
    retained = row.evidence_handles if isinstance(row, ImageSearchResult) else ()
    seen = set(retained)
    for text in (row.content, row.matched_content, row.image_info):
        seen.update(match[0] for match in _RESOURCE_REFERENCE.finditer(text))

    handles = list(retained)
    for source in row.citation_sources or ():
        for match in _RESOURCE_REFERENCE.finditer(source.content):
            if match[0] not in seen:
                seen.add(match[0])
                handles.append(match[0])
    return (replace(ImageSearchResult.from_result(row), evidence_handles=tuple(handles))
            if len(handles) != len(retained) else row)


# ---------------------------------------------------------------------------
# 内部引文快照融合与候选筛选辅助函数
# ---------------------------------------------------------------------------


def _finalize(hit: MergeHit, sources: tuple[SearchResult, ...] = ()) -> SearchResult:
    """将工作节点 ``MergeHit`` 收口为最终不可变 ``SearchResult``，验证快照完整性并挂接资源句柄。"""
    row = hit.row
    if not (row.content_rewritten or hit.sub_chunk_ids):
        return row
    citations = sources or None
    if hit.verified_sources:
        # 复用已有引文快照时，必须同时覆盖后续再次合并进正文的所有新增待核实分块。
        verified = dict(hit.verified_sources)
        for source in sources:
            verified.setdefault(source.id, source)
        citations = None
        if hit.pending_citation_ids.issubset(verified):
            citations = tuple(sorted(verified.values(), key=lambda source: (source.chunk_index, source.id)))
    sub_chunk_ids = tuple(hit.sub_chunk_ids) or (None if row.sub_chunk_ids_are_matches else row.sub_chunk_id)
    result = replace(row, content_rewritten=True, sub_chunk_id=sub_chunk_ids,
                     sub_chunk_ids_are_matches=False, citation_sources=citations)
    return record_citation_source_evidence(result) if citations else result


def _citation_sources(hit: MergeHit, by_id: dict[str, SearchChunk]) -> tuple[SearchResult, ...]:
    """从已加载分块映射中筛选出归属当前合并正文的有效原始引文分块，并按文档块序排列。"""
    row = hit.row
    direct_ids = {row.id, *hit.sub_chunk_ids}
    allowed_parents = set()
    for chunk_id in direct_ids:
        if (chunk := by_id.get(chunk_id)) is not None:
            parent_id = chunk.source.parent_chunk_id or ""
            allowed_parents.add(parent_id)
            if (parent := by_id.get(parent_id)) is not None and parent.chunk_type == "text":
                allowed_parents.add(parent.source.parent_chunk_id or "")

    candidates = []
    for chunk in by_id.values():
        source = chunk.source
        if (not chunk.is_enabled or source.knowledge_id != row.knowledge_id or
                source.knowledge_base_id != row.knowledge_base_id or not source.text or chunk.chunk_type == "parent_text"):
            continue
        parent_id = source.parent_chunk_id or ""
        direct = source.chunk_id in direct_ids
        is_image = chunk.chunk_type in _RECOGNIZED_IMAGE_TYPES
        parent = by_id.get(parent_id)
        related = (direct or parent_id in allowed_parents or
                   (is_image and parent is not None and (parent.source.parent_chunk_id or "") in allowed_parents))
        if not related:
            continue
        body = prune_markdown_images_by_image_info(source.text, row.image_info)
        image_hit = is_image and bool(filter_image_info_by_content_urls(row.content, source.image_info))
        if direct or image_hit or (body.strip() and body in row.content):
            candidates.append(source)

    output = []
    for source in sorted(candidates, key=lambda source: (source.chunk_index, source.chunk_id)):
        original = replace(
            row, id=source.chunk_id, content=source.text, chunk_index=source.chunk_index, chunk_type=source.chunk_type,
            parent_chunk_id=source.parent_chunk_id or "", source_locators=source.source_locators,
            start_at=source.start_at or 0, end_at=source.end_at or 0, content_revision=source.content_revision,
            context_header=source.context_header, chunk_metadata=source.chunk_metadata, matched_content="",
            content_rewritten=False, sub_chunk_id=None, sub_chunk_ids_are_matches=False,
            citation_sources=None, primary_source=source,
        )
        if isinstance(original, ImageSearchResult):
            original = replace(original, image_info=source.image_info)
        output.append(original)
    return tuple(output)
