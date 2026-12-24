"""文献内联图片与附件引用解析、落盘与事务回滚模块。

在文献转换完成（``ReadResult``）之后、送入自适应分块器之前，学术文档的 Markdown 正文中仍可能
残留内联 Base64 图片（Markdown data URI、HTML ``<img>`` data URI、裸 data URI 与裸 ``base64,``）
或由解析器产出的相对路径附件引用（``ImageRef``）。

本模块提供无状态的 ``ImageResolver`` 编排器，负责：
1. 依次解包链接套图并扫描四类内联载荷与附件引用，跳过代码块字面量，过滤图标与超额/损坏载荷；
2. 将有效图片异步落盘至注入的 ``ImageStore``（如 ``local://exports/``），同时复用 MinerU 已保存的
   ``local://images/`` 图表及其原始图注与页码坐标；
3. 随着每一轮文本改写精确同步图片出现偏移与 ``SourceBlock`` 原文定位区间；
4. 在分块前执行残留 Base64 守卫检查，并在任意异常或协程取消时在 5 秒超时内自动回滚本轮新建图片。
"""

from __future__ import annotations

import asyncio
import logging
import re
from bisect import bisect_right
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, replace
from hashlib import sha256
from operator import attrgetter, itemgetter
from pathlib import PurePosixPath
from uuid import uuid4

from .doc_reader import ImageRef, ReadResult
from .document_source import ImageStore
from .image_validation import ext_from_mime, is_icon_image
from .inline_images import has_unresolved_inline_image, without_code_literals
from .inline_payloads import (
    INLINE_IMAGE_OMITTED,
    InlineImage,
    bare_data_images,
    bare_prefix_images,
    html_data_images,
    markdown_data_images,
)
from .markdown_image_scanner import (
    HTML_IMAGE_SRC,
    linked_image_edits,
    scan_markdown_image_targets,
    split_markdown_image_target,
)
from .models import PDFParseError, SourceBlock, StoredImage
from .source_index import SourceIndex, image_occurrences
from .source_remap import TextEdit, remap_blocks_by_lines, remap_source_blocks, rewrite_markdown, rewritten_edit_starts

logger = logging.getLogger(__name__)

# 单篇文献允许解析落盘的内联图片数量上限、总字节上限、进入多模态理解的数量上限及回滚超时（秒）。
MAX_INLINE_IMAGES_PER_DOCUMENT = 1000
MAX_INLINE_BYTES_PER_DOCUMENT = 100 * 1024 * 1024
MAX_INLINE_IMAGES_FOR_MULTIMODAL = 30
INLINE_IMAGE_ROLLBACK_TIMEOUT = 5

InlinePass = Callable[[str], Iterator[InlineImage | TextEdit]]
ResolvedImages = tuple[str, tuple[StoredImage, ...]]


class UnresolvedInlineImageError(ValueError):
    """完成全部解析轮次后正文中仍残留未处理的内联图片 Base64 载荷，禁止进入分块阶段。"""


@dataclass(frozen=True, slots=True)
class ResolvedDocument:
    """图片解析落盘并同步重映射源码索引后的最终待分块文献对象。"""

    markdown_content: str
    images: tuple[StoredImage, ...]
    source_index: SourceIndex | None

    @property
    def source_blocks(self) -> tuple[SourceBlock, ...]:
        """返回与最终 ``markdown_content`` 对齐的原文定位块列表。"""
        return self.source_index.blocks if self.source_index else ()

    @property
    def multimodal_images(self) -> tuple[StoredImage, ...]:
        """返回需要进入后续 OCR 与 VLM 图注生成管线的图片子集（排除超额跳过项）。"""
        return tuple(image for image in self.images if not image.skip_multimodal)


@dataclass(slots=True)
class InlineQuota:
    """单篇文献内联图片数量与累计字节预算计数器。"""

    count: int = 0
    size: int = 0

    def permits(self, size: int) -> bool:
        """检查并扣减单张内联图片配额，超出篇级数量或总字节上限时返回 ``False``。"""
        if self.count >= MAX_INLINE_IMAGES_PER_DOCUMENT or size > MAX_INLINE_BYTES_PER_DOCUMENT - self.size:
            return False
        self.count += 1
        self.size += size
        return True


class ImageResolver:
    """无状态文献图片解析与存储编排器。

    所有落盘操作仅通过调用方注入的 ``ImageStore`` 完成；绝不主动读取 Markdown 中出现的
    任意宿主磁盘路径或发起远程图片下载。
    """

    async def resolve_document(self, result: ReadResult, file_service: ImageStore) -> ResolvedDocument:
        """执行完整图片解析流水线：四类内联载荷 -> 附件引用 -> 残留守卫 -> 定位索引绑定。

        任一阶段发生异常或任务取消时，自动在超时保护内清理本轮新写入的图片，输入对象保持原样。
        """
        state = _Resolution(result.markdown_content, file_service, result.source_blocks)
        async with state.transaction():
            await state.inline(markdown_data_images, html_data_images, bare_data_images, bare_prefix_images)
            if result.image_refs:
                refs = {ref.original_ref: ref for ref in result.image_refs}
                await state.references(refs)
            if has_unresolved_inline_image(state.markdown):
                raise UnresolvedInlineImageError("unresolved inline image base64 payload remains before chunking")
            return state.finish(result)

    async def resolve_and_store(self, result: ReadResult, file_service: ImageStore) -> ResolvedImages:
        """兼容入口：返回改写后的 Markdown 文本与有序已存图片元组 ``(markdown, images)``。"""
        document = await self.resolve_document(result, file_service)
        return document.markdown_content, document.images

    async def resolve_data_uri_images(self, markdown: str, file_service: ImageStore) -> ResolvedImages:
        """仅解析并落盘 Markdown 图片语法中的 ``data:image/...;base64,...`` 载荷。"""
        return await self._inline_passes(markdown, file_service, markdown_data_images)

    async def resolve_html_data_uri_images(self, markdown: str, file_service: ImageStore) -> ResolvedImages:
        """仅解析并落盘 HTML ``<img>`` 标签中的 ``data:image/...;base64,...`` 载荷。"""
        return await self._inline_passes(markdown, file_service, html_data_images)

    async def resolve_bare_base64_content(self, markdown: str, file_service: ImageStore) -> ResolvedImages:
        """仅解析并落盘正文中未包裹在标准图片标记内的裸 data URI 与裸 ``base64,`` 载荷。"""
        return await self._inline_passes(markdown, file_service, bare_data_images, bare_prefix_images)

    async def resolve_relative_html_images(
        self, markdown: str, file_service: ImageStore, ref_map: Mapping[str, ImageRef],
        saved_refs: dict[str, StoredImage] | None = None,
    ) -> ResolvedImages:
        """解析 HTML ``<img>`` 标签中指向 ``ref_map`` 的相对路径图片引用，并可选同步调用方缓存表。"""
        state = _Resolution(markdown, file_service)
        if saved_refs:
            state.saved.update(saved_refs)
            state.by_filename.update({ref_map[key].filename: image for key, image in saved_refs.items() if key in ref_map})
        async with state.transaction():
            await state.references(ref_map, html_only=True)
            if saved_refs is not None:
                saved_refs.update(state.saved)
            return state.markdown, state.images

    async def _inline_passes(self, markdown: str, file_service: ImageStore, *passes: InlinePass) -> ResolvedImages:
        """在独立事务上下文中按顺序执行指定的一组内联图片扫描器。"""
        state = _Resolution(markdown, file_service)
        async with state.transaction():
            await state.inline(*passes)
            return state.markdown, state.images


def sort_images_by_position(
    markdown: str, images: list[StoredImage], *, preserve_occurrences: bool = False,
) -> list[StoredImage]:
    """按图片地址在可见正文（排除代码块）中的出现位置原地稳定排序。

    默认按 URL 首次出现位置排序；当 ``preserve_occurrences=True`` 时为同一资源的不同出现位置
    独立推进偏移（适配 MinerU 跨页复用同一图表资源的逐页定位）。
    """
    positions = image_occurrences(without_code_literals(markdown), images, preserve_occurrences=preserve_occurrences)
    images[:] = [image for _, image in sorted(positions, key=itemgetter(0))]
    return images


class _Resolution:
    """单次文档解析周期内的可变状态容器（严禁跨文档共享缓存、配额或待回滚清单）。"""

    def __init__(self, markdown: str, store: ImageStore, blocks: tuple[SourceBlock, ...] = ()):
        self.markdown = markdown
        self.store = store
        self.blocks = blocks
        self.positions: list[tuple[int, StoredImage]] = []
        self.created: list[str] = []
        self.discarded: set[str] = set()
        self.quota = InlineQuota()
        self.saved: dict[str, StoredImage] = {}
        self.by_filename: dict[str, StoredImage] = {}

    @property
    def images(self) -> tuple[StoredImage, ...]:
        return tuple(image for _, image in self.positions)

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[None]:
        """事务上下文：成功退出时清理被后续轮次覆写丢弃的孤儿图；异常/取消时全量回滚本轮新建图。"""
        try:
            yield
            if self.discarded:
                # 内容寻址存储可能为多张相同内容返回同一 URL；仅删除本轮创建且最终正文已无引用的文件。
                unused = [url for url in self.created if url in self.discarded and url not in self.markdown]
                if unused:
                    await _rollback(self.store, unused)
        except BaseException:
            if self.created:
                await asyncio.shield(_rollback(self.store, self.created))
            raise

    def apply(self, edits: list[TextEdit], resolved: Mapping[int, StoredImage] | None = None) -> None:
        """应用本轮文本编辑，同步平移已有图片位置、登记新图片位置并重映射 ``SourceBlock``。"""
        if not edits:
            return
        text = rewrite_markdown(self.markdown, edits)
        # 每一轮编辑都会使前序已登记图片发生位移；通过编辑区累计偏移维护准确坐标，不依赖 URL 唯一性。
        starts = rewritten_edit_starts(edits)
        retained = []
        for at, image in self.positions:
            following = bisect_right(edits, at, key=attrgetter("end"))
            if following < len(edits) and edits[following].start < at + len(image.serving_url):
                self.discarded.add(image.serving_url)
                continue
            if following:
                edit = edits[following - 1]
                at += starts[following - 1] + len(edit.replacement) - edit.end
            retained.append((at, image))
        self.positions = retained
        if resolved:
            for idx, image in resolved.items():
                # 裸 Base64/HTML 替换文本外部可能包裹了 ![image](...) 语法，定位至内部真实 URL 起点。
                at = starts[idx] + edits[idx].replacement.rindex(image.serving_url)
                self.positions.append((at, image))
        if self.blocks:
            try:
                mapped = remap_source_blocks(self.blocks, edits)
                self.blocks = tuple(block for block in mapped if block.start < block.end)
            except PDFParseError:
                # 外部阅读器的块区间可能跨越整段图片语法，回退至按文本行对齐以保留可确认定位。
                self.blocks = remap_blocks_by_lines(self.blocks, self.markdown, text)
        self.markdown = text

    async def save(self, data: bytes, mime: str, filename: str = "") -> tuple[str, str]:
        """推断安全扩展名并将图片字节写入存储服务，记录至本轮回滚清单。"""
        ext = ext_from_mime(mime) or PurePosixPath(filename.replace("\\", "/")).suffix
        if not re.fullmatch(r"\.[A-Za-z0-9]{1,16}", ext):
            ext = ".png"
        url = await self.store.save_bytes(data, f"{uuid4()}{ext}", False)
        self.created.append(url)
        return url, sha256(data).hexdigest()

    async def inline(self, *passes: InlinePass) -> None:
        """按顺序执行多轮内联图片扫描；单张解码校验在线程池迭代执行以防阻塞事件循环。"""
        for scan in passes:
            if scan is markdown_data_images:
                self.apply(linked_image_edits(self.markdown))
            if "base64," not in self.markdown.lower():
                break
            edits: list[TextEdit] = []
            resolved: dict[int, StoredImage] = {}
            saved_count = 0
            candidates = scan(self.markdown)
            # 在线程池按需拉取下一候选，避免长时间占用事件循环或同时在内存中驻留整篇所有解码字节。
            while (item := await asyncio.to_thread(next, candidates, None)) is not None:
                if isinstance(item, TextEdit):
                    edits.append(item)
                elif not self.quota.permits(len(item.data)):
                    edits.append(TextEdit(item.start, item.end, INLINE_IMAGE_OMITTED))
                else:
                    url, digest = await self.save(item.data, item.mime_type)
                    resolved[len(edits)] = StoredImage(
                        original_ref=item.original_ref, serving_url=url, mime_type=item.mime_type, inline=True,
                        sha256=digest, image_source_type="inline",
                        skip_multimodal=saved_count >= MAX_INLINE_IMAGES_FOR_MULTIMODAL,
                    )
                    edits.append(item.edit(url))
                    saved_count += 1
            self.apply(edits, resolved)

    async def save_referenced_image(self, path: str, ref: ImageRef | None) -> StoredImage | None:
        """将单个解析器附件引用转为 ``StoredImage``（支持已落盘复用、按文件名去重与单图容错）。"""
        if path in self.saved:
            return self.saved[path]
        if ref is None:
            return None
        if _local_key(ref.storage_key):
            stored = StoredImage(original_ref=path, serving_url=ref.storage_key, mime_type=ref.mime_type)
        elif not ref.image_data or (not ref.is_original and is_icon_image(ref.image_data)):
            return None
        elif ref.filename and ref.filename in self.by_filename:
            stored = replace(self.by_filename[ref.filename], original_ref=path, newly_stored=False, source_locators=())
        else:
            try:
                url, digest = await self.save(ref.image_data, ref.mime_type, ref.filename)
            except Exception:
                # 单个解析器附件写入失败时保留正文原始引用并继续处理其余图表，不阻断整篇入库。
                logger.warning("Failed to save referenced image %s", path, exc_info=True)
                return None
            stored = StoredImage(
                original_ref=path, serving_url=url, mime_type=ref.mime_type, newly_stored=True,
                sha256=digest, image_source_type="original" if ref.is_original else "document",
            )
        self.saved[path] = stored
        if ref.filename:
            self.by_filename[ref.filename] = stored
        return stored

    async def references(self, refs: Mapping[str, ImageRef], *, html_only: bool = False) -> None:
        """按原文顺序统一扫描 Markdown 与 HTML 相对图片引用，落盘并改写为 ``local://`` 地址。"""
        visible = without_code_literals(self.markdown)
        targets: list[tuple[int, int, str]] = []
        if not html_only:
            for _, start, end in scan_markdown_image_targets(visible):
                split = split_markdown_image_target(self.markdown[start:end], refs)
                if split:
                    path, lo, hi = split
                    targets.append((start + lo, start + hi, path))
        for match in HTML_IMAGE_SRC.finditer(visible):
            path = match["src"].strip()
            if path in refs or path in self.saved:
                targets.append((*match.span("src"), path))

        edits: list[TextEdit] = []
        resolved: dict[int, StoredImage] = {}
        seen: set[tuple[str, str]] = set()
        for start, end, path in sorted(targets):
            if not _relative(path) or (edits and start < edits[-1].end):
                continue
            stored = await self.save_referenced_image(path, refs.get(path))
            if stored:
                # 即便命中已有缓存也须记录入返回列表，但同一 (original_ref, serving_url) 仅绑定首次出现位点。
                key = (stored.original_ref, stored.serving_url)
                if key not in seen:
                    resolved[len(edits)] = stored
                    seen.add(key)
                edits.append(TextEdit(start, end, stored.serving_url))
        self.apply(edits, resolved)

    def finish(self, result: ReadResult) -> ResolvedDocument:
        """汇总预持久化 PDF 图表与本轮新落盘图片，绑定源码定位器并按正文出现顺序输出。"""
        # PDFDocReader 已将 MinerU/PyMuPDF 产出的图表落盘，并为同一 URL 的不同出现位置绑定独立坐标。
        doc = result.prepared_document
        if doc and self.markdown == doc.markdown and self.blocks == doc.locator_blocks and doc.source_index:
            index = doc.source_index
        else:
            index = SourceIndex(self.markdown, self.blocks) if self.blocks else None
        prepared = doc.images if doc else ()
        visible = without_code_literals(self.markdown) if prepared or result.image_refs else self.markdown
        known = {image.serving_url for image in prepared}
        known.update(image.serving_url for _, image in self.positions)
        for ref in result.image_refs:
            if not _local_key(ref.storage_key) or ref.storage_key in known:
                continue
            at = visible.find(ref.storage_key)
            if at >= 0:
                stored = StoredImage(original_ref=ref.original_ref, serving_url=ref.storage_key, mime_type=ref.mime_type)
                self.positions.append((at, stored))
                known.add(ref.storage_key)
        positioned = list(image_occurrences(visible, prepared))
        for at, image in self.positions:
            if index:
                image = replace(image, source_locators=index.locators_at(at))
            positioned.append((at, image))
        return ResolvedDocument(self.markdown, tuple(image for _, image in sorted(positioned, key=itemgetter(0))), index)


async def _rollback(store: ImageStore, urls: list[str]) -> None:
    """在有限超时窗口内尽力删除本轮创建的孤儿图片，单条失败仅记警告。"""
    try:
        async with asyncio.timeout(INLINE_IMAGE_ROLLBACK_TIMEOUT):
            for url in dict.fromkeys(urls):
                try:
                    await store.delete_file(url)
                except Exception:
                    logger.warning("Failed to roll back image %s", url, exc_info=True)
    except TimeoutError:
        logger.warning("Image rollback timed out")


def _relative(path: str) -> bool:
    """判断图片引用路径是否为需要映射的相对附件路径（排除协议 URL、data URI 与 /files/）。"""
    return bool(path) and "://" not in path and not path.lower().startswith(("data:", "/files/"))


def _local_key(key: str) -> bool:
    """校验给定的存储键是否为合法且无路径穿越风险的 ``local://`` 托管地址。"""
    path = key.removeprefix("local://")
    return (key.startswith("local://") and bool(path) and not path.startswith("/")
            and ":" not in path and "\\" not in path and ".." not in PurePosixPath(path).parts)
