"""本地文献原件托管服务、Markdown 直读器与转换输出清洗模块。

本模块负责入库前期的三项核心基础能力：
1. **托管文件与图片存储服务**（``FileService`` / ``ImageStore`` / ``LocalFileService``）：
   严格防御路径穿越与符号链接越界，支持 ``local://`` / ``storage:`` 托管键与本地普通路径导入，
   提供并发安全的原子写盘与任务取消清理，并兼容检索侧的 ``open_image`` 接口；
2. **Markdown 文献透传阅读器**（``MarkdownDocReader``）：
   对已是 Markdown 格式的学术笔记或文献综述执行多编码容错解码，不触发云端解析；
3. **输出净化与源码定位附加**（``sanitize_read_result`` / ``attach_structure_blocks``）：
   清除孤立 UTF-16 代理项与 NUL 字符并同步重映射已有 ``SourceBlock`` / ``SourceIndex``，
   同时为原样 UTF-8 透传的 Markdown 文档按空行分段生成精确的原文字符定位块。
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from bisect import bisect_left
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import replace
from pathlib import Path
from typing import Protocol, runtime_checkable
from uuid import uuid4

from ...paths import local_storage_root
from ..common.local_paths import normalized_path
from ..retrieval.search import SourceLocator
from .doc_reader import ReadRequest, ReadResult
from .knowledge_process_config import MARKDOWN_TYPES, normalize_file_type
from .models import SourceBlock
from .source_index import build_source_index
from .storage import pdf_size_limit

logger = logging.getLogger(__name__)


class DocumentRejected(ValueError):
    """文献原件、路径或配置不符合安全/业务约束，重试同一任务无法恢复。"""


class DocumentFileError(OSError):
    """本地或托管文件服务读取/访问故障（用于与 DocReader 上游网络故障区分）。"""


class DocumentFileService(Protocol):
    """转换阶段读取文献原件字节所需的最小只读文件服务协议。"""

    async def get_file(self, file_path: str | Path) -> bytes: ...


@runtime_checkable
class ImageStore(Protocol):
    """图片解析落盘与异常回滚所需的最小可写存储协议，便于注入外部对象存储实现。"""

    async def save_bytes(self, data: bytes, file_name: str, temp: bool = False) -> str: ...
    async def delete_file(self, file_path: str | Path) -> None: ...


@runtime_checkable
class FileService(DocumentFileService, ImageStore, Protocol):
    """完整文献原件与附件托管存储协议。"""

    async def check_connectivity(self) -> None: ...
    async def save_file(self, data: bytes, file_name: str, knowledge_id: str) -> str: ...
    async def copy_file(self, src_path: str | Path, knowledge_id: str) -> str: ...
    async def get_file_url(self, file_path: str | Path) -> str: ...


class LocalFileService:
    """基于本地应用托管目录的文献原件与图片资产存储实现。

    同时支持直接导入本地文件系统上的普通论文文件，以及读写带有 ``local://`` /
    ``storage:`` 作用域前缀的受管存储键；并可直接作为检索侧 ``ImageFileService`` 复用。
    """

    def __init__(self, storage_root: str | Path | None = None) -> None:
        self.root = normalized_path(local_storage_root(storage_root))

    async def get_file(self, file_path: str | Path) -> bytes:
        """读取指定本地路径或受管键的完整字节内容（受 ``pdf_size_limit()`` 上限保护）。"""
        return await asyncio.to_thread(self._read, str(file_path))

    async def save_bytes(self, data: bytes, file_name: str, temp: bool = False) -> str:
        """将图片或导出字节写入托管 ``exports/`` 目录并返回 ``local://`` 访问地址。

        与本地存储语义一致，``temp`` 标志仅作接口兼容，不触发自动定时过期清理。
        """
        base, suffix = _split_file_name(file_name)
        return await self._store("exports", f"{base}_{time.time_ns()}{suffix}", data)

    async def save_file(self, data: bytes, file_name: str, knowledge_id: str) -> str:
        """将文献原件保存至以 ``knowledge_id`` 命名的托管子目录下。"""
        _, suffix = _split_file_name(file_name)
        return await self._store(_safe_name(knowledge_id), f"{time.time_ns()}{suffix}", data)

    async def copy_file(self, src_path: str | Path, knowledge_id: str) -> str:
        """复制托管目录内的已有原件至指定 ``knowledge_id`` 命名空间。"""
        src = self._managed(src_path)
        return await self.save_file(await self.get_file(src), src.name, knowledge_id)

    async def delete_file(self, file_path: str | Path) -> None:
        """删除托管目录内的指定文件（受边界校验保护）。"""
        await asyncio.to_thread(self._managed(file_path).unlink)

    async def get_file_url(self, file_path: str | Path) -> str:
        """将托管目录内的路径转换为标准 ``local://`` POSIX 访问地址。"""
        return "local://" + self._managed(file_path).relative_to(self.root).as_posix()

    async def check_connectivity(self) -> None:
        """校验本地存储根目录当前存在且可访问。"""
        if not await asyncio.to_thread(self.root.is_dir):
            raise DocumentFileError("storage directory not accessible")

    @asynccontextmanager
    async def open_image(self, url: str) -> AsyncIterator[AsyncIterator[bytes]]:
        """以异步字节流上下文形式打开托管图片（兼作检索侧 ``KnowledgeImageReader`` 的文件服务）。"""
        async def chunks() -> AsyncIterator[bytes]:
            yield await self.get_file(self._managed(url))

        yield chunks()

    def _read(self, value: str) -> bytes:
        """同步解析路径类型、执行安全校验并按体积上限读取原件字节。"""
        value = value.strip()
        key = value.replace("\\", "/")
        if not key or Path(value) in (Path("."), self.root):
            raise DocumentRejected("expected a nonempty file path")
        if key.startswith(("local:", "storage:", "originals/", "images/", "exports/")):
            path = self._managed(value)
        elif "://" in key or key.startswith("//"):
            raise DocumentRejected("expected a local document path")
        else:
            path = Path(value).expanduser()
            # 普通相对路径优先按当前工作目录导入，未命中时再尝试托管根目录下的 knowledge_id 路径。
            if (not path.is_absolute() and ".." not in path.parts
                    and not path.is_file() and (self.root / path).is_file()):
                path = self._managed(path)
        limit = pdf_size_limit()
        with path.open("rb") as stream:
            try:
                data = stream.read(limit + 1)
            except OSError as exc:
                raise DocumentFileError(f"failed to read file: {exc}") from exc
        if len(data) > limit:
            raise DocumentRejected(f"file exceeds {limit} bytes")
        return data

    async def _store(self, directory: str, name: str, data: bytes) -> str:
        """在后台线程中独占落盘，若协程在写入中途被取消则等待落盘结束并主动删除孤儿文件。"""
        # 取消 await 并不会中止已在执行的线程池写盘，必须等待写入完成后清理对应路径。
        task = asyncio.create_task(asyncio.to_thread(self._write, directory, name, data))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            try:
                await self.delete_file(await task)
            except Exception:
                logger.warning("Failed to finish cancelled local write", exc_info=True)
            raise

    def _write(self, directory: str, name: str, data: bytes) -> str:
        """使用独占模式（``xb``）安全写入托管文件，时间戳撞名时自动追加 UUID 后缀。"""
        # directory 已由 _safe_name 限定为单级安全目录名，或为固定子目录 exports。
        (self.root / directory).mkdir(parents=True, exist_ok=True)
        path = self._managed(Path(directory) / name)
        try:
            stream = path.open("xb")
        except FileExistsError:
            # 平台时钟精度可能导致同纳秒并发冲突，通过随机 UUID 保证写入目标完全隔离。
            path = path.with_name(f"{path.stem}_{uuid4().hex}{path.suffix}")
            stream = path.open("xb")
        try:
            with stream:
                stream.write(data)
        except BaseException:
            path.unlink(missing_ok=True)
            raise
        return "local://" + path.relative_to(self.root).as_posix()

    def _managed(self, value: str | Path) -> Path:
        """将受管路径键解析为真实本地路径，严格拦截目录穿越、跨盘符与符号链接逃逸。"""
        raw = str(value).strip().replace("\\", "/")
        if raw.startswith("storage:"):
            scope = re.fullmatch(r"storage:/{1,2}([^/]+)/(local:/.+)", raw)
            if not scope or scope[1] in (".", ".."):
                raise DocumentRejected("invalid local storage scope")
            raw = scope[2]
        if raw.startswith("local:"):
            raw = re.sub(r"^local:/{1,2}", "", raw)
            if raw.startswith(("/", "local:")) or Path(raw).drive:
                raise DocumentRejected("invalid local storage key")
        if not raw.strip() or "://" in raw or raw.startswith("//") or ".." in Path(raw).parts:
            raise DocumentRejected("file path is outside the storage directory")
        path = self.root / raw
        # 校验真实父目录并独立拒绝符号链接叶节点，避免在并发创建文件时直接对叶路径调用 resolve()。
        if (path == self.root or not path.is_relative_to(self.root) or path.is_symlink() or path.is_dir()
                or not normalized_path(path.parent.resolve()).is_relative_to(self.root)):
            raise DocumentRejected("file path is outside the storage directory")
        return path


class MarkdownDocReader:
    """Markdown 文献直读器：无需外部转换，直接将文件服务交付的字节按多编码策略解码为正文。"""

    async def read(self, req: ReadRequest) -> ReadResult:
        if not isinstance(req.file_content, bytes) or normalize_file_type(req.file_type) not in MARKDOWN_TYPES:
            raise DocumentRejected("expected Markdown file content")
        return ReadResult(markdown_content=await asyncio.to_thread(decode_text, req.file_content))


def sanitize_read_result(result: ReadResult) -> ReadResult:
    """清洗 ``ReadResult`` 全部文本字段中的 NUL 与孤立代理项，并同步修正源码块与 PDF 索引偏移。

    ``ReadResult`` 为不可变冻结对象；若正文因剔除非法码点发生位移，会基于删点位置
    线性重映射 ``source_blocks`` 并重建 ``prepared_document.source_index``。
    """
    text = clean_invalid_utf8(result.markdown_content)
    blocks, doc = result.source_blocks, result.prepared_document
    if text != result.markdown_content and (blocks or doc):
        removed = [match.start() for match in _INVALID_TEXT.finditer(result.markdown_content)]

        def remap(items: tuple[SourceBlock, ...]) -> tuple[SourceBlock, ...]:
            updated = []
            for item in items:
                start = item.start - bisect_left(removed, item.start)
                end = item.end - bisect_left(removed, item.end)
                if start < end:
                    updated.append(replace(item, start=start, end=end))
            return tuple(updated)

        if not blocks and doc:
            blocks = doc.locator_blocks
        blocks = remap(blocks)
        if doc:
            index, images = build_source_index(text, blocks, text, doc.images)
            doc = replace(doc, markdown=text, source_blocks=remap(doc.source_blocks), source_index=index, images=images)

    return replace(
        result, markdown_content=text, image_dir_path=clean_invalid_utf8(result.image_dir_path),
        error=clean_invalid_utf8(result.error), source_blocks=blocks, prepared_document=doc,
        metadata={key: clean_invalid_utf8(value) for key, value in result.metadata.items()},
        image_refs=tuple(replace(
            ref, filename=clean_invalid_utf8(ref.filename), original_ref=clean_invalid_utf8(ref.original_ref),
            mime_type=clean_invalid_utf8(ref.mime_type), storage_key=clean_invalid_utf8(ref.storage_key),
        ) for ref in result.image_refs),
    )


def attach_structure_blocks(file_type: str, data: bytes, result: ReadResult, source_hash: str = "") -> ReadResult:
    """为原样 UTF-8 透传的 Markdown 转换结果附加段落级精确原文定位块。

    仅当尚无 ``source_blocks`` 且清洗后的 UTF-8 字节与原始文件字节完全一致时生效，
    确保原文查看器定位偏移绝不产生漂移。
    """
    if (result.source_blocks or not result.markdown_content or not data
            or normalize_file_type(file_type) not in MARKDOWN_TYPES
            or result.markdown_content.encode("utf-8") != data):
        return result
    return replace(result, source_blocks=pass_through_text_blocks(result.markdown_content, source_hash))


def pass_through_text_blocks(content: str, source_hash: str = "") -> tuple[SourceBlock, ...]:
    """按空行对透传 Markdown 文本分段，构建精确的 ``type="text"`` 源码定位块。

    块的 ``start`` / ``end`` 相对含 BOM 的 Markdown 字符串；
    内嵌 ``SourceLocator`` 偏移相对查看器剥离首字节 UTF-8 BOM 后的原文坐标。
    """
    offset = int(content.startswith("\ufeff"))
    blocks = []

    def emit(start: int, end: int) -> None:
        blocks.append(SourceBlock(
            start=start, end=end,
            locator=SourceLocator(type="text", mapping="exact", source_hash=source_hash,
                                  start=start - offset, end=end - offset),
        ))

    start = None
    pos = offset
    while pos < len(content):
        newline = content.find("\n", pos)
        end = newline if newline >= 0 else len(content)
        if content[pos:end].strip(" \t\r"):
            if start is None:
                start = pos
        elif start is not None and newline >= 0:
            emit(start, pos)
            start = None
        pos = end + 1
    if start is not None:
        emit(start, len(content))
    return tuple(blocks)


def decode_text(data: bytes) -> str:
    """按 UTF-16 BOM -> UTF-8 -> GB18030 -> CP1252 -> Latin-1 顺序解码文本字节。

    保留 UTF-8 BOM（``\\ufeff``）以便下游判定解码后文本是否与原始字节完全一致。
    """
    if data.startswith((b"\xff\xfe", b"\xfe\xff")):
        return data.decode("utf-16", errors="replace")
    for encoding in ("utf-8", "gb18030", "cp1252"):
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        if encoding == "utf-8" or "\ufffd" not in text:
            return text
    return data.decode("latin-1")


def clean_invalid_utf8(text: str) -> str:
    """移除字符串中的 NUL 字节与孤立 UTF-16 代理码点，同时保留合法的替代字符 ``U+FFFD``。"""
    # Python 字符串对象内部仍可能混入孤立代理项，会导致入库或 JSON/UTF-8 编码报错；合法 U+FFFD 须保留。
    return _INVALID_TEXT.sub("", text)


_INVALID_TEXT = re.compile(r"[\x00\ud800-\udfff]")


def _safe_name(value: str) -> str:
    """校验单级存储文件名或目录名不包含控制字符、路径分隔符与 Windows 非法字符。"""
    if (not value or value in (".", "..") or value.endswith((" ", "."))
            or re.search(r'[\x00-\x1f/\\:*?"<>|]', value)):
        raise DocumentRejected("invalid storage file name")
    return value


def _split_file_name(value: str) -> tuple[str, str]:
    """拆分安全文件名的主干与后缀，兼容 ``.png`` 等仅含扩展名的边界输入。"""
    base, dot, ext = _safe_name(value).rpartition(".")
    return (base, dot + ext) if dot else (value, "")
