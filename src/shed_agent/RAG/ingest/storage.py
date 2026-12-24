"""PDF 文献原件与提取图片的本地持久化托管模块。

遵循项目 ``local://`` 资产读写契约，负责：
1. 读取并校验 PDF 原件输入（路径、字节或二进制流）的体积上限、``%PDF-`` 文件头与 SHA-256 摘要；
2. 借助跨进程文件锁（``FileLock``）与临时文件原子替换机制，将原件保存至 ``originals/<hash>.pdf``、
   将本次解析提取的图表按渲染版本哈希隔离保存至 ``images/<doc_key>/<name>``；
3. 当下游正文重写或源码索引构建抛出异常时，自动回滚清理本轮新创建的全部文件，防止脏资产残留。
"""

from __future__ import annotations

import os
import re
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import BinaryIO, TypeAlias

from filelock import FileLock

from ...paths import local_storage_root
from ..common.local_paths import normalized_path
from .models import ExtractedImage, PDFInputError, PDFParseError

# 支持的 PDF 输入形态：本地路径、内存字节串或二进制文件流。
PDFInput: TypeAlias = str | Path | bytes | BinaryIO


@contextmanager
def store_document(
    data: bytes, file_hash: str, images: Sequence[ExtractedImage], root: str | Path | None,
) -> Iterator[tuple[str, dict[str, str]]]:
    """原子发布 PDF 原件与所有提取图片至托管存储目录，并在异常时回滚本轮新建文件。

    同一篇 PDF 在不同渲染参数（如 DPI、解析后端）下可能产生不同字节的图表文件；
    通过综合 ``file_hash`` 与全部图表 ``(name, sha256)`` 派生不可变命名空间 ``doc_key``，
    确保历史已入库引用的图片地址永远有效且互不覆盖。

    Args:
        data: 已通过校验的 PDF 原始字节。
        file_hash: PDF 原件的 SHA-256 十六进制摘要。
        images: 待落盘的提取图片集合（``ref_path`` 须符合 ``images/<safe>.(jpg|png)`` 且无重复）。
        root: 可选本地存储根目录覆盖值。

    Yields:
        二元组 ``(原件相对路径, {ref_path: local://images/<doc_key>/<name>})``。
    """
    root = normalized_path(local_storage_root(root))
    original = _within_root(root, f"originals/{file_hash}.pdf")
    # 不同解析配置可能为同一 PDF 生成不同字节的同名图表；按本次渲染集合派生不可变命名空间，保护旧引用。
    rendition = sha256(file_hash.encode("ascii"))
    names = {}
    for image in images:
        match = _IMAGE_REF.fullmatch(image.ref_path)
        if not match or image.ref_path in names:
            raise PDFParseError(f"invalid or duplicate PDF image reference: {image.ref_path}")
        names[image.ref_path] = match[1]
        rendition.update(f"{match[1]}:{image.sha256}\n".encode("ascii"))
    doc_key = rendition.hexdigest()
    urls = {ref: f"local://images/{doc_key}/{name}" for ref, name in names.items()}

    lock = _within_root(root, f"originals/{file_hash}.lock")
    lock.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(lock):
        created: list[Path] = []
        try:
            _publish(original, data, file_hash, created)
            for image in images:
                path = _within_root(root, urls[image.ref_path].removeprefix("local://"))
                _publish(path, image.image_bytes, image.sha256, created)
            yield original.relative_to(root).as_posix(), urls
        except BaseException:
            for path in reversed(created):
                path.unlink(missing_ok=True)
            raise


def read_verified_pdf_input(source: PDFInput, file_hash: str | None) -> tuple[bytes, str]:
    """读取 PDF 原件并计算 SHA-256；若调用方提供了期望哈希则执行强一致性核验。"""
    data = read_pdf_input(source)
    digest = sha256(data).hexdigest()
    if file_hash is not None and file_hash.lower() != digest:
        raise PDFInputError("supplied SHA-256 does not match PDF bytes")
    return data, digest


def read_pdf_input(source: PDFInput) -> bytes:
    """从路径、字节或二进制流读取 PDF 数据，并校验体积上限与 ``%PDF-`` 文件魔数。"""
    limit = pdf_size_limit()
    if isinstance(source, bytes):
        data = source
    elif isinstance(source, (str, Path)):
        with Path(source).open("rb") as stream:
            data = stream.read(limit + 1)
    else:
        # 二进制流在到达 EOF 前可能发生短读（short read），需循环读取直至耗尽或超限。
        buffer = bytearray()
        while len(buffer) <= limit:
            part = source.read(min(1024 * 1024, limit + 1 - len(buffer)))
            if not isinstance(part, bytes):
                raise PDFParseError("expected a binary PDF stream")
            if not part:
                break
            buffer.extend(part)
        data = bytes(buffer)
    if len(data) > limit:
        raise PDFInputError(f"PDF exceeds the {limit // (1024 * 1024)} MiB size limit")
    if not data.startswith(b"%PDF-"):
        raise PDFInputError("input does not begin with %PDF-")
    return data


def pdf_size_limit() -> int:
    """读取环境变量 ``MAX_FILE_SIZE_MB`` 对应的单篇文献字节体积上限（默认 50 MiB，最小 1 MiB）。"""
    try:
        limit = int(os.getenv("MAX_FILE_SIZE_MB", "50"))
    except ValueError:
        limit = 50
    return max(1, limit) * 1024 * 1024


def sha256_file(stream: BinaryIO) -> str:
    """分块流式计算二进制文件流的 SHA-256 十六进制摘要（每块 1 MiB）。"""
    digest = sha256()
    for part in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(part)
    return digest.hexdigest()


# 允许落盘的 PDF 提取图片规范相对路径格式。
_IMAGE_REF = re.compile(r"images/([a-zA-Z0-9_]+\.(?:jpg|png))\Z")


def _within_root(root: Path, relative: str) -> Path:
    """校验目标相对路径严格位于托管根目录内且叶节点非符号链接。"""
    path = root / relative
    # Windows 下并发 Worker 可能正持有锁文件句柄；独立校验父目录真实路径并拒绝符号链接叶节点。
    if not normalized_path(path.parent.resolve()).is_relative_to(normalized_path(root)) or path.is_symlink():
        raise PDFParseError("PDF asset path is outside the storage directory")
    return path


def _publish(path: Path, data: bytes, digest: str, created: list[Path]) -> None:
    """幂等原子写入资产文件：若已存在同内容文件则直接复用，内容冲突则报错；新建文件记入回滚表。"""
    if path.exists():
        with path.open("rb") as existing:
            if sha256_file(existing) == digest:
                return
        raise PDFParseError(f"existing PDF asset has different content: {path.name}")
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(data)
        temporary.replace(path)
        created.append(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
