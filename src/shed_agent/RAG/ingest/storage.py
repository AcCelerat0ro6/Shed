"""Local original and image storage using the existing local:// reader contract."""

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
from .models import ExtractedImage, PDFParseError

PDFInput: TypeAlias = str | Path | bytes | BinaryIO
_IMAGE_REF = re.compile(r"images/([a-zA-Z0-9_]+\.(?:jpg|png))\Z")


def read_pdf_input(source: PDFInput) -> bytes:
    try:
        limit = int(os.getenv("MAX_FILE_SIZE_MB", "50"))
    except ValueError:
        limit = 50
    limit = max(1, limit) * 1024 * 1024
    if isinstance(source, bytes):
        data = source
    elif isinstance(source, (str, Path)):
        with Path(source).open("rb") as stream:
            data = stream.read(limit + 1)
    else:
        # Binary streams can return short reads even before reaching EOF.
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
        raise PDFParseError(f"PDF exceeds the {limit // (1024 * 1024)} MiB size limit")
    if not data.startswith(b"%PDF-"):
        raise PDFParseError("input does not begin with %PDF-")
    return data


def _within_root(root: Path, relative: str) -> Path:
    path = root / relative
    # Another worker can hold the Windows lock file open while this check runs.
    # Resolve the containing directory and reject symlink leaves independently.
    if not path.parent.resolve().is_relative_to(root) or path.is_symlink():
        raise PDFParseError("PDF asset path is outside the storage directory")
    return path


def _publish(path: Path, data: bytes, digest: str, created: list[Path]) -> None:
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


def sha256_file(stream: BinaryIO) -> str:
    digest = sha256()
    for part in iter(lambda: stream.read(1024 * 1024), b""):
        digest.update(part)
    return digest.hexdigest()


@contextmanager
def store_document(
    data: bytes, file_hash: str, images: Sequence[ExtractedImage], root: str | Path | None,
) -> Iterator[tuple[str, dict[str, str]]]:
    root = local_storage_root(root)
    original = _within_root(root, f"originals/{file_hash}.pdf")
    # Multiple render settings can produce different bytes for the same PDF and filename.
    # Use an immutable image namespace per rendition so previous references stay valid.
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
