"""Prepare model inputs using the limits advertised by the embedding or rerank endpoint."""

from __future__ import annotations

import base64
from dataclasses import dataclass
from io import BytesIO


@dataclass(frozen=True, slots=True)
class ImageLimits:
    max_bytes: int = 0
    mime_types: tuple[str, ...] = ()

    def accepts(self, mime: str) -> bool:
        return not self.mime_types or mime in self.mime_types

    def fits(self, size: int) -> bool:
        return self.max_bytes <= 0 or size <= self.max_bytes


@dataclass(frozen=True, slots=True)
class PreparedImage:
    data: bytes
    mime_type: str

    def data_uri(self) -> str:
        return f"data:{self.mime_type};base64,{base64.b64encode(self.data).decode('ascii')}"


def _image_mime(data: bytes) -> str:
    # Image signatures recognized by Go net/http.DetectContentType.
    for signature, mime in (
        (b"\x89PNG\r\n\x1a\n", "image/png"), (b"\xff\xd8\xff", "image/jpeg"),
        (b"GIF87a", "image/gif"), (b"GIF89a", "image/gif"), (b"BM", "image/bmp"),
        (b"\x00\x00\x01\x00", "image/x-icon"), (b"\x00\x00\x02\x00", "image/x-icon"),
    ):
        if data.startswith(signature):
            return mime
    if data.startswith(b"RIFF") and data[8:15] == b"WEBPVP8":
        return "image/webp"
    raise ValueError("not an image")


def prepare_image(data: bytes, limits: ImageLimits) -> PreparedImage:
    if not data:
        raise ValueError("image is empty")
    mime = _image_mime(data)
    if limits.accepts(mime) and limits.fits(len(data)):
        return PreparedImage(data, mime)

    from PIL import Image

    with Image.open(BytesIO(data), formats=("PNG", "JPEG", "GIF", "BMP", "WEBP")) as source:
        frame = source.copy()
    if limits.accepts("image/jpeg"):
        target = "JPEG"
        mime = "image/jpeg"
    elif limits.accepts("image/png"):
        target = "PNG"
        mime = "image/png"
    else:
        raise ValueError(f"model accepts none of the output formats: {limits.mime_types}")
    while True:
        out = BytesIO()
        if target == "JPEG":
            if "A" in frame.getbands() or "transparency" in frame.info:
                rgba = frame.convert("RGBA")
                flat = Image.new("RGB", frame.size, "white")
                flat.paste(rgba, mask=rgba.getchannel("A"))
            else:
                flat = frame.convert("RGB")
            flat.save(out, format=target, quality=85)
        else:
            if frame.mode == "I;16L":
                frame = frame.convert("I;16")
            elif frame.mode not in {"1", "L", "LA", "P", "RGB", "RGBA", "I", "I;16", "I;16B"}:
                frame = frame.convert("RGB")
            frame.save(out, format=target)
        if limits.fits(out.tell()):
            return PreparedImage(out.getvalue(), mime)
        size = (int(frame.width * 0.75), int(frame.height * 0.75))
        if min(size) < 64:
            raise ValueError(f"image does not fit {limits.max_bytes} bytes even scaled down")
        if frame.mode == "1":
            frame = frame.convert("L")
        elif frame.mode == "P":
            frame = frame.convert("RGBA" if "transparency" in frame.info else "RGB")
        frame = frame.resize(size, Image.Resampling.BILINEAR)


_MAX_QUERY_IMAGE_BYTES = 8 << 20


def validate_query_image(data: bytes, media_type: str = "") -> str:
    if len(data) > _MAX_QUERY_IMAGE_BYTES:
        raise ValueError("query_image exceeds 8 MiB")
    if not data:
        raise ValueError("query_image decoded to no bytes")
    if not media_type:
        media_type = _image_mime(data)
    if media_type not in {"image/png", "image/jpeg", "image/webp", "image/gif"}:
        raise ValueError("query_image must be PNG, JPEG, WebP or GIF")
    return media_type


def decode_query_image(raw: str) -> tuple[bytes, str]:
    """Decode the knowledge-search wire value. A data URI may supply the MIME type."""
    raw = raw.strip()
    if not raw:
        return b"", ""
    media_type = ""
    if raw.startswith("data:"):
        header, comma, raw = raw.partition(",")
        if not comma:
            raise ValueError("query_image data URI is missing its payload")
        if not header.endswith(";base64"):
            raise ValueError("query_image data URI must be base64 encoded")
        media_type = header[5:-7]
    # Go StdEncoding ignores CR and LF but rejects other whitespace and surplus padding.
    raw = raw.replace("\r", "").replace("\n", "")
    if len(raw) % 4 or raw.endswith("==="):
        raise ValueError("query_image is not valid base64")
    if len(raw) > 4 * ((_MAX_QUERY_IMAGE_BYTES + 2) // 3):
        raise ValueError("query_image exceeds 8 MiB")
    try:
        data = base64.b64decode(raw, validate=True)
    except ValueError as error:
        raise ValueError("query_image is not valid base64") from error
    return data, validate_query_image(data, media_type)
