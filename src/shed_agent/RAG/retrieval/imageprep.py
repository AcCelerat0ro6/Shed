"""面向多模态向量化、重排与 VLM 视野的图片输入预处理与安全校验。

本模块负责将论文图表原件或用户上传的查询图片按目标模型端点的格式与体积约束
进行零损耗直通或渐进式转码缩放，并提供面向外部检索接口的 Base64 / Data URI
解码与大小防御校验：
- 当原图已满足目标 MIME 与字节上限时直接零拷贝透传，避免无谓重编码损失清晰度；
- 超限时按 0.75 倍等比缩放并优先转码为 JPEG（透明通道铺白底）或 PNG，确保学术图表
  与公式截图在满足模型请求限制的前提下尽可能保留文字可读性。
"""

from __future__ import annotations

import base64
from dataclasses import dataclass
from io import BytesIO

# 单张查询图片解码前后的最大允许字节数（8 MiB），防止恶意或超大载荷耗尽内存。
_MAX_QUERY_IMAGE_BYTES = 8 << 20


# ---------------------------------------------------------------------------
# 核心图片约束与产物模型
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class ImageLimits:
    """目标多模态模型端点声明的图片输入规格上限。"""

    max_bytes: int = 0  # 单张图片允许的最大字节数；<= 0 表示不限制体积。
    mime_types: tuple[str, ...] = ()  # 允许的 MIME 类型白名单；空元组表示接受全部已识别格式。

    def accepts(self, mime: str) -> bool:
        """判断给定 MIME 类型是否被目标端点接受。"""
        return not self.mime_types or mime in self.mime_types

    def fits(self, size: int) -> bool:
        """判断给定字节大小是否满足端点体积上限。"""
        return self.max_bytes <= 0 or size <= self.max_bytes


@dataclass(frozen=True, slots=True)
class PreparedImage:
    """已完成格式校验与尺寸适配、可直接送入模型或序列化为 Data URI 的图片载荷。"""

    data: bytes
    mime_type: str

    def data_uri(self) -> str:
        """编码为标准 Base64 ``data:<mime>;base64,...`` URI 字符串，供多模态 API 消费。"""
        return f"data:{self.mime_type};base64,{base64.b64encode(self.data).decode('ascii')}"


# ---------------------------------------------------------------------------
# 公开图片预处理与查询图片解码校验接口
# ---------------------------------------------------------------------------


def prepare_image(data: bytes, limits: ImageLimits) -> PreparedImage:
    """按目标端点的 ``limits`` 准备图片字节，必要时转码并渐进缩小尺寸。

    处理策略：
        1. 通过魔数识别图片真实 MIME；若已同时满足格式与体积要求则直接透传返回；
        2. 否则使用 Pillow 解码，优先选择端点支持的 JPEG（质量 85，透明图铺白底）或 PNG；
        3. 若输出仍超出 ``max_bytes``，按 0.75 比例循环双线性下采样，直至满足限制或短边低于 64px。

    Args:
        data: 原始图片二进制字节。
        limits: 目标模型或上下文窗口声明的图片约束。

    Returns:
        满足约束的 ``PreparedImage`` 对象。

    Raises:
        ValueError: 输入为空、非合法图片格式、端点不接受 JPEG/PNG，或缩放至最小边仍超限。
    """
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


def decode_query_image(raw: str) -> tuple[bytes, str]:
    """解码外部检索接口传入的查询图片字符串（裸 Base64 或 Base64 Data URI）。

    在解码前先估算 Base64 长度以拦截超限载荷，随后执行严格 Base64 校验与图片格式检查。

    Args:
        raw: 接口传输层的图片编码字符串；纯空白时返回 ``(b"", "")``。

    Returns:
        二元组 ``(图片原始字节, 校验后的 MIME 类型)``。

    Raises:
        ValueError: Data URI 头缺失/非 base64、Base64 语法非法、体积超过 8 MiB 或格式不受支持。
    """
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
    # 仅忽略 CR 与 LF 换行符，拒绝其余空白字符和多余填充符（对齐标准 Base64 严格解码语义）。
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


def validate_query_image(data: bytes, media_type: str = "") -> str:
    """校验查询图片字节的体积上限与允许格式（PNG / JPEG / WebP / GIF）。

    若未显式提供 ``media_type``，自动依据文件魔数推断。

    Args:
        data: 已解码的图片二进制字节。
        media_type: 可选的声明 MIME 类型。

    Returns:
        校验通过的规范 MIME 类型字符串。

    Raises:
        ValueError: 图片为空、超过 8 MiB，或格式不在允许范围内。
    """
    if len(data) > _MAX_QUERY_IMAGE_BYTES:
        raise ValueError("query_image exceeds 8 MiB")
    if not data:
        raise ValueError("query_image decoded to no bytes")
    if not media_type:
        media_type = _image_mime(data)
    if media_type not in {"image/png", "image/jpeg", "image/webp", "image/gif"}:
        raise ValueError("query_image must be PNG, JPEG, WebP or GIF")
    return media_type


# ---------------------------------------------------------------------------
# 内部魔数嗅探辅助函数
# ---------------------------------------------------------------------------


def _image_mime(data: bytes) -> str:
    """依据文件头魔数识别常见位图 MIME 类型（PNG / JPEG / GIF / BMP / ICO / WebP）。"""
    # 与 Go net/http.DetectContentType 识别的图片魔数签名保持一致。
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
