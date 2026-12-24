"""文献图片图标过滤、完整解码校验与防解压炸弹预算控制模块。

在将学术文献中的内联图片或文档附件落盘入库前，本模块提供两层安全与质量闸门：
1. **图标/装饰小图过滤（``is_icon_image``）**：剔除双轴均小于 64px 的网页徽标、按钮图标
   或小于 512 字节且非有效 EMF/WMF 矢量图元的噪声资源，减少冗余存储与 VLM 算力浪费；
2. **内联图片安全校验（``validate_inline_image_data``）**：针对光栅图（PNG/JPEG/GIF/WEBP/BMP）
   校验容器尾部完整度、像素/GIF 帧数解码预算及完整像素解包（含 PNG CRC）；针对 SVG 采用
   流式 Expat 校验根元素闭合且严禁 XML 实体声明，防范 XXE 与解压炸弹攻击。
"""

from __future__ import annotations

import struct
from io import BytesIO
from xml.parsers import expat

from PIL import Image

from .inline_images import sniff_image_mime

# 图标判定阈值与内联图片防解压炸弹像素/帧数预算上限。
MIN_IMAGE_DIMENSION = 64
MIN_IMAGE_BYTES = 512
MAX_INLINE_IMAGE_PIXELS = 16 * 1024 * 1024
MAX_INLINE_GIF_PIXELS = 32 * 1024 * 1024
MAX_INLINE_GIF_FRAMES = 256


def validate_inline_image_data(data: bytes) -> tuple[bool, bool]:
    """对内联图片字节执行完整性与解码预算校验。

    Returns:
        二元组 ``(是否可确认容器结束边界, 是否在安全预算内且可保存)``；
        对于结构完整但超出像素/帧数预算的图片返回 ``(True, False)``，便于折行 Base64 扫描器
        立即停止扩展并将其安全替换为省略占位符。
    """
    mime = sniff_image_mime(data)
    if not mime:
        valid = bool(SVGValidator().feed(data))
        return valid, valid
    if not has_raster_end(data, mime):
        return False, False
    if mime == "image/gif":
        valid, permitted = gif_decode_budget(data)
        if not valid or not permitted:
            return valid, False
    try:
        with Image.open(BytesIO(data), formats=_FORMATS) as image:
            if image.width * image.height > MAX_INLINE_IMAGE_PIXELS:
                return True, False
            if mime == "image/png":
                image.verify()  # Pillow 的 load() 不会校验全部 PNG 分块的 CRC，需先调用 verify()。
            else:
                image.load()
                if mime == "image/gif":
                    for i in range(1, image.n_frames):
                        image.seek(i)
                        image.load()
                return True, True
        with Image.open(BytesIO(data), formats=("PNG",)) as image:
            image.load()
        return True, True
    except Image.DecompressionBombError:
        return True, False
    except _DECODE_ERRORS:
        return False, False


def is_icon_image(data: bytes) -> bool:
    """判断图片字节是否为应跳过入库的微小图标或装饰徽章。

    可读取光栅尺寸时要求宽高均小于 ``MIN_IMAGE_DIMENSION``（64px）；
    无法读取光栅尺寸时回退为字节数小于 ``MIN_IMAGE_BYTES``（512B）且非大尺寸 EMF/WMF 矢量图元。
    """
    if sniff_image_mime(data):
        try:
            with Image.open(BytesIO(data), formats=_FORMATS) as image:
                return max(image.size) < MIN_IMAGE_DIMENSION
        except _DECODE_ERRORS:
            pass
    return len(data) < MIN_IMAGE_BYTES and not has_large_metafile_bounds(data)


def ext_from_mime(mime_type: str) -> str:
    """将常见图片 MIME 类型映射为标准小写文件扩展名，未知类型返回空字符串。"""
    return _EXTENSIONS.get(mime_type, "")


class SVGValidator:
    """流式 SVG 结构校验器：增量确认 ``<svg>`` 根元素闭合，不构建 DOM、不加载外部资源且禁止 XML 实体声明。"""

    def __init__(self) -> None:
        self.depth = 0
        self.closed = False
        self.parser = expat.ParserCreate()
        self.parser.StartElementHandler = self._start
        self.parser.EndElementHandler = self._end
        self.parser.EntityDeclHandler = self._reject_entity

    def feed(self, data: bytes) -> bool | None:
        """向 Expat 推送增量字节片段。

        Returns:
            ``True`` 表示完整合法 SVG；``None`` 表示根元素尚未闭合；``False`` 表示语法非法或含禁用实体。
        """
        try:
            self.parser.Parse(data, False)
            if not self.closed:
                return None
            self.parser.Parse(b"", True)
            return True
        except (expat.ExpatError, ValueError, LookupError):
            return False

    def _start(self, name: str, attrs: dict[str, str]) -> None:
        if not self.depth and name.rsplit(":", 1)[-1] != "svg":
            raise ValueError("expected SVG root")
        self.depth += 1

    def _end(self, name: str) -> None:
        self.depth -= 1
        self.closed = self.depth == 0

    @staticmethod
    def _reject_entity(*args: object) -> None:
        raise ValueError("XML entity declaration")


def has_raster_end(data: bytes | bytearray, mime: str) -> bool:
    """基于文件尾标记或头部声明长度快速判断常见光栅图容器是否已接收完整。"""
    if mime == "image/png":
        return data.endswith(b"\0\0\0\0IEND\xaeB\x60\x82")
    if mime == "image/jpeg":
        return data.endswith(b"\xff\xd9")
    if mime == "image/gif":
        return data.endswith(b";")
    if mime == "image/webp":
        return len(data) >= 12 and int.from_bytes(data[4:8], "little") + 8 == len(data)
    return mime == "image/bmp" and len(data) >= 6 and int.from_bytes(data[2:6], "little") == len(data)


def gif_decode_budget(data: bytes) -> tuple[bool, bool]:
    """在交给 Pillow 解码前轻量扫描 GIF 帧描述符与子块结构，校验容器完整性与总帧数/总像素预算。

    区分“容器损坏”（返回 ``(False, False)``）与“完整但超预算动图”（返回 ``(True, False)``）。
    """
    if (len(data) < 13 or data[:6] not in (b"GIF87a", b"GIF89a")
            or not all(struct.unpack_from("<HH", data, 6))):
        return False, False

    def palette_size(flags: int) -> int:
        return 3 << (1 + (flags & 7)) if flags & 0x80 else 0

    pos = 13 + palette_size(data[10])
    frames = pixels = 0
    while pos < len(data):
        marker = data[pos]
        pos += 1
        if marker == 0x3B:
            valid = frames > 0 and pos == len(data)
            return valid, valid and frames <= MAX_INLINE_GIF_FRAMES and pixels <= MAX_INLINE_GIF_PIXELS
        if marker == 0x21:
            pos += 1  # extension label
        elif marker == 0x2C and pos + 9 <= len(data):
            width, height, flags = struct.unpack_from("<HHB", data, pos + 4)
            if not width or not height:
                return False, False
            frames += 1
            pixels += width * height
            pos += 9 + palette_size(flags) + 1  # 跳过调色板与 LZW 最小编码长度字节
        else:
            return False, False
        while pos < len(data):
            size = data[pos]
            pos += size + 1
            if not size:
                break
    return False, False


def has_large_metafile_bounds(data: bytes) -> bool:
    """仅解析小型 EMF / 可放置 WMF 矢量图元文件头部的尺寸边界与校验和（不渲染），避免误滤学术矢量插图。"""
    if len(data) >= 88 and data[:4] == b"\x01\0\0\0" and data[40:44] == b" EMF":
        size, x0, y0, x1, y1 = struct.unpack_from("<Iiiii", data, 4)
        if not 88 <= size <= len(data) or int.from_bytes(data[48:52], "little") != len(data):
            return False
        return x1 >= x0 and y1 >= y0 and max(x1 - x0 + 1, y1 - y0 + 1) >= MIN_IMAGE_DIMENSION
    if len(data) >= 46 and data[:4] == b"\xd7\xcd\xc6\x9a" and data[24:26] == b"\x09\0":
        if int.from_bytes(data[28:32], "little") * 2 != len(data) - 22:
            return False
        checksum = 0
        for word in struct.unpack_from("<11H", data):
            checksum ^= word
        x0, y0, x1, y1, units = struct.unpack_from("<hhhhH", data, 6)
        return (not checksum and units > 0 and x1 > x0 and y1 > y0
                and max(x1 - x0, y1 - y0) * 96 >= MIN_IMAGE_DIMENSION * units)
    return False


_EXTENSIONS = {"image/png": ".png", "image/jpeg": ".jpg", "image/gif": ".gif",
               "image/webp": ".webp", "image/bmp": ".bmp", "image/svg+xml": ".svg"}
_FORMATS = ("PNG", "JPEG", "GIF", "WEBP", "BMP")
_DECODE_ERRORS = (ValueError, OSError, SyntaxError, EOFError, IndexError, struct.error, Image.DecompressionBombError)
