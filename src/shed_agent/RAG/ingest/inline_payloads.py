"""四类内联 Base64 图片载荷扫描与折行边界增量解码模块。

本模块按以下四种语法轮次从文献 Markdown 可见正文（自动屏蔽代码块）中提取待落盘图片
（``InlineImage``）或降级/清理编辑（``TextEdit``）：
1. ``markdown_data_images``：Markdown ``![alt](data:image/...;base64,...)``；
2. ``html_data_images``：HTML ``<img src="data:image/...;base64,...">``；
3. ``bare_data_images``：裸 ``data:image/...;base64,...``（支持多行折行增量解码）；
4. ``bare_prefix_images``：裸 ``base64,...`` 载荷（自动放行普通非图片 Base64 数据）。

对损坏或超预算图片输出 ``[image omitted]`` 占位编辑；对微小图标直接输出空字符串删除编辑；
若损坏的多行折行图片后紧跟疑似续行导致无法安全划定结束边界，则抛出 ``AmbiguousInlineImageError``
阻止误删学术正文。
"""

from __future__ import annotations

import re
from collections.abc import Iterator
from dataclasses import dataclass

from .image_validation import SVGValidator, ext_from_mime, has_raster_end, is_icon_image, validate_inline_image_data
from .inline_images import (
    MAX_REMOTE_IMAGE_SIZE,
    decode_base64_flexible,
    looks_like_image_base64,
    sniff_image_mime,
    sniff_inline_image_mime,
    without_code_literals,
)
from .markdown_image_scanner import scan_markdown_image_targets, split_markdown_image_target
from .source_remap import TextEdit

# 超预算或解码损坏的内联图片在正文中统一替换为此占位标记。
INLINE_IMAGE_OMITTED = "[image omitted]"


class AmbiguousInlineImageError(ValueError):
    """无法安全确定损坏折行内联图片的结束位置，必须保留原文并中止入库以防误删正文。"""

    def __init__(self) -> None:
        super().__init__("cannot determine the end of a malformed multiline inline image; repair or remove the image")


@dataclass(frozen=True, slots=True)
class InlineImage:
    """已解码并通过完整性与体积校验的待落盘内联图片候选。"""

    start: int
    end: int
    original_ref: str
    mime_type: str
    data: bytes
    as_markdown: bool = False
    target: tuple[int, int] | None = None

    def edit(self, url: str) -> TextEdit:
        """构造将原始内联载荷替换为持久化 ``url`` 的精确文本编辑对象。"""
        if self.target:
            return TextEdit(*self.target, url)
        return TextEdit(self.start, self.end, f"![image]({url})" if self.as_markdown else url)


def markdown_data_images(markdown: str) -> Iterator[InlineImage | TextEdit]:
    """第一轮扫描：提取 Markdown 图片标记中的单行 ``data:image/...;base64,...`` 载荷。"""
    visible = without_code_literals(markdown)
    # 后续 HTML 轮次会整体改写带 data URI 的 <img> 标签，跳过其属性内部嵌入的 Markdown 图片示例。
    tags = _HTML_DATA.finditer(visible)
    tag = next(tags, None)
    for image, start, end in scan_markdown_image_targets(visible):
        while tag and tag.end() <= image:
            tag = next(tags, None)
        if tag and tag.start() <= image:
            continue
        raw = markdown[start:end]
        if raw.lstrip(" \t\r\n<")[:11].lower() != "data:image/" or "base64," not in raw.lower():
            continue
        split = split_markdown_image_target(raw)
        if split is None:
            continue
        uri, lo, hi = split
        # 若右括号损坏导致目标跨越换行吞入正文，则交由后续裸载荷扫描器增量判定真实边界。
        if "\r" not in uri and "\n" not in uri:
            yield _explicit(uri, image, end + 1, (start + lo, start + hi))


def html_data_images(markdown: str) -> Iterator[InlineImage | TextEdit]:
    """第二轮扫描：提取 HTML ``<img>`` 标签 ``src`` 属性中的 ``data:image/...;base64,...`` 载荷。"""
    for match in _HTML_DATA.finditer(without_code_literals(markdown)):
        yield _explicit(markdown[match.start(1):match.end(1)], match.start(), match.end())


def bare_data_images(markdown: str) -> Iterator[InlineImage | TextEdit]:
    """第三轮扫描：提取裸 ``data:image/...;base64,...`` 载荷（支持跨行折行增量拼接）。"""
    yield from _bare_images(markdown, with_mime=True)


def bare_prefix_images(markdown: str) -> Iterator[InlineImage | TextEdit]:
    """第四轮扫描：提取无 MIME 前缀的裸 ``base64,...`` 图片载荷。"""
    yield from _bare_images(markdown, with_mime=False)


def parse_image_data_uri(uri: str) -> tuple[str, str] | None:
    """拆分 ``data:image/<subtype>;base64,<payload>``，去除载荷内空白并返回 ``(mime, payload)``。"""
    marker = _MARKER.search(uri)
    if marker is None:
        return None
    meta = uri[:marker.start()].strip().lower()
    if not meta.startswith("data:image/"):
        return None
    payload = uri[marker.end():].strip().translate(_SPACE)
    if not payload:
        return None
    return "image/" + meta[11:].strip(), payload


def oversized_inline_payload(payload: str) -> bool:
    """在解码前按 Base64 编码膨胀比例预判载荷是否已超出 ``MAX_REMOTE_IMAGE_SIZE``。"""
    return len(payload) > ((MAX_REMOTE_IMAGE_SIZE + 2) // 3) * 4


def wrapped_base64_payload_end(text: str, start: int, end: int) -> tuple[int, bool, bool]:
    """对可能跨行折行的 Base64 图片载荷按 4 字符分组增量解码，精确定位容器真实结束偏移。

    折行宽度本身不决定结束位置，而是依据实时解码出的光栅尾标记/容器长度或 SVG 根元素闭合
    精确停在图片末尾；若解码失败则仅回退至首行结束偏移 ``first_end``。

    Returns:
        三元组 ``(结束偏移, 是否确认容器结束边界, 是否在安全预算内可保存)``。
    """
    line = text[start:end].rstrip(".,;")
    first_end = pos = start + len(line)
    if len(line) < 32 and not looks_like_image_base64(line):
        return first_end, True, False

    data = bytearray()
    pending = ""
    mime = ""
    svg = None
    svg_offset = 0
    while line and not oversized_inline_payload(line) and _STRICT_LINE.fullmatch(line):
        encoded = pending + line
        cut = len(encoded) // 4 * 4
        pending = encoded[cut:]
        part = decode_base64_flexible(encoded[:cut])
        if (cut and not part) or len(data) + len(part) > MAX_REMOTE_IMAGE_SIZE:
            break
        data.extend(part)
        if not mime:
            mime = sniff_image_mime(bytes(data[:12]))
        tail = decode_base64_flexible(pending) if pending else b""
        if (not pending or tail) and len(data) + len(tail) <= MAX_REMOTE_IMAGE_SIZE:
            last = data[-64:] + tail
            # 仅在解码尾部出现 '>' 可能闭合 SVG 根元素时才推送增量 XML，避免反复解析长属性。
            if not mime and last.rstrip().endswith(b">"):
                if svg is None:
                    svg = SVGValidator()
                valid = svg.feed(bytes(data[svg_offset:]) + tail[max(0, svg_offset - len(data)):])
                svg_offset = len(data) + len(tail)
                if valid is not None:
                    return (pos, True, True) if valid else (first_end, False, False)
            if mime in ("image/bmp", "image/webp"):
                offset = 2 if mime == "image/bmp" else 4
                size = int.from_bytes(data[offset:offset + 4], "little") + (8 if offset == 4 else 0)
                boundary = len(data) + len(tail) == size
            else:
                boundary = has_raster_end(last, mime)
            if boundary:
                complete, supported = validate_inline_image_data(bytes(data) + tail)
                if complete:
                    return pos, True, supported
        if "=" in line and not pending:
            break
        next_pos = pos + int(text.startswith("\r", pos))
        if not text.startswith("\n", next_pos):
            break
        start = next_pos + 1
        match = _FRAGMENT.match(text, start)
        assert match is not None
        line = match[0].rstrip(".,;")
        pos = start + len(line)
    return first_end, False, False


def has_inline_image_continuation(text: str, end: int) -> bool:
    """判断损坏的内联载荷首行之后下一行是否呈现疑似 Base64 续行（用于触发歧义保护报错）。"""
    while end < len(text) and text[end] in " \t\r":
        end += 1
    if not text.startswith("\n", end):
        return False
    stop = text.find("\n", end + 1)
    line = text[end + 1:stop if stop >= 0 else len(text)].strip()
    return bool(line and not _HEADING.match(line) and (line[0].isascii() or not line[0].isalpha()))


def _explicit(uri: str, start: int, end: int, target: tuple[int, int] | None = None) -> InlineImage | TextEdit:
    """处理具有显式起止边界的 Markdown 或 HTML ``data:image/...`` 载荷。"""
    parsed = parse_image_data_uri(uri)
    omitted = TextEdit(start, end, INLINE_IMAGE_OMITTED)
    if not parsed or oversized_inline_payload(parsed[1]):
        return omitted
    mime, payload = parsed
    data = decode_base64_flexible(payload)
    if not data or len(data) > MAX_REMOTE_IMAGE_SIZE or not validate_inline_image_data(data)[1]:
        return omitted
    if is_icon_image(data):
        return TextEdit(start, end, "")
    if target:
        return InlineImage(start, end, uri, mime, data, target=target)
    return InlineImage(start, end, "html-img-data-uri", mime, data, as_markdown=True)


def _bare_images(markdown: str, *, with_mime: bool) -> Iterator[InlineImage | TextEdit]:
    """统一扫描裸 ``data:image/...;base64,`` 与裸 ``base64,`` 载荷，区分真实图片与教程/普通数据。"""
    pattern = _BARE_DATA if with_mime else _BARE_PREFIX
    for match in pattern.finditer(without_code_literals(markdown)):
        start = match.start()
        before = markdown[max(0, start - 2):start]
        if not with_mime and before.endswith(";"):
            continue
        mime = "image/" + match[1].lower() if with_mime else ""
        lo, end = match.span(2 if with_mime else 1)
        recognizable = looks_like_image_base64(markdown[lo:end])
        complete, supported = True, False
        if not with_mime or ext_from_mime(mime) or recognizable:
            end, complete, supported = wrapped_base64_payload_end(markdown, lo, end)
        omitted = TextEdit(start, end, INLINE_IMAGE_OMITTED)
        if not complete and (with_mime or recognizable):
            if has_inline_image_continuation(markdown, end):
                raise AmbiguousInlineImageError()
            yield omitted
            continue
        payload = markdown[lo:end].translate(_SPACE)
        if not payload or oversized_inline_payload(payload):
            if with_mime or recognizable:
                yield omitted
            continue
        data = decode_base64_flexible(payload)
        if not data:
            if (with_mime and len(payload) >= 64) or (not with_mime and recognizable):
                yield omitted
            continue
        detected = sniff_inline_image_mime(data)
        if with_mime and not detected and mime != "image/svg+xml" and len(payload) < 100:
            continue  # 放行极短的教程示例字符串
        if not with_mime and not detected and not recognizable:
            continue  # 放行非图片的普通 Base64 文本数据
        if not supported or len(data) > MAX_REMOTE_IMAGE_SIZE:
            yield omitted
        elif is_icon_image(data):
            yield TextEdit(start, end, "")
        else:
            inside = with_mime and before.endswith(("'", '"', "(", "(<"))
            yield InlineImage(start, end, "bare-data-uri" if with_mime else "bare-base64",
                              mime or detected, data, as_markdown=not inside)


_HTML_DATA = re.compile(r"""<img\s[^>]*?src\s*=\s*["'](data:image/[^;<>]+;base64,[^"'<>]+)["'][^>]*>""", re.I)
_BARE_DATA = re.compile(r"""data:image/([^;\s]+);base64,[ \t\r\n]*([^\s"'<>)]{1,})""", re.I)
_BARE_PREFIX = re.compile(r"""base64,[ \t\r\n]*([^\s"'<>)]{32,})""")
_FRAGMENT = re.compile(r"""[^\r\n \t"'<>)\]]*""")
_STRICT_LINE = re.compile(r"[A-Za-z0-9+/_=-]+")
_HEADING = re.compile(r"^#{1,6}(?:[ \t]|$)")
_SPACE = str.maketrans("", "", " \t\r\n")
_MARKER = re.compile(";base64,", re.I)
