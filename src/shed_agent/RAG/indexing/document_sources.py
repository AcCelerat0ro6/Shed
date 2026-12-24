"""文件直链安全下载、原件完整性校验与正文远程图片本地转储模块。

本模块复用检索侧图片读取器的 SSRF 防护内核（``parse_download_url`` / ``_pinned_host`` /
``_bounded_read``），在入库阶段为两类外部网络输入提供逐跳 IP 钉扎与有界流式下载保障：
1. **文件直链导入**（``download_original`` / ``verify_original``）：限制单文件上限 10 MiB、
   超时 60 秒、最多 10 次重定向，校验 PDF 结构或计算 SHA-256 后写入本地托管存储，且绝不将
   预签名 URL 参数或远端响应正文泄露至错误消息；
2. **正文远程图片转储**（``resolve_remote_images``）：按 Markdown 与 HTML 两轮分别倒序抓取
   最多 30 张远程图片，过滤小图标与无效图片并写入事务性 ``ImageStore``，完成后按正文位置
   重排图片清单并重建 ``SourceIndex``；单图失败保留原引用，协程取消自动回滚本轮新落盘图片。
"""

from __future__ import annotations

import asyncio
import html
import logging
from dataclasses import replace
from email.message import Message
from hashlib import sha256
from pathlib import Path

import httpx

from ..ingest.document_source import DocumentFileError, DocumentRejected, FileService, ImageStore
from ..ingest.image_resolver import ResolvedDocument, _Resolution, sort_images_by_position
from ..ingest.image_validation import is_icon_image, validate_inline_image_data
from ..ingest.inline_images import MAX_REMOTE_IMAGE_SIZE, sniff_inline_image_mime, without_code_literals
from ..ingest.knowledge import DocumentProcessPayload
from ..ingest.knowledge_process import _source
from ..ingest.knowledge_process_config import FileType
from ..ingest.markdown_image_scanner import HTML_IMAGE_SRC, scan_markdown_image_targets, split_markdown_image_target
from ..ingest.models import StoredImage
from ..ingest.source_index import build_source_index
from ..ingest.source_remap import TextEdit
from ..ingest.storage import read_verified_pdf_input
from ..retrieval.knowledge_image_reader import _bounded_read, _pinned_host, parse_download_url
from .chunk_models import Knowledge

logger = logging.getLogger(__name__)

# 文件直链字节上限（10 MiB）、单轮远程图片转储张数上限与单图超时秒数。
MAX_FILE_URL_SIZE = 10 * 1024 * 1024
MAX_REMOTE_IMAGES = 30
REMOTE_IMAGE_FETCH_TIMEOUT = 15


# ---------------------------------------------------------------------------
# 1. 公开直链下载、原件校验与远程图片转储入口
# ---------------------------------------------------------------------------
async def download_original(
    payload: DocumentProcessPayload, knowledge: Knowledge, files: FileService,
) -> Knowledge:
    """通过安全下载器拉取文件直链、校验文件类型与内容后写入本地托管目录。

    从 ``Content-Disposition`` 响应头或 URL 路径推断文件名，先执行白名单类型校验与原件验证，
    再落盘返回带有实际路径、哈希、尺寸与规范化文件类型的新 ``Knowledge`` 快照。
    """
    try:
        data, headers = await _download(payload.file_url)
        disposition = Message()
        disposition["Content-Disposition"] = headers.get("content-disposition", "")
        candidate = disposition.get_filename() or Path(parse_download_url(payload.file_url).path).name
        name = payload.file_name or knowledge.file_name or Path(candidate.replace("\\", "/")).name
        if not name:
            name = knowledge.id + "." + (payload.file_type or knowledge.file_type)
        name, ext = _source(replace(payload, file_name=name), knowledge)
    except DocumentRejected:
        raise
    except (ValueError, httpx.InvalidURL):
        raise DocumentRejected("File URL is not allowed for security reasons") from None
    except (httpx.HTTPError, OSError) as exc:
        if isinstance(exc, DocumentFileError):
            raise
        raise DocumentFileError("failed to download file from URL") from None
    digest = await asyncio.to_thread(verify_original, data, ext)
    path = await files.save_file(data, name, knowledge.id)
    return replace(knowledge, file_path=path, file_size=len(data), file_hash=digest, file_type=ext, file_name=name)


async def resolve_remote_images(document: ResolvedDocument, store: ImageStore) -> ResolvedDocument:
    """将解析后正文中的远程 HTTP(S) 图片按 Markdown/HTML 两轮转储为本地托管 ``local://`` 资源。

    每轮均从后向前扫描最多 ``MAX_REMOTE_IMAGES`` 张图片（倒序便于直接构造精确 ``TextEdit``）；
    跳过图标、非图片或校验失败资源并保留原 URL，全部替换完成后重排图片位置并重建源码定位索引。
    """
    if "://" not in document.markdown_content:
        return document
    state = _Resolution(document.markdown_content, store, document.source_blocks)
    async with state.transaction():
        for html_only in (False, True):
            targets = list(_image_targets(state.markdown, html_only=html_only))
            found: list[tuple[TextEdit, StoredImage]] = []
            for start, end, url in reversed(targets):
                if len(found) >= MAX_REMOTE_IMAGES:
                    break
                if not url.startswith(("http://", "https://")):
                    continue
                try:
                    data, _ = await _download(url, image=True)
                    mime = sniff_inline_image_mime(data)
                    if not mime or is_icon_image(data) or not (await asyncio.to_thread(validate_inline_image_data, data))[1]:
                        continue
                    local, digest = await state.save(data, mime)
                except Exception as exc:
                    logger.warning("Skipping remote document image (%s)", type(exc).__name__)
                    continue
                found.append((TextEdit(start, end, local), StoredImage(
                    original_ref=url, serving_url=local, mime_type=mime, sha256=digest, newly_stored=True,
                )))
            if found:
                found.reverse()
                state.apply([e for e, _ in found], {i: img for i, (_, img) in enumerate(found)})
        if not state.images:
            return document
        ordered = sort_images_by_position(state.markdown, [*document.images, *state.images], preserve_occurrences=True)
        index, images = build_source_index(state.markdown, state.blocks, state.markdown, ordered)
        return ResolvedDocument(state.markdown, images, index)


def verify_original(data: bytes, file_type: str) -> str:
    """校验待入库原件字节合法性并返回十六进制 SHA-256 摘要（PDF 额外执行头部与体积核验）。"""
    if file_type == FileType.PDF:
        try:
            return read_verified_pdf_input(data, None)[1]
        except ValueError as exc:
            raise DocumentRejected(str(exc)) from exc
    return sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# 2. 内部安全下载与远程图片引用扫描辅助
# ---------------------------------------------------------------------------
async def _download(url: str, *, image: bool = False) -> tuple[bytes, httpx.Headers]:
    """执行防 DNS 重绑定与内网探测的有界流式 HTTP(S) 下载。

    逐跳解析并钉扎公网 IP，显式透传 ``Host`` 与 TLS ``sni_hostname``，禁用系统环境代理与长连接复用；
    图片模式额外校验响应 MIME 并施加更严格的重定向与超时预算。
    """
    timeout, redirects, limit = (REMOTE_IMAGE_FETCH_TIMEOUT, 5, MAX_REMOTE_IMAGE_SIZE) if image else (60, 10, MAX_FILE_URL_SIZE)
    current = parse_download_url(url)
    async with asyncio.timeout(timeout), httpx.AsyncClient(
        trust_env=False, timeout=timeout, limits=httpx.Limits(max_keepalive_connections=0),
    ) as client:
        for _ in range(redirects):
            ip = await _pinned_host(current)
            headers = {"Host": current.netloc.decode("ascii"), "Accept-Encoding": "identity"}
            if image:
                headers["User-Agent"] = "Mozilla/5.0 (compatible; WeKnora/1.0)"
            async with client.stream(
                "GET", current.copy_with(host=ip), headers=headers,
                extensions={"sni_hostname": current.raw_host.decode("ascii")},
            ) as response:
                if response.is_redirect and "location" in response.headers:
                    current = parse_download_url(response.headers["location"], base=current)
                    continue
                if response.status_code != 200:
                    raise DocumentFileError(f"remote server returned status {response.status_code}")
                mime = response.headers.get("content-type", "").partition(";")[0].strip().lower()
                if image and mime and not (mime.startswith("image/") or mime == "application/octet-stream"):
                    raise DocumentRejected("non-image content type")
                size = response.headers.get("content-length", "")
                if size.isdecimal() and int(size) > limit:
                    raise DocumentFileError(f"file exceeds {limit} bytes")
                try:
                    return await _bounded_read(response.aiter_bytes(chunk_size=65536), limit), response.headers
                except ValueError as exc:
                    raise DocumentFileError(f"file exceeds {limit} bytes") from exc
    raise DocumentFileError("too many redirects")


def _image_targets(text: str, *, html_only: bool):
    """在排除代码块后的可见正文中迭代所有 HTML ``<img>`` 或 Markdown 图片的目标区间与 URL。"""
    visible = without_code_literals(text)
    if html_only:
        for match in HTML_IMAGE_SRC.finditer(visible):
            url = html.unescape(match["src"].strip()).strip()
            scheme, sep, rest = url.partition("://")
            yield *match.span("src"), scheme.lower() + sep + rest
    else:
        for _, start, end in scan_markdown_image_targets(visible):
            target = split_markdown_image_target(text[start:end])
            if target:
                url, lo, hi = target
                yield start + lo, start + hi, url
