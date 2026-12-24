"""MinerU 云端 API v4 高精度 PDF 解析后端模块。

作为文献深度调研助手的默认主力 PDF 解析引擎，本模块对接 MinerU 云端服务，
专门处理复杂双栏学术论文、多行 LaTeX 块级公式、跨行跨列 HTML 表格与图表裁剪：
1. 同步/异步全流程（``parse_pdf_mineru`` / ``parse_pdf_mineru_async``）：
   申请预签名上传地址 -> 纯二进制 PUT 至 OSS（严禁附带冗余签名头）-> 轮询批次状态 -> 下载结果 ZIP；
2. 产物标准化（``build_prepared_document_from_mineru_zip``）：
   优先解析 ``*_content_list.json``（缺失时回退 ``full.md``），将 ``0~1000`` 坐标归一化至 ``[0, 1]``
   写入 ``SourceLocator.bbox``，规范学术章节层级并支持参考文献/附录裁剪，落盘原件与 ``local://images/`` 图表，
   对外输出与本地 PyMuPDF 引擎 100% 对齐的 ``PreparedPDFDocument`` 契约。"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import re
import time
import zipfile
from collections.abc import Sequence
from dataclasses import fields, replace
from hashlib import sha256
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import unquote

import httpx
from PIL import Image

from ..retrieval.search import SourceLocator
from ..settings import MinerUSettings, PDFParserBackend, PDFParserSettings
from .image_validation import is_icon_image
from .inline_images import has_unresolved_inline_image, without_code_literals
from .markdown_image_scanner import HTML_IMAGE_SRC, scan_markdown_image_targets, split_markdown_image_target
from .models import (
    BBox,
    ExtractedImage,
    PDFParseError,
    PDFParseOptions,
    PreparedPDFDocument,
    SourceBlock,
    StoredImage,
)
from .source_index import build_source_index
from .source_remap import TextEdit, remap_source_blocks, rewrite_markdown, rewritten_edit_starts
from .storage import PDFInput, read_verified_pdf_input, store_document
from .text_cleaner import (
    _APPENDICES,
    _DOTTED_HEADING,
    _LETTERED_HEADING,
    _NUMBERED_HEADING,
    _REFERENCES,
    _ROMAN_HEADING,
    _section_key,
    _section_match,
)


logger = logging.getLogger(__name__)


class MinerUConfigurationError(PDFParseError):
    """MinerU API Token 缺失或服务配置无效，重试同一配置无法恢复。"""


class MinerUPollTimeout(PDFParseError):
    """MinerU 批次任务轮询超过设定超时上限（区别于上游明确返回的解析失败）。"""


class MinerUResourceLimit(PDFParseError):
    """MinerU 结果压缩包解压体积超过安全资源上限。"""


def parse_pdf_mineru(
    source: PDFInput,
    options: PDFParseOptions | None = None,
    *,
    file_hash: str | None = None,
    storage_root: str | Path | None = None,
    client: httpx.Client | None = None,
) -> PreparedPDFDocument:
    """通过 MinerU 云端 API v4 同步解析 PDF 文献并输出标准 ``PreparedPDFDocument``。"""
    options = options or PDFParseOptions()
    settings = resolve_mineru_settings(options)
    data, digest, filename, local_page_count = _prepare_pdf_bytes(source, file_hash)
    zip_bytes, batch_id = _download_mineru_zip_sync(data, filename, digest, options, settings, client=client)
    return build_prepared_document_from_mineru_zip(
        data,
        digest,
        zip_bytes,
        options,
        storage_root=storage_root,
        batch_id=batch_id,
        model_version=settings.model_version,
        local_page_count=local_page_count,
    )


async def parse_pdf_mineru_async(
    source: PDFInput,
    options: PDFParseOptions | None = None,
    *,
    file_hash: str | None = None,
    storage_root: str | Path | None = None,
    client: httpx.AsyncClient | None = None,
) -> PreparedPDFDocument:
    """通过 MinerU 云端 API v4 原生异步 HTTP 解析 PDF 文献并输出标准 ``PreparedPDFDocument``。"""
    options = options or PDFParseOptions()
    settings = resolve_mineru_settings(options)
    data, digest, filename, local_page_count = await asyncio.to_thread(_prepare_pdf_bytes, source, file_hash)
    zip_bytes, batch_id = await _download_mineru_zip_async(data, filename, digest, options, settings, client=client)
    return await asyncio.to_thread(
        build_prepared_document_from_mineru_zip,
        data,
        digest,
        zip_bytes,
        options,
        storage_root=storage_root,
        batch_id=batch_id,
        model_version=settings.model_version,
        local_page_count=local_page_count,
    )


def build_prepared_document_from_mineru_zip(
    data: bytes,
    digest: str,
    zip_bytes: bytes,
    options: PDFParseOptions,
    *,
    storage_root: str | Path | None = None,
    batch_id: str = "",
    model_version: str = "",
    local_page_count: int | None = None,
) -> PreparedPDFDocument:
    """解压 MinerU 返回的 ZIP 结果包，装配标准 Markdown 与 ``SourceBlock`` 定位并原子落盘原件与图表。

    优先采用 ``*_content_list.json`` 保留逐块页码与边界框；缺失时降级至 ``full.md``。
    """
    content_list, full_md, layout, zip_images = _read_mineru_zip(zip_bytes)
    if options.doc_reader_mode:
        # 走 DocReader 时 ZIP 图片在这里就会落盘，提前执行解析器附件的图标过滤。
        # 独立 PDF 解析入口保持原有的全量导出约定。
        zip_images = {name: raw for name, raw in zip_images.items() if not is_icon_image(raw)}
    layout_pages = layout.get("pdf_info") if isinstance(layout, dict) else None
    layout_page_count = len(layout_pages) if isinstance(layout_pages, list) else 0

    if content_list:
        parsed, title, source_blocks, image_refs, unique_images, max_page = _assemble_from_content_list(
            content_list, zip_images, digest, options,
        )
        assembly_mode = "content_list"
    elif full_md is not None:
        if local_page_count is None:
            try:
                from .pdf_backend import open_pdf

                with open_pdf(data) as pdf:
                    local_page_count = pdf.page_count
            except (ImportError, PDFParseError):
                pass
        parsed, title, source_blocks = _assemble_from_full_markdown(
            full_md, digest, single_page=(local_page_count or layout_page_count) == 1,
        )
        image_refs, unique_images = [], {}
        max_page = 0
        assembly_mode = "full_md"
    else:
        raise PDFParseError("MinerU 结果压缩包中未找到 content_list.json 或 full.md")

    page_count = local_page_count or layout_page_count or max_page
    positions = _zip_references(parsed, source_blocks, image_refs, unique_images, zip_images)

    with store_document(data, digest, list(unique_images.values()), storage_root) as (original_path, urls):
        edits = [TextEdit(start, end, urls[image.ref_path]) for start, end, image in positions]
        markdown = rewrite_markdown(parsed, edits)
        if not options.doc_reader_mode and has_unresolved_inline_image(markdown):
            raise PDFParseError("unresolved inline image base64 payload remains before chunking")
        source_blocks = remap_source_blocks(source_blocks, edits)
        images = [
            StoredImage(
                original_ref=image.ref_path,
                serving_url=edit.replacement,
                mime_type=image.mime_type,
                sha256=image.sha256,
                image_source_type=image.image_source_type,
                caption_hint=image.caption_hint,
            ) for (_, _, image), edit in zip(positions, edits, strict=True)
        ]
        index, stored_images = build_source_index(
            markdown, source_blocks, markdown, images, image_offsets=rewritten_edit_starts(edits),
        )

        metadata: dict[str, object] = {
            "parser": "mineru",
            "assembly_mode": assembly_mode,
            "title": title,
            "page_count": page_count,
            "original_path": original_path,
            "image_count": len(stored_images),
            "figure_count": sum(img.image_source_type == "mineru_figure" for img in stored_images),
            "chart_count": sum(img.image_source_type == "mineru_chart" for img in stored_images),
            "table_image_count": sum(img.image_source_type == "mineru_table" for img in stored_images),
            "mineru_model_version": model_version,
            "mineru_batch_id": batch_id,
        }
        if isinstance(layout, dict):
            if layout.get("_version_name"):
                metadata["mineru_version_name"] = str(layout["_version_name"])
            if layout.get("_backend"):
                metadata["mineru_backend"] = str(layout["_backend"])

        return PreparedPDFDocument(
            markdown=markdown,
            source_blocks=source_blocks,
            images=stored_images,
            file_hash=digest,
            metadata=metadata,
            source_index=index,
        )


def resolve_parser_backend(options: PDFParseOptions | None = None) -> PDFParserBackend:
    """解析当前生效的 PDF 解析后端分支：显式 ``options.parser`` > 环境变量/.env > 默认主力 ``mineru``。"""
    if options is not None and options.parser is not None:
        return options.parser
    env_file = options.mineru_env_file if options is not None else None
    try:
        return PDFParserSettings.from_env(
            env_file=env_file, auto_discover=options is None or options.mineru_auto_discover,
        ).backend
    except ValueError as exc:
        raise PDFParseError(str(exc)) from exc


def resolve_mineru_settings(options: PDFParseOptions) -> MinerUSettings:
    """合并环境变量/.env 与单次调用覆盖项，校验并返回可用的 ``MinerUSettings``。"""
    try:
        overrides: dict[str, Any] = {}
        if options.mineru_api_token is not None:
            overrides["api_token"] = options.mineru_api_token.strip()
        if options.mineru_base_url is not None:
            overrides["base_url"] = options.mineru_base_url.strip()
        if options.mineru_model_version is not None:
            overrides["model_version"] = options.mineru_model_version.strip()
        if options.mineru_language is not None:
            overrides["language"] = options.mineru_language.strip()
        if options.mineru_poll_interval_sec is not None:
            overrides["poll_interval_sec"] = options.mineru_poll_interval_sec
        if options.mineru_timeout_sec is not None:
            overrides["timeout_sec"] = options.mineru_timeout_sec
        # 服务已固定全部参数时，避免任务执行期间再次读取并校验宿主环境。
        if options.mineru_env_file is None and all(f.name in overrides for f in fields(MinerUSettings)):
            settings = MinerUSettings(**overrides)
        else:
            base = PDFParserSettings.from_env(
                env_file=options.mineru_env_file, auto_discover=options.mineru_auto_discover,
            ).mineru
            settings = replace(base, **overrides) if overrides else base
    except (FileNotFoundError, ValueError) as exc:
        raise MinerUConfigurationError(f"MinerU 配置无效: {exc}") from exc

    if not settings.api_token:
        raise MinerUConfigurationError(
            "未配置 MINERU_API_TOKEN：请在项目 .env 或环境变量中设置，"
            "或通过 PDF_PARSER_BACKEND=pymupdf / PDFParseOptions(parser='pymupdf') 切换回本地 PyMuPDF 解析器"
        )
    return settings


def _prepare_pdf_bytes(source: PDFInput, file_hash: str | None) -> tuple[bytes, str, str, int | None]:
    """统一执行 PDF 字节读取、体积与魔数校验、SHA-256 核验以及可选的本地加密/空页预检。"""
    data, digest = read_verified_pdf_input(source, file_hash)

    local_page_count: int | None = None
    try:
        from . import pdf_backend
    except ImportError:
        pdf_backend = None  # type: ignore[assignment]
    if pdf_backend is not None:
        with pdf_backend.open_pdf(data) as doc:
            local_page_count = doc.page_count

    return data, digest, _infer_upload_filename(source, digest), local_page_count


def _infer_upload_filename(source: PDFInput, digest: str) -> str:
    """基于本地路径或内容摘要推导提交给 MinerU 批量上传接口的 ``.pdf`` 文件名。"""
    if isinstance(source, (str, Path)):
        name = Path(source).name.strip()
        if name:
            return name if name.lower().endswith(".pdf") else f"{name}.pdf"
    return f"document_{digest[:16]}.pdf"


def _download_mineru_zip_sync(
    data: bytes,
    filename: str,
    digest: str,
    options: PDFParseOptions,
    settings: MinerUSettings,
    *,
    client: httpx.Client | None = None,
) -> tuple[bytes, str]:
    """同步执行 MinerU 申请上传链接 -> OSS 裸 PUT -> 状态轮询 -> 结果 ZIP 下载全流程。"""
    data_id = f"shed_{digest[:16]}"
    auth_headers = {"Authorization": f"Bearer {settings.api_token}"}
    json_headers = {**auth_headers, "Content-Type": "application/json"}
    payload = _build_batch_payload(filename, data_id, options, settings)
    owns_client = client is None
    http_client = client if client is not None else httpx.Client(timeout=httpx.Timeout(120.0, connect=30.0))
    try:
        try:
            init_resp = http_client.post(f"{settings.base_url}/file-urls/batch", headers=json_headers, json=payload)
        except httpx.HTTPError as exc:
            raise PDFParseError(f"MinerU 申请上传链接请求异常: {exc}") from exc
        batch_id, upload_url = _extract_upload_target(_parse_json_response(init_resp, "申请上传链接"))

        # 向预签名 OSS 地址 PUT 原始二进制时切勿附加 Authorization 或多余 Content-Type，防止签名不匹配 403
        try:
            put_resp = http_client.put(upload_url, content=data)
        except httpx.HTTPError as exc:
            raise PDFParseError(f"MinerU 文件上传失败: {exc}") from exc
        if put_resp.status_code < 200 or put_resp.status_code >= 300:
            raise PDFParseError(f"MinerU 文件上传返回 HTTP {put_resp.status_code}: {put_resp.text[:300].strip()}")

        deadline = time.monotonic() + settings.timeout_sec
        zip_url = ""
        while True:
            try:
                poll_resp = http_client.get(f"{settings.base_url}/extract-results/batch/{batch_id}", headers=auth_headers)
            except httpx.HTTPError as exc:
                raise PDFParseError(f"MinerU 轮询任务状态失败: {exc}") from exc
            item = _extract_poll_item(_parse_json_response(poll_resp, "查询批次结果"), data_id)
            state = str(item.get("state") or "").strip().lower()
            if state == "done":
                zip_url = str(item.get("full_zip_url") or "").strip()
                if not zip_url:
                    raise PDFParseError("MinerU 任务完成但未返回 full_zip_url")
                break
            if state == "failed":
                err_msg = str(item.get("err_msg") or "unknown failure")
                raise PDFParseError(f"MinerU 解析任务失败: {err_msg}")
            if state not in _IN_PROGRESS_STATES:
                raise PDFParseError(f"MinerU 返回未知任务状态: {state!r}")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise MinerUPollTimeout(f"MinerU 解析超时（>{settings.timeout_sec}s，batch_id={batch_id}，最后状态={state}）")
            time.sleep(min(settings.poll_interval_sec, remaining))

        try:
            zip_resp = http_client.get(zip_url)
        except httpx.HTTPError as exc:
            raise PDFParseError(f"MinerU 解析结果压缩包下载失败: {exc}") from exc
        if zip_resp.status_code < 200 or zip_resp.status_code >= 300:
            raise PDFParseError(f"MinerU 结果压缩包下载返回 HTTP {zip_resp.status_code}")
        return zip_resp.content, batch_id
    finally:
        if owns_client:
            http_client.close()


async def _download_mineru_zip_async(
    data: bytes,
    filename: str,
    digest: str,
    options: PDFParseOptions,
    settings: MinerUSettings,
    *,
    client: httpx.AsyncClient | None = None,
) -> tuple[bytes, str]:
    """原生异步执行 MinerU 申请上传链接 -> OSS 裸 PUT -> 状态轮询 -> 结果 ZIP 下载全流程。"""
    data_id = f"shed_{digest[:16]}"
    auth_headers = {"Authorization": f"Bearer {settings.api_token}"}
    json_headers = {**auth_headers, "Content-Type": "application/json"}
    payload = _build_batch_payload(filename, data_id, options, settings)
    owns_client = client is None
    http_client = client if client is not None else httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=30.0))
    try:
        try:
            init_resp = await http_client.post(f"{settings.base_url}/file-urls/batch", headers=json_headers, json=payload)
        except httpx.HTTPError as exc:
            raise PDFParseError(f"MinerU 申请上传链接请求异常: {exc}") from exc
        batch_id, upload_url = _extract_upload_target(_parse_json_response(init_resp, "申请上传链接"))

        try:
            put_resp = await http_client.put(upload_url, content=data)
        except httpx.HTTPError as exc:
            raise PDFParseError(f"MinerU 文件上传失败: {exc}") from exc
        if put_resp.status_code < 200 or put_resp.status_code >= 300:
            raise PDFParseError(f"MinerU 文件上传返回 HTTP {put_resp.status_code}: {put_resp.text[:300].strip()}")

        deadline = time.monotonic() + settings.timeout_sec
        zip_url = ""
        while True:
            try:
                poll_resp = await http_client.get(
                    f"{settings.base_url}/extract-results/batch/{batch_id}", headers=auth_headers,
                )
            except httpx.HTTPError as exc:
                raise PDFParseError(f"MinerU 轮询任务状态失败: {exc}") from exc
            item = _extract_poll_item(_parse_json_response(poll_resp, "查询批次结果"), data_id)
            state = str(item.get("state") or "").strip().lower()
            if state == "done":
                zip_url = str(item.get("full_zip_url") or "").strip()
                if not zip_url:
                    raise PDFParseError("MinerU 任务完成但未返回 full_zip_url")
                break
            if state == "failed":
                err_msg = str(item.get("err_msg") or "unknown failure")
                raise PDFParseError(f"MinerU 解析任务失败: {err_msg}")
            if state not in _IN_PROGRESS_STATES:
                raise PDFParseError(f"MinerU 返回未知任务状态: {state!r}")
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise MinerUPollTimeout(f"MinerU 解析超时（>{settings.timeout_sec}s，batch_id={batch_id}，最后状态={state}）")
            await asyncio.sleep(min(settings.poll_interval_sec, remaining))

        try:
            zip_resp = await http_client.get(zip_url)
        except httpx.HTTPError as exc:
            raise PDFParseError(f"MinerU 解析结果压缩包下载失败: {exc}") from exc
        if zip_resp.status_code < 200 or zip_resp.status_code >= 300:
            raise PDFParseError(f"MinerU 结果压缩包下载返回 HTTP {zip_resp.status_code}")
        return zip_resp.content, batch_id
    finally:
        if owns_client:
            await http_client.aclose()


def _build_batch_payload(
    filename: str, data_id: str, options: PDFParseOptions, settings: MinerUSettings,
) -> dict[str, Any]:
    """构造提交至 ``/file-urls/batch`` 的单文件解析参数载荷（公式、表格、OCR 与模型版本）。"""
    payload: dict[str, Any] = {
        "enable_formula": bool(options.mineru_enable_formula),
        "enable_table": bool(options.mineru_enable_table),
        "model_version": settings.model_version,
        "files": [
            {
                "name": filename,
                "is_ocr": bool(options.force_scanned),
                "data_id": data_id,
            }
        ],
    }
    if settings.language:
        payload["language"] = settings.language
    return payload


def _parse_json_response(response: httpx.Response, stage: str) -> dict[str, Any]:
    """校验 MinerU REST 响应 HTTP 状态码与业务 ``code == 0``，提取结构化 ``data`` 字典。"""
    if response.status_code < 200 or response.status_code >= 300:
        detail = response.text[:300].strip()
        raise PDFParseError(f"MinerU {stage} HTTP {response.status_code}: {detail}")
    try:
        body = response.json()
    except ValueError as exc:
        raise PDFParseError(f"MinerU {stage} 返回非合法 JSON") from exc
    if not isinstance(body, dict):
        raise PDFParseError(f"MinerU {stage} 响应结构异常")
    if body.get("code") != 0:
        msg = str(body.get("msg") or body.get("message") or "unknown error")
        raise PDFParseError(f"MinerU {stage} 接口失败 (code={body.get('code')}): {msg}")
    data = body.get("data")
    if not isinstance(data, dict):
        raise PDFParseError(f"MinerU {stage} 缺少 data 字段")
    return data


def _extract_upload_target(data: dict[str, Any]) -> tuple[str, str]:
    """从批量初始化响应中提取 ``batch_id`` 与首个预签名上传地址。"""
    batch_id = str(data.get("batch_id") or "").strip()
    file_urls = data.get("file_urls")
    if not batch_id or not isinstance(file_urls, list) or not file_urls or not isinstance(file_urls[0], str):
        raise PDFParseError("MinerU 批量上传接口未返回有效的 batch_id 或 file_urls")
    return batch_id, file_urls[0]


def _extract_poll_item(data: dict[str, Any], data_id: str) -> dict[str, Any]:
    """从批次轮询响应列表中匹配当前 ``data_id`` 对应的任务状态条目。"""
    results = data.get("extract_result")
    if not isinstance(results, list) or not results:
        raise PDFParseError("MinerU 批次查询结果缺少 extract_result")
    for item in results:
        if isinstance(item, dict) and item.get("data_id") == data_id:
            return item
    first = results[0]
    if not isinstance(first, dict):
        raise PDFParseError("MinerU 批次查询结果项格式异常")
    return first


def _read_mineru_zip(zip_bytes: bytes) -> tuple[list[dict[str, Any]] | None, str | None, dict[str, Any] | None, dict[str, bytes]]:
    """在解压总字节上限与防路径穿越保护下读取 ZIP 中的 ``content_list``、``full.md``、``layout.json`` 与图片字节表。"""
    try:
        zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
    except zipfile.BadZipFile as exc:
        raise PDFParseError("MinerU 返回的结果压缩包损坏") from exc

    content_list_name: str | None = None
    full_md_name: str | None = None
    layout_name: str | None = None
    image_members: dict[str, str] = {}
    total_size = 0

    with zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            normalized = _normalize_zip_member(info.filename)
            if normalized is None:
                continue
            total_size += max(0, info.file_size)
            if total_size > _MAX_ZIP_EXPANDED_BYTES:
                raise MinerUResourceLimit("MinerU 结果压缩包解压体积超过安全上限")
            lower = normalized.lower()
            basename = PurePosixPath(normalized).name.lower()
            if (basename == "content_list.json" or basename.endswith("_content_list.json")) and not basename.endswith("_content_list_v2.json"):
                content_list_name = info.filename
            elif basename == "full.md" or (full_md_name is None and lower.endswith(".md")):
                full_md_name = info.filename
            elif basename == "layout.json":
                layout_name = info.filename
            elif lower.endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp", ".gif")):
                image_members[normalized] = info.filename

        content_list: list[dict[str, Any]] | None = None
        if content_list_name is not None:
            try:
                loaded = json.loads(zf.read(content_list_name).decode("utf-8"))
                if isinstance(loaded, list):
                    content_list = [item for item in loaded if isinstance(item, dict)]
            except (UnicodeDecodeError, ValueError) as exc:
                logger.warning("无法解析 MinerU content_list.json，将尝试回退 full.md: %s", exc)

        full_md: str | None = None
        if full_md_name is not None:
            try:
                full_md = zf.read(full_md_name).decode("utf-8")
            except UnicodeDecodeError as exc:
                raise PDFParseError("MinerU full.md 并非有效 UTF-8 编码") from exc

        layout: dict[str, Any] | None = None
        if layout_name is not None:
            try:
                loaded_layout = json.loads(zf.read(layout_name).decode("utf-8"))
                if isinstance(loaded_layout, dict):
                    layout = loaded_layout
            except (UnicodeDecodeError, ValueError):
                layout = None

        images = {norm_path: zf.read(raw_name) for norm_path, raw_name in image_members.items()}
    return content_list, full_md, layout, images


def _normalize_zip_member(name: str) -> str | None:
    """规范化 ZIP 成员 POSIX 路径并拒绝目录条目、绝对路径及 ``..`` 目录穿越。"""
    cleaned = name.replace("\\", "/").lstrip("./")
    if not cleaned or cleaned.endswith("/") or cleaned.startswith("/"):
        return None
    parts = PurePosixPath(cleaned).parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        return None
    return "/".join(parts)


def _assemble_from_content_list(
    content_list: list[dict[str, Any]],
    zip_images: dict[str, bytes],
    file_hash: str,
    options: PDFParseOptions,
) -> tuple[str, str, tuple[SourceBlock, ...], list[tuple[int, ExtractedImage]], dict[str, ExtractedImage], int]:
    """遍历 ``content_list.json`` 按学术章节规则过滤装饰元素/参考文献/附录，装配正文、坐标与图块。"""
    entries: list[str] = []
    source_blocks: list[SourceBlock] = []
    image_refs: list[tuple[int, ExtractedImage]] = []
    unique_images: dict[str, ExtractedImage] = {}
    offset = 0
    block_seq = 0
    max_page = 0
    title = ""
    has_title = False
    excluded_section: str | None = None
    appendix_context: str | None = None
    saw_ref_entry = False

    def append_block(text: str, page: int, bbox: BBox | None, *, source_id: str | None = None) -> None:
        nonlocal offset, block_seq
        cleaned = _clean_mineru_text(text)
        if not cleaned:
            return
        if entries:
            offset += 2
        block_seq += 1
        if page > 0:
            locator = SourceLocator(
                type="pdf", page=page, bbox=bbox, mapping="exact", source_hash=file_hash,
                source_id=source_id or f"mineru:{page}:{block_seq}",
            )
            source_blocks.append(SourceBlock(start=offset, end=offset + len(cleaned), locator=locator))
        entries.append(cleaned)
        offset += len(cleaned)

    def append_image_block(image: ExtractedImage) -> None:
        nonlocal offset, block_seq
        alt = _safe_alt_text(image.caption_hint, image.ref_path)
        prefix = f"![{alt}]("
        text = f"{prefix}{image.ref_path})"
        if entries:
            offset += 2
        block_seq += 1
        name = image.ref_path.rsplit("/", 1)[-1]
        start = offset
        if image.page > 0:
            locator = SourceLocator(
                type="pdf", page=image.page, bbox=image.bbox, mapping="exact", source_hash=file_hash,
                source_id=f"mineru:{image.page}:{name}",
            )
            source_blocks.append(SourceBlock(start=start, end=start + len(text), locator=locator))
        entries.append(text)
        offset += len(text)
        image_refs.append((start + len(prefix), image))

    for item in content_list:
        block_type = str(item.get("type") or "text").strip().lower()
        raw_page_idx = item.get("page_idx")
        page = raw_page_idx + 1 if type(raw_page_idx) is int and raw_page_idx >= 0 else 0
        max_page = max(max_page, page)
        bbox = _normalize_mineru_bbox(item.get("bbox"))

        if options.strip_repeating_edges and block_type in _DECORATIVE_BLOCK_TYPES:
            continue

        # 参考文献独立条目块
        if block_type == "ref_text":
            appendix_context = "references"
            saw_ref_entry = True
            if options.exclude_references:
                continue
            append_block(str(item.get("text") or ""), page, bbox)
            continue

        # 标题块处理及参考文献/附录过滤状态机
        is_heading = block_type == "title" or (block_type == "text" and item.get("text_level") is not None)
        if is_heading:
            heading_text = " ".join(_clean_mineru_text(str(item.get("text") or "")).splitlines()).strip()
            if not heading_text:
                continue
            level, section, is_appendix = _resolve_heading_level(
                heading_text,
                item.get("text_level"),
                options,
                has_title=has_title,
                appendix_context=appendix_context,
            )
            if section in _REFERENCES:
                appendix_context = "references"
                excluded_section = "references" if options.exclude_references else None
            elif is_appendix:
                appendix_context = "appendix"
                excluded_section = "appendix" if options.exclude_appendix else None
            elif appendix_context == "references":
                # 参考文献后的新章节按补充/附录语义处理
                if options.exclude_appendix:
                    appendix_context = "appendix"
                    excluded_section = "appendix"
                else:
                    appendix_context = "appendix"
                    excluded_section = None
            if excluded_section is not None:
                continue
            if level == 1 and not has_title:
                title = heading_text
                has_title = True
            append_block(f"{'#' * level} {heading_text}", page, bbox)
            continue

        # 若参考文献区段之后出现非 ref_text 的补充内容（如论文末尾的 Attention Visualizations 图页）
        if excluded_section == "references" and saw_ref_entry:
            if options.exclude_appendix:
                excluded_section = "appendix"
            else:
                appendix_context = "appendix"
                excluded_section = None

        if excluded_section is not None:
            continue

        if block_type in ("image", "chart"):
            caption = _join_text_items(item.get("chart_caption" if block_type == "chart" else "image_caption"))
            footnote = _join_text_items(item.get("chart_footnote" if block_type == "chart" else "image_footnote"))
            raw_img_path = str(item.get("img_path") or "").strip()
            found = _lookup_zip_image(raw_img_path, zip_images) if raw_img_path else None
            if found is not None:
                img_name, img_bytes = found
                image = _normalize_image_asset(
                    img_name,
                    img_bytes,
                    page,
                    bbox,
                    "mineru_chart" if block_type == "chart" else "mineru_figure",
                    caption,
                    unique_images,
                )
                append_image_block(image)
            elif raw_img_path[:11].lower() == "data:image/":
                append_block(f"![{_safe_alt_text(caption, 'image')}]({raw_img_path})", page, bbox)
            if caption:
                append_block(caption, page, bbox)
            if footnote:
                append_block(footnote, page, bbox)
            extra_content = _clean_mineru_text(str(item.get("content") or ""))
            if extra_content:
                append_block(extra_content, page, bbox)
            continue

        if block_type == "table":
            caption = _join_text_items(item.get("table_caption"))
            footnote = _join_text_items(item.get("table_footnote"))
            table_body = _clean_mineru_text(str(item.get("table_body") or ""))
            if caption:
                append_block(caption, page, bbox)
            if table_body:
                append_block(table_body, page, bbox)
            else:
                raw_img_path = str(item.get("img_path") or "").strip()
                found = _lookup_zip_image(raw_img_path, zip_images) if raw_img_path else None
                if found is not None:
                    img_name, img_bytes = found
                    image = _normalize_image_asset(
                        img_name, img_bytes, page, bbox, "mineru_table", caption, unique_images,
                    )
                    append_image_block(image)
                elif raw_img_path[:11].lower() == "data:image/":
                    append_block(f"![{_safe_alt_text(caption, 'image')}]({raw_img_path})", page, bbox)
            if footnote:
                append_block(footnote, page, bbox)
            continue

        if block_type in ("equation", "interline_equation"):
            eq_text = _clean_mineru_text(str(item.get("text") or item.get("equation") or item.get("latex") or ""))
            if eq_text:
                if not (eq_text.startswith("$$") and eq_text.endswith("$$")):
                    eq_text = f"$$\n{eq_text.strip('$').strip()}\n$$"
                append_block(eq_text, page, bbox)
            continue

        if block_type == "list":
            list_items = item.get("list_items")
            if isinstance(list_items, list):
                lines = [_clean_mineru_text(str(entry)) for entry in list_items if _clean_mineru_text(str(entry))]
                if lines:
                    append_block("\n".join(lines), page, bbox)
            else:
                append_block(str(item.get("text") or ""), page, bbox)
            continue

        if block_type == "code":
            caption = _join_text_items(item.get("code_caption"))
            code_body = _clean_mineru_text(str(item.get("code_body") or item.get("text") or ""))
            lang = re.sub(r"[^a-zA-Z0-9_+-]+", "", str(item.get("guess_lang") or "").strip())
            if caption:
                append_block(caption, page, bbox)
            if code_body:
                append_block(f"```{lang}\n{code_body}\n```", page, bbox)
            continue

        # 其余标准文本及未知块兜底保留
        text = str(item.get("text") or "")
        if text:
            append_block(text, page, bbox)

    return "\n\n".join(entries), title, tuple(source_blocks), image_refs, unique_images, max_page


def _assemble_from_full_markdown(
    full_md: str, file_hash: str, *, single_page: bool,
) -> tuple[str, str, tuple[SourceBlock, ...]]:
    """缺少 ``content_list`` 时基于 ``full.md`` 保留图文与代码结构（单页文档按段生成页级定位块）。"""
    # 保留缩进代码、行尾硬换行和围栏内的空行，防止示例图片被误认为真实附件。
    text = _CONTROL_ARTIFACTS.sub("", full_md.replace("\r\n", "\n").replace("\r", "\n")).strip("\n")
    heading = re.search(r"^# (.+)$", text, re.M)
    title = heading[1].strip() if heading else ""
    blocks = []
    if single_page:
        for idx, paragraph in enumerate(re.finditer(r"[^\n]+(?:\n[^\n]+)*", text), 1):
            if not paragraph[0].strip():
                continue
            blocks.append(SourceBlock(
                start=paragraph.start(), end=paragraph.end(),
                locator=SourceLocator(type="pdf", page=1, mapping="exact", source_hash=file_hash,
                                      source_id=f"mineru:md:{idx}"),
            ))
    return text, title, tuple(blocks)


def _zip_references(
    text: str, blocks: tuple[SourceBlock, ...], generated: list[tuple[int, ExtractedImage]],
    unique: dict[str, ExtractedImage], zip_images: dict[str, bytes],
) -> list[tuple[int, int, ExtractedImage]]:
    """综合结构化图块与正文/表格内的 Markdown/HTML 图片引用，在 ZIP 资产表中定位并去重映射。"""
    refs = [(at, at + len(img.ref_path), img) for at, img in generated]
    if not zip_images:
        return refs
    visible = without_code_literals(text)
    targets = []
    for image, start, end in scan_markdown_image_targets(visible):
        raw = text[start:end]
        target = split_markdown_image_target(raw, zip_images) or split_markdown_image_target(raw)
        if target:
            path, lo, hi = target
            targets.append((start + lo, start + hi, path, text[image + 2:start - 2].strip()))
    for match in HTML_IMAGE_SRC.finditer(visible):
        targets.append((*match.span("src"), match["src"].strip(), ""))

    # 结构化图块按文档顺序生成并优先保留。其余引用只接受第一个成功解析的非重叠区间。
    reserved = [(start, end) for start, end, _ in refs]
    block_idx = reserved_idx = last_end = 0
    for start, end, path, caption in sorted(targets):
        while reserved_idx < len(reserved) and reserved[reserved_idx][1] <= start:
            reserved_idx += 1
        if start < last_end or (reserved_idx < len(reserved) and reserved[reserved_idx][0] < end):
            continue
        found = _lookup_zip_image(path, zip_images)
        if not found:
            continue
        while block_idx < len(blocks) and blocks[block_idx].end <= start:
            block_idx += 1
        block = blocks[block_idx] if block_idx < len(blocks) else None
        loc = block.locator if block and block.start <= start else None
        image = _normalize_image_asset(*found, loc.page if loc else 0, loc.bbox if loc else None,
                                       "mineru_figure", caption, unique)
        refs.append((start, end, image))
        last_end = end
    refs.sort(key=lambda ref: ref[0])
    return refs


def _resolve_heading_level(
    heading_text: str,
    raw_level: object,
    options: PDFParseOptions,
    *,
    has_title: bool,
    appendix_context: str | None,
) -> tuple[int, str, bool]:
    """结合 MinerU 级别、编号标题模式与附录上下文计算规范 Markdown 标题级别（H1~H6）。"""
    try:
        parsed_level = int(raw_level) if raw_level is not None else 2
    except (TypeError, ValueError):
        parsed_level = 2
    parsed_level = max(1, min(6, parsed_level))

    match = _section_match(heading_text, strong=True)
    section = _section_key(match) if match is not None else ""
    lettered = _LETTERED_HEADING.match(heading_text) if appendix_context else None
    is_appendix = section in _APPENDICES or lettered is not None

    if parsed_level == 1 and not has_title and section not in _REFERENCES and not is_appendix:
        return 1, section, False

    if options.detect_headings:
        numbered = (
            lettered
            or (match if match is not None and match["number"] else None)
            or _NUMBERED_HEADING.match(heading_text)
            or _ROMAN_HEADING.match(heading_text)
            or _DOTTED_HEADING.match(heading_text)
        )
        if numbered is not None:
            number = (numbered["number"] or "").strip()
            level = min(6, 2 + number.count("."))
            return level, section, is_appendix

    return max(2, parsed_level), section, is_appendix


def _normalize_image_asset(
    raw_name: str,
    raw_bytes: bytes,
    page: int,
    bbox: BBox | None,
    image_source_type: str,
    caption_hint: str,
    used_refs: dict[str, ExtractedImage],
) -> ExtractedImage:
    """将 MinerU 导出的任意格式图片规范化为符合 ``storage.py`` 契约的 ``.jpg``/``.png`` 资产并按内容去重。"""
    basename = PurePosixPath(raw_name).name
    suffix = PurePosixPath(basename).suffix.lower()
    if suffix == ".png":
        ext, mime_type, final_bytes = ".png", "image/png", raw_bytes
    elif suffix in (".jpg", ".jpeg"):
        ext, mime_type, final_bytes = ".jpg", "image/jpeg", raw_bytes
    else:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb = img.convert("RGB")
            with io.BytesIO() as buf:
                rgb.save(buf, format="JPEG", quality=90, optimize=True)
                final_bytes = buf.getvalue()
        ext, mime_type = ".jpg", "image/jpeg"

    digest = sha256(final_bytes).hexdigest()
    candidate_name = f"{PurePosixPath(basename).stem}{ext}"
    if _SAFE_IMAGE_NAME.fullmatch(candidate_name):
        ref_path = f"images/{candidate_name}"
    else:
        # 同一 ZIP 资源即使出现在多页也只保存一份，每次出现的定位单独保留。
        ref_path = f"images/mineru_{digest[:16]}{ext}"

    existing = used_refs.get(ref_path)
    if existing is not None:
        if existing.sha256 == digest:
            return ExtractedImage(
                ref_path=ref_path,
                image_bytes=existing.image_bytes,
                mime_type=existing.mime_type,
                sha256=existing.sha256,
                page=page,
                bbox=bbox,
                image_source_type=image_source_type,
                caption_hint=caption_hint,
            )
        ref_path = f"images/mineru_{digest[:16]}{ext}"

    extracted = ExtractedImage(
        ref_path=ref_path,
        image_bytes=final_bytes,
        mime_type=mime_type,
        sha256=digest,
        page=page,
        bbox=bbox,
        image_source_type=image_source_type,
        caption_hint=caption_hint,
    )
    used_refs[ref_path] = extracted
    return extracted


def _lookup_zip_image(raw_path: str, zip_images: dict[str, bytes]) -> tuple[str, bytes] | None:
    """按规范相对路径、URL 解码路径与文件名回退在 ZIP 图片字典中查找目标字节。"""
    if "://" in raw_path or raw_path[:5].lower() == "data:":
        return None
    normalized = _normalize_zip_member(raw_path)
    if normalized is None:
        return None
    if normalized in zip_images:
        return normalized, zip_images[normalized]
    normalized = unquote(normalized)
    if normalized in zip_images:
        return normalized, zip_images[normalized]
    basename = PurePosixPath(normalized).name
    for key, content in zip_images.items():
        if PurePosixPath(key).name == basename:
            return key, content
    return None


def _normalize_mineru_bbox(raw: object) -> BBox | None:
    """将 MinerU 原始 ``0~1000``（或已是归一化）四元组坐标归一化为合法 ``[0, 1]`` 边界框。"""
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        x0, y0, x1, y1 = (float(v) for v in raw)
    except (TypeError, ValueError):
        return None
    if max(abs(x0), abs(y0), abs(x1), abs(y1)) > 1.0:
        x0, y0, x1, y1 = x0 / 1000.0, y0 / 1000.0, x1 / 1000.0, y1 / 1000.0
    x0 = round(min(1.0, max(0.0, x0)), 4)
    y0 = round(min(1.0, max(0.0, y0)), 4)
    x1 = round(min(1.0, max(0.0, x1)), 4)
    y1 = round(min(1.0, max(0.0, y1)), 4)
    if not (0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0):
        return None
    return (x0, y0, x1, y1)


def _clean_mineru_text(text: str) -> str:
    """统一换行符并剔除不可见控制字符与孤立代理项。"""
    cleaned = text.replace("\r\n", "\n").replace("\r", "\n")
    return _CONTROL_ARTIFACTS.sub("", cleaned).strip()


def _safe_alt_text(caption_hint: str, ref_path: str) -> str:
    """清理图注文本中的换行与方括号，生成安全的 Markdown 图片替代描述（最长 160 字符）。"""
    cleaned = " ".join(caption_hint.split()).replace("[", "(").replace("]", ")")
    if cleaned:
        return cleaned[:160]
    return ref_path.rsplit("/", 1)[-1]


def _join_text_items(value: object) -> str:
    """将字符串或字符串列表形式的图注/表注/脚注合并为换行分隔文本。"""
    if isinstance(value, str):
        return _clean_mineru_text(value)
    if isinstance(value, Sequence):
        parts = [_clean_mineru_text(str(item)) for item in value if item is not None and _clean_mineru_text(str(item))]
        return "\n".join(parts)
    return ""


_SAFE_IMAGE_NAME = re.compile(r"^[a-zA-Z0-9_]+\.(?:jpg|png)\Z")

_CONTROL_ARTIFACTS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f\u200b-\u200f\ud800-\udfff\ufeff\ufffe\uffff]")

_IN_PROGRESS_STATES = frozenset({"waiting-file", "pending", "running", "converting"})

_DECORATIVE_BLOCK_TYPES = frozenset({"header", "footer", "page_number", "aside_text", "page_footnote", "discarded"})

_MAX_ZIP_EXPANDED_BYTES = 256 * 1024 * 1024
