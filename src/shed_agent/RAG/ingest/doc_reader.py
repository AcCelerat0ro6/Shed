"""文献阅读器（DocReader）进程内异步契约与学术 PDF 阅读器实现。

用法示例::

    reader: DocReader = PDFDocReader()
    result = await reader.read(ReadRequest(file_path="paper.pdf"))

默认沿用项目的 MinerU 云端解析配置处理学术论文双栏排版、公式与表格；
如需在离线环境切换至本地解析引擎，只需显式传入 ``parser_engine="pymupdf"``。
"""

from __future__ import annotations

from collections.abc import Mapping
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import BinaryIO, Protocol, runtime_checkable

from ..retrieval.knowledge_image_reader import download_file
from . import pdf_parser
from .mineru_parser import resolve_parser_backend
from .models import PDFInputError, PDFParseOptions, PreparedPDFDocument, SourceBlock
from .storage import PDFInput, pdf_size_limit


@runtime_checkable
class DocReader(Protocol):
    """文献原件异步读取与转换协议。

    取消与超时控制由当前 ``asyncio`` 任务上下文透传，解析或读取异常直接抛出。
    """

    async def read(self, req: ReadRequest) -> ReadResult: ...


@dataclass(frozen=True, slots=True, kw_only=True)
class ReadRequest:
    """单次文献读取请求参数。

    原件来源在 ``file_content``、``file_path``、``url`` 三者中必须且只能提供一个；
    ``file_name`` 仅用于推断文件类型与展示标题，不会被直接当作本地磁盘路径打开。
    """

    file_content: bytes | BinaryIO | None = field(default=None, repr=False)
    file_name: str = ""
    file_type: str = ""
    url: str = field(default="", repr=False)
    title: str = ""
    parser_engine: str = ""
    request_id: str = ""
    parser_engine_overrides: Mapping[str, str] = field(default_factory=dict, repr=False)
    file_path: str | Path | None = None
    file_hash: str | None = None


@dataclass(frozen=True, slots=True, kw_only=True)
class ReadResult:
    """文献转换阶段统一输出结果。

    ``source_blocks`` 与最终 ``markdown_content`` 的 Unicode 码点严格对齐；
    PDF 路径还会附带 ``prepared_document``，保留原生源码索引、图注提示与结构化元数据。
    """

    markdown_content: str = ""
    image_refs: tuple[ImageRef, ...] = ()
    image_dir_path: str = ""
    metadata: dict[str, str] = field(default_factory=dict)
    error: str = ""
    is_audio: bool = False
    audio_data: bytes = field(default=b"", repr=False)
    source_blocks: tuple[SourceBlock, ...] = ()
    prepared_document: PreparedPDFDocument | None = field(default=None, repr=False)


@dataclass(frozen=True, slots=True, kw_only=True)
class ImageRef:
    """文献正文中的图片引用描述与可直接访问的存储定位。

    由 PDF 解析器提前落盘至本地托管目录的图表仅通过 ``storage_key`` 传递，无需重复携带二进制字节。
    """

    filename: str
    original_ref: str
    mime_type: str
    storage_key: str = ""
    image_data: bytes = field(default=b"", repr=False)
    is_original: bool = False


@dataclass(frozen=True, slots=True, kw_only=True)
class PDFDocReader:
    """学术 PDF 文献异步阅读器实现。

    支持读取二进制字节/流、本地路径或 HTTP(S) 直链；未在请求中显式指定 ``parser_engine`` 时，
    沿用 ``parse_pdf_async`` 的后端路由优先级（默认 MinerU 云端主力引擎）。
    """

    options: PDFParseOptions = field(default_factory=PDFParseOptions)
    storage_root: str | Path | None = None
    executor: ProcessPoolExecutor | None = None

    async def read(self, req: ReadRequest) -> ReadResult:
        """读取并解析 PDF 文献，返回标准化 ``ReadResult``。

        解析失败时直接向上传播具体异常（保留 ``PDFParseError`` 子类型及调用方取消信号）。
        """
        options = _request_options(req, self.options)
        source = await _pdf_source(req)
        if resolve_parser_backend(options) == "mineru":
            options = replace(options, doc_reader_mode=True)
        doc = await pdf_parser.parse_pdf_async(
            source,
            options,
            executor=self.executor,
            file_hash=req.file_hash,
            storage_root=self.storage_root,
        )
        if not doc.markdown.strip():
            raise PDFInputError("PDF parser returned empty Markdown")

        # PyMuPDF 的 pages 字段为逐页诊断明细，统一转换为总页数字符串以对齐下游元数据契约。
        metadata = {k: str(v) for k, v in doc.metadata.items() if k != "pages"}
        if "page_count" in metadata:
            metadata["pages"] = metadata["page_count"]
        metadata["file_hash"] = doc.file_hash
        if req.title and not metadata.get("title"):
            metadata["title"] = req.title
        if req.request_id:
            metadata["request_id"] = req.request_id
        refs = tuple(
            ImageRef(
                filename=Path(image.original_ref).name,
                original_ref=image.original_ref,
                mime_type=image.mime_type,
                storage_key=image.serving_url,
            )
            for image in doc.images
        )
        return ReadResult(
            markdown_content=doc.markdown,
            image_refs=refs,
            metadata=metadata,
            source_blocks=doc.locator_blocks,
            prepared_document=doc,
        )


# 允许通过单次请求动态覆盖的 MinerU 参数白名单；服务地址与配置文件仅由宿主 PDFParseOptions 控制。
_MINERU_OVERRIDES = {
    "mineru_api_key": "mineru_api_token",
    "mineru_cloud_model": "mineru_model_version",
    "mineru_cloud_language": "mineru_language",
    "mineru_cloud_enable_formula": "mineru_enable_formula",
    "mineru_cloud_enable_table": "mineru_enable_table",
    "mineru_cloud_enable_ocr": "force_scanned",
}


def _request_options(req: ReadRequest, defaults: PDFParseOptions) -> PDFParseOptions:
    """结合请求级引擎选择与参数白名单生成本次调用的 ``PDFParseOptions``。"""
    engine = req.parser_engine.strip().lower()
    if engine == "mineru_cloud":
        engine = "mineru"
    if engine in ("mineru", "pymupdf"):
        defaults = replace(defaults, parser=engine)
    elif engine not in ("", "builtin"):
        raise ValueError(f"unsupported PDF parser engine: {engine}")
    changes: dict[str, str | bool] = {}
    for key, value in req.parser_engine_overrides.items():
        option = _MINERU_OVERRIDES.get(key)
        if option is None:
            raise ValueError(f"unsupported PDF parser override: {key}")
        value = value.strip()
        if not value:
            continue
        if isinstance(getattr(defaults, option), bool):
            if value.lower() not in ("true", "false", "1", "0", "yes", "no"):
                raise ValueError(f"{key} must be a boolean")
            changes[option] = value.lower() in ("true", "1", "yes")
        else:
            changes[option] = value
    # 防止 MinerU 的 OCR 强制开关错误影响本地 PyMuPDF，导致原生文本页全部被当作扫描件渲染。
    if not changes or resolve_parser_backend(defaults) == "pymupdf":
        return defaults
    return replace(defaults, parser="mineru", **changes)


async def _pdf_source(req: ReadRequest) -> PDFInput:
    """校验请求来源唯一性与显式文件类型，并在指定直链时按体积上限拉取远端字节。"""
    url = req.url
    if sum((req.file_content is not None, req.file_path is not None, bool(url))) != 1:
        raise ValueError("provide exactly one of file_content, file_path or url")
    # 本地路径可能是无后缀存储键或论文编号，仅校验显式声明类型，实际字节魔数由 read_pdf_input 核验。
    file_type = (req.file_type.strip() or Path(req.file_name).suffix).lower().removeprefix(".")
    if file_type not in ("", "pdf", "application/pdf"):
        raise ValueError(f"unsupported PDF file type: {file_type}")
    if url:
        return await download_file(url, limit=pdf_size_limit())
    if req.file_path is not None:
        if not req.file_path:
            raise ValueError("file_path must not be empty")
        return req.file_path
    content = req.file_content
    if content is None or (not isinstance(content, bytes) and not callable(getattr(content, "read", None))):
        raise TypeError("file_content must be bytes or a binary stream")
    if isinstance(content, bytes) and not content:
        raise PDFInputError("file_content must not be empty")
    return content
