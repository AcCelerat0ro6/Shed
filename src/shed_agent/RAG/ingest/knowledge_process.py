"""文献入库文档转换（Convert）编排服务模块。

面向学术文献深度调研助手的入库前处理流水线，本模块负责执行单次文献转换任务
（将本地原件、托管存储文件或远端文件直链解析为尚未分块的 ``ReadResult``），
并在分块前衔接内联与附件图片落盘（``resolve_images``）。

核心契约与容错语义：
1. 转换成功仅表示原件已完成解析与清洗，并不代表后续分块与向量入库已完成；
2. 永久性拒绝（格式不支持、非法 URL、配置不合法）或原件已被替换/任务已取消时返回 ``None``；
3. 文件读取或解析服务瞬时故障抛出 ``DocReaderError``，队列可在同一 ``attempt`` 内重试，
   仅在最后一次重试耗尽（``is_last_retry=True``）时将失败状态有条件写回 ``Knowledge`` 记录。
"""

from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Mapping
from dataclasses import replace
from datetime import datetime, timezone
from enum import StrEnum
from pathlib import Path

import httpx

from ..retrieval.knowledge_image_reader import download_file, parse_download_url
from ..retrieval.retrieval_trace import LogTracer, RetrieveSpan, RetrieveTracer
from ..settings import PDFParserSettings
from .doc_reader import DocReader, PDFDocReader, ReadRequest, ReadResult, _request_options
from .document_source import (
    DocumentFileError,
    DocumentFileService,
    DocumentRejected,
    ImageStore,
    LocalFileService,
    MarkdownDocReader,
    attach_structure_blocks,
    clean_invalid_utf8,
    sanitize_read_result,
)
from .image_resolver import ImageResolver, ResolvedDocument
from .knowledge import DocumentProcessPayload, Knowledge, KnowledgeRepository, ParseStatus, _normalize_file_path
from .knowledge_process_config import (
    IMPORT_FILE_TYPES,
    MARKDOWN_TYPES,
    EffectiveProcessConfig,
    FileType,
    KnowledgeBase,
    KnowledgeProcessOverrides,
    normalize_file_type,
    resolve_process_config,
)
from .mineru_parser import MinerUConfigurationError, MinerUPollTimeout, MinerUResourceLimit
from .models import EmptyPDFError, EncryptedPDFError, PDFInputError, PDFParseOptions
from .storage import pdf_size_limit

logger = logging.getLogger(__name__)

# 单次 DocReader 转换调用的默认硬超时上限（30 分钟）。
DOCREADER_CALL_TIMEOUT = 30 * 60
# 区分省略阅读器与显式禁用（None），模块导入时不读取配置。
_DEFAULT_READER = PDFDocReader()
# 终态或终止中的解析状态集合：处于这些状态时旧任务不得覆盖写回。
_STOPPED = {ParseStatus.DELETING, ParseStatus.CANCELLED, ParseStatus.COMPLETED, ParseStatus.FINALIZING}


class DocReaderErrorCode(StrEnum):
    """文档解析服务调用失败的标准错误码分类。"""

    TIMEOUT = "DOCREADER_TIMEOUT"
    UNAVAILABLE = "DOCREADER_UNAVAILABLE"
    PARSE_FAILED = "DOCREADER_PARSE_FAILED"


class DocReaderError(RuntimeError):
    """可反馈给异步任务执行器的文档转换异常。

    ``retryable`` 表示错误本身是否属于瞬时可重试故障；
    ``will_retry`` 表示当前任务是否尚余重试预算（为 ``True`` 时不落库写入最终失败态）。
    """

    def __init__(self, code: DocReaderErrorCode, message: str, *, retryable: bool, is_last_retry: bool) -> None:
        super().__init__(message)
        self.code = code
        self.retryable = retryable
        self.will_retry = retryable and not is_last_retry


class KnowledgeService:
    """文献入库文档转换编排服务。

    仅依赖转换阶段所需的最小仓储、文件服务与阅读器接口；未注入持久化 ``repo`` 时，
    直接在内存中同步更新传入的 ``Knowledge`` 对象状态，便于本地调试与轻量单机入库。
    """

    def __init__(
        self, *, repo: KnowledgeRepository | None = None, document_reader: DocReader | None = _DEFAULT_READER,
        file_service: DocumentFileService | None = None, storage_root: str | Path | None = None,
        parser_engine_overrides: Mapping[str, str] | None = None, docreader_call_timeout: float = DOCREADER_CALL_TIMEOUT,
        pdf_parser: PDFParserSettings | None = None, default_pdf_engine: str | None = None,
        tracer: RetrieveTracer | None = None,
    ) -> None:
        self.repo = repo
        if isinstance(file_service, LocalFileService):
            storage_root = file_service.root
        if document_reader is _DEFAULT_READER:
            settings = pdf_parser or PDFParserSettings.from_env()
            document_reader = PDFDocReader(options=PDFParseOptions.from_settings(settings))
        if isinstance(document_reader, PDFDocReader):
            default_pdf_engine = default_pdf_engine or document_reader.options.parser
            if storage_root is not None:
                document_reader = replace(document_reader, storage_root=storage_root)
            else:
                storage_root = document_reader.storage_root
        self.document_reader = document_reader
        self.file_service = file_service or LocalFileService(storage_root)
        self.image_store = (self.file_service if isinstance(self.file_service, ImageStore)
                            else LocalFileService(storage_root))
        self._parser_defaults = dict(parser_engine_overrides or {})
        self._default_pdf_engine = default_pdf_engine
        self.docreader_call_timeout = docreader_call_timeout if docreader_call_timeout > 0 else DOCREADER_CALL_TIMEOUT
        self.tracer = tracer or LogTracer()

    async def convert(
        self, payload: DocumentProcessPayload, kb: KnowledgeBase, knowledge: Knowledge,
        eff: EffectiveProcessConfig | None = None, is_last_retry: bool = True,
    ) -> ReadResult | None:
        """执行单次文献原件转换，产出清洗后且附带结构定位块的 ``ReadResult``。

        单机直接调用默认无剩余重试预算（``is_last_retry=True``）；
        异步队列消费方可在非末次重试时传入 ``is_last_retry=False`` 以延迟写入失败终态。

        Args:
            payload: 本次文献处理任务快照。
            kb: 目标文献知识库配置。
            knowledge: 待处理的文献记录（失败时在确认仍为当前原件后写回错误状态）。
            eff: 可选的预计算生效配置；未传入时自动结合 ``kb`` 与文档覆盖项合并。
            is_last_retry: 当前是否为队列最后一次重试机会。

        Returns:
            转换成功返回 ``ReadResult``；永久拒绝、原件被替换或任务已取消时返回 ``None``。

        Raises:
            ValueError: 任务快照与传入的 ``kb`` / ``knowledge`` 标识不一致。
            DocReaderError: 可重试的文件读取或解析引擎瞬时故障。
        """
        if (kb.id != knowledge.knowledge_base_id or (payload.knowledge_id and payload.knowledge_id != knowledge.id)
                or (payload.knowledge_base_id and payload.knowledge_base_id != kb.id)):
            raise ValueError("document task does not match knowledge or knowledge base")
        path = _normalize_file_path(knowledge.file_path)
        if path and _normalize_file_path(payload.file_path) != path:
            return None
        snapshot = replace(knowledge)
        if not await self._is_current(knowledge, snapshot):
            return None
        options = _process_overrides(snapshot)
        eff = eff or resolve_process_config(kb, options)
        overrides = merge_parser_engine_overrides(
            self._parser_defaults, options.parser_engine_overrides if options else None,
        )
        span = self._begin_stage(payload, knowledge)
        try:
            try:
                result = await self._read_document(payload, snapshot, eff, overrides, is_last_retry)
            except DocReaderError as error:
                if not await self._fail_knowledge(knowledge, snapshot, error):
                    self._end_stage(span, {"status": "cancelled"})
                    return None
                self._end_stage(span, {
                    "status": "failed", "error_code": error.code, "error_message": str(error),
                    "retryable": error.retryable, "will_retry": error.will_retry,
                }, error)
                if error.retryable:
                    raise
                return None
            if not await self._is_current(knowledge, snapshot):
                self._end_stage(span, {"status": "cancelled"})
                return None
        except asyncio.CancelledError:
            self._end_stage(span, {"status": "cancelled"})
            raise
        except DocReaderError:
            raise
        except Exception:
            # 仓储读写故障不能被误判为文档永久拒绝而确认消费，保留原异常供上层重试。
            self._end_stage(span, {"status": "failed"}, RuntimeError("knowledge state unavailable"))
            raise

        output: dict[str, object] = {
            "text_length": len(result.markdown_content.encode("utf-8")),
            "images_found": len(result.image_refs), "is_audio": False,
        }
        if pages := result.metadata.get("pages"):
            output["pages"] = pages
        self._end_stage(span, output)
        return result

    async def resolve_images(self, result: ReadResult) -> ResolvedDocument:
        """在 ``convert()`` 之后、分块之前解析并落盘文档内联与引用图片。

        只读原件读取服务与可写本地图片存储服务解耦，统一委托 ``ImageResolver`` 处理。
        """
        return await ImageResolver().resolve_document(result, self.image_store)

    def preflight_reparse_engine(self, knowledge: Knowledge, eff: EffectiveProcessConfig) -> None:
        """在清理旧索引重新解析文献之前执行本地路由与参数白名单预检。

        本方法纯本地校验，不读取原件磁盘内容，也不访问远端解析服务。
        """
        payload = DocumentProcessPayload.from_knowledge(knowledge, eff)
        if not (payload.file_path or payload.url or payload.file_url):
            return
        _, file_type = _source(payload, knowledge)
        opts = _process_overrides(knowledge)
        overrides = merge_parser_engine_overrides(self._parser_defaults, opts.parser_engine_overrides if opts else None)
        self._select_reader(file_type, eff, overrides)

    def resolve_doc_reader(self, engine: str, file_type: str) -> DocReader | None:
        """根据解析引擎标识与归一化文件类型路由对应的文档阅读器实例。"""
        file_type = normalize_file_type(file_type)
        if engine == "pymupdf" and file_type == FileType.PDF and isinstance(self.document_reader, PDFDocReader):
            return self.document_reader
        if engine not in ("", "builtin", "mineru", "mineru_cloud"):
            return None
        if file_type in MARKDOWN_TYPES:
            return MarkdownDocReader()
        if file_type == FileType.PDF:
            return self.document_reader
        return None

    async def call_doc_reader_with_timeout(self, reader: DocReader, req: ReadRequest) -> ReadResult:
        """在硬超时保护下调用 ``reader.read(req)`` 并拦截空返回结果。"""
        timeout = asyncio.timeout(self.docreader_call_timeout)
        try:
            async with timeout:
                result = await reader.read(req)
        except TimeoutError as exc:
            if timeout.expired():
                raise TimeoutError(f"docreader call timeout after {self.docreader_call_timeout:g}s") from exc
            raise
        if result is None:
            raise RuntimeError("document parser returned no result")
        return result

    async def _read_document(
        self, payload: DocumentProcessPayload, snapshot: Knowledge, eff: EffectiveProcessConfig,
        overrides: dict[str, str], is_last_retry: bool,
    ) -> ReadResult:
        """串联原件加载、阅读器解析、异常分类脱敏以及正文清洗/源码块附加。"""
        def failure(
            message: str, *, code: DocReaderErrorCode = DocReaderErrorCode.PARSE_FAILED, retryable: bool = False,
        ) -> DocReaderError:
            return DocReaderError(
                code, _safe_message(message, overrides), retryable=retryable, is_last_retry=is_last_retry,
            )

        try:
            name, file_type = _source(payload, snapshot)
            engine, reader = self._select_reader(file_type, eff, overrides)
            content = await self._content(payload)
        except _ReaderUnavailable as exc:
            raise failure(str(exc), code=DocReaderErrorCode.UNAVAILABLE) from None
        except DocumentRejected as exc:
            raise failure(str(exc)) from None
        except DocumentFileError as exc:
            raise failure(str(exc), retryable=True) from None

        req = ReadRequest(
            file_name=name, file_type=file_type, file_content=content, file_hash=snapshot.file_hash or None,
            title=snapshot.title, request_id=payload.request_id, parser_engine=engine,
            parser_engine_overrides=overrides if file_type == FileType.PDF else {},
        )
        try:
            result = await self.call_doc_reader_with_timeout(reader, req)
        except MinerUConfigurationError:
            raise failure("MinerU Cloud API key is missing or the configuration is invalid.") from None
        except (DocumentRejected, MinerUResourceLimit, PDFInputError, EmptyPDFError, EncryptedPDFError) as exc:
            raise failure(str(exc)) from None
        except Exception as exc:
            code, message = doc_reader_failure(exc)
            if file_type == FileType.PDF and engine in ("mineru", "mineru_cloud"):
                message = f"Document parsing failed in the {engine} engine: {str(exc) or message}"
            raise failure(message, code=code, retryable=True) from None

        try:
            result = await asyncio.to_thread(sanitize_read_result, result)
            if result.error:
                raise DocumentRejected(result.error)
            if result.is_audio or result.audio_data:
                raise DocumentRejected("unsupported document content")
            return await asyncio.to_thread(attach_structure_blocks, file_type, content, result, snapshot.file_hash)
        except DocumentRejected as exc:
            raise failure(str(exc)) from None
        except Exception as exc:
            raise failure(f"failed to process document output: {exc}", retryable=True) from None

    def _select_reader(
        self, file_type: str, eff: EffectiveProcessConfig, overrides: Mapping[str, str],
    ) -> tuple[str, DocReader]:
        """解析生效引擎名称、获取阅读器并预校验 PDF 解析参数白名单。"""
        engine = eff.chunking_config.resolve_parser_engine(file_type)
        if (file_type == FileType.PDF and self._default_pdf_engine
                and eff.chunking_config.resolve_parser_engine_rule(file_type) is None):
            engine = self._default_pdf_engine
        reader = self.resolve_doc_reader(engine, file_type)
        if reader is None:
            raise _ReaderUnavailable("Document parsing service is not configured for this engine.")
        if file_type == FileType.PDF and overrides:
            # 复用 PDFDocReader 的参数白名单与布尔值校验，确保预检完全离线。
            try:
                _request_options(ReadRequest(parser_engine="mineru", parser_engine_overrides=overrides),
                                 _DEFAULT_READER.options)
            except ValueError as exc:
                raise DocumentRejected(str(exc)) from exc
        if file_type == FileType.PDF and engine in ("", "builtin"):
            # 避免空值或 builtin 落回环境变量中可能配置的本地解析后端。
            engine = "mineru_cloud"
        return engine, reader

    async def _content(self, payload: DocumentProcessPayload) -> bytes:
        """从本地/托管文件服务读取原件字节，或按安全限制下载远端文件直链。"""
        path = _normalize_file_path(payload.file_path)
        if not path:
            try:
                return await download_file(payload.url or payload.file_url, limit=pdf_size_limit())
            except httpx.InvalidURL as exc:
                raise DocumentRejected("invalid file URL") from exc
            except ValueError as exc:
                if str(exc).startswith("HTTP "):
                    raise DocumentFileError(f"failed to download file: {exc}") from exc
                raise DocumentRejected("file URL rejected or download limit exceeded") from exc
            except Exception as exc:
                # httpx 在返回 3xx 响应前即可能解析 Location 并用 RemoteProtocolError 包装 InvalidURL。
                if isinstance(exc, httpx.RemoteProtocolError) and isinstance(
                    exc.__cause__ or exc.__context__, httpx.InvalidURL,
                ):
                    raise DocumentRejected("invalid file URL") from exc
                # 异步网络下载栈也可能通过 ExceptionGroup 包装连接错误。
                raise DocumentFileError("failed to download file") from exc
        try:
            return await self.file_service.get_file(path)
        except (DocumentFileError, DocumentRejected):
            raise
        except Exception as exc:
            raise DocumentFileError(f"failed to get file: {exc}") from exc

    async def _is_current(self, knowledge: Knowledge, snapshot: Knowledge) -> bool:
        """核验内存对象与持久化仓储中的文献记录是否仍与任务启动时的原件快照一致。"""
        if knowledge.parse_status in _STOPPED:
            return False
        if self.repo is not None and not await self.repo.is_current(snapshot):
            return False
        return _same_source(knowledge, snapshot)

    async def _fail_knowledge(
        self, knowledge: Knowledge, snapshot: Knowledge, error: DocReaderError,
    ) -> bool:
        """在确认原件未过期时将最终失败状态写入仓储与内存对象。

        返回 ``False`` 表示任务已过期（原件被替换或已终止），旧任务既不能覆写记录，
        也不应再驱动执行器重试。
        """
        if error.will_retry:
            return await self._is_current(knowledge, snapshot)
        if not _same_source(knowledge, snapshot):
            return False
        now = datetime.now(timezone.utc)
        if self.repo is not None and not await self.repo.mark_failed_if_current(snapshot, str(error), now):
            return False
        if not _same_source(knowledge, snapshot):
            return False
        knowledge.parse_status = ParseStatus.FAILED
        knowledge.error_message = str(error)
        knowledge.updated_at = now
        return True

    def _begin_stage(self, payload: DocumentProcessPayload, knowledge: Knowledge) -> RetrieveSpan | None:
        """开启 ``docreader`` 链路追踪 Span（仅在 ``attempt > 0`` 时上报）。"""
        if payload.attempt <= 0:
            return None
        try:
            return self.tracer.start_span("docreader", {
                "file_name": payload.file_name, "file_type": payload.file_type, "is_url": bool(payload.url),
            }, {
                "knowledge_id": knowledge.id, "knowledge_base_id": knowledge.knowledge_base_id,
                "attempt": payload.attempt, "request_id": payload.request_id,
            })
        except Exception:
            logger.warning("Failed to start docreader span for %s", knowledge.id)
            return None

    @staticmethod
    def _end_stage(span: RetrieveSpan | None, output: dict[str, object], error: BaseException | None = None) -> None:
        """安全结束追踪 Span，避免可观测性后端异常干扰入库主流程。"""
        if span is not None:
            try:
                span.finish(output, error)
            except Exception:
                logger.warning("Failed to finish docreader span")


def doc_reader_failure(error: Exception) -> tuple[DocReaderErrorCode, str]:
    """将底层网络/超时/解析异常归类为标准 ``DocReaderErrorCode`` 与对外错误说明。"""
    # MinerU 解析器会将底层 httpx 异常通过异常链包装在 PDFParseError 中。
    causes = (error, error.__cause__)
    if (any(isinstance(e, (TimeoutError, MinerUPollTimeout, httpx.TimeoutException)) for e in causes)
            or "docreader call timeout" in str(error)):
        return (DocReaderErrorCode.TIMEOUT,
                "Document parsing service timed out. Check service health and load before retrying.")
    if any(isinstance(e, (ConnectionError, httpx.NetworkError, httpx.RemoteProtocolError)) for e in causes):
        return (DocReaderErrorCode.UNAVAILABLE,
                "Cannot connect to the document parsing service, or the connection was interrupted. "
                "Check that DocReader is running and healthy, then retry.")
    return (DocReaderErrorCode.PARSE_FAILED,
            "Document parsing failed. Check the file format and the DocReader logs for this attempt.")


def merge_parser_engine_overrides(
    defaults: Mapping[str, str] | None, upload: Mapping[str, str] | None,
) -> dict[str, str]:
    """合并服务级默认解析参数与单篇文献上传覆盖项（文档级覆盖优先）。"""
    return {**(defaults or {}), **(upload or {})}


class _ReaderUnavailable(DocumentRejected):
    """内部信号异常：当前文件类型未配置可用解析引擎。"""

    pass


def _source(payload: DocumentProcessPayload, knowledge: Knowledge) -> tuple[str, str]:
    """校验任务来源唯一性及文件类型一致性，返回规范化后的 ``(文件名, 扩展类型)``。"""
    # file_url 下载完成后的任务可能同时携带原始链接与已落盘路径，优先读取本地已下载原件。
    path = _normalize_file_path(payload.file_path)
    url = payload.url or (payload.file_url if not path else "")
    if payload.passages or (payload.url and payload.file_url) or bool(path) == bool(url):
        raise DocumentRejected("provide exactly one document path or file URL")
    if url:
        try:
            parsed = parse_download_url(url)
        except (ValueError, httpx.InvalidURL) as exc:
            raise DocumentRejected("invalid file URL") from exc
        original = Path(parsed.path).name
    else:
        original = Path(path).name

    # URL 末段与暂存存储键仅作为兜底名称，不可反向推翻用户显式声明的文件名或类型。
    declared_name = payload.file_name or knowledge.file_name
    name = declared_name or original
    ext = normalize_file_type(payload.file_type or knowledge.file_type or Path(name).suffix)
    if ext not in IMPORT_FILE_TYPES:
        raise DocumentRejected(f"unsupported file type: {ext or 'unknown'}")
    for hint in (Path(payload.file_name).suffix, Path(knowledge.file_name).suffix, knowledge.file_type):
        if not hint:
            continue
        ft = normalize_file_type(hint)
        if ft != ext and not (ft in MARKDOWN_TYPES and ext in MARKDOWN_TYPES):
            raise DocumentRejected(f"file type mismatch: {ft} and {ext}")
    return name, ext


def _same_source(knowledge: Knowledge, snapshot: Knowledge) -> bool:
    """判断内存中的 ``Knowledge`` 是否仍指向与启动快照相同的未终止原件。"""
    return (knowledge.parse_status not in _STOPPED
            and _normalize_file_path(knowledge.file_path) == _normalize_file_path(snapshot.file_path)
            and knowledge.file_hash == snapshot.file_hash)


def _process_overrides(knowledge: Knowledge) -> KnowledgeProcessOverrides | None:
    """容错读取文献元数据中的单篇处理覆盖配置，损坏元数据时回退至知识库默认配置。"""
    try:
        return knowledge.process_overrides()
    except ValueError:
        # 与上游容错语义一致：旧记录中损坏的覆盖元数据不得阻断知识库默认配置生效。
        logger.warning("Ignoring invalid process overrides for %s", knowledge.id)
        return None


def _safe_message(message: str, overrides: Mapping[str, str]) -> str:
    """对上游异常文本执行脱敏与无效码点清洗，防止泄漏预签名 URL 或单次覆盖密钥。"""
    # 上游报错可能回显预签名上传链接或单次覆盖的 MinerU API Key，严禁写入日志、数据库或追踪 Span。
    token = overrides.get("mineru_api_key", "").strip()
    if token:
        message = message.replace(token, "[redacted]")
    return re.sub(r"https?://\S+", "[url]", clean_invalid_utf8(message), flags=re.IGNORECASE)
