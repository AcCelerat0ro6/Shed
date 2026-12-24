"""文献深度调研助手文献入库与文档转换子包。

本子包整合学术文献从导入配置、原件转换、图片落盘到源码定位索引构建的完整入库前处理链路：
1. **入库任务编排与配置层**（``knowledge`` / ``knowledge_process`` / ``knowledge_process_config``）：
   提供写入侧文献记录 ``Knowledge``、队列任务快照 ``DocumentProcessPayload``、带原件校验的
   ``PostgresKnowledgeRepository``、单次转换编排服务 ``KnowledgeService`` 及字段级覆盖合并配置；
2. **阅读器契约与托管存储层**（``doc_reader`` / ``document_source`` / ``models`` / ``storage``）：
   定义统一异步阅读器协议 ``DocReader``（``PDFDocReader`` / ``MarkdownDocReader``）、防路径穿越的
   ``LocalFileService`` 与带文件锁原子发布/回滚机制的 PDF 原件及图片托管存储；
3. **双引擎 PDF 版面解析层**（``mineru_parser`` / ``pdf_parser`` / ``pdf_backend`` / ``pdf_links`` /
   ``pdf_math`` / ``image_filters`` / ``text_cleaner``）：
   默认以 MinerU 云端 API v4 为主力，同时保留本地 PyMuPDF 离线分支开关，统一输出标准 ``PreparedPDFDocument``；
4. **内联图片解析与源码定位层**（``image_resolver`` / ``image_validation`` / ``inline_images`` /
   ``inline_payloads`` / ``markdown_image_scanner`` / ``source_index`` / ``source_locator`` /
   ``source_remap`` / ``source_wire``）：
   事务性落盘内联与引用图表、屏蔽代码字面量并拦截残留 Base64，构建高精度引文高亮坐标索引。
"""

from ..settings import MinerUSettings, PDFParserBackend, PDFParserSettings
from .doc_reader import DocReader, ImageRef, PDFDocReader, ReadRequest, ReadResult
from .document_source import FileService, ImageStore, LocalFileService, MarkdownDocReader
from .image_resolver import ImageResolver, ResolvedDocument, UnresolvedInlineImageError, sort_images_by_position
from .inline_images import has_unresolved_inline_image
from .inline_payloads import AmbiguousInlineImageError
from .knowledge import DocumentProcessPayload, Knowledge, KnowledgeRepository, ParseStatus, PostgresKnowledgeRepository
from .knowledge_process import DocReaderError, DocReaderErrorCode, KnowledgeService
from .knowledge_process_config import (
    ChunkingConfig,
    EffectiveProcessConfig,
    FileType,
    ImageActionsConfig,
    ImageAttrCondition,
    ImageOCRAction,
    ImageProcessingConfig,
    KnowledgeBase,
    KnowledgeProcessOverrides,
    ParserEngineRule,
    QuestionGenerationConfig,
    VLMConfig,
    apply_knowledge_process_overrides,
    build_parent_child_configs,
    build_splitter_config_from_chunking,
    resolve_file_import_process_config,
    resolve_process_config,
)
from .markdown_image_scanner import (
    scan_markdown_image_targets,
    split_markdown_image_target,
    strip_markdown_images,
    unwrap_linked_images,
)
from .mineru_parser import (
    build_prepared_document_from_mineru_zip,
    parse_pdf_mineru,
    parse_pdf_mineru_async,
    resolve_mineru_settings,
    resolve_parser_backend,
)
from .models import (
    EmptyPDFError,
    EncryptedPDFError,
    PDFInputError,
    PDFParseError,
    PDFParseOptions,
    PreparedPDFDocument,
    SourceBlock,
    StoredImage,
)
from .pdf_parser import parse_pdf, parse_pdf_async, parse_pdf_pymupdf
from .source_index import SourceIndex, assign_chunk_locators, build_source_index, clean_quote, index_document_sources
from .source_locator import PageGeometry, VisualLine, locate_lines, page_blocks
from .source_wire import WireSourceBlock, source_blocks_to_wire

__all__ = [
    "AmbiguousInlineImageError",
    "ChunkingConfig",
    "DocReader",
    "DocReaderError",
    "DocReaderErrorCode",
    "DocumentProcessPayload",
    "EffectiveProcessConfig",
    "EmptyPDFError",
    "EncryptedPDFError",
    "FileService",
    "FileType",
    "ImageActionsConfig",
    "ImageAttrCondition",
    "ImageOCRAction",
    "ImageProcessingConfig",
    "ImageRef",
    "ImageResolver",
    "ImageStore",
    "Knowledge",
    "KnowledgeBase",
    "KnowledgeProcessOverrides",
    "KnowledgeRepository",
    "KnowledgeService",
    "LocalFileService",
    "MarkdownDocReader",
    "MinerUSettings",
    "PDFDocReader",
    "PDFInputError",
    "PDFParseError",
    "PDFParseOptions",
    "PDFParserBackend",
    "PDFParserSettings",
    "PageGeometry",
    "ParseStatus",
    "ParserEngineRule",
    "PostgresKnowledgeRepository",
    "PreparedPDFDocument",
    "QuestionGenerationConfig",
    "ReadRequest",
    "ReadResult",
    "ResolvedDocument",
    "SourceBlock",
    "SourceIndex",
    "StoredImage",
    "UnresolvedInlineImageError",
    "VLMConfig",
    "VisualLine",
    "WireSourceBlock",
    "apply_knowledge_process_overrides",
    "assign_chunk_locators",
    "build_parent_child_configs",
    "build_prepared_document_from_mineru_zip",
    "build_source_index",
    "build_splitter_config_from_chunking",
    "clean_quote",
    "has_unresolved_inline_image",
    "index_document_sources",
    "locate_lines",
    "page_blocks",
    "parse_pdf",
    "parse_pdf_async",
    "parse_pdf_mineru",
    "parse_pdf_mineru_async",
    "parse_pdf_pymupdf",
    "resolve_file_import_process_config",
    "resolve_mineru_settings",
    "resolve_parser_backend",
    "resolve_process_config",
    "scan_markdown_image_targets",
    "sort_images_by_position",
    "source_blocks_to_wire",
    "split_markdown_image_target",
    "strip_markdown_images",
    "unwrap_linked_images",
]
