"""Academic PDF preparation for the Shed RAG pipeline."""

from ..settings import MinerUSettings, PDFParserBackend, PDFParserSettings
from .mineru_parser import (
    build_prepared_document_from_mineru_zip,
    parse_pdf_mineru,
    parse_pdf_mineru_async,
    resolve_mineru_settings,
    resolve_parser_backend,
)
from .models import EmptyPDFError, EncryptedPDFError, PDFParseError, PDFParseOptions, PreparedPDFDocument
from .pdf_parser import parse_pdf, parse_pdf_async, parse_pdf_pymupdf

__all__ = [
    "EmptyPDFError",
    "EncryptedPDFError",
    "MinerUSettings",
    "PDFParseError",
    "PDFParseOptions",
    "PDFParserBackend",
    "PDFParserSettings",
    "PreparedPDFDocument",
    "build_prepared_document_from_mineru_zip",
    "parse_pdf",
    "parse_pdf_async",
    "parse_pdf_mineru",
    "parse_pdf_mineru_async",
    "parse_pdf_pymupdf",
    "resolve_mineru_settings",
    "resolve_parser_backend",
]
