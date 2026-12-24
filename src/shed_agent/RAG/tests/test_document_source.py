"""原件预检、下载和 DocReader 调用的边界。所有网络与解析调用均离线。"""

import asyncio
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from shed_agent.RAG import (
    DocReaderError, DocumentProcessPayload, Knowledge, KnowledgeBase, KnowledgeProcessOverrides,
    KnowledgeService, PDFDocReader, PostgresKnowledgeRepository, ReadRequest, ReadResult,
    resolve_process_config,
)
from shed_agent.RAG.retrieval import knowledge_image_reader
from shed_agent.RAG.ingest import (
    PDFInputError, PDFParseOptions, PreparedPDFDocument, knowledge_process, mineru_parser, pdf_parser,
)
from shed_agent.RAG.ingest.document_source import DocumentRejected
from shed_agent.RAG.ingest.knowledge import _normalize_file_path

KB = KnowledgeBase(id="kb")
CONFIG = resolve_process_config(KB)


def convert(service, doc, payload=None):
    payload = payload or DocumentProcessPayload.from_knowledge(doc, CONFIG)
    return asyncio.run(service.convert(payload, KB, doc, is_last_retry=False))


@pytest.mark.parametrize("url", [
    "https://example.org:abc/paper.pdf",
    "https://example.org:99999/paper.pdf",
    "https://example.org:0/paper.pdf",
    "https://example.org:/paper.pdf",
    "https://example.org/paper.pdf\nextra",
    "https://exam\tple.org/paper.pdf",
    "https://example.org/a\x00b.pdf",
    "https://example.org/a b.pdf",
])
def test_bad_url_is_rejected_in_preflight_and_conversion(url, monkeypatch):
    download = AsyncMock(return_value=b"%PDF-mock")
    monkeypatch.setattr(knowledge_process, "download_file", download)
    reader = Mock(read=AsyncMock(return_value=ReadResult()))
    tracer = Mock()
    service = KnowledgeService(document_reader=reader, tracer=tracer)
    doc = Knowledge(id="doc", knowledge_base_id=KB.id, type="file_url", source=url, file_type="pdf")
    with pytest.raises(DocumentRejected, match="invalid file URL"):
        service.preflight_reparse_engine(doc, CONFIG)
    assert doc.parse_status == "pending"
    assert convert(service, doc) is None
    assert doc.parse_status == "failed" and doc.error_message == "invalid file URL"
    assert not tracer.start_span.return_value.finish.call_args.args[1].retryable
    download.assert_not_awaited()
    reader.read.assert_not_awaited()


@pytest.mark.parametrize("port", [0, 65536])
def test_pinned_host_checks_ports_before_dns(monkeypatch, port):
    dns = AsyncMock(return_value=[(0, 0, 0, "", ("93.184.216.34", 443))])
    monkeypatch.setattr(asyncio.BaseEventLoop, "getaddrinfo", dns)
    with pytest.raises(ValueError, match="invalid"):
        asyncio.run(knowledge_image_reader._pinned_host(httpx.URL(f"https://example.org:{port}/paper.pdf")))
    dns.assert_not_awaited()


@pytest.mark.parametrize("port", ["0", "99999", "abc"])
def test_redirect_to_bad_port_never_reaches_second_dns_lookup(monkeypatch, port):
    dns = AsyncMock(return_value=[(0, 0, 0, "", ("93.184.216.34", 443))])
    monkeypatch.setattr(asyncio.BaseEventLoop, "getaddrinfo", dns)
    client = httpx.AsyncClient
    location = f"https://target.test:{port}/a.pdf"
    redirect = httpx.MockTransport(lambda req: httpx.Response(302, headers={"location": location}))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=redirect, **kw))
    doc = Knowledge(id="doc", knowledge_base_id=KB.id, type="url", source="https://example.org:65535/a%20b.pdf")
    reader = Mock(read=AsyncMock())
    assert convert(KnowledgeService(document_reader=reader), doc) is None
    assert doc.parse_status == "failed" and "mineru" not in doc.error_message.lower()
    dns.assert_awaited_once()
    assert dns.await_args.args[1] == 65535
    reader.read.assert_not_awaited()


def test_download_errors_have_their_own_retry_policy(monkeypatch):
    download = AsyncMock(side_effect=[
        httpx.InvalidURL("invalid redirect"), ExceptionGroup("network", [OSError("connection closed")]),
    ])
    monkeypatch.setattr(knowledge_process, "download_file", download)
    reader = Mock(read=AsyncMock())
    service = KnowledgeService(document_reader=reader)
    doc = Knowledge(id="doc", knowledge_base_id=KB.id, type="file_url", source="https://example.org/paper.pdf")
    assert convert(service, doc) is None and doc.error_message == "invalid file URL"
    with pytest.raises(DocReaderError, match="failed to download file") as exc:
        convert(service, doc)
    assert exc.value.will_retry and "mineru" not in str(exc.value).lower()
    reader.read.assert_not_awaited()


def test_engine_message_only_applies_during_read(monkeypatch):
    files = Mock(get_file=AsyncMock(return_value=b"%PDF-mock"))
    reader = Mock(read=AsyncMock(side_effect=[RuntimeError("upstream error"), ReadResult()]))
    service = KnowledgeService(document_reader=reader, file_service=files)
    doc = Knowledge(id="doc", knowledge_base_id=KB.id, file_path="paper.pdf")
    with pytest.raises(DocReaderError, match="mineru_cloud engine"):
        convert(service, doc)
    monkeypatch.setattr(knowledge_process, "sanitize_read_result", Mock(side_effect=RuntimeError("cleanup failed")))
    with pytest.raises(DocReaderError) as exc:
        convert(service, doc)
    assert "mineru" not in str(exc.value).lower()


@pytest.mark.parametrize("raw,canonical", [
    ("./paper.md", "paper.md"),
    (r".\originals\\paper.md", "originals/paper.md"),
    ("originals//./paper.md", "originals/paper.md"),
])
def test_relative_path_aliases_match_task_and_original(raw, canonical):
    doc = Knowledge(id="doc", knowledge_base_id=KB.id, file_path=raw)
    files = Mock(get_file=AsyncMock(return_value=b"paper"))
    task = DocumentProcessPayload(file_path=Path(canonical))
    pool = Mock(fetchval=AsyncMock(return_value=1))
    service = KnowledgeService(file_service=files, repo=PostgresKnowledgeRepository(pool))
    assert convert(service, doc, task).markdown_content == "paper"
    files.get_file.assert_awaited_once_with(canonical)
    assert all(call.args[3] == canonical for call in pool.fetchval.await_args_list)
    assert _normalize_file_path("local://originals/paper.md") == "local://originals/paper.md"
    assert _normalize_file_path("originals/../paper.md") == "originals/../paper.md"


def test_markdown_ignores_historical_pdf_and_spreadsheet_options(tmp_path):
    path = tmp_path / "study.markdown"
    path.write_bytes(b"body")
    doc = Knowledge(id="doc", knowledge_base_id=KB.id, file_path=path)
    doc.set_process_overrides(KnowledgeProcessOverrides(parser_engine_overrides={"xlsx_first_row_as_header": "true"}))
    svc = KnowledgeService(parser_engine_overrides={"mineru_cloud_enable_ocr": "legacy"})
    svc.preflight_reparse_engine(doc, CONFIG)
    assert convert(svc, doc).markdown_content == "body"


def test_payload_cannot_hide_conflicting_record_name():
    files = Mock(get_file=AsyncMock())
    doc = Knowledge(id="doc", knowledge_base_id=KB.id, file_path="upload.tmp", file_name="paper.md")
    task = DocumentProcessPayload(file_path="upload.tmp", file_name="paper.pdf", file_type="pdf")
    assert convert(KnowledgeService(file_service=files, document_reader=Mock()), doc, task) is None
    assert "file type mismatch" in doc.error_message
    files.get_file.assert_not_awaited()


def test_direct_pdf_reader_still_checks_magic_for_opaque_path(tmp_path, monkeypatch):
    path = tmp_path / "1706.03762"
    path.write_bytes(b"not a PDF")
    upload = AsyncMock()
    monkeypatch.setattr(mineru_parser, "_download_mineru_zip_async", upload)
    reader = PDFDocReader(options=PDFParseOptions(parser="mineru", mineru_api_token="mock"))
    with pytest.raises(PDFInputError, match="%PDF-"):
        asyncio.run(reader.read(ReadRequest(file_path=path)))
    upload.assert_not_awaited()


def test_direct_pdf_reader_accepts_opaque_path(tmp_path, monkeypatch):
    path = tmp_path / "1706.03762"
    path.write_bytes(b"%PDF-mock")
    prepared = PreparedPDFDocument(markdown="report", images=(), source_blocks=(), file_hash="hash", metadata={})
    parse = AsyncMock(return_value=prepared)
    monkeypatch.setattr(pdf_parser, "parse_pdf_async", parse)
    result = asyncio.run(PDFDocReader().read(ReadRequest(file_path=path)))
    assert result.markdown_content == "report" and parse.await_args.args[0] == path
    with pytest.raises(ValueError, match="unsupported PDF file type"):
        asyncio.run(PDFDocReader().read(ReadRequest(file_path=path, file_name="explicit.docx")))
    parse.assert_awaited_once()


def test_empty_pdf_output_is_a_permanent_rejection(monkeypatch, tmp_path):
    path = tmp_path / "blank.pdf"
    path.write_bytes(b"%PDF-mock")
    prepared = PreparedPDFDocument(markdown=" \n\t", images=(), source_blocks=(), file_hash="hash", metadata={})
    monkeypatch.setattr(pdf_parser, "parse_pdf_async", AsyncMock(return_value=prepared))
    with pytest.raises(PDFInputError, match="empty Markdown"):
        asyncio.run(PDFDocReader().read(ReadRequest(file_path=path)))
    doc = Knowledge(id="doc", knowledge_base_id=KB.id, file_path=path)
    assert convert(KnowledgeService(), doc) is None
    assert doc.parse_status == "failed" and "empty Markdown" in doc.error_message
