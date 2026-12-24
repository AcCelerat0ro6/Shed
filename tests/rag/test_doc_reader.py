from __future__ import annotations

import asyncio
import io
import json
import zipfile
from hashlib import sha256
from unittest.mock import AsyncMock

import httpx
import pytest
from PIL import Image

from shed_agent.RAG import DocReader, PDFDocReader, PDFParseOptions, ReadRequest, ReadResult, default_config, split
from shed_agent.RAG.ingest import PDFParseError, PreparedPDFDocument, index_document_sources, pdf_parser


@pytest.fixture
def pdf():
    pymupdf = pytest.importorskip("pymupdf")
    with pymupdf.open() as doc:
        doc.new_page().insert_text((50, 80), "A study of distant galaxies.")
        return doc.tobytes()


def test_default_mineru_preserves_images_and_citation_offsets(tmp_path, monkeypatch, pdf):
    monkeypatch.delenv("PDF_PARSER_BACKEND", raising=False)
    env_file = tmp_path / "empty.env"
    env_file.write_text("", encoding="utf-8")
    digest = sha256(pdf).hexdigest()
    png = io.BytesIO()
    with Image.new("RGB", (120, 80), "teal") as image:
        image.save(png, format="PNG")
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr(
            "paper_content_list.json",
            json.dumps(
                [
                    {"type": "title", "text": "星系研究 🌌", "page_idx": 0, "text_level": 1},
                    {"type": "image", "img_path": "images/fig.png", "page_idx": 0, "bbox": [10, 30, 900, 600]},
                    {"type": "text", "text": "图后的正文。", "page_idx": 0, "bbox": [10, 610, 900, 820]},
                ]
            ),
        )
        zf.writestr("images/fig.png", png.getvalue())

    download = AsyncMock(return_value=(archive.getvalue(), "batch-test"))
    monkeypatch.setattr("shed_agent.RAG.ingest.mineru_parser._download_mineru_zip_async", download)
    reader: DocReader = PDFDocReader(storage_root=tmp_path, options=PDFParseOptions(mineru_env_file=env_file))
    assert isinstance(reader, DocReader)
    req = ReadRequest(
        file_name="paper.PDF",
        file_content=pdf,
        request_id="read-1",
        file_hash=digest,
        parser_engine_overrides={
            "mineru_api_key": "unit-test-secret",
            "mineru_cloud_model": "pipeline",
            "mineru_cloud_enable_table": "false",
            "mineru_cloud_enable_ocr": "1",
            "mineru_cloud_language": "ch",
        },
    )
    result = asyncio.run(reader.read(req))
    download.assert_awaited_once()
    data, _, file_hash, opts, settings = download.await_args.args
    assert data == pdf and file_hash == digest
    assert settings.model_version == "pipeline" and settings.language == "ch"
    assert opts.force_scanned and not opts.mineru_enable_table
    assert "unit-test-secret" not in repr((req, opts, settings, result))
    assert isinstance(result, ReadResult) and not result.error and not result.is_audio
    assert result.metadata["parser"] == "mineru" and result.metadata["pages"] == "1"
    assert result.metadata["file_hash"] == digest and result.metadata["request_id"] == "read-1"
    doc = result.prepared_document
    assert doc is not None and result.markdown_content == doc.markdown
    assert result.source_blocks is doc.locator_blocks
    index, (stored,) = index_document_sources(doc)
    assert index is doc.source_index and index is not None
    (ref,) = result.image_refs
    assert ref.original_ref == stored.original_ref and ref.mime_type == "image/png"
    assert not ref.image_data and ref.storage_key == stored.serving_url
    assert ref.storage_key.startswith("local://images/") and ref.storage_key in doc.markdown
    assert (tmp_path / ref.storage_key.removeprefix("local://")).is_file()
    assert stored.source_locators[0].bbox == (0.01, 0.03, 0.9, 0.6)
    last = result.source_blocks[-1]
    assert result.markdown_content[last.start : last.end] == "图后的正文。"
    chunks = split(result.markdown_content, default_config())
    assert chunks and index.locators(chunks[-1].start, chunks[-1].end)[-1].page == 1


def test_pymupdf_path_and_binary_stream_reuse_storage(tmp_path, monkeypatch, pdf):
    monkeypatch.setenv("PDF_PARSER_BACKEND", "mineru")
    path = tmp_path / "study.pdf"
    path.write_bytes(pdf)
    reader = PDFDocReader(storage_root=tmp_path)
    from_file = asyncio.run(reader.read(ReadRequest(file_path=path, parser_engine="PyMuPDF")))
    stream = io.BytesIO(pdf)
    req = ReadRequest(
        file_content=stream,
        file_type=".PDF",
        parser_engine="pymupdf",
        parser_engine_overrides={"mineru_cloud_enable_ocr": "yes"},
    )
    from_stream = asyncio.run(reader.read(req))
    assert from_file == from_stream and not stream.closed
    assert from_file.metadata["parser"] == "pymupdf" and from_file.metadata["pages"] == "1"
    assert "distant galaxies" in from_file.markdown_content
    assert from_file.source_blocks[0].locator.source_hash == sha256(pdf).hexdigest()
    assert (tmp_path / from_file.metadata["original_path"]).read_bytes() == pdf
    with pytest.raises(PDFParseError, match="SHA-256"):
        asyncio.run(reader.read(ReadRequest(file_path=path, parser_engine="pymupdf", file_hash="bad")))


def test_pdf_url_checks_redirects_and_download_budget(tmp_path, monkeypatch, pdf):
    monkeypatch.delenv("SSRF_WHITELIST", raising=False)
    monkeypatch.delenv("SSRF_WHITELIST_EXTRA", raising=False)
    monkeypatch.setenv("MAX_FILE_SIZE_MB", "1")
    monkeypatch.setattr(
        asyncio.BaseEventLoop, "getaddrinfo", AsyncMock(return_value=[(0, 0, 0, "", ("93.184.216.34", 443))])
    )

    def respond(request):
        assert request.headers["Host"] == "papers.test" and request.url.host == "93.184.216.34"
        if request.url.path == "/redirect":
            return httpx.Response(302, headers={"Location": "http://localhost/private"})
        if request.url.path == "/large":
            return httpx.Response(200, content=b"x" * (1024 * 1024 + 1), headers={"content-length": "unknown"})
        return httpx.Response(200, content=pdf)

    client = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(respond), **kw))
    reader = PDFDocReader(storage_root=tmp_path, options=PDFParseOptions(parser="pymupdf"))
    result = asyncio.run(reader.read(ReadRequest(url="https://papers.test/paper")))
    assert result.metadata["file_hash"] == sha256(pdf).hexdigest()
    with pytest.raises(ValueError, match="restricted"):
        asyncio.run(reader.read(ReadRequest(url="https://papers.test/redirect")))
    with pytest.raises(ValueError, match="exceeds"):
        asyncio.run(reader.read(ReadRequest(url="https://papers.test/large")))


@pytest.mark.parametrize(
    "req, message",
    [
        (ReadRequest(file_name="not-a-path.pdf"), "exactly one"),
        (ReadRequest(file_path=""), "empty"),
        (ReadRequest(file_content=b""), "empty"),
        (ReadRequest(file_content=b"x", url="https://example.org"), "exactly one"),
        (ReadRequest(file_content=b"x", file_name="other.docx"), "file type"),
        (ReadRequest(file_content=b"x", parser_engine="unknown"), "engine"),
        (
            ReadRequest(file_content=b"x", parser_engine_overrides={"mineru_base_url": "https://example.org"}),
            "override",
        ),
        (ReadRequest(file_content=b"x", parser_engine_overrides={"mineru_cloud_enable_table": "maybe"}), "boolean"),
    ],
)
def test_bad_request_fails_before_parsing(monkeypatch, req, message):
    parse = AsyncMock()
    monkeypatch.setattr(pdf_parser, "parse_pdf_async", parse)
    with pytest.raises(ValueError, match=message):
        asyncio.run(PDFDocReader().read(req))
    parse.assert_not_awaited()


def test_empty_pdf_output_is_not_a_success(monkeypatch):
    doc = PreparedPDFDocument(markdown="  ", images=(), source_blocks=(), file_hash="hash", metadata={})
    monkeypatch.setattr(pdf_parser, "parse_pdf_async", AsyncMock(return_value=doc))
    with pytest.raises(PDFParseError, match="empty Markdown"):
        asyncio.run(PDFDocReader().read(ReadRequest(file_content=b"data")))


def test_reader_keeps_request_options_local_and_propagates_cancellation(monkeypatch):
    doc = PreparedPDFDocument(markdown="body", images=(), source_blocks=(), file_hash="hash", metadata={})
    parse = AsyncMock(side_effect=[doc, asyncio.CancelledError()])
    monkeypatch.setattr(pdf_parser, "parse_pdf_async", parse)
    options = PDFParseOptions(parser="pymupdf")
    reader = PDFDocReader(options=options)
    req = ReadRequest(file_content=b"data", title="Paper", parser_engine="mineru_cloud")
    assert asyncio.run(reader.read(req)).metadata["title"] == "Paper"
    assert parse.await_args.args[1].parser == "mineru"
    with pytest.raises(asyncio.CancelledError):
        asyncio.run(reader.read(ReadRequest(file_content=b"data")))
    assert parse.await_args.args[1] is options
