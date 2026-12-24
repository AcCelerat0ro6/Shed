"""转换到 ReadResult 为止，所有 MinerU 调用均离线。"""

import asyncio
import io
import json
import zipfile
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import httpx
import pytest

from shed_agent.RAG import (
    ChunkingConfig, DocReaderError, DocReaderErrorCode, DocumentProcessPayload, ImageRef, Knowledge, KnowledgeBase,
    KnowledgeProcessOverrides, KnowledgeService, ParseStatus, ParserEngineRule, PostgresKnowledgeRepository,
    ReadResult, SourceLocator, build_splitter_config_from_chunking, resolve_process_config, split,
)
from shed_agent.RAG.ingest import PDFParseError, SourceBlock, build_source_index, mineru_parser
from shed_agent.RAG.ingest.document_source import attach_structure_blocks, sanitize_read_result
from shed_agent.RAG.ingest.knowledge_process import doc_reader_failure


@pytest.fixture
def document(tmp_path):
    path = tmp_path / "paper.PDF"
    path.write_bytes(b"%PDF-mock")
    return Knowledge(id="d", knowledge_base_id="kb", file_path=path, title="Paper", parse_status=ParseStatus.PROCESSING)


def run(service, doc, *, last=True, kb=None, payload=None):
    kb = kb or KnowledgeBase(id="kb")
    task = payload or DocumentProcessPayload.from_knowledge(doc, resolve_process_config(kb), request_id="req")
    return asyncio.run(service.convert(task, kb, doc, is_last_retry=last))


@pytest.mark.parametrize("explicit_rule", [False, True])
def test_pdf_defaults_real_reader_and_mineru_zip(document, monkeypatch, tmp_path, explicit_rule):
    pymupdf = pytest.importorskip("pymupdf")
    with pymupdf.open() as pdf:
        pdf.new_page()
        data = pdf.tobytes()
    document.file_path.write_bytes(data)
    document.file_hash = sha256(data).hexdigest()
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("paper_content_list.json", json.dumps([
            {"type": "text", "text": "结论一。", "page_idx": 0, "bbox": [5, 20, 905, 330]},
        ]))
    download = AsyncMock(return_value=(archive.getvalue(), "batch"))
    monkeypatch.setattr(mineru_parser, "_download_mineru_zip_async", download)
    cfg = tmp_path / "parser.env"
    cfg.write_text("MINERU_API_TOKEN=mock\n", encoding="utf-8")
    monkeypatch.setenv("SHED_RAG_ENV_FILE", str(cfg))
    for key in ("PDF_PARSER_BACKEND", "MINERU_API_TOKEN", "MINERU_API_BASE_URL", "MINERU_MODEL_VERSION", "MINERU_LANGUAGE",
                "MINERU_POLL_INTERVAL_SEC", "MINERU_TIMEOUT_SEC", "WEKNORA_DOCREADER_CALL_TIMEOUT"):
        monkeypatch.delenv(key, raising=False)
    if explicit_rule:
        monkeypatch.setenv("PDF_PARSER_BACKEND", "pymupdf")
        document.set_process_overrides(KnowledgeProcessOverrides(
            parser_engine_rules=(ParserEngineRule(file_types=("pdf",), engine="mineru_cloud"),),
        ))
    tracer = Mock()
    svc = KnowledgeService(storage_root=tmp_path, tracer=tracer)
    assert svc.docreader_call_timeout == 1800
    result = run(svc, document)
    download.assert_awaited_once()
    content, _, digest, opts, settings = download.await_args.args
    assert content == data and digest == document.file_hash
    assert opts.parser == "mineru" and not opts.force_scanned and opts.mineru_enable_table and opts.mineru_enable_formula
    assert settings.api_token == "mock" and result.metadata["mineru_model_version"] == "vlm"
    assert (settings.model_version, settings.language, settings.poll_interval_sec, settings.timeout_sec) == (
        "vlm", "", 2, 600,
    )
    assert (tmp_path / result.metadata["original_path"]).read_bytes() == data
    assert result.metadata["parser"] == "mineru" and result.metadata["request_id"] == "req"
    assert result.markdown_content == result.prepared_document.markdown
    assert result.source_blocks == result.prepared_document.locator_blocks
    loc = result.source_blocks[0].locator
    assert loc.page == 1 and loc.bbox == (0.005, 0.02, 0.905, 0.33) and loc.source_hash == document.file_hash
    name, inputs, metadata = tracer.start_span.call_args.args
    assert name == "docreader" and inputs["file_type"] == "pdf"
    assert metadata["attempt"] == 1 and metadata["knowledge_id"] == "d"
    tracer.start_span.return_value.finish.assert_called_once_with(
        {"text_length": len(result.markdown_content.encode()), "pages": "1", "images_found": 0, "is_audio": False}, None,
    )
    assert document.parse_status == "processing"


@pytest.mark.parametrize("explicit_rule", [False, True])
def test_pdf_local_backend_and_kb_rule_preserve_text(document, monkeypatch, tmp_path, explicit_rule):
    pymupdf = pytest.importorskip("pymupdf")
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((60, 120), "A local research paper with enough selectable text for a simple test.")
        document.file_path.write_bytes(pdf.tobytes())
    download = AsyncMock(side_effect=AssertionError("local parsing must stay offline"))
    monkeypatch.setattr(mineru_parser, "_download_mineru_zip_async", download)
    monkeypatch.setenv("MINERU_API_TOKEN", "mock")
    monkeypatch.setenv("PDF_PARSER_BACKEND", "mineru" if explicit_rule else "pymupdf")
    kb = KnowledgeBase(id="kb")
    if explicit_rule:
        kb = replace(kb, chunking_config=ChunkingConfig(parser_engine_rules=(
            ParserEngineRule(file_types=("pdf",), engine="pymupdf"),
        )))
    result = run(KnowledgeService(storage_root=tmp_path), document, kb=kb)
    assert result.metadata["parser"] == "pymupdf" and "local research" in result.markdown_content
    download.assert_not_awaited()


def test_payload_request_overrides_and_sanitization(document):
    ref = ImageRef(filename="A\x00", original_ref="\ud800fig", storage_key="local://a\x00", mime_type="a\x00",
                   image_data=b"\x00\x01")
    original = ReadResult(markdown_content="\x00a\ud800图\ufffd", image_refs=(ref,), image_dir_path="\x00dir",
                          metadata={"title": "\x00一"}, source_blocks=(
                              SourceBlock(start=3, end=4, locator=SourceLocator(type="pdf", page=2)),
                          ))
    reader = Mock(read=AsyncMock(return_value=original))
    defaults = {"mineru_cloud_model": "pipeline", "mineru_cloud_enable_ocr": "false"}
    document.set_process_overrides(KnowledgeProcessOverrides(
        parser_engine_rules=(ParserEngineRule(file_types=(".pdf",), engine="mineru"),),
        parser_engine_overrides={"mineru_cloud_model": "vlm", "mineru_api_key": "test-secret"},
    ))
    svc = KnowledgeService(document_reader=reader, parser_engine_overrides=defaults)
    result = run(svc, document)
    req, = reader.read.await_args.args
    assert req.title == "Paper" and req.file_content == b"%PDF-mock" and req.file_name == "paper.PDF"
    assert req.file_type == "pdf" and req.parser_engine == "mineru" and req.request_id == "req"
    assert req.parser_engine_overrides == {**defaults, "mineru_cloud_model": "vlm", "mineru_api_key": "test-secret"}
    assert defaults["mineru_cloud_model"] == "pipeline" and "test-secret" not in repr(req)
    assert result.image_dir_path == "dir" and result.metadata == {"title": "一"}
    assert result.markdown_content == "a图\ufffd" and result.source_blocks[0].start == 1
    assert result.image_refs[0] == ImageRef(
        filename="A", original_ref="fig", mime_type="a", storage_key="local://a", image_data=b"\x00\x01",
    )
    assert original.image_refs[0] == ref and original.metadata["title"] == "\x00一"


def test_markdown_bom_crlf_unicode_and_chunker(tmp_path):
    text = "\ufeff正文一段\r\n \t\r\n  第二段🦉\n代码\n\n最后"
    data = text.encode()
    (tmp_path / "study.Markdown").write_bytes(data)
    doc = Knowledge(id="d", knowledge_base_id="kb", file_path="local://study.Markdown", file_hash=sha256(data).hexdigest())
    result = run(KnowledgeService(document_reader=None, storage_root=tmp_path), doc)
    assert result.markdown_content == text
    first, second, last = result.source_blocks
    assert (first.start, first.locator.start, first.end, first.locator.end) == (1, 0, 7, 6)
    assert text[second.start:second.end] == "  第二段🦉\n代码\n"
    assert text[1:][second.locator.start:second.locator.end] == text[second.start:second.end]
    assert last.locator.mapping == "exact" and last.locator.type == "text"
    assert last.locator.source_hash == doc.file_hash
    final = text.replace("\r\n", "\n")
    index, _ = build_source_index(text, result.source_blocks, final)
    chunks = split(final, build_splitter_config_from_chunking(ChunkingConfig()))
    assert index and chunks and index.locators(chunks[0].start, chunks[0].end)
    assert attach_structure_blocks("md", data, result) is result
    assert not attach_structure_blocks("md", data, ReadResult(markdown_content="rewritten")).source_blocks


@pytest.mark.parametrize("encoding,text", [
    ("gb18030", "论文摘要"), ("utf-16", "引言"), ("cp1252", "caf\u00e9"), ("latin-1", "\x81"),
    ("utf-8", "a\x00b"),
])
def test_decoded_or_cleaned_markdown_never_fabricates_exact_positions(tmp_path, encoding, text):
    path = tmp_path / "doc.md"
    path.write_bytes(text.encode(encoding))
    doc = Knowledge(id="d", knowledge_base_id="kb", file_path=path)
    result = run(KnowledgeService(), doc)
    assert result.markdown_content == text.replace("\x00", "") and not result.source_blocks


@pytest.mark.parametrize("ext", ["html", "txt", "jpg", "mp4", "wav", "mp3", "abc"])
def test_unsupported_files_fail_before_io(document, ext):
    files = Mock(get_file=AsyncMock())
    document.file_path = "paper." + ext
    assert run(KnowledgeService(file_service=files), document, last=False) is None
    files.get_file.assert_not_awaited()
    assert document.parse_status == "failed" and "unsupported" in document.error_message


@pytest.mark.parametrize("file_name,file_type", [
    ("1706.03762.pdf", "pdf"), ("1706.03762.pdf", ""), ("", "application/pdf"),
])
def test_arxiv_url_uses_declared_type_or_name(monkeypatch, file_name, file_type):
    url = "https://arxiv.org/pdf/1706.03762"
    download = AsyncMock(return_value=b"%PDF-mock")
    monkeypatch.setattr("shed_agent.RAG.ingest.knowledge_process.download_file", download)
    reader = Mock(read=AsyncMock(return_value=ReadResult(markdown_content="abstract")))
    doc = Knowledge(id="d", knowledge_base_id="kb", type="file_url", source=url,
                    file_name=file_name, file_type=file_type)
    svc = KnowledgeService(document_reader=reader)
    svc.preflight_reparse_engine(doc, resolve_process_config(KnowledgeBase(id="kb")))
    assert run(svc, doc).markdown_content == "abstract"
    assert download.await_args.args == (url,)
    req, = reader.read.await_args.args
    assert req.file_type == "pdf" and req.file_content == b"%PDF-mock"
    assert req.file_name == (file_name or "1706.03762")


@pytest.mark.parametrize("file_path,file_name,file_type", [
    ("upload.tmp", "study.pdf", "pdf"),
    ("originals/1706.03762v5", "", "pdf"),
    ("originals/1706.03762v5", "study.pdf", ""),
])
def test_storage_key_is_not_an_original_filename(file_path, file_name, file_type):
    files = Mock(get_file=AsyncMock(return_value=b"%PDF-mock"))
    reader = Mock(read=AsyncMock(return_value=ReadResult(markdown_content="body")))
    doc = Knowledge(id="d", knowledge_base_id="kb", file_path=file_path, file_name=file_name, file_type=file_type)
    assert run(KnowledgeService(file_service=files, document_reader=reader), doc).markdown_content == "body"
    assert reader.read.await_args.args[0].file_type == "pdf"


def test_explicit_file_name_and_type_must_still_agree():
    files = Mock(get_file=AsyncMock())
    doc = Knowledge(id="d", knowledge_base_id="kb", file_path="upload.tmp", file_name="paper.md", file_type="pdf")
    assert run(KnowledgeService(file_service=files), doc) is None
    assert "file type mismatch" in doc.error_message
    files.get_file.assert_not_awaited()


def test_managed_path_separators_match_across_task_reader_and_database(tmp_path):
    (tmp_path / "originals").mkdir()
    (tmp_path / "originals/paper.pdf").write_bytes(b"%PDF-mock")
    path = "originals/paper.pdf"
    doc = Knowledge(id="d", knowledge_base_id="kb", file_path=path)
    pool = Mock(fetchval=AsyncMock(return_value=1))

    async def read(req):
        assert req.file_content == b"%PDF-mock"
        doc.file_path = Path(path)
        return ReadResult(markdown_content="body")

    svc = KnowledgeService(document_reader=Mock(read=read), repo=PostgresKnowledgeRepository(pool), storage_root=tmp_path)
    task = DocumentProcessPayload(file_path=Path(path))
    assert run(svc, doc, payload=task).markdown_content == "body"
    doc.file_path = r"originals\paper.pdf"
    assert run(svc, doc, payload=replace(task, file_path=path)).markdown_content == "body"
    doc.file_path = Path(path)
    svc.document_reader = None
    assert run(svc, doc, payload=task) is None and doc.parse_status == "failed"
    assert all(call.args[3] == path for call in pool.fetchval.await_args_list)
    assert "UPDATE knowledges" in pool.fetchval.await_args.args[0]


@pytest.mark.parametrize("kind", ["file_url", "url"])
def test_empty_path_is_absent_for_factory_and_direct_payload(monkeypatch, kind):
    url = "https://papers.example/paper.md"
    doc = Knowledge(id="d", knowledge_base_id="kb", type=kind, source=url, file_path=Path(""))
    task = DocumentProcessPayload.from_knowledge(doc, resolve_process_config(KnowledgeBase(id="kb")))
    assert task.file_path == "" and getattr(task, kind) == url
    download = AsyncMock(return_value=b"# paper")
    monkeypatch.setattr("shed_agent.RAG.ingest.knowledge_process.download_file", download)
    assert run(KnowledgeService(), doc, payload=replace(task, file_path=Path("."))).markdown_content == "# paper"
    download.assert_awaited_once()


@pytest.mark.parametrize("content,digest,reason", [
    (b"", "", "empty"),
    (b"not a pdf", "", "%PDF-"),
    (b"%PDF-mock", "0" * 64, "SHA-256"),
])
def test_invalid_pdf_is_permanent_before_upload(document, monkeypatch, content, digest, reason):
    monkeypatch.setenv("MINERU_API_TOKEN", "mock")
    download = AsyncMock()
    monkeypatch.setattr(mineru_parser, "_download_mineru_zip_async", download)
    document.file_path.write_bytes(content)
    document.file_hash = digest
    tracer = Mock()
    assert run(KnowledgeService(tracer=tracer), document, last=False) is None
    assert document.parse_status == "failed" and reason in document.error_message
    output, error = tracer.start_span.return_value.finish.call_args.args
    assert output["error_code"] == "DOCREADER_PARSE_FAILED" and not error.retryable and not error.will_retry
    download.assert_not_awaited()


def test_wrapped_mineru_transport_error_still_retries(document):
    error = PDFParseError("MinerU transport failure")
    error.__cause__ = httpx.ReadTimeout("timeout")
    reader = Mock(read=AsyncMock(side_effect=error))
    with pytest.raises(DocReaderError) as caught:
        run(KnowledgeService(document_reader=reader), document, last=False)
    assert caught.value.code == DocReaderErrorCode.TIMEOUT and caught.value.will_retry
    assert document.parse_status == ParseStatus.PROCESSING


def test_file_url_uses_existing_download_and_type_gate(monkeypatch):
    download = AsyncMock(return_value=b"# Study")
    monkeypatch.setattr("shed_agent.RAG.ingest.knowledge_process.download_file", download)
    doc = Knowledge(id="d", knowledge_base_id="kb")
    task = DocumentProcessPayload(file_url="https://papers.example/doc.md?key=signature")
    result = run(KnowledgeService(), doc, payload=task)
    assert result.markdown_content == "# Study" and result.source_blocks
    assert run(KnowledgeService(), doc, payload=replace(task, file_url="https://papers.example/a.html")) is None
    assert download.await_count == 1


def test_downloaded_source_with_original_url_uses_disk(tmp_path, monkeypatch):
    path = tmp_path / "download.md"
    path.write_bytes(b"# local")
    download = AsyncMock()
    monkeypatch.setattr("shed_agent.RAG.ingest.knowledge_process.download_file", download)
    doc = Knowledge(id="d", knowledge_base_id="kb", file_path=path)
    payload = DocumentProcessPayload(file_url="https://papers.example/paper.md", file_path=path)
    assert run(KnowledgeService(), doc, payload=payload).markdown_content == "# local"
    download.assert_not_awaited()


def test_disabled_engine_and_unsafe_override_do_not_reach_file_reader(document):
    files = Mock(get_file=AsyncMock())
    reader = Mock(read=AsyncMock())
    svc = KnowledgeService(document_reader=reader, file_service=files)
    document.set_process_overrides(KnowledgeProcessOverrides(
        parser_engine_rules=(ParserEngineRule(file_types=("pdf",), engine="pymupdf"),),
    ))
    assert run(svc, document) is None and document.parse_status == "failed"
    document.set_process_overrides(KnowledgeProcessOverrides(parser_engine_overrides={"mineru_base_url": "http://x"}))
    assert run(svc, document) is None and "override" in document.error_message
    document.file_path = "local://../outside.pdf"
    document.set_process_overrides(None)
    assert run(KnowledgeService(document_reader=reader), document) is None
    assert "outside" in document.error_message
    files.get_file.assert_not_awaited()
    reader.read.assert_not_awaited()


@pytest.mark.parametrize("last", [False, True])
@pytest.mark.parametrize("case,code,retryable", [
    ("reader missing", "DOCREADER_UNAVAILABLE", False),
    ("parser error", "DOCREADER_PARSE_FAILED", False),
    ("resource limit", "DOCREADER_PARSE_FAILED", False),
    ("no result", "DOCREADER_PARSE_FAILED", True),
    ("file missing", "DOCREADER_PARSE_FAILED", True),
    ("disconnected", "DOCREADER_UNAVAILABLE", True),
    ("timed out", "DOCREADER_TIMEOUT", True),
])
def test_failure_span_matches_task_outcome(document, case, code, retryable, last):
    reader = Mock(read=AsyncMock(return_value=None))
    if case == "reader missing":
        reader = None
    elif case == "parser error":
        reader.read.return_value = ReadResult(error="rejected\x00")
    elif case == "resource limit":
        reader.read.side_effect = mineru_parser.MinerUResourceLimit("too large")
    elif case == "file missing":
        document.file_path = "missing.pdf"
    elif case == "disconnected":
        reader.read.side_effect = ConnectionError("disconnected")
    elif case == "timed out":
        reader.read.side_effect = mineru_parser.MinerUPollTimeout("slow")
    tracer = Mock()
    service = KnowledgeService(document_reader=reader, tracer=tracer)
    if retryable:
        with pytest.raises(DocReaderError) as info:
            run(service, document, last=last)
        assert info.value.code == code and info.value.will_retry is (not last)
    else:
        assert run(service, document, last=last) is None
    output, error = tracer.start_span.return_value.finish.call_args.args
    assert output["error_code"] == code and error.code == code
    assert output["retryable"] == retryable and output["will_retry"] == (retryable and not last)
    if retryable and not last:
        assert document.parse_status == "processing" and not document.error_message and document.updated_at is None
    else:
        assert document.parse_status == "failed" and document.updated_at is not None
        assert document.error_message and "\x00" not in document.error_message


def test_task_timeout_and_cancellation_are_distinct(document):
    async def slow(req):
        await asyncio.sleep(5)

    reader = Mock(read=slow)
    with pytest.raises(DocReaderError, match="docreader call timeout") as err:
        run(KnowledgeService(document_reader=reader, docreader_call_timeout=0.01), document, last=False)
    assert err.value.code == DocReaderErrorCode.TIMEOUT

    reader.read = AsyncMock(side_effect=asyncio.CancelledError)
    with pytest.raises(asyncio.CancelledError):
        run(KnowledgeService(document_reader=reader), document)
    assert document.parse_status == "processing"
    failure = PDFParseError("connection interrupted")
    failure.__cause__ = httpx.ReadTimeout("timeout")
    assert doc_reader_failure(failure)[0] == DocReaderErrorCode.TIMEOUT


@pytest.mark.parametrize("outcome", [ReadResult(markdown_content="old"), ReadResult(error="old"), ConnectionError()])
def test_replaced_source_does_not_retry_or_overwrite(document, outcome):
    async def read(req):
        document.file_path = "replacement.pdf"
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    assert run(KnowledgeService(document_reader=Mock(read=read)), document) is None
    assert document.parse_status == "processing" and not document.error_message


def test_postgres_conditional_failure_and_secret_redaction(document):
    pool = Mock(fetchval=AsyncMock(side_effect=[1, None]))
    reader = Mock(read=AsyncMock(return_value=ReadResult(error="bad my-secret https://cloud.test/p?sig=abcd")))
    svc = KnowledgeService(repo=PostgresKnowledgeRepository(pool), document_reader=reader,
                           parser_engine_overrides={"mineru_api_key": "my-secret"})
    assert run(svc, document) is None
    assert document.parse_status == "processing"
    sql, kid, kb, path, digest, msg, now = pool.fetchval.await_args.args
    assert "UPDATE knowledges" in sql and "file_path" in sql and "deleted_at IS NULL" in sql
    assert (kid, kb, path) == ("d", "kb", str(document.file_path))
    assert "my-secret" not in msg and "abcd" not in msg


def test_tracer_failure_is_not_a_parse_failure(document):
    reader = Mock(read=AsyncMock(return_value=ReadResult(markdown_content="body")))
    tracer = Mock()
    tracer.start_span.side_effect = OSError()
    assert run(KnowledgeService(document_reader=reader, tracer=tracer), document) == sanitize_read_result(
        reader.read.return_value,
    )


def test_reparse_preflight_uses_the_same_engine_and_override_gate(document):
    files = Mock(get_file=AsyncMock())
    reader = Mock(read=AsyncMock())
    svc = KnowledgeService(file_service=files, document_reader=reader)
    kb = KnowledgeBase(id="kb")
    eff = resolve_process_config(kb)
    svc.preflight_reparse_engine(document, eff)
    document.set_process_overrides(KnowledgeProcessOverrides(parser_engine_overrides={"mineru_cloud_enable_ocr": "?"}))
    with pytest.raises(ValueError, match="boolean"):
        svc.preflight_reparse_engine(document, eff)
    assert document.parse_status == "processing"
    assert run(svc, document, last=False) is None and document.parse_status == "failed"
    files.get_file.assert_not_awaited()
    reader.read.assert_not_awaited()


def test_repository_error_is_propagated_and_span_is_closed(document):
    pool = Mock(fetchval=AsyncMock(side_effect=[1, OSError("write failed")]))
    tracer = Mock()
    svc = KnowledgeService(repo=PostgresKnowledgeRepository(pool), document_reader=None, tracer=tracer)
    with pytest.raises(OSError, match="write failed"):
        run(svc, document)
    assert document.parse_status == "processing" and not document.error_message
    tracer.start_span.return_value.finish.assert_called_once()


def test_repo_success_does_not_overwrite_locally_replaced_record(document):
    async def update(snapshot, message, now):
        document.file_path = "replacement.pdf"
        return True

    repo = Mock(is_current=AsyncMock(return_value=True), mark_failed_if_current=update)
    assert run(KnowledgeService(repo=repo, document_reader=None), document) is None
    assert document.parse_status == "processing" and not document.error_message


def test_missing_mineru_token_is_permanent(document, monkeypatch, tmp_path):
    monkeypatch.setenv("MINERU_API_TOKEN", "")
    download = AsyncMock()
    monkeypatch.setattr(mineru_parser, "_download_mineru_zip_async", download)
    assert run(KnowledgeService(storage_root=tmp_path), document, last=False) is None
    assert document.parse_status == "failed" and "API key" in document.error_message
    download.assert_not_awaited()


def test_cancelled_stale_and_wrong_owner_tasks_do_not_read(document):
    reader = Mock(read=AsyncMock())
    svc = KnowledgeService(document_reader=reader)
    with pytest.raises(ValueError, match="does not match"):
        run(svc, document, payload=DocumentProcessPayload(knowledge_id="unrelated", file_path=document.file_path))
    assert run(svc, document, payload=DocumentProcessPayload(file_path="old.pdf")) is None
    document.parse_status = ParseStatus.CANCELLED
    assert run(svc, document) is None
    reader.read.assert_not_awaited()
