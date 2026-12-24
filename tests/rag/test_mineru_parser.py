from __future__ import annotations

import asyncio
import io
import json
import zipfile
from dataclasses import asdict
from hashlib import sha256

import httpx
import pytest
from PIL import Image

from shed_agent.RAG import MinerUSettings, PDFParserSettings, RagSettings
from shed_agent.RAG.ingest import (
    EmptyPDFError,
    EncryptedPDFError,
    PDFParseError,
    PDFParseOptions,
    build_prepared_document_from_mineru_zip,
    parse_pdf,
    parse_pdf_async,
    parse_pdf_mineru,
    parse_pdf_mineru_async,
    resolve_mineru_settings,
    resolve_parser_backend,
)
from shed_agent.RAG.retrieval.knowledge_image_reader import _read_local
from shed_agent.RAG.retrieval.postgres_search_result_repository import _read_locator

pymupdf = pytest.importorskip("pymupdf")


def _sample_pdf_bytes(text: str = "Hello academic paper.") -> bytes:
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        page.insert_text((45, 80), text, fontsize=14)
        return doc.tobytes()


def _png_bytes(color: tuple[int, int, int] = (30, 120, 210)) -> bytes:
    with Image.new("RGB", (120, 80), color) as img:
        with io.BytesIO() as buf:
            img.save(buf, format="PNG")
            return buf.getvalue()


def _webp_bytes(color: tuple[int, int, int] = (200, 80, 50)) -> bytes:
    with Image.new("RGB", (100, 60), color) as img:
        with io.BytesIO() as buf:
            img.save(buf, format="WEBP")
            return buf.getvalue()


def _build_zip(files: dict[str, bytes | str]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for name, content in files.items():
            zf.writestr(name, content.encode("utf-8") if isinstance(content, str) else content)
    return buf.getvalue()


def _assert_coordinates(result) -> None:
    previous = 0
    for block in result.source_blocks:
        assert previous <= block.start < block.end <= len(result.markdown)
        assert result.markdown[previous:block.start] == ("\n\n" if previous else "")
        locator = block.locator
        assert locator.mapping == "exact"
        assert locator.source_hash == result.file_hash
        assert _read_locator(json.loads(json.dumps(asdict(locator)))) == locator
        if locator.bbox is not None:
            x0, y0, x1, y1 = locator.bbox
            assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1
        previous = block.end
    assert previous == len(result.markdown)


def test_settings_default_and_priority(tmp_path, monkeypatch):
    # 默认主力为 mineru，显式 environ={} 不会读取宿主硬盘上的 .env
    default_cfg = PDFParserSettings.from_env({})
    assert default_cfg.backend == "mineru"
    assert default_cfg.mineru.base_url == "https://mineru.net/api/v4"
    assert default_cfg.mineru.model_version == "vlm"
    assert default_cfg.mineru.api_token == ""

    env_file = tmp_path / ".env"
    env_file.write_text(
        "PDF_PARSER_BACKEND=pymupdf\n"
        "MINERU_API_TOKEN=sk-from-file\n"
        "MINERU_MODEL_VERSION=pipeline\n",
        encoding="utf-8",
    )
    file_cfg = PDFParserSettings.from_env({}, env_file=env_file)
    assert file_cfg.backend == "pymupdf"
    assert file_cfg.mineru.api_token == "sk-from-file"
    assert file_cfg.mineru.model_version == "pipeline"
    assert "sk-from-file" not in repr(file_cfg)

    # 进程环境覆盖 .env 文件
    override_cfg = PDFParserSettings.from_env(
        {"PDF_PARSER_BACKEND": "mineru", "MINERU_API_TOKEN": "sk-from-env"},
        env_file=env_file,
    )
    assert override_cfg.backend == "mineru"
    assert override_cfg.mineru.api_token == "sk-from-env"

    # options.parser 显式开关优先级最高
    monkeypatch.setenv("PDF_PARSER_BACKEND", "mineru")
    assert resolve_parser_backend(PDFParseOptions()) == "mineru"
    assert resolve_parser_backend(PDFParseOptions(parser="pymupdf")) == "pymupdf"
    monkeypatch.setenv("PDF_PARSER_BACKEND", "pymupdf")
    assert resolve_parser_backend(PDFParseOptions()) == "pymupdf"
    assert resolve_parser_backend(PDFParseOptions(parser="mineru")) == "mineru"

    # Token 脱敏不进入 options repr
    opts = PDFParseOptions(mineru_api_token="sk-secret-token")
    assert "sk-secret-token" not in repr(opts)


def test_configured_env_file_is_explicit_and_does_not_override_isolation(tmp_path, monkeypatch):
    monkeypatch.setenv("SHED_RAG_ENV_FILE", "relative.env")
    with pytest.raises(ValueError, match="SHED_RAG_ENV_FILE"):
        PDFParserSettings.from_env()
    assert PDFParserSettings.from_env({}) == PDFParserSettings()
    assert RagSettings.from_env({}).pdf_parser == PDFParserSettings()
    monkeypatch.setenv("PDF_PARSER_BACKEND", "mineru")
    assert PDFParserSettings.from_env(auto_discover=False).backend == "mineru"
    monkeypatch.setenv("SHED_RAG_ENV_FILE", str(tmp_path / "missing.env"))
    with pytest.raises(FileNotFoundError):
        PDFParserSettings.from_env()
    explicit = tmp_path / "explicit.env"
    explicit.write_text("MINERU_MODEL_VERSION=pipeline\n", encoding="utf-8")
    monkeypatch.delenv("MINERU_MODEL_VERSION", raising=False)
    assert PDFParserSettings.from_env(env_file=explicit).mineru.model_version == "pipeline"


def test_settings_validation_errors():
    with pytest.raises(ValueError, match="PDF_PARSER_BACKEND"):
        PDFParserSettings.from_env({"PDF_PARSER_BACKEND": "unknown"})
    with pytest.raises(ValueError, match="MINERU_API_BASE_URL"):
        MinerUSettings(base_url="ftp://mineru.net/api/v4")
    with pytest.raises(ValueError, match="parser must be"):
        PDFParseOptions(parser="invalid")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="PDF_PARSER_BACKEND"):
        RagSettings.from_env({"PDF_PARSER_BACKEND": "invalid"})


def test_missing_mineru_token_raises_actionable_error(tmp_path, monkeypatch):
    empty_env = tmp_path / "empty.env"
    empty_env.write_text("PDF_PARSER_BACKEND=mineru\n", encoding="utf-8")
    monkeypatch.delenv("MINERU_API_TOKEN", raising=False)
    monkeypatch.delenv("PDF_PARSER_BACKEND", raising=False)
    with pytest.raises(PDFParseError, match="MINERU_API_TOKEN"):
        resolve_mineru_settings(PDFParseOptions(mineru_env_file=empty_env))


def test_mineru_content_list_assembly_headings_images_and_filters(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_STORAGE_BASE_DIR", str(tmp_path))
    pdf_bytes = _sample_pdf_bytes("Attention Is All You Need")
    digest = sha256(pdf_bytes).hexdigest()

    fig_png = _png_bytes((15, 110, 220))
    chart_webp = _webp_bytes((220, 60, 40))
    table_png = _png_bytes((80, 180, 90))

    content_list = [
        {"type": "aside_text", "text": "arXiv:1706.03762v7 [cs.CL]", "bbox": [20, 200, 50, 700], "page_idx": 0},
        {"type": "text", "text": "Attention Is All You Need", "text_level": 1, "bbox": [300, 150, 700, 210], "page_idx": 0},
        {"type": "text", "text": "Abstract", "text_level": 2, "bbox": [450, 260, 550, 290], "page_idx": 0},
        {"type": "text", "text": "We propose the Transformer architecture.", "bbox": [180, 310, 820, 380], "page_idx": 0},
        {"type": "page_number", "text": "1", "bbox": [490, 930, 510, 950], "page_idx": 0},
        {"type": "text", "text": "3 Model Architecture", "text_level": 2, "bbox": [180, 100, 500, 130], "page_idx": 1},
        {"type": "text", "text": "3.1 Encoder and Decoder Stacks", "text_level": 2, "bbox": [180, 150, 600, 180], "page_idx": 1},
        {"type": "text", "text": "3.2.1 Scaled Dot-Product Attention", "text_level": 2, "bbox": [180, 200, 620, 230], "page_idx": 1},
        {"type": "equation", "text": r"\operatorname{Attention}(Q,K,V)=\operatorname{softmax}(\frac{QK^T}{\sqrt{d_k}})V", "bbox": [300, 250, 700, 310], "page_idx": 1},
        {
            "type": "image",
            "img_path": "images/fig-1-arch.png",
            "image_caption": ["Figure 1: Transformer architecture."],
            "image_footnote": [],
            "bbox": [250, 340, 750, 620],
            "page_idx": 1,
        },
        {
            "type": "table",
            "table_caption": ["Table 1: Complexity comparison."],
            "table_body": "<table><tr><td>Layer</td><td>Complexity</td></tr><tr><td>Self-Attention</td><td>$O(n^2 d)$</td></tr></table>",
            "table_footnote": ["Note: n is sequence length."],
            "bbox": [180, 640, 820, 790],
            "page_idx": 1,
        },
        {
            "type": "table",
            "img_path": "images/table_fallback.png",
            "table_caption": ["Table 2: Image fallback table."],
            "table_body": "",
            "bbox": [180, 800, 820, 900],
            "page_idx": 1,
        },
        {"type": "text", "text": "References", "text_level": 2, "bbox": [180, 100, 350, 130], "page_idx": 2},
        {"type": "ref_text", "text": "[1] Bahdanau et al. Neural Machine Translation.", "bbox": [180, 150, 820, 200], "page_idx": 2},
        {
            "type": "chart",
            "img_path": "images/viz-attn.webp",
            "chart_caption": ["Attention Visualizations", "Figure 3: Attention heads."],
            "bbox": [190, 120, 810, 600],
            "page_idx": 3,
        },
    ]
    zip_bytes = _build_zip({
        "abc_content_list.json": json.dumps(content_list),
        "full.md": "# Fallback",
        "layout.json": json.dumps({"pdf_info": [{}, {}, {}, {}], "_version_name": "v2.5", "_backend": "vlm"}),
        "images/fig-1-arch.png": fig_png,
        "images/table_fallback.png": table_png,
        "images/viz-attn.webp": chart_webp,
    })

    # 默认过滤 References 和 Appendix（含参考文献后补充可视化图页）
    doc = build_prepared_document_from_mineru_zip(
        pdf_bytes, digest, zip_bytes, PDFParseOptions(), batch_id="batch-1", model_version="vlm",
    )
    assert doc.metadata["parser"] == "mineru"
    assert doc.metadata["title"] == "Attention Is All You Need"
    assert doc.metadata["page_count"] == 4
    assert doc.metadata["mineru_batch_id"] == "batch-1"
    assert "# Attention Is All You Need" in doc.markdown
    assert "## 3 Model Architecture" in doc.markdown
    assert "### 3.1 Encoder and Decoder Stacks" in doc.markdown
    assert "#### 3.2.1 Scaled Dot-Product Attention" in doc.markdown
    assert "$$\n\\operatorname{Attention}" in doc.markdown
    assert "<table><tr><td>Layer</td>" in doc.markdown
    assert "arXiv:1706.03762" not in doc.markdown
    assert "References" not in doc.markdown
    assert "Bahdanau" not in doc.markdown
    assert "Figure 3: Attention heads." not in doc.markdown
    assert len(doc.images) == 2
    assert [img.image_source_type for img in doc.images] == ["mineru_figure", "mineru_table"]
    for img in doc.images:
        raw = _read_local(img.serving_url.removeprefix("local://"))
        assert sha256(raw).hexdigest() == img.sha256
    _assert_coordinates(doc)

    # 开启保留附录（exclude_appendix=False），仍过滤 References 但保留后续补充图（并验证 WEBP -> JPEG 转码）
    with_appendix = build_prepared_document_from_mineru_zip(
        pdf_bytes,
        digest,
        zip_bytes,
        PDFParseOptions(exclude_appendix=False),
        batch_id="batch-1",
        model_version="vlm",
    )
    assert "Bahdanau" not in with_appendix.markdown
    assert "Figure 3: Attention heads." in with_appendix.markdown
    assert len(with_appendix.images) == 3
    chart_img = with_appendix.images[2]
    assert chart_img.image_source_type == "mineru_chart"
    assert chart_img.mime_type == "image/jpeg"
    chart_bytes = _read_local(chart_img.serving_url.removeprefix("local://"))
    with Image.open(io.BytesIO(chart_bytes)) as parsed_img:
        assert parsed_img.format == "JPEG"
    _assert_coordinates(with_appendix)


def test_mineru_full_md_fallback_when_content_list_absent(tmp_path):
    pdf_bytes = _sample_pdf_bytes("Fallback Doc")
    digest = sha256(pdf_bytes).hexdigest()
    zip_bytes = _build_zip({
        "full.md": "# Fallback Title\n\nIntro paragraph.\n\n![diagram](images/sample_fig.png)\n",
        "images/sample_fig.png": _png_bytes(),
    })
    doc = build_prepared_document_from_mineru_zip(
        pdf_bytes, digest, zip_bytes, PDFParseOptions(), storage_root=tmp_path,
    )
    assert doc.metadata["assembly_mode"] == "full_md"
    assert doc.metadata["title"] == "Fallback Title"
    assert len(doc.images) == 1
    assert doc.images[0].serving_url in doc.markdown
    _assert_coordinates(doc)


def test_mineru_sync_and_async_http_flow_and_branch_switch(tmp_path, monkeypatch):
    pdf_bytes = _sample_pdf_bytes("End to end test paper")
    digest = sha256(pdf_bytes).hexdigest()
    zip_bytes = _build_zip({
        "doc_content_list.json": json.dumps([
            {"type": "text", "text": "End to End Paper", "text_level": 1, "bbox": [200, 100, 800, 150], "page_idx": 0},
            {"type": "text", "text": "Body parsed by MinerU.", "bbox": [100, 200, 900, 300], "page_idx": 0},
        ]),
        "layout.json": json.dumps({"pdf_info": [{}]}),
    })

    calls: list[tuple[str, str]] = []
    poll_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal poll_count
        calls.append((request.method, str(request.url)))
        if request.method == "POST" and str(request.url) == "https://mock.mineru.test/api/v4/file-urls/batch":
            assert request.headers["Authorization"] == "Bearer sk-unit-test"
            body = json.loads(request.content.decode("utf-8"))
            assert body["model_version"] == "vlm"
            assert body["enable_formula"] is True
            assert body["enable_table"] is True
            assert len(body["files"]) == 1
            return httpx.Response(200, json={
                "code": 0,
                "msg": "ok",
                "data": {"batch_id": "b-123", "file_urls": ["https://oss.mock.test/upload/doc.pdf?sig=1"]},
            })
        if request.method == "PUT" and str(request.url) == "https://oss.mock.test/upload/doc.pdf?sig=1":
            # 确认不会把 MinerU Authorization 泄漏或破坏 OSS 预签名
            assert "authorization" not in {k.lower() for k in request.headers}
            assert request.content == pdf_bytes
            return httpx.Response(200)
        if request.method == "GET" and str(request.url) == "https://mock.mineru.test/api/v4/extract-results/batch/b-123":
            assert request.headers["Authorization"] == "Bearer sk-unit-test"
            poll_count += 1
            state = "running" if poll_count == 1 else "done"
            item = {"data_id": f"shed_{digest[:16]}", "file_name": "paper.pdf", "state": state, "err_msg": ""}
            if state == "done":
                item["full_zip_url"] = "https://cdn.mock.test/result/b-123.zip"
            return httpx.Response(200, json={"code": 0, "msg": "ok", "data": {"batch_id": "b-123", "extract_result": [item]}})
        if request.method == "GET" and str(request.url) == "https://cdn.mock.test/result/b-123.zip":
            assert "authorization" not in {k.lower() for k in request.headers}
            return httpx.Response(200, content=zip_bytes)
        raise AssertionError(f"unexpected request: {request.method} {request.url}")

    options = PDFParseOptions(
        parser="mineru",
        mineru_api_token="sk-unit-test",
        mineru_base_url="https://mock.mineru.test/api/v4",
        mineru_poll_interval_sec=0.001,
        mineru_timeout_sec=5.0,
    )

    with httpx.Client(transport=httpx.MockTransport(handler)) as sync_client:
        sync_doc = parse_pdf_mineru(pdf_bytes, options, storage_root=tmp_path, client=sync_client)
    assert sync_doc.metadata["parser"] == "mineru"
    assert "# End to End Paper" in sync_doc.markdown
    assert "Body parsed by MinerU." in sync_doc.markdown
    assert poll_count == 2
    _assert_coordinates(sync_doc)

    poll_count = 0

    async def run_async():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as async_client:
            return await parse_pdf_mineru_async(pdf_bytes, options, storage_root=tmp_path, client=async_client)

    async_doc = asyncio.run(run_async())
    assert async_doc == sync_doc

    # 通过统一入口 parse_pdf 与分支开关切换至原有 PyMuPDF 引擎
    monkeypatch.setenv("PDF_PARSER_BACKEND", "mineru")
    pymupdf_doc = parse_pdf(pdf_bytes, PDFParseOptions(parser="pymupdf"), storage_root=tmp_path)
    assert pymupdf_doc.metadata["parser"] == "pymupdf"
    assert "End to end test paper" in pymupdf_doc.markdown

    # 统一入口 parse_pdf_async 默认（mineru）路由到 parse_pdf_mineru_async
    called_async = False

    async def fake_mineru_async(source, opts, *, file_hash=None, storage_root=None, client=None):
        nonlocal called_async
        called_async = True
        return sync_doc

    monkeypatch.setattr("shed_agent.RAG.ingest.mineru_parser.parse_pdf_mineru_async", fake_mineru_async)
    routed = asyncio.run(parse_pdf_async(pdf_bytes, storage_root=tmp_path))
    assert called_async is True and routed == sync_doc


def test_mineru_error_handling_and_prevalidation(tmp_path):
    pdf_bytes = _sample_pdf_bytes("Failure test")
    options = PDFParseOptions(
        parser="mineru",
        mineru_api_token="sk-unit-test",
        mineru_base_url="https://mock.mineru.test/api/v4",
        mineru_poll_interval_sec=0.001,
        mineru_timeout_sec=0.02,
    )

    # 1. 空页/加密 PDF 在本地预检即被拦截，不发起网络请求
    with pymupdf.open() as doc:
        doc.new_page().insert_text((30, 60), "Secret")
        encrypted = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="pw", owner_pw="owner")
    with pytest.raises(EncryptedPDFError):
        parse_pdf_mineru(encrypted, options, storage_root=tmp_path)

    with pytest.raises(PDFParseError, match="SHA-256"):
        parse_pdf_mineru(pdf_bytes, options, file_hash="0" * 64, storage_root=tmp_path)

    # 2. MinerU 任务返回 failed
    def fail_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"code": 0, "data": {"batch_id": "b-fail", "file_urls": ["https://oss.mock/u"]}})
        if request.method == "PUT":
            return httpx.Response(200)
        return httpx.Response(200, json={
            "code": 0,
            "data": {"extract_result": [{"state": "failed", "err_msg": "corrupt layout"}]},
        })

    with httpx.Client(transport=httpx.MockTransport(fail_handler)) as client:
        with pytest.raises(PDFParseError, match="corrupt layout"):
            parse_pdf_mineru(pdf_bytes, options, storage_root=tmp_path, client=client)

    # 3. 轮询超时
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"code": 0, "data": {"batch_id": "b-slow", "file_urls": ["https://oss.mock/u"]}})
        if request.method == "PUT":
            return httpx.Response(200)
        return httpx.Response(200, json={"code": 0, "data": {"extract_result": [{"state": "running"}]}})

    with httpx.Client(transport=httpx.MockTransport(timeout_handler)) as client:
        with pytest.raises(PDFParseError, match="超时"):
            parse_pdf_mineru(pdf_bytes, options, storage_root=tmp_path, client=client)

    # 4. 损坏 ZIP
    with pytest.raises(PDFParseError, match="压缩包损坏"):
        build_prepared_document_from_mineru_zip(
            pdf_bytes, sha256(pdf_bytes).hexdigest(), b"not-a-zip", options, storage_root=tmp_path,
        )

    # 5. 空 PDF 字节检查 EmptyPDFError 导出可用
    assert issubclass(EmptyPDFError, PDFParseError)
