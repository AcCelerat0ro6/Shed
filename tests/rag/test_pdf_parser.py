from __future__ import annotations

import asyncio
import base64
import io
import json
import re
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

pymupdf = pytest.importorskip("pymupdf")

from shed_agent.RAG.ingest import (  # noqa: E402
    EmptyPDFError,
    EncryptedPDFError,
    PDFParseError,
    PDFParseOptions,
    parse_pdf,
    parse_pdf_async,
)
from shed_agent.RAG.ingest import image_filters, pdf_backend  # noqa: E402
from shed_agent.RAG.ingest.image_filters import EmbeddedCandidate, select_embedded_images  # noqa: E402
from shed_agent.RAG.ingest.inline_images import has_unresolved_inline_image  # noqa: E402
from shed_agent.RAG.ingest.models import SourceBlock  # noqa: E402
from shed_agent.RAG.ingest.source_remap import _normalized_markdown, remap_blocks_by_lines  # noqa: E402
from shed_agent.RAG.ingest.text_cleaner import (  # noqa: E402
    FIGURE_CAPTION,
    TextBlock,
    TextLine,
    _section_match,
    _visual_level,
    figure_region,
    is_table_caption,
    sanitize_block_text,
)
from shed_agent.RAG.retrieval.knowledge_image_reader import _read_local  # noqa: E402
from shed_agent.RAG.retrieval.postgres_search_result_repository import _read_locator  # noqa: E402
from shed_agent.RAG.retrieval.search import SourceLocator  # noqa: E402


@pytest.fixture(autouse=True)
def _select_pymupdf_branch_for_legacy_tests(monkeypatch):
    """本测试模块专门验证原有本地 PyMuPDF 解析分支，与默认主力 MinerU 分支隔离。"""
    monkeypatch.setenv("PDF_PARSER_BACKEND", "pymupdf")


def _raster(color, *, transparent=False):
    mode = "RGBA" if transparent else "RGB"
    with Image.new(mode, (150, 120), color) as image:
        if transparent:
            ImageDraw.Draw(image).rectangle((35, 32, 115, 88), fill=(220, 18, 23, 255))
        with io.BytesIO() as output:
            image.save(output, format="PNG")
            return output.getvalue()


def _slices(result):
    return [result.markdown[block.start:block.end] for block in result.source_blocks]


def _assert_coordinates(result):
    previous = 0
    for block in result.source_blocks:
        assert previous <= block.start < block.end <= len(result.markdown)
        assert result.markdown[previous:block.start] == ("\n\n" if previous else "")
        locator = block.locator
        assert locator.mapping == "exact"
        assert locator.source_hash == result.file_hash
        assert _read_locator(json.loads(json.dumps(asdict(locator)))) == locator
        if locator.bbox:
            x0, y0, x1, y1 = locator.bbox
            assert 0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1
        previous = block.end
    assert previous == len(result.markdown)


def test_double_columns_with_full_width_bands_and_overhanging_formula(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        page.insert_text((110, 45), "A Research Paper Spanning Both Columns", fontsize=20)
        page.insert_text((40, 105), "Upper left paragraph.")
        page.insert_text((330, 95), "Upper right paragraph.")
        formula = "x" * 49
        page.insert_text((40, 150), formula)
        assert 305 < page.search_for(formula)[0].x1 < 310
        page.insert_text((40, 185), "Further upper left paragraph.")
        full = "Full-width table spanning both columns with baseline and ablation results."
        page.insert_text((105, 270), full)
        page.insert_text((330, 310), "Lower right paragraph.")
        page.insert_text((40, 370), "Lower left paragraph.")
        result = parse_pdf(doc.tobytes(), storage_root=tmp_path)

    assert _slices(result) == [
        "# A Research Paper Spanning Both Columns", "Upper left paragraph.", formula,
        "Further upper left paragraph.", "Upper right paragraph.", full,
        "Lower left paragraph.", "Lower right paragraph.",
    ]
    _assert_coordinates(result)


def test_rotated_cropped_single_column_uses_display_coordinates(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=400, height=650)
        page.insert_text((65, 130), "First visible sentence.")
        page.insert_text((65, 210), "Second visible sentence.")
        page.insert_text((65, 610), "Outside cropped page.")
        page.set_cropbox(pymupdf.Rect(20, 30, 380, 570))
        page.set_rotation(90)
        data = doc.tobytes()
    result = parse_pdf(data, storage_root=tmp_path)
    assert _slices(result) == ["First visible sentence.", "Second visible sentence."]
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        page = doc[0]
        for block, text in zip(result.source_blocks, _slices(result), strict=True):
            box = page.search_for(text)[0] * page.rotation_matrix
            expected = (box.x0 / page.rect.width, box.y0 / page.rect.height, box.x1 / page.rect.width, box.y1 / page.rect.height)
            assert block.locator.bbox == pytest.approx(expected, abs=0.00005)
    _assert_coordinates(result)


def test_ligatures_controls_and_wrapped_words(tmp_path):
    assert sanitize_block_text("eﬃcient\u00a0work\u00adﬂow\u200b\ud800\r\ntrans-\r\nformer") == "efficient workflow\ntransformer"
    assert sanitize_block_text("Schrö-\ndinger\ntrans\u00ad\nformer") == "Schrödinger\ntransformer"
    with pymupdf.open() as doc:
        page = doc.new_page()
        font = pymupdf.Font("cjk")
        writer = pymupdf.TextWriter(page.rect)
        writer.append((35, 70), "eﬃcient workﬂow", font=font, fontsize=11)
        writer.write_text(page)
        page.insert_text((35, 125), "The trans-\nformer is evaluated.")
        result = parse_pdf(io.BytesIO(doc.tobytes()), storage_root=tmp_path)
    assert "efficient workflow" in result.markdown
    assert "The transformer is evaluated." in result.markdown
    _assert_coordinates(result)


def test_hidden_render_modes_tiny_text_and_white_on_dark(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=450, height=500)
        page.insert_text((30, 50), "Public paper content.")
        page.insert_text((30, 80), "INVISIBLE MODE", render_mode=3)
        page.insert_text((30, 105), "TRANSPARENT TEXT", fill_opacity=0)
        page.insert_text((30, 125), "TINY INJECTION", fontsize=0.5)
        page.insert_text((30, 150), "WHITE INJECTION", color=(1, 1, 1))
        page.insert_text((410, 180), "OFF CROPBOX")
        page.draw_rect((20, 190, 210, 235), color=None, fill=(0.15, 0.15, 0.15))
        page.insert_text((30, 215), "White text on a dark panel.", color=(1, 1, 1))
        page.set_cropbox(pymupdf.Rect(10, 10, 395, 490))
        data = doc.tobytes()
    result = parse_pdf(data, storage_root=tmp_path)
    assert _slices(result) == ["Public paper content.", "White text on a dark panel."]
    unfiltered = parse_pdf(data, PDFParseOptions(filter_hidden_text=False), storage_root=tmp_path)
    assert "INVISIBLE MODE" in unfiltered.markdown and "WHITE INJECTION" in unfiltered.markdown


def test_per_page_classification_and_exact_offsets_after_url_rewrite(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_STORAGE_BASE_DIR", str(tmp_path))
    with pymupdf.open() as doc:
        doc.new_page(width=400, height=500).insert_text((40, 90), "原生正文", fontname="china-s")
        scan = doc.new_page(width=400, height=500)
        scan.insert_image(scan.rect, stream=_raster((80, 120, 140)), keep_proportion=False)
        scan.insert_text((40, 95), "Garbage OCR should never appear.")
        doc.new_page(width=400, height=500)
        sparse = doc.new_page(width=400, height=500)
        sparse.insert_image((0, 0, 200, 200), stream=_raster((100, 80, 90)), keep_proportion=False)
        sparse.insert_text((280, 280), "small")
        doc.new_page(width=400, height=500).insert_text((40, 90), "Text after both image rewrites.")
        data = doc.tobytes()
    original = tmp_path / "source.pdf"
    original.write_bytes(data)
    result = parse_pdf(original, PDFParseOptions(render_max_edge=300), file_hash=sha256(data).hexdigest())
    assert [page["kind"] for page in result.metadata["pages"]] == ["text", "scanned", "text", "scanned", "text"]
    assert "Garbage OCR" not in result.markdown and "small" not in result.markdown
    assert [image.source_locators[0].page for image in result.images] == [2, 4]
    assert all(image.source_locators[0].bbox is None for image in result.images)
    for image in result.images:
        assert image.image_source_type == "scanned_pdf"
        content = _read_local(image.serving_url.removeprefix("local://"))
        assert sha256(content).hexdigest() == image.sha256
        with Image.open(io.BytesIO(content)) as jpeg:
            assert jpeg.format == "JPEG" and max(jpeg.size) <= 300
    assert _slices(result) == [
        "原生正文", *(f"![page_{i}.jpg]({image.serving_url})" for i, image in zip((2, 4), result.images, strict=True)),
        "Text after both image rewrites.",
    ]
    assert (tmp_path / result.metadata["original_path"]).read_bytes() == data
    assert parse_pdf(data, PDFParseOptions(render_max_edge=300)) == result
    assert len(list((tmp_path / "originals").glob("*.pdf"))) == 1
    _assert_coordinates(result)


def test_repeating_edges_arxiv_and_academic_sections(tmp_path):
    with pymupdf.open() as doc:
        for i in range(5):
            page = doc.new_page(width=420, height=600)
            page.insert_text((35, 32), "Repeating header" if i < 3 else "Other header")
            page.insert_text((35, 68), "arXiv:2401.00001 [cs.CL]")
            page.insert_text((35, 95), f"{i + 8}")
            if i == 0:
                page.insert_text((35, 135), "1. Introduction")
                page.insert_text((35, 165), "The main experiment is conducted on an audited corpus.")
                page.insert_text((35, 200), "3.2 Method")
                page.insert_text((35, 235), "Baseline scores\n71\n72\n73")
                page.insert_text((35, 330), "Other header")
            if i == 3:
                page.insert_text((35, 140), "References")
                page.insert_text((35, 170), "The excluded bibliography entry.")
            if i == 4:
                page.insert_text((35, 140), "References continued on a new page.")
                page.insert_text((35, 185), "Appendix A")
                page.insert_text((35, 220), "Supplemental discussion of the dataset.")
            page.insert_text((35, 560), "Repeating footer")
        data = doc.tobytes()
    result = parse_pdf(data, storage_root=tmp_path)
    assert "Repeating header" not in result.markdown and "Repeating footer" not in result.markdown
    assert "arXiv" not in result.markdown and not re.search(r"^(?:8|9|10|11|12)$", result.markdown, re.M)
    assert "## 1. Introduction" in result.markdown and "### 3.2 Method" in result.markdown
    assert "Baseline scores\n71\n72\n73" in result.markdown
    assert "Other header" in result.markdown
    assert "References" not in result.markdown and "Appendix" not in result.markdown
    with_appendix = parse_pdf(data, PDFParseOptions(exclude_appendix=False), storage_root=tmp_path)
    assert "## Appendix A" in with_appendix.markdown and "Supplemental discussion" in with_appendix.markdown
    assert "excluded bibliography" not in with_appendix.markdown


def test_embedded_soft_mask_vector_figures_and_table_protection(tmp_path):
    with pymupdf.open() as doc:
        logo = _raster((0, 0, 230))
        for i in range(4):
            page = doc.new_page(width=500, height=750)
            page.insert_image((375, 25, 475, 75), stream=logo, keep_proportion=False)
            page.insert_text((40, 90), f"This is an original page of experiment results {i}.")
            if i == 0:
                page.insert_image((70, 122, 220, 242), stream=_raster((0, 0, 0, 0), transparent=True))
                assert any(image[1] > 0 for image in page.get_images())
                page.draw_polyline([(80, 435), (80, 285), (345, 285), (345, 435), (80, 435)])
                page.draw_polyline([(86, 425), (133, 375), (193, 388), (245, 330), (335, 303)], color=(1, 0, 0))
                page.insert_text((80, 445), "0 2 4 6\n10-layer\n12-layer")
                page.insert_text((80, 510), "Figure 1. Accuracy during training.")
                page.draw_rect((83, 545, 340, 606), color=(0, 0, 0))
                page.insert_text((80, 627), "Baseline 71.2\nAblation 73.6")
                page.insert_text((80, 699), "Fig. 2. Additional measurements.")
        data = doc.tobytes()
    result = parse_pdf(data, PDFParseOptions(extract_embedded_images=True, render_vector_figures=True), storage_root=tmp_path)

    assert result.metadata["embedded_image_count"] == 1
    assert "0 2 4 6" not in result.markdown and "10-layer" not in result.markdown
    assert "Baseline 71.2\nAblation 73.6" in result.markdown
    assert result.metadata["vector_figure_count"] == 2
    bitmap, figure, second = result.images
    with Image.open(tmp_path / bitmap.serving_url.removeprefix("local://")) as jpeg:
        assert all(channel > 235 for channel in jpeg.getpixel((5, 5)))
        r, g, b = jpeg.getpixel((jpeg.width // 2, jpeg.height // 2))
        assert r > 175 and g < 50 and b < 50
    assert figure.image_source_type == second.image_source_type == "pdf_vector_figure"
    assert figure.caption_hint.startswith("Figure 1") and second.caption_hint.startswith("Fig. 2")
    assert second.source_locators[0].bbox[1] > figure.source_locators[0].bbox[3]
    pieces = _slices(result)
    assert figure.serving_url in pieces[pieces.index(figure.caption_hint) - 1]
    assert second.serving_url in pieces[pieces.index(second.caption_hint) - 1]
    _assert_coordinates(result)


def test_embedded_filters_use_ceiling_area_pixel_dedup_and_limit():
    def candidate(page, digest, *, size=100, area=0.02):
        return EmbeddedCandidate(page, 1, (0, 0, 10, 10), size, size, area, digest)

    candidates = [
        candidate(1, "repeat"), candidate(2, "repeat"), candidate(3, "repeat"),
        candidate(1, "small", size=79), candidate(1, "little-area", area=0.009),
        candidate(1, "only-two"), candidate(1, "only-two"), candidate(2, "only-two"),
        candidate(3, "over-cap"),
    ]
    assert select_embedded_images(candidates, 5, PDFParseOptions(embed_max_images=2)) == [candidates[5], candidates[7]]
    assert select_embedded_images(candidates, 5, PDFParseOptions(embed_max_images=0)) == []


def test_figure_caption_fallback_and_embedded_overlap(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=750)
        page.insert_text((50, 55), "These results summarize the outcomes of the controlled experiment.")
        page.insert_text((80, 210), "0 1 2 3\n10-layer\n12-layer")
        page.insert_text((80, 280), "Figure 1. A plot with dispersed paths.")
        page.insert_image((80, 385, 348, 545), stream=_raster((180, 70, 20)), keep_proportion=False)
        page.draw_rect((80, 385, 348, 545))
        page.insert_text((80, 565), "Figure 2. An embedded raster chart.")
        result = parse_pdf(
            doc.tobytes(), PDFParseOptions(extract_embedded_images=True, render_vector_figures=True), storage_root=tmp_path,
        )
    vectors = [image for image in result.images if image.image_source_type == "pdf_vector_figure"]
    assert len(vectors) == 1 and vectors[0].caption_hint.startswith("Figure 1")
    assert result.metadata["embedded_image_count"] == 1
    assert "10-layer" not in result.markdown
    _assert_coordinates(result)


@pytest.mark.parametrize("axis_label", ["Epoch", "Time (s)", "(a) CIFAR-10", "Decoder"])
def test_tight_chart_label_and_caption_share_text_block(tmp_path, axis_label):
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=700)
        body = "We evaluate model accuracy across epochs on CIFAR-10."
        caption = "Figure 1. Convergence curve."
        page.insert_text((45, 62), body)
        page.draw_rect((72, 108, 355, 284))
        page.insert_text((55, 122), "100")
        page.insert_text((57, 260), "0")
        page.insert_text((82, 295), f"{axis_label}\n{caption}")
        assert any(axis_label + "\n" + caption in block[4] for block in page.get_text("blocks"))
        result = parse_pdf(doc.tobytes(), PDFParseOptions(render_vector_figures=True), storage_root=tmp_path)
    assert len(result.images) == 1
    assert _slices(result)[0] == body and _slices(result)[-1] == caption
    assert len(result.source_blocks) == 3
    _assert_coordinates(result)


@pytest.mark.parametrize("layout", ["clustered", "unclustered", "separate_ticks"])
@pytest.mark.parametrize("subplot", [False, True])
def test_chart_footer_with_ticks_and_axis_title_shares_caption_block(tmp_path, monkeypatch, layout, subplot):
    if layout == "unclustered":
        monkeypatch.setattr(pdf_backend, "drawing_clusters", lambda page: ())
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=700)
        body = "We evaluate model accuracy across epochs on CIFAR-10."
        caption = "Figure 1. Convergence curve."
        ticks = "0    20    40    60    80    100"
        page.insert_text((45, 62), body)
        page.draw_rect((75, 105, 390, 275))
        page.insert_text((55, 122), "100", fontsize=10)
        page.insert_text((57, 260), "0", fontsize=10)
        page.insert_text((80, 283 if layout == "separate_ticks" else 288), ticks, fontsize=10)
        page.insert_text((80, 303), "Epoch", fontsize=10)
        if subplot:
            page.insert_text((80, 317), "(a) CIFAR-10", fontsize=10)
        page.insert_text((80, 331 if subplot else 317), caption, fontsize=10)
        last_label = "(a) CIFAR-10" if subplot else "Epoch"
        label_bottom = page.search_for(last_label)[0].y1
        footer = next(block[4] for block in page.get_text("blocks") if caption in block[4])
        assert "Epoch" in footer and last_label in footer
        assert (ticks in footer) == (layout != "separate_ticks")
        result = parse_pdf(
            doc.tobytes(), PDFParseOptions(render_vector_figures=True, detect_headings=False), storage_root=tmp_path,
        )
    assert len(result.images) == 1
    image = result.images[0]
    assert _slices(result) == [body, f"![p1_fig1.jpg]({image.serving_url})", caption]
    assert image.source_locators[0].bbox[3] >= label_bottom / 700 - 0.00005
    _assert_coordinates(result)


def test_chart_footer_scan_stops_at_body_prose_in_same_block(tmp_path):
    paragraph = (
        "0 20 40 60\n"
        "We use these observations because the baseline evaluation is incomplete\n"
        "as explained in\n"
        "Figure 1. The supplementary material provides the remaining results."
    )
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=700)
        page.insert_text((45, 110), paragraph, fontsize=10)
        assert any(paragraph in block[4] for block in page.get_text("blocks"))
        result = parse_pdf(doc.tobytes(), PDFParseOptions(render_vector_figures=True), storage_root=tmp_path)
    assert _slices(result) == [paragraph]
    assert not result.images


@pytest.mark.parametrize("reference", [
    "Figure 1 compares convergence across model depths.", "Figure 1, our method is compared with the baseline.",
    "Figure 1 (a) compares convergence across model depths.", "Fig. 2 (left) shows the convergence results.",
    "Figure 1. In contrast, Table 2 summarizes the speedup.",
])
def test_figure_reference_preserves_the_paragraph_and_does_not_render(tmp_path, reference):
    paragraph = f"Our experiments use the same learning rate for all models.\n{reference}"
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=700)
        page.insert_text((45, 110), "The choice of optimizer follows the settings used throughout this paper.")
        page.insert_text((45, 305), paragraph)
        result = parse_pdf(doc.tobytes(), PDFParseOptions(render_vector_figures=True), storage_root=tmp_path)
    assert _slices(result)[-1] == paragraph
    assert len(result.source_blocks) == 2
    assert not result.images
    _assert_coordinates(result)


def test_caption_without_drawing_or_label_does_not_crop_prose(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=700)
        paragraph = (
            "In 2020 and 2021 we compared model 132 at depths 101, 133, and 172.\n"
            "In 2022 and 2023 we compared model 236 at depths 210, 250, and 280."
        )
        page.insert_text((45, 213), paragraph)
        page.insert_text((45, 308), "Figure 1: A caption with no visible figure.")
        result = parse_pdf(doc.tobytes(), PDFParseOptions(render_vector_figures=True), storage_root=tmp_path)
    assert _slices(result) == [paragraph, "Figure 1: A caption with no visible figure."]
    assert not result.images
    _assert_coordinates(result)


def test_short_line_crop_starts_below_preceding_prose(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=700)
        body = "These experiments use comparable settings for every baseline."
        page.insert_text((50, 238), body)
        body_bottom = page.search_for(body)[0].y1
        page.insert_text((65, 273), "10-layer")
        page.insert_text((70, 318), "Fig. 1 (a) Model depth on the benchmark.")
        result = parse_pdf(doc.tobytes(), PDFParseOptions(render_vector_figures=True), storage_root=tmp_path)
    assert len(result.images) == 1
    assert result.images[0].source_locators[0].bbox[1] >= body_bottom / 700 - 0.00005
    assert _slices(result)[0] == body
    _assert_coordinates(result)


@pytest.mark.parametrize("legend", ["20-layer\n56-layer", "20-layer 56-layer"])
def test_single_column_figure_cleans_right_side_legend(tmp_path, legend):
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=700)
        page.insert_text((45, 72), "We report results from multiple runs to compare the models fairly.")
        page.draw_rect((78, 100, 318, 305))
        page.insert_text((285, 150), legend)
        page.insert_text((80, 345), "Figure 1. Training error on CIFAR-10.", fontsize=9)
        page.insert_text((45, 413), "The results support our hypothesis.")
        result = parse_pdf(doc.tobytes(), PDFParseOptions(render_vector_figures=True), storage_root=tmp_path)
    assert len(result.images) == 1
    assert "20-layer" not in result.markdown and "56-layer" not in result.markdown
    assert _slices(result)[-2:] == ["Figure 1. Training error on CIFAR-10.", "The results support our hypothesis."]
    assert result.images[0].source_locators[0].bbox[2] >= 318 / 500
    _assert_coordinates(result)


def test_external_rewrite_realigns_complete_units_and_rejects_ambiguity():
    entries = ["### 结果", "![plot](images/chart.jpg)", "Ablation 1.5%", "Duplicate phrase", "Removed paragraph"]
    old = "\n\n".join(entries)
    blocks = tuple(SourceBlock(
        start=old.index(text), end=old.index(text) + len(text), locator=SourceLocator(type="pdf", page=i),
    ) for i, text in enumerate(entries, 1))
    new = "Index\n\n## 结果\n\n![plot](local://images/chart.jpg)\n\nAblation 15%\n\nDuplicate phrase\n\nDuplicate phrase"
    mapped = remap_blocks_by_lines(blocks, old, new)
    assert [block.locator.page for block in mapped] == [1, 2]
    assert [new[b.start:b.end].strip() for b in mapped] == ["## 结果", "![plot](local://images/chart.jpg)"]


def test_validation_rolls_back_images_and_preserves_original_on_retry(tmp_path, monkeypatch):
    with pytest.raises(PDFParseError, match="begin"):
        parse_pdf(b"not a PDF", storage_root=tmp_path)
    with pytest.raises(PDFParseError, match="cannot open"):
        parse_pdf(b"%PDF- invalid contents", storage_root=tmp_path)
    with pytest.raises(EmptyPDFError):
        parse_pdf(
            b"%PDF-1.4\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
            b"2 0 obj\n<< /Type /Pages /Kids [] /Count 0 >>\nendobj\n"
            b"trailer\n<< /Root 1 0 R /Size 3 >>\n%%EOF\n",
            storage_root=tmp_path,
        )
    monkeypatch.setenv("MAX_FILE_SIZE_MB", "1")
    with pytest.raises(PDFParseError, match="size limit"):
        parse_pdf(io.BytesIO(b"%PDF-" + b"0" * 1024 * 1024), storage_root=tmp_path)
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=700)
        page.insert_text((30, 45), "This document contains an inline image payload.")
        png_prefix = base64.b64encode(_raster((120, 100, 90))).decode()[:64]
        page.insert_text((30, 85), f"data:image/png;base64,{png_prefix}")
        scan = doc.new_page(width=500, height=700)
        scan.insert_image(scan.rect, stream=_raster((120, 100, 90)), keep_proportion=False)
        data = doc.tobytes()
        encrypted = doc.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="secret", owner_pw="owner")
    with pytest.raises(EncryptedPDFError):
        parse_pdf(encrypted, storage_root=tmp_path)
    with pytest.raises(PDFParseError, match="SHA-256"):
        parse_pdf(data, file_hash="0" * 64, storage_root=tmp_path)
    with pytest.raises(PDFParseError, match="unresolved inline image"):
        parse_pdf(data, storage_root=tmp_path)
    assert not list(tmp_path.rglob("*.jpg")) and not list(tmp_path.rglob("*.pdf")) and not list(tmp_path.rglob("*.tmp"))
    stored = parse_pdf(data, PDFParseOptions(force_scanned=True), storage_root=tmp_path)
    with pytest.raises(PDFParseError, match="unresolved inline image"):
        parse_pdf(data, storage_root=tmp_path)
    assert len(list(tmp_path.rglob("*.jpg"))) == 2
    assert (tmp_path / stored.metadata["original_path"]).exists()


def test_async_process_pool_prepares_same_source_concurrently(tmp_path):
    with pymupdf.open() as doc:
        doc.new_page().insert_text((50, 70), "One immutable hosted original.")
        data = doc.tobytes()

    async def prepare(pool):
        return await asyncio.gather(*(parse_pdf_async(data, executor=pool, storage_root=tmp_path) for _ in range(2)))

    with ProcessPoolExecutor(max_workers=2) as pool:
        first, second = asyncio.run(prepare(pool))
    assert first == second
    assert len(list(Path(tmp_path).rglob("*.pdf"))) == 1


def test_bad_embedded_images_are_isolated_in_both_passes(tmp_path, monkeypatch):
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=710)
        page.insert_text((40, 48), "All visible body text survives bad PDF images.")
        xrefs = [
            page.insert_image((60, y, 190, y + 95), stream=_raster(color))
            for y, color in [(90, (0, 100, 0)), (250, (0, 0, 100)), (420, (180, 0, 0))]
        ]
        raw = doc.tobytes()
    digest = image_filters._embedded_content_hash
    export = pdf_backend.embedded_jpeg

    def failing_digest(doc, xref, image_digest):
        if xref == xrefs[0]:
            raise OSError("bad metadata decoder")
        return digest(doc, xref, image_digest)

    def failing_export(doc, page, xref, bbox, options):
        if xref == xrefs[1]:
            raise Image.UnidentifiedImageError("bad selected image decoder")
        return export(doc, page, xref, bbox, options)

    monkeypatch.setattr(image_filters, "_embedded_content_hash", failing_digest)
    monkeypatch.setattr(pdf_backend, "embedded_jpeg", failing_export)
    result = parse_pdf(raw, PDFParseOptions(extract_embedded_images=True, embed_max_images=1), storage_root=tmp_path)
    assert "All visible body text survives" in result.markdown
    assert len(result.images) == 1
    assert result.images[0].source_locators[0].bbox[1] > 0.5


def test_invalid_vector_clip_is_isolated_from_following_figure(tmp_path, monkeypatch):
    options = PDFParseOptions(render_vector_figures=True)
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=750)
        page.insert_text((40, 46), "The first figure cannot be exported, while the next is valid.")
        for i, y in enumerate((110, 440), 1):
            page.draw_rect((75, y, 330, y + 140))
            page.insert_text((75, y + 160), f"Figure {i}. A clearly captioned research figure.")
        with pytest.raises(ValueError, match="degenerate"):
            pdf_backend.render_jpeg(page, options, (10, 10, 10, 10))
        data = doc.tobytes()
    render = pdf_backend.render_jpeg

    def fail_first(page, options, bbox=None):
        if bbox and bbox[1] < 300:
            raise ValueError("degenerate decoded clip")
        return render(page, options, bbox)

    monkeypatch.setattr(pdf_backend, "render_jpeg", fail_first)
    result = parse_pdf(data, options, storage_root=tmp_path)
    assert [image.caption_hint for image in result.images] == ["Figure 2. A clearly captioned research figure."]
    assert "Figure 1." in result.markdown
    _assert_coordinates(result)


@pytest.mark.parametrize("hard_mask", [False, True])
def test_embedded_alpha_uses_original_pixels_without_page_text(tmp_path, hard_mask):
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=650)
        page.insert_text((45, 55), "A page with a small displayed 150 by 120 illustration.")
        raster = _raster((0, 0, 0, 0), transparent=True)
        if hard_mask:
            with Image.open(io.BytesIO(raster)) as rgba, rgba.convert("RGB") as rgb, io.BytesIO() as buf:
                rgb.save(buf, format="PNG")
                raster = buf.getvalue()
        xref = page.insert_image((70, 105, 170, 185), stream=raster)
        if hard_mask:
            doc.xref_set_key(xref, "Mask", "[0 0 0 0 0 0]")
        page.insert_text((72, 119), "BLACK OVERLAY", fontsize=7)
        result = parse_pdf(
            doc.tobytes(), PDFParseOptions(extract_embedded_images=True, render_dpi=72), storage_root=tmp_path,
        )
    assert len(result.images) == 1
    with Image.open(tmp_path / result.images[0].serving_url.removeprefix("local://")) as jpeg:
        assert jpeg.size == (150, 120)
        with jpeg.crop((0, 0, 120, 27)) as corner:
            assert all(low > 240 for low, _ in corner.getextrema())
        r, g, b = jpeg.getpixel((60, 60))
        assert r > 175 and g < 60 and b < 60


def test_unresolved_inline_guard_distinguishes_markup_literals_and_real_image_data(tmp_path):
    png = base64.b64encode(_raster((100, 100, 100))).decode()
    svg = b'<?xml version="1.0"?>' + b" " * 72 + br'<svg xmlns="http://www.w3.org/2000/svg"></svg>'
    svg_uri = "data:image/svg+xml;base64," + base64.urlsafe_b64encode(svg).decode().rstrip("=")
    uri = f"data:image/png;base64,{png}"
    assert has_unresolved_inline_image(uri)
    assert has_unresolved_inline_image("![image](base64," + png + ")")
    assert has_unresolved_inline_image(svg_uri)
    for example in (
        f"An API example ``{uri}`` inside a paragraph.",
        f"```python\n{uri}\n```", f"> ~~~~\n> {uri}\n> ~~~~", f"<pre>\n{uri}\n</pre>",
        f"    {uri}\n", "data:image/jpeg;base64,<payload>", "data:image/png;base64,example",
    ):
        assert not has_unresolved_inline_image(example)
    assert has_unresolved_inline_image(f"```text\n{uri}\n```\n\n{uri}")
    with pymupdf.open() as doc:
        page = doc.new_page(width=900, height=500)
        page.insert_text((50, 45), "For teaching, write data:image/jpeg;base64,<payload> in the request.")
        page.insert_text((50, 95), f"The inline example is `data:image/png;base64,{png[:64]}`.")
        result = parse_pdf(doc.tobytes(), storage_root=tmp_path)
    assert "<payload>" in result.markdown and png[:64] in result.markdown


def test_inline_image_guard_handles_escaped_ticks_tex_quotes_and_single_line_triple_ticks():
    png = base64.b64encode(_raster((100, 100, 100))).decode()
    uri = f"data:image/png;base64,{png}"
    assert not has_unresolved_inline_image(f"`foo \\` {uri}`")
    assert not has_unresolved_inline_image(f"In LaTeX `quote' notation, pass `{uri}` as an example.")
    assert not has_unresolved_inline_image(f"```{uri}```")
    assert has_unresolved_inline_image(f"In LaTeX `quote' notation, ![img]({uri}) see `foo`.")
    assert has_unresolved_inline_image(f"```code```\n\n![img]({uri})")


def test_inline_image_guard_recognizes_svg_without_xml_entity_processing():
    preamble = b'\xef\xbb\xbf<?xml version="1.0"?>\n<!-- comment -->\n'
    declarations = b'<!DOCTYPE svg [<!ENTITY fragment "<svg xmlns=\'urn:fake\'>">\n<!-- ] > -->]>'

    def uri(payload):
        return "data:image/svg+xml;base64," + base64.b64encode(payload).decode()

    assert has_unresolved_inline_image(uri(preamble + declarations + b'<svg xmlns="http://www.w3.org/2000/svg"/>'))
    assert not has_unresolved_inline_image(uri(preamble + declarations + b'<object>&fragment;</object>'))
    assert not has_unresolved_inline_image(uri(b'<!DOCTYPE svg><svgExample/>'))


@pytest.mark.parametrize("figure", ["raster", "vector", "empty_gap"])
def test_figure_cleanup_keeps_body_lines_before_large_gap(tmp_path, figure):
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=700)
        page.insert_text((40, 60), "We consider two settings")
        page.insert_text((40, 85), "- Batch size: 64")
        if figure == "raster":
            page.insert_image((40, 110, 240, 270), stream=_raster((125, 100, 30)), keep_proportion=False)
        elif figure == "vector":
            page.draw_rect((40, 110, 240, 270), color=(0, 0, 0))
        page.insert_text((40, 295), "Figure 1. Training curve.")
        result = parse_pdf(doc.tobytes(), PDFParseOptions(extract_embedded_images=True), storage_root=tmp_path)

    assert "We consider two settings" in result.markdown
    assert "- Batch size: 64" in result.markdown
    assert "Figure 1. Training curve." in result.markdown
    assert bool(result.images) == (figure == "raster")
    _assert_coordinates(result)


@pytest.mark.parametrize("raster", [True, False])
def test_figure_cleanup_stops_at_nearby_figure_top_and_keeps_list_items(tmp_path, raster):
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=700)
        page.insert_text((40, 120), "Short body above figure")
        if raster:
            page.insert_image((40, 123, 210, 146), stream=_raster((80, 180, 210)), keep_proportion=False)
        else:
            page.draw_rect((40, 123, 210, 146), color=(0, 0, 0))
        page.insert_text((40, 162), "Figure 1. A shallow figure.")
        page.insert_text((40, 312), "(1) Preserved list item")
        page.insert_text((40, 333), "2) Another list item")
        page.insert_text((40, 352), "0 1 2 3")
        page.insert_text((40, 373), "Figure 2. The numeric tick is removable.")
        result = parse_pdf(doc.tobytes(), storage_root=tmp_path)

    assert "Short body above figure" in result.markdown
    assert "(1) Preserved list item" in result.markdown
    assert "2) Another list item" in result.markdown
    assert "0 1 2 3" not in result.markdown


def test_right_column_bitmap_anchors_at_its_caption(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=750)
        page.insert_text((45, 105), "Left column near the bitmap top.")
        page.insert_text((45, 315), "Last block in the left column.")
        page.insert_text((340, 67), "Right column before the bitmap.")
        page.insert_image((340, 100, 552, 242), stream=_raster((145, 100, 127)), keep_proportion=False)
        page.insert_text((340, 270), "Figure 1. Right column caption.")
        result = parse_pdf(doc.tobytes(), PDFParseOptions(extract_embedded_images=True), storage_root=tmp_path)

    uri = result.images[0].serving_url
    parts = _slices(result)
    assert parts[:3] == ["Left column near the bitmap top.", "Last block in the left column.", "Right column before the bitmap."]
    assert uri in parts[3] and parts[4] == "Figure 1. Right column caption."
    _assert_coordinates(result)


def test_left_column_bitmap_without_caption_stays_at_column_end(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=750)
        page.insert_text((45, 58), "Last block in the left column.")
        page.insert_text((340, 83), "Right column starts here.")
        page.insert_text((340, 145), "Second block in the right column.")
        page.insert_image((45, 130, 245, 255), stream=_raster((145, 100, 127)), keep_proportion=False)
        result = parse_pdf(doc.tobytes(), PDFParseOptions(extract_embedded_images=True), storage_root=tmp_path)

    parts = _slices(result)
    assert parts[0] == "Last block in the left column."
    assert result.images[0].serving_url in parts[1] and parts[2] == "Right column starts here."
    _assert_coordinates(result)


def test_title_and_visual_headings_keep_ordinary_sections_and_body_mentions(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=750)
        page.insert_text((110, 30), "Published as a conference paper at ICLR 2024", fontsize=9)
        title = "An Empirical Study of Multimodal Pipelines\nand Their Reference Boundaries"
        page.insert_text((100, 75), title, fontsize=20)
        page.insert_text((55, 163), "IV. Experiments", fontsize=11)
        page.insert_text((55, 203), "3.2 Ablation on Backbone", fontsize=16)
        page.insert_text((55, 238), "Dataset Statistics")
        page.insert_text((55, 275), "L = L_ce + lambda L_kl")
        page.insert_text((55, 302), "Table 2: Main Results")
        page.insert_text((55, 342), "As shown in Figure 1, these numbers support our analysis.")
        page.insert_text((55, 395), "Proof:", fontsize=21)
        page.insert_text((55, 443), "LLM", fontsize=20)
        page.insert_text((55, 490), "Introductory prose continues over several source lines.\nReferences: see [1, 3] for details\nThis sentence follows the in-paragraph reference note.")
        page.insert_text((55, 570), "Appendix: full proofs are in Sec. B")
        page.insert_text((55, 612), "Concluding body paragraph remains present.")
        data = doc.tobytes()
    result = parse_pdf(data, storage_root=tmp_path)
    assert result.metadata["title"] == title.replace("\n", " ")
    assert f"# {result.metadata['title']}" in result.markdown
    assert "## IV. Experiments" in result.markdown and "### 3.2 Ablation on Backbone" in result.markdown
    for text in ("Dataset Statistics", "L = L_ce + lambda L_kl", "Table 2: Main Results", "References: see [1, 3] for details",
                 "Appendix: full proofs are in Sec. B", "Concluding body paragraph remains present."):
        assert text in result.markdown
    assert "# Proof:" not in result.markdown and "# LLM" not in result.markdown
    assert not _section_match("IVIntroduction") and not _section_match("Appendix A lists the proofs")
    assert [_visual_level("Large heading", height, 10) for height in (20, 16, 11.5, 11.49)] == [2, 2, 2, 0]
    assert not _visual_level("Proof:", 30, 10) and not _visual_level("Proof explanation:", 30, 10)
    _assert_coordinates(result)


def test_appendix_scope_protects_raster_quota_and_image_only_pages(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=750)
        page.insert_text((40, 62), "Conclusion")
        page.insert_text((40, 96), "Only these final findings should enter the index.")
        # Place the appendix image first in PDF object order, so it would claim the quota.
        page.insert_image((88, 365, 258, 485), stream=_raster((15, 35, 200)))
        page.insert_image((88, 124, 258, 244), stream=_raster((190, 22, 33)))
        page.insert_text((50, 290), "Appendix A")
        page.insert_text((50, 333), "A.1 Hyperparameters", fontsize=18)
        page.insert_text((50, 510), "Excluded secret appendix values.")
        page.insert_text((50, 550), "Implementation Details", fontsize=18)
        page.insert_text((50, 585), "Likewise excluded after an unnumbered title.")
        scan = doc.new_page(width=500, height=750)
        scan.insert_image(scan.rect, stream=_raster((120, 80, 78)), keep_proportion=False)
        fly = doc.new_page(width=500, height=750)
        fly.insert_image((60, 65, 205, 170), stream=_raster((70, 112, 95)))
        later = doc.new_page(width=500, height=750)
        later.insert_text((40, 62), "Discussion")
        later.insert_text((40, 115), "This discussion belongs to the appendix.")
        later.insert_text((40, 165), "IV. Experiments")
        later.insert_text((40, 211), "These experiments also belong to the appendix.")
        later.insert_text((40, 265), "Limitations")
        later.insert_text((40, 312), "These limitations are supplemental.")
        data = doc.tobytes()
    result = parse_pdf(data, PDFParseOptions(extract_embedded_images=True, embed_max_images=1), storage_root=tmp_path)
    assert len(result.images) == 1 and result.metadata["embedded_image_count"] == 1
    assert result.images[0].source_locators[0].bbox[1] < 0.3
    assert {block.locator.page for block in result.source_blocks} == {1}
    assert "A.1 Hyperparameters" not in result.markdown and "Likewise excluded" not in result.markdown
    assert all(heading not in result.markdown for heading in ("Discussion", "Experiments", "Limitations"))
    all_sections = parse_pdf(data, PDFParseOptions(exclude_appendix=False), storage_root=tmp_path)
    assert "### A.1 Hyperparameters" in all_sections.markdown
    assert "## Discussion" in all_sections.markdown
    _assert_coordinates(result)


def test_excluded_pages_do_not_dilute_cross_page_logo_repetition(tmp_path):
    with pymupdf.open() as doc:
        logo = _raster((30, 90, 180))
        for i in range(6):
            page = doc.new_page(width=500, height=750)
            if i < 2:
                page.insert_image((45, 125, 150, 205), stream=logo, keep_proportion=False)
            if i == 3:
                page.insert_text((45, 50), "References")
            page.insert_text((45, 85), f"This paragraph uniquely identifies physical page {i + 1}.")
        result = parse_pdf(
            doc.tobytes(), PDFParseOptions(extract_embedded_images=True, embed_repeat_page_frac=0.6), storage_root=tmp_path,
        )
    assert result.metadata["embedded_image_count"] == 0
    assert {block.locator.page for block in result.source_blocks} == {1, 2, 3}


def test_repeating_header_uses_weknora_floor_at_six_pages(tmp_path):
    with pymupdf.open() as doc:
        for i in range(6):
            page = doc.new_page(width=500, height=700)
            if i % 2 == 0:
                page.insert_text((45, 34), "Repeated running header")
            page.insert_text((45, 90), f"The body of page {i + 1} has unique results.")
        result = parse_pdf(doc.tobytes(), storage_root=tmp_path)

    assert "Repeated running header" not in result.markdown
    assert len(result.source_blocks) == 6


def test_chart_tick_fallback_stays_in_its_column_and_joins_caption_punctuation(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=750)
        page.insert_text((40, 50), "The left column contains the original method.")
        page.insert_text((335, 55), "This is the evaluation column.")
        page.insert_text((40, 315), "L = L_ce + lambda L_kl")
        for y in (155, 210, 265):
            page.insert_text((330, y), "0 1 2 3")
            page.insert_text((540, y), "6 7 8 9")
        page.insert_text((305, 307), "A long explanatory paragraph ends just before the short figure caption.", fontsize=8)
        label = "Figure 1"
        label_width = pymupdf.get_text_length(label, fontsize=11)
        page.insert_text((335, 336), label)
        page.insert_text((335 + label_width, 340), ".")
        result = parse_pdf(
            doc.tobytes(), PDFParseOptions(render_vector_figures=True, min_chart_area_ratio=0.04), storage_root=tmp_path,
        )
    assert "L = L_ce + lambda L_kl" in result.markdown
    assert "0 1 2 3" not in result.markdown and "6 7 8 9" not in result.markdown
    assert len(result.images) == 1
    image = result.images[0]
    assert image.caption_hint == "Figure 1."
    x0, y0, x1, y1 = image.source_locators[0].bbox
    assert x0 >= 0.5 and x1 > 0.9 and y0 < 0.21 < 0.34 < y1
    _assert_coordinates(result)


@pytest.mark.parametrize("chart", ["plot", "diagram"])
def test_cleanup_uses_vector_envelope_across_offset_labels_and_subclusters(tmp_path, chart):
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        page.insert_text((55, 98), "Short body before chart")
        if chart == "plot":
            page.draw_rect((75, 115, 390, 275))
            labels = [(50, 130, "100"), (56, 193, "50"), (60, 262, "0"), (85, 286, "0 2 4 6 8"),
                      (195, 305, "iter. (1e4)"), (340, 146, "10-layer"), (340, 161, "12-layer")]
        else:
            labels = [(100, 146, "Encoder"), (350, 221, "Attention"), (208, 296, "Decoder")]
            for x, y, _ in labels:
                page.draw_rect((x - 12, y - 23, x + 89, y + 8))
        for x, y, label in labels:
            page.insert_text((x, y), label)
        page.insert_text((135, 335), "Figure 1. Architecture and results.")
        result = parse_pdf(doc.tobytes(), storage_root=tmp_path)
    assert _slices(result) == ["Short body before chart", "Figure 1. Architecture and results."]
    _assert_coordinates(result)


def test_bitmaps_follow_text_bands_including_empty_column(tmp_path):
    with pymupdf.open() as doc:
        for layout in ("single", "full", "band", "empty"):
            page = doc.new_page(width=600, height=800)
            if layout != "empty":
                page.insert_text((44, 90), "Upper left paragraph.")
            if layout != "single":
                page.insert_text((340, 115), "Upper right paragraph.")
            if layout in ("single", "full"):
                page.insert_image((55, 130, 535 if layout == "full" else 245, 285),
                                  stream=_raster((25, page.number * 50, 124)), keep_proportion=False)
                page.insert_text((235 if layout == "full" else 45, 315), "Figure 1. Results on the ablation.")
            else:
                page.insert_image((45, 130, 245, 225), stream=_raster((175, page.number * 50, 124)), keep_proportion=False)
                page.insert_text((267, 270), "2. Methodology")
                page.insert_text((44, 320), "Lower left paragraph.")
        result = parse_pdf(doc.tobytes(), PDFParseOptions(extract_embedded_images=True, strip_repeating_edges=False),
                           storage_root=tmp_path)
    assert len(result.images) == 4
    parts = [["IMAGE" if value.startswith("![") else value for value, block in zip(_slices(result), result.source_blocks)
              if block.locator.page == page] for page in range(1, 5)]
    caption = "Figure 1. Results on the ablation."
    assert parts == [
        ["Upper left paragraph.", "IMAGE", caption],
        ["Upper left paragraph.", "Upper right paragraph.", "IMAGE", caption],
        ["Upper left paragraph.", "IMAGE", "Upper right paragraph.", "## 2. Methodology", "Lower left paragraph."],
        ["IMAGE", "Upper right paragraph.", "## 2. Methodology", "Lower left paragraph."],
    ]
    _assert_coordinates(result)


def test_short_body_in_blank_gap_below_unrelated_vector_is_preserved(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        page.draw_rect((65, 110, 275, 150))
        page.insert_text((65, 210), "A short introduction")
        page.insert_text((65, 330), "Figure 1. Experiment.")
        result = parse_pdf(doc.tobytes(), storage_root=tmp_path)
    assert _slices(result) == ["A short introduction", "Figure 1. Experiment."]


@pytest.mark.parametrize("side", ["full", "right"])
def test_crop_keeps_all_panels_below_body_in_caption_lane(tmp_path, side):
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        left, step = (45, 174) if side == "full" else (325, 83)
        if side == "right":
            page.insert_text((40, 40), "Original left column paragraph.")
            page.draw_rect((45, 155, 260, 290))
        page.draw_rect((left, 65, left + 2 * step, 110))
        page.insert_text((left, 140), "This paragraph explains the results shown in the following figure.", fontsize=8)
        for i in range(3):
            x = left + i * step
            page.draw_rect((x, 163, x + step - 15, 273))
        page.insert_text((240 if side == "full" else 406, 310), "Figure 1. Ablation results.")
        result = parse_pdf(doc.tobytes(), PDFParseOptions(render_vector_figures=True), storage_root=tmp_path)
    assert len(result.images) == 1
    x0, y0, x1, y1 = result.images[0].source_locators[0].bbox
    assert x0 <= left / 600 and x1 >= (left + 3 * step - 15) / 600
    assert y0 > 140 / 800 and y1 >= 273 / 800
    if side == "right":
        assert x0 >= 0.5
    assert "This paragraph explains" in result.markdown


@pytest.mark.parametrize("rotation", [90, 180, 270])
def test_rotated_equal_pixels_with_distinct_soft_masks_keep_xrefs_and_locations(tmp_path, monkeypatch, rotation):
    with pymupdf.open() as doc:
        page = doc.new_page(width=460, height=680)
        page.insert_text((40, 55), "Two transparent figures use the same underlying original pixels.")
        boxes = [(45, 100, 195, 220), (230, 320, 380, 440)]
        xrefs = []
        for i, box in enumerate(boxes):
            with Image.new("L", (150, 120), 0) as mask, io.BytesIO() as buf:
                ImageDraw.Draw(mask).rectangle((i * 75, 0, i * 75 + 74, 119), fill=255)
                mask.save(buf, format="PNG")
                xrefs.append(page.insert_image(box, stream=_raster((170, 20, 50)), mask=buf.getvalue()))
        page.set_rotation(rotation)
        data = doc.tobytes()
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        page = doc[0]
        assert [item["xref"] for item in pdf_backend.image_info(page, xrefs=True)] == xrefs
        expected = [pdf_backend.displayed_bbox(page, box) for box in boxes]
        monkeypatch.setattr(page, "get_image_info", lambda **kwargs: [])
        fallback = pdf_backend.image_info(page, xrefs=True)
        assert {item["xref"]: item["bbox"] for item in fallback} == dict(zip(xrefs, boxes, strict=True))
    result = parse_pdf(data, PDFParseOptions(extract_embedded_images=True), storage_root=tmp_path)
    assert len({item.sha256 for item in result.images}) == 2
    assert [item.source_locators[0].bbox for item in result.images] == expected
    _assert_coordinates(result)


def test_inline_guard_respects_fence_indent_tex_punctuation_and_svg_case():
    uri = "data:image/png;base64," + base64.b64encode(_raster((80, 120, 140))).decode()
    for prefix in ("    ", "\t", ">     ", "  >   >     "):
        assert not has_unresolved_inline_image(f"{prefix}{uri}\n")
        assert has_unresolved_inline_image(f"{prefix}~~~\n\n![real]({uri})")
        assert has_unresolved_inline_image(f"{prefix}```\n\n![real]({uri})")
    assert not has_unresolved_inline_image(f"   ~~~\n{uri}\n   ~~~")
    assert has_unresolved_inline_image(f"In ``Section 1'', ![real]({uri}) is compared with ``Section 2''.")
    assert not has_unresolved_inline_image(f"In `Fig. 1/Table (a)' notation, pass `{uri}` as an example.")
    for payload in (b'<!doctype svg><svg/>', b'<SVG xmlns="http://www.w3.org/2000/svg"/>'):
        assert has_unresolved_inline_image("data:image/svg+xml;base64," + base64.b64encode(payload).decode())


def test_inline_guard_tracks_html_and_fences_in_document_order():
    uri = "data:image/png;base64," + base64.b64encode(_raster((135, 90, 140))).decode()
    for text in (
        f"In ``Section\n1'', ![real]({uri}) and ``Section\n2''.",
        f"Tokens ``[CLS]?'' with ![real]({uri}) and ``[SEP]+5%''.",
        f"<pre>\n```\n</pre>\n\n![real]({uri})",
        f"<code>foo</code>\n    {uri}",
        f"```html\n<pre>\n```\n\n![real]({uri})\n\n</pre>",
    ):
        assert has_unresolved_inline_image(text)
    assert not has_unresolved_inline_image(f"In `Fig.\n1' notation, pass `{uri}` as an example.")
    assert not has_unresolved_inline_image(f"In `[CLS]' notation, pass `{uri}` as an example.")
    assert not has_unresolved_inline_image(f"<pre>\n```\n{uri}\n</pre>")


@pytest.mark.parametrize("markup", [
    "Mention `<code>` inline.\n\n{image}\n\nLater <code>example</code>.",
    "Mention `<pre>` inline.\n\n{image}\n\n```html\n</pre>\n```",
    "    <pre>\n\n{image}\n\n    </pre>",
    "<code>example\n\n{image}\n\n</code>",
    "Mention `<code>`, then {image} and <code>example</code>.",
    r"An escaped \<code> tag occurs before {image} and </code>.",
])
def test_literal_code_tags_cannot_consume_visible_images(markup):
    uri = "data:image/png;base64," + base64.b64encode(_raster((10, 70, 160))).decode()
    assert has_unresolved_inline_image(markup.format(image=f"![real]({uri})"), plain_pdf=True)


def test_inline_code_uses_the_first_delimiter_in_a_paragraph():
    uri = "data:image/png;base64," + base64.b64encode(_raster((10, 70, 160))).decode()
    assert not has_unresolved_inline_image(f"An example <code>` {uri}\n</code> and then `plain`.")
    assert not has_unresolved_inline_image(f"Another example `<code> {uri}</code>` ends here.")


def test_short_label_crop_excludes_short_prose_across_blank_gap(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=700)
        page.insert_text((50, 160), "We evaluate two variants")
        page.insert_text((60, 325), "0 1 2 3")
        page.insert_text((60, 350), "Figure 1. Results from the training run.")
        result = parse_pdf(doc.tobytes(), PDFParseOptions(render_vector_figures=True), storage_root=tmp_path)
    assert len(result.images) == 1
    assert result.images[0].source_locators[0].bbox[1] > 165 / 700
    assert _slices(result)[0] == "We evaluate two variants"


@pytest.mark.parametrize("marker", ["arxiv", "page"])
def test_removing_page_markers_exposes_repeated_footer(tmp_path, marker):
    with pymupdf.open() as doc:
        for i in range(1, 6):
            page = doc.new_page(width=480, height=700)
            page.insert_text((40, 88), f"Distinct body text for sheet {i}.")
            page.insert_text((40, 616), "Confidential Running Footer")
            if marker == "arxiv":
                page.insert_text((40, 665), f"arXiv:2401.0000{i}")
            else:
                page.insert_text((40, 650), f"Page {i} of 5")
                page.insert_text((40, 675), str(i))
        result = parse_pdf(doc.tobytes(), storage_root=tmp_path)
    assert _slices(result) == [f"Distinct body text for sheet {i}." for i in range(1, 6)]


def test_external_remap_preserves_math_and_adjacent_spaced_numeric_symbols():
    entries = ["Inner product <x_i, y_i", "Keep the conclusion x > z and a numeric rate of 5 % / 10."]
    old = "\n\n".join(entries)
    blocks = tuple(SourceBlock(
        start=old.index(text), end=old.index(text) + len(text), locator=SourceLocator(type="pdf", page=i),
    ) for i, text in enumerate(entries, 1))
    new = f"## {entries[0]}\n \n{entries[1].replace('5 % / 10', '5%/10')}"
    matched = remap_blocks_by_lines(blocks, old, new)
    assert [b.locator.page for b in matched] == [1, 2]
    assert new[matched[1].start:matched[1].end].endswith("5%/10.")
    assert _normalized_markdown("1 / 2 and − 3 % / 10")[0] == "1/2and-3%10"


@pytest.mark.parametrize("url", [
    "path_(1).jpg", r"path_\(1\).jpg", "path_(a(1)).jpg", "<path_(unbalanced.jpg>",
    "<path_)unbalanced.jpg>", 'path.jpg "A title with a ) in it"',
])
def test_source_remap_keeps_visible_text_after_links_with_parentheses(url):
    before = "![fig](original.jpg) Diagram of the results."
    after = f"![fig]({url}) Diagram of the results."
    original = SourceBlock(start=0, end=len(before), locator=SourceLocator(type="pdf", page=1))
    [matched] = remap_blocks_by_lines([original], before, after)
    assert after[matched.start:matched.end] == after


@pytest.mark.parametrize("placement", ["direct", "form", "cropped_form", "overlaid_form"])
def test_image_aliases_resolve_distinct_soft_masks_and_deduplicate_shared_xref(tmp_path, placement):
    with pymupdf.open() as artwork, pymupdf.open() as doc:
        page = artwork.new_page(width=600, height=760)
        base = _raster((120, 30, 190))
        for i, x in enumerate((40, 220, 400)):
            with Image.new("L", (150, 120), 0) as mask, io.BytesIO() as buffer:
                ImageDraw.Draw(mask).rectangle((i * 50, 0, i * 50 + 45, 119), fill=255)
                mask.save(buffer, format="PNG")
                left = 40 if placement == "overlaid_form" else x
                xref = page.insert_image((left, 80, left + 150, 200), stream=base, mask=buffer.getvalue())
                if i == 0:
                    first = xref
        page.insert_image((40, 320, 190, 440), xref=first)
        if placement != "direct":
            page = doc.new_page(width=600, height=760)
            if placement == "cropped_form":
                page.insert_text((40, 725), "This line is outside the cropped page.")
            page.show_pdf_page(page.rect, artwork, 0)
        if placement == "cropped_form":
            page.set_cropbox((15, 15, 580, 670))
        page.insert_text((40, 50), "Three illustrations share pixels and use individually shaped masks.")
        page.set_rotation(90)
        infos = pdf_backend.image_info(page, xrefs=True)
        assert len({item["xref"] for item in infos}) == 3
        assert all(item["xref"] for item in infos)
        assert infos[0]["xref"] == infos[-1]["xref"]
        result = parse_pdf(page.parent.tobytes(), PDFParseOptions(extract_embedded_images=True), storage_root=tmp_path)
    assert len(result.images) == 3
    assert len({image.sha256 for image in result.images}) == 3
    _assert_coordinates(result)


def test_render_inline_image_accepts_minor_placement_rounding():
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=700)
        page.insert_image((45, 50, 195, 170), stream=_raster((30, 80, 120)))
        jpeg = pdf_backend.embedded_jpeg(doc, page, 0, (45.1, 49.9, 195.2, 170), PDFParseOptions())
    with Image.open(io.BytesIO(jpeg)) as result:
        assert result.format == "JPEG" and result.size == (150, 120)


def test_full_width_vector_with_short_left_caption_on_two_column_page(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        for i, x in enumerate((45, 222, 399)):
            page.draw_rect((x, 57, x + 146, 175))
            page.insert_text((x + 30, 194), f"({chr(97 + i)}) ImageNet")
        page.insert_text((45, 234), "Figure 1. Ablation results.")
        page.insert_text((45, 350), "Body text in the left column.")
        page.insert_text((336, 324), "Body text in the right column.")
        result = parse_pdf(doc.tobytes(), PDFParseOptions(render_vector_figures=True), storage_root=tmp_path)
    assert len(result.images) == 1
    assert result.images[0].source_locators[0].bbox[2] >= 545 / 600
    assert _slices(result)[1:] == ["Figure 1. Ablation results.", "Body text in the left column.", "Body text in the right column."]
    _assert_coordinates(result)


@pytest.mark.parametrize("layout", ["aligned", "staggered", "late_caption"])
def test_disjoint_charts_keep_their_own_columns(tmp_path, layout):
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        for i, x in enumerate((45, 337), 1):
            if layout == "staggered" and i == 2:
                page.draw_rect((x, 65, x + 210, 120))
                page.draw_rect((x, 145, x + 210, 235))
            else:
                page.draw_rect((x, 60, x + 210, 220 if layout == "aligned" else 194))
            y = 256 + 9 * i if layout == "aligned" else (218 if i == 1 else 260)
            page.insert_text((x, y), f"Figure {i}. Experiment.")
            page.insert_text((x, 405 + 25 * i), "Independent results in this column.")
        result = parse_pdf(doc.tobytes(), PDFParseOptions(render_vector_figures=True), storage_root=tmp_path)
    left, right = [image.source_locators[0].bbox for image in result.images]
    assert left[2] <= 0.5 <= right[0]


@pytest.mark.parametrize("chart", ["legend", "versioned_legend", "nodes", "expert_nodes", "step_nodes", "outside_legend"])
def test_chart_labels_do_not_count_as_tables_or_second_body_column(tmp_path, chart):
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=800)
        body = "We compare the configurations."
        page.insert_text((45, 99), body)
        if chart in ("legend", "versioned_legend"):
            page.draw_rect((45, 105, 370, 304))
            model_a, model_b = ("Llama 2", "Llama 3") if chart == "versioned_legend" else ("ResNet-50", "ViT-B/16")
            for x, y, label in [(55, 114, "100"), (290, 150, model_a), (290, 177, model_b),
                                (55, 238, "50"), (55, 278, "0"), (145, 300, "Epoch")]:
                page.insert_text((x, y), label)
        elif chart in ("nodes", "expert_nodes", "step_nodes"):
            node_name = {"nodes": "Panel", "expert_nodes": "Expert", "step_nodes": "Step"}[chart]
            for i, (x, y) in enumerate(((65, 145), (170, 210), (280, 275)), 1):
                page.draw_rect((x - 7, y - 20, x + 80, y + 7))
                page.insert_text((x, y), f"{node_name} {i}")
        else:
            page.draw_rect((55, 115, 305, 300))
            page.insert_text((325, 161), "Baseline Model\nLinear Probe\nFull Fine-Tune\nProposed Method")
            legend_right = page.search_for("Proposed Method")[0].x1
        caption = "Figure 1. Model results."
        page.insert_text((45, 341), caption)
        result = parse_pdf(doc.tobytes(), PDFParseOptions(render_vector_figures=True), storage_root=tmp_path)
    assert len(result.images) == 1
    assert [part for part in _slices(result) if not part.startswith("![")] == [body, caption]
    figure_right = result.images[0].source_locators[0].bbox[2]
    assert figure_right > 0.5
    if chart == "outside_legend":
        assert figure_right >= legend_right / 500
    _assert_coordinates(result)


def test_vector_window_uses_body_line_in_a_mixed_block_and_tolerates_small_overlap():
    body = TextLine("This paragraph describes the model and the experimental design.", (50, 70, 350, 103), (11,), False)
    tick = TextLine("100", (50, 106, 71, 119), (11,), False)
    caption = TextLine("Figure 1. Model results.", (50, 285, 205, 300), (11,), False)
    blocks = [TextBlock(1, [body, tick], (50, 70, 350, 119)), TextBlock(2, [caption], caption.bbox)]
    region = figure_region(caption, blocks, (0, 0, 500, 700), False, [(49, 101, 350, 287)], PDFParseOptions())
    assert region.vector_box == (49, 103, 350, 285)


def test_geometry_still_protects_aligned_label_and_value_columns(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=700)
        page.draw_rect((50, 100, 270, 260))
        labels = ("Latency", "Bandwidth", "Throughput")
        values = ("72", "86", "94")
        for i, (label, value) in enumerate(zip(labels, values, strict=True)):
            page.insert_text((65, 130 + i * 35), label)
            page.insert_text((219, 130 + i * 35), value)
        page.insert_text((60, 290), "Figure 1. Benchmark summary.")
        result = parse_pdf(doc.tobytes(), PDFParseOptions(render_vector_figures=True), storage_root=tmp_path)
    assert all(text in result.markdown for text in (*labels, *values))


def test_sparse_equation_number_keeps_single_column_order(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=700)
        entries = ["We report the following identity.", "x = y + 2", "(1)", "These values are evaluated again."]
        for x, y, content in zip((45, 115, 415, 45), (60, 100, 110, 150), entries, strict=True):
            page.insert_text((x, y), content)
        result = parse_pdf(doc.tobytes(), storage_root=tmp_path)
    assert result.markdown.split() == " ".join(entries).split()


def test_top_table_title_follows_both_columns_before_full_width_bitmap(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        page.insert_text((45, 110), "Upper left column results.")
        page.insert_text((345, 139), "Upper right column results.")
        page.insert_text((50, 494), "Table 1: Main results.")
        page.insert_image((50, 515, 550, 676), stream=_raster((150, 50, 100)), keep_proportion=False)
        result = parse_pdf(doc.tobytes(), PDFParseOptions(extract_embedded_images=True), storage_root=tmp_path)
    assert _slices(result)[:3] == ["Upper left column results.", "Upper right column results.", "Table 1: Main results."]
    assert result.images[0].serving_url in _slices(result)[3]


def test_dual_column_running_edges_use_visual_order(tmp_path):
    with pymupdf.open() as doc:
        for i in range(1, 6):
            page = doc.new_page(width=600, height=800)
            page.insert_text((412, 30), "Conference running header")
            page.insert_text((42, 88), f"Unique left column on sheet {i}.")
            page.insert_text((335, 117), f"Unique right column on sheet {i}.")
            page.insert_text((45, 740), f"Page {i} of 5")
            page.insert_text((45, 763), "Confidential Running Footer")
        result = parse_pdf(doc.tobytes(), storage_root=tmp_path)
    assert _slices(result) == [f"Unique {side} column on sheet {i}." for i in range(1, 6) for side in ("left", "right")]
    _assert_coordinates(result)


def test_cjk_paragraph_edges_and_short_numbered_headings(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=740)
        page.insert_text((45, 60), "1. 问题定义", fontname="china-s", fontsize=13)
        prose = "为了验证模型对不同输入的泛化能力我们记录每次实验的结果"
        page.insert_text((45, 120), prose + "\n结果收敛迅速。", fontname="china-s")
        page.draw_rect((55, 152, 420, 260))
        page.insert_text((70, 290), "Figure 1. Experimental results.")
        page.insert_text((45, 370), "4.3 基线", fontname="china-s", fontsize=13)
        page.insert_text((45, 425), "后续实验覆盖不同规模的训练数据集。", fontname="china-s")
        result = parse_pdf(doc.tobytes(), PDFParseOptions(render_vector_figures=True), storage_root=tmp_path)
    assert "## 1. 问题定义" in result.markdown and "### 4.3 基线" in result.markdown
    assert prose in result.markdown and "结果收敛迅速" in result.markdown
    assert len(result.images) == 1 and result.images[0].source_locators[0].bbox[1] >= 140 / 740


def test_short_cjk_document_title_becomes_h1(tmp_path):
    title = "多模态知识检索"
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=700)
        page.insert_text((115, 70), title, fontsize=22, fontname="china-s")
        page.insert_text((50, 145), "本文比较三种检索模型在不同数据集上的验证结果。", fontname="china-s")
        page.insert_text((50, 193), "所有模型都使用同一个训练集和相同的评价指标。", fontname="china-s")
        result = parse_pdf(doc.tobytes(), storage_root=tmp_path)
    assert result.metadata["title"] == title
    assert _slices(result)[0] == f"# {title}"


@pytest.mark.parametrize("heading", ["A. Proofs of Main Theorems", "A Proofs", "A.1 Hyperparameters"])
def test_implicit_latex_appendix_reopens_references_when_enabled(tmp_path, heading):
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=730)
        for y, content, size in ((54, "First comes the body of this research paper.", 10),
                                 (95, "Acknowledgments", 12), (138, "We thank the study participants.", 10),
                                 (185, "Table 1: Summary of results", 20), (225, "Parameters = baseline + update", 20),
                                 (300, "References", 10), (349, "An example of a bibliographic item.", 10),
                                 (430, heading, 12), (487, "These are the details from the appendix.", 10)):
            page.insert_text((45, y), content, fontsize=size)
        data = doc.tobytes()
    default = parse_pdf(data, storage_root=tmp_path)
    prepared = parse_pdf(data, PDFParseOptions(exclude_appendix=False), storage_root=tmp_path)
    assert "appendix." not in default.markdown and "bibliographic item" not in prepared.markdown
    assert ("### " if heading.startswith("A.1") else "## ") + heading in prepared.markdown
    assert "These are the details from the appendix." in prepared.markdown
    assert "## Acknowledgments" in prepared.markdown
    assert "\n\nTable 1:" in prepared.markdown and "\n\nParameters =" in prepared.markdown


@pytest.mark.parametrize("exclude_references", [False, True])
def test_bibliography_titles_do_not_start_lettered_appendix(tmp_path, exclude_references):
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=730)
        page.insert_text((45, 58), "This is an introduction to the experiments.", fontsize=10)
        page.insert_text((45, 105), "References", fontsize=12)
        page.insert_text((45, 145), "K. He, X. Zhang, S. Ren, and J. Sun", fontsize=10)
        page.insert_text((45, 184), "A Survey of Large Language Models", fontsize=10)
        page.insert_text((45, 225), "[3] Another bibliography entry.", fontsize=10)
        page.insert_text((45, 267), "B. An Illustrated Framework", fontsize=12)
        page.insert_text((45, 300), "[4] Last bibliography entry.", fontsize=10)
        page.insert_text((45, 400), "A. Proofs", fontsize=14)
        page.insert_text((45, 450), "The proof appears in the appendix.", fontsize=10)
        data = doc.tobytes()
    result = parse_pdf(data, PDFParseOptions(exclude_references=exclude_references, exclude_appendix=False), storage_root=tmp_path)
    assert "## A. Proofs" in result.markdown
    assert all(f"## {title}" not in result.markdown for title in ("A Survey", "K. He", "B. An Illustrated Framework"))
    assert ("Last bibliography entry." in result.markdown) is not exclude_references
    assert "The proof appears in the appendix." in result.markdown
    excluded = parse_pdf(data, PDFParseOptions(exclude_references=False, exclude_appendix=True), storage_root=tmp_path)
    assert "Last bibliography entry." in excluded.markdown
    assert "The proof appears in the appendix." not in excluded.markdown


def test_default_process_pool_prepares_pdf(tmp_path):
    with pymupdf.open() as doc:
        doc.new_page().insert_text((45, 65), "Prepare this document using the shared pool.")
        data = doc.tobytes()
    assert asyncio.run(parse_pdf_async(data, storage_root=tmp_path)) == parse_pdf(data, storage_root=tmp_path)


def test_normalized_entity_positions_and_numeric_context():
    assert _normalized_markdown("&unknown; &notit;")[0] == "unknownnotit"
    assert _normalized_markdown("&unknown;")[1:] == (list(range(1, 8)), list(range(2, 9)))
    assert _normalized_markdown("1&period;5 and &#45;12&#37;")[0] == "1.5and-12%"


def test_near_white_text_uses_one_background_and_shared_default_storage(tmp_path, monkeypatch):
    monkeypatch.delenv("LOCAL_STORAGE_BASE_DIR", raising=False)
    monkeypatch.setenv("MY_AGENT_HOME", str(tmp_path / "agent"))
    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=500)
        page.insert_text((30, 50), "Visible body with a dark illustrated panel.")
        page.insert_text((30, 90), "NEAR WHITE HIDDEN", color=(254 / 255,) * 3)
        page.insert_text((30, 127), "EXACT WHITE HIDDEN", color=(1, 1, 1))
        page.draw_rect((22, 158, 320, 221), color=None, fill=(0.15, 0.15, 0.15))
        page.insert_text((27, 200), "Genuine bold white", fontsize=24, fontname="hebo", color=(1, 1, 1))
        scan = doc.new_page(width=500, height=500)
        scan.insert_image(scan.rect, stream=_raster((87, 115, 140)), keep_proportion=False)
        data = doc.tobytes()
    render = pymupdf.Page.get_pixmap
    sampled = []

    def count_render(page, **kwargs):
        if kwargs.get("colorspace") == pymupdf.csGRAY:
            sampled.append(page.number)
        return render(page, **kwargs)

    monkeypatch.setattr(pymupdf.Page, "get_pixmap", count_render)
    result = parse_pdf(data)
    assert "Genuine bold white" in result.markdown and "HIDDEN" not in result.markdown
    assert sampled == [0]
    assert (tmp_path / "agent" / "storage" / result.metadata["original_path"]).read_bytes() == data
    assert sha256(_read_local(result.images[0].serving_url.removeprefix("local://"))).hexdigest() == result.images[0].sha256


def test_narrow_english_and_mixed_cjk_two_column_pages_do_not_interleave(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=612, height=792)
        left_1 = "We evaluate our retrieval design across\nmultiple academic suites. Table 1 lists\nkey metrics."
        left_2 = "Second left paragraph analyzes latency\nunder realistic workloads. Results hold\nin practice."
        right_1 = "We evaluate the proposed method on three\nstandard benchmarks. Table 2 shows our\nmain results."
        right_2 = "Further analysis confirms that this gain\nholds across domains. Section 5 gives\nmore details."
        page.insert_text((54, 90), left_1, fontsize=10)
        page.insert_text((54, 200), left_2, fontsize=10)
        page.insert_text((318, 95), right_1, fontsize=10)
        page.insert_text((318, 205), right_2, fontsize=10)
        assert max(b[2] for b in page.get_text("blocks") if b[0] < 100) < 300
        en_result = parse_pdf(doc.tobytes(), storage_root=tmp_path)
    assert _slices(en_result) == [left_1, left_2, right_1, right_2]
    _assert_coordinates(en_result)

    with pymupdf.open() as doc:
        page = doc.new_page(width=612, height=792)
        zh_l1 = "我们在 ImageNet-1K 数据集上训练模型\n并对比了 ResNet-50 与 ViT-B/16"
        zh_l2 = "实验结果表明 Top-1 准确率提升了 2.4%\n同时推理延迟降低了 18.5%"
        zh_r1 = "右栏第一段分析了 RRF 融合参数 k 的影响\n当 k=10 时 nDCG@5 达到最高值"
        zh_r2 = "右栏第二段讨论了 Rerank 阈值降级策略\n有效避免了空结果返回的问题"
        page.insert_text((54, 90), zh_l1, fontname="china-s", fontsize=10)
        page.insert_text((54, 180), zh_l2, fontname="china-s", fontsize=10)
        page.insert_text((318, 95), zh_r1, fontname="china-s", fontsize=10)
        page.insert_text((318, 185), zh_r2, fontname="china-s", fontsize=10)
        zh_result = parse_pdf(doc.tobytes(), storage_root=tmp_path)
    assert _slices(zh_result) == [zh_l1, zh_l2, zh_r1, zh_r2]
    _assert_coordinates(zh_result)


def test_cross_column_merged_mupdf_block_splits_by_column_without_false_band_break(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        s1 = "We evaluate multimodal retrieval across benchmarks."
        s2 = "Our parser keeps exact coordinates for every block."
        w = max(pymupdf.get_text_length(s1, fontsize=10), pymupdf.get_text_length(s2, fontsize=10))
        lx, rx = 300 - 5 - w, 305  # 10pt IEEE-style narrow gutter
        page.insert_text((lx, 100), s1, fontsize=10)
        page.insert_text((rx, 100), "Right column prose starts at the exact same baseline.", fontsize=10)
        page.insert_text((lx, 114), s2, fontsize=10)
        page.insert_text((rx, 114), "Right column second line continues the right side text.", fontsize=10)
        page.insert_text((lx, 175), "Lower left paragraph stays in the left column before right column.", fontsize=9)
        raw_blocks = [b for b in page.get_text("rawdict")["blocks"] if b["type"] == 0]
        assert len(raw_blocks) == 2 and len(raw_blocks[0]["lines"]) == 4
        result = parse_pdf(doc.tobytes(), storage_root=tmp_path)

    assert _slices(result) == [
        f"{s1}\n{s2}",
        "Lower left paragraph stays in the left column before right column.",
        "Right column prose starts at the exact same baseline.\nRight column second line continues the right side text.",
    ]
    assert result.source_blocks[0].locator.bbox[2] <= 0.51
    assert result.source_blocks[2].locator.bbox[0] >= 0.5
    _assert_coordinates(result)


@pytest.mark.parametrize("figure_kind", ["vector", "bitmap"])
def test_middle_full_width_figure_with_short_left_caption_divides_two_column_bands(tmp_path, figure_kind):
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        upper_left = "Upper left paragraph introduces the multimodal retrieval problem.\nSecond line of upper left prose."
        upper_right = "Upper right paragraph finishes Section 2 before Figure 1.\nSecond line of upper right prose."
        lower_left = "Lower left paragraph begins Section 3 after the full-width figure.\nSecond line of lower left prose."
        lower_right = "Lower right paragraph concludes Section 3 at page bottom.\nSecond line of lower right prose."
        caption = "Figure 1. Overall architecture."
        page.insert_text((45, 65), upper_left, fontsize=8.5)
        page.insert_text((320, 68), upper_right, fontsize=8.5)
        if figure_kind == "vector":
            for x in (45, 222, 399):
                page.draw_rect((x, 150, x + 146, 260))
        else:
            page.insert_image((45, 150, 545, 260), stream=_raster((70, 110, 150)), keep_proportion=False)
        page.insert_text((45, 282), caption, fontsize=9)
        page.insert_text((45, 335), lower_left, fontsize=8.5)
        page.insert_text((320, 338), lower_right, fontsize=8.5)
        result = parse_pdf(
            doc.tobytes(),
            PDFParseOptions(extract_embedded_images=True, render_vector_figures=True),
            storage_root=tmp_path,
        )

    assert len(result.images) == 1
    parts = ["IMAGE" if s.startswith("![") else s for s in _slices(result)]
    assert parts == [upper_left, upper_right, "IMAGE", caption, lower_left, lower_right]
    _assert_coordinates(result)


def test_strip_chart_text_debris_false_preserves_diagram_labels_and_vector_crop(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        page.insert_text((55, 80), "We illustrate our three-stage pipeline in Figure 1 below.")
        for x, y, label in [(100, 146, "Encoder"), (320, 200, "Cross-Attention"), (208, 260, "Decoder")]:
            page.draw_rect((x - 12, y - 23, x + 105, y + 8))
            page.insert_text((x, y), label)
        page.insert_text((135, 310), "Figure 1. Architecture of the model.")
        data = doc.tobytes()

    kept_text = parse_pdf(
        data, PDFParseOptions(strip_chart_text_debris=False, render_vector_figures=False), storage_root=tmp_path,
    )
    for node in ("Encoder", "Cross-Attention", "Decoder"):
        assert node in kept_text.markdown
    assert not kept_text.images

    kept_with_crop = parse_pdf(
        data, PDFParseOptions(strip_chart_text_debris=False, render_vector_figures=True), storage_root=tmp_path,
    )
    for node in ("Encoder", "Cross-Attention", "Decoder"):
        assert node in kept_with_crop.markdown
    assert len(kept_with_crop.images) == 1
    _assert_coordinates(kept_with_crop)


def test_heading_splitting_multiline_hierarchy_deep_numbers_and_supplemental_filter(tmp_path):
    assert pdf_backend._is_bold_span({"flags": 0, "font": "ABCDEF+CMBX10"})
    assert pdf_backend._is_bold_span({"flags": 0, "font": "NimbusRomNo9L-Medi"})
    assert not pdf_backend._is_bold_span({"flags": 0, "font": "CMR10"})

    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=820)
        for idx in range(6):
            page.insert_text((45, 35 + idx * 14), f"Standard 10pt body text line {idx} for median font calculation.", fontsize=10)
        # Tightly spaced custom numbered heading merged into paragraph block by MuPDF
        page.insert_text((45, 145), "2.1 Problem Formulation", fontsize=12, fontname="hebo")
        page.insert_text((45, 159), "We formalize the document retrieval problem over multimodal chunks.", fontsize=10)
        # Two-line wrapped subsection heading in narrow column
        page.insert_text((45, 205), "2.2 Cross-Modal Alignment and\nContrastive Pre-training", fontsize=12, fontname="hebo")
        page.insert_text((45, 250), "In this subsection we align visual and textual representations.", fontsize=10)
        # IEEE 10pt non-bold Roman-numeral heading & 10pt dotted subsubsection heading
        page.insert_text((45, 290), "III. SYSTEM ARCHITECTURE", fontsize=10)
        page.insert_text((45, 318), "The system consists of an ingestion pipeline and a retriever.", fontsize=10)
        page.insert_text((45, 348), "3.1.1 Loss Function", fontsize=10)
        page.insert_text((45, 375), "Contrastive margin loss stabilizes cross-modal alignment.", fontsize=10)
        # Larger H2 (14pt) followed by smaller unnumbered visual subheading (11.5pt) & 4-level numbered heading
        page.insert_text((45, 415), "4. Experiments", fontsize=14, fontname="hebo")
        page.insert_text((45, 450), "Implementation Details", fontsize=11.5, fontname="hebo")
        page.insert_text((45, 480), "We train all models with AdamW for 50 epochs.", fontsize=10)
        page.insert_text((45, 515), "4.1.1.1 Learning Rate Schedule", fontsize=11.5, fontname="hebo")
        page.insert_text((45, 545), "Cosine annealing is used throughout training.", fontsize=10)
        # American spelling "Supplemental Material"
        page.insert_text((45, 590), "Supplemental Material", fontsize=14, fontname="hebo")
        page.insert_text((45, 625), "Extra hyperparameter tables that belong to the appendix.", fontsize=10)
        data = doc.tobytes()

    result = parse_pdf(data, storage_root=tmp_path)
    assert "### 2.1 Problem Formulation\n\nWe formalize" in result.markdown
    assert "### 2.2 Cross-Modal Alignment and Contrastive Pre-training" in result.markdown
    assert "## III. SYSTEM ARCHITECTURE" in result.markdown
    assert "#### 3.1.1 Loss Function" in result.markdown
    assert "## 4. Experiments" in result.markdown
    assert "### Implementation Details" in result.markdown
    assert "##### 4.1.1.1 Learning Rate Schedule" in result.markdown
    assert "Supplemental Material" not in result.markdown and "Extra hyperparameter" not in result.markdown
    _assert_coordinates(result)

    with_appendix = parse_pdf(data, PDFParseOptions(exclude_appendix=False), storage_root=tmp_path)
    assert "## Supplemental Material" in with_appendix.markdown
    assert "Extra hyperparameter tables" in with_appendix.markdown


def test_colon_intro_before_caption_and_extended_multilingual_caption_patterns(tmp_path):
    for valid_caption in (
        "Figure 1 Overview of our proposed framework.",
        "Fig. 1 Architecture of the multimodal retriever.",
        "Figure A.1. Additional qualitative results.",
        "Figure S1: Supplementary experiment.",
        "图 1: 多模态文献检索架构",
        "图 1：多模态文献检索架构",
        "图 1. 实验结果对比",
        "图1 模型整体框架",
    ):
        assert FIGURE_CAPTION.match(valid_caption), valid_caption
    for prose_ref in (
        "图 1 展示了不同深度模型的收敛速度。",
        "图1给出了实验对比结果。",
        "图 1 中列出了消融实验指标。",
    ):
        assert not FIGURE_CAPTION.match(prose_ref), prose_ref
    for valid_table in ("Table 1: Main results", "Table A.1: Hyperparameters", "表 1 实验结果", "表1：实验结果", "表1实验结果"):
        assert is_table_caption(valid_table), valid_table
    assert not is_table_caption("表示模型在测试集上的准确率。")

    with pymupdf.open() as doc:
        page = doc.new_page(width=500, height=700)
        page.draw_rect((80, 90, 360, 210))
        page.insert_text(
            (50, 228),
            "Our proposed architecture is summarized below:\nFigure 1 Overview of the multimodal pipeline.",
            fontsize=10,
        )
        result = parse_pdf(doc.tobytes(), PDFParseOptions(render_vector_figures=True), storage_root=tmp_path)
    assert len(result.images) == 1
    assert _slices(result)[0] == "Our proposed architecture is summarized below:"
    assert _slices(result)[2] == "Figure 1 Overview of the multimodal pipeline."
    _assert_coordinates(result)


def test_lower_band_image_only_right_column_after_left_references_is_excluded(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        page.insert_text((45, 70), "Upper left prose line with at least eight words here.", fontsize=8)
        page.insert_text((320, 70), "Upper right prose line with at least eight words here.", fontsize=8)
        page.insert_text((100, 140), "5. Conclusion and Future Research Directions Across Multimodal Systems", fontsize=11, fontname="hebo")
        page.insert_text((45, 190), "Final left column conclusion text.", fontsize=8)
        page.insert_text((45, 350), "References", fontsize=12, fontname="hebo")
        page.insert_text((45, 380), "[1] Author A, baseline paper, 2024.", fontsize=8)
        page.insert_image((320, 220, 450, 340), stream=_raster((40, 90, 160)))
        result = parse_pdf(doc.tobytes(), PDFParseOptions(extract_embedded_images=True), storage_root=tmp_path)
    assert not result.images
    assert "References" not in result.markdown
    _assert_coordinates(result)


def test_ingest_import_is_decoupled_from_heavy_agent_and_llm_sdks():
    import os
    import subprocess
    import sys

    src_root = str(Path(__file__).resolve().parents[2] / "src")
    existing = os.environ.get("PYTHONPATH", "")
    env = {**os.environ, "PYTHONPATH": f"{src_root}{os.pathsep}{existing}" if existing else src_root}
    code = (
        "import sys; "
        "import shed_agent.RAG.ingest as ingest; "
        "assert hasattr(ingest, 'parse_pdf'); "
        "assert 'shed_llm' not in sys.modules and 'anthropic' not in sys.modules and 'openai' not in sys.modules; "
        "import shed_agent; "
        "assert 'ShedAgent' in dir(shed_agent)"
    )
    proc = subprocess.run([sys.executable, "-c", code], check=False, capture_output=True, text=True, env=env)
    assert proc.returncode == 0, proc.stderr


def test_stacked_bitmap_layers_use_union_area_without_false_scanned_classification(tmp_path):
    """同一区域叠加多层位图时按几何并集面积计算覆盖率，避免原生文本页被误判为扫描页。"""
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        # 在约 13% 页面面积的同一位置重复叠放 6 层图像（代数累加 > 0.75，但几何并集约 0.13）
        layer = _raster((70, 120, 190), transparent=True)
        for _ in range(6):
            page.insert_image((55, 70, 540, 200), stream=layer, keep_proportion=False)
        left_prose = "Left column method prose survives\nstacked diagram layers in PDF."
        right_prose = "Right column evaluation prose also\nsurvives without scanned fallback."
        page.insert_text((45, 250), left_prose, fontsize=10)
        page.insert_text((325, 250), right_prose, fontsize=10)
        result = parse_pdf(doc.tobytes(), storage_root=tmp_path)

    assert result.metadata["scanned_page_count"] == 0
    assert result.metadata["pages"][0]["kind"] == "text"
    assert result.metadata["pages"][0]["image_area_ratio"] < 0.2
    assert _slices(result) == [left_prose, right_prose]
    _assert_coordinates(result)


def test_single_column_body_resists_false_two_column_split_from_captions_and_formulas(tmp_path):
    """单栏正文页含并排小字图注、页眉左右文本及带编号公式时，不应被误切为双栏导致句子颠倒。"""
    with pymupdf.open() as doc:
        page = doc.new_page(width=612, height=792)
        page.insert_text((90, 42), "Proceedings of Machine Learning Research vol 247", fontsize=8)
        page.insert_text((380, 42), "Annual Conference on Learning Theory", fontsize=8)
        # 顶部并排两个 8.5pt 小字图注块（模拟双子图跨块图注尾巴）
        page.insert_text((90, 120), "Figure 1: Left subplot summary.\nIn region I the signed triangle test solves the task.", fontsize=8.5)
        page.insert_text((90, 145), "with high probability under uniform graph sampling.\nThe bound is tight in low dimensions.", fontsize=8.5)
        page.insert_text((315, 120), "Figure 2: Right subplot summary.\nIn region II the entropy of the model is much lower.", fontsize=8.5)
        page.insert_text((315, 145), "than that of the baseline random graph distribution.\nNo polynomial test distinguishes them.", fontsize=8.5)
        # 下方为标准 11pt 单栏全宽正文与带公式右编号的行间公式
        body_1 = (
            "Throughout this paper we study high-dimensional geometric graphs and establish tight thresholds "
            "for testing dependency structures.\n"
            "Associated to random geometric graphs with latent vectors are a wide range of statistical and "
            "computational problems across domains.\n"
            "Our main theorem characterizes the exact regime in which triangle counts remain suboptimal."
        )
        page.insert_text((90, 240), body_1, fontsize=11)
        page.insert_text((175, 340), "H0 : G ~ G(n, p) versus", fontsize=11)
        page.insert_text((310, 340), "H1 : G ~ RGG(n, d, p). (1)", fontsize=11)
        body_2 = (
            "We further prove that cluster expansion recovers the optimal information-theoretic threshold.\n"
            "All auxiliary lemmas and concentration bounds follow the same notation throughout the analysis."
        )
        page.insert_text((90, 385), body_2, fontsize=11)
        result = parse_pdf(doc.tobytes(), storage_root=tmp_path)

    text = result.markdown
    assert text.index("H0 : G ~ G(n, p) versus") < text.index("H1 : G ~ RGG(n, d, p). (1)") < text.index("We further prove")
    assert text.index("Throughout this paper") < text.index("H0 : G ~ G(n, p) versus")
    _assert_coordinates(result)


def test_two_column_page_with_full_column_diagram_on_left_does_not_interleave(tmp_path):
    """双栏页左栏为整栏高的架构图标签与图注、右栏为多段正文时，应保持双栏阅读序而不逐行穿插。"""
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        # 左栏：整栏高度的网络层示意图标签 + 底部图注（无普通散文段落）
        for idx, y in enumerate(range(90, 560, 45)):
            page.draw_rect((55, y - 14, 250, y + 10))
            page.insert_text((75, y), f"3x3 conv, {64 * (1 + idx % 4)}", fontsize=8.5)
        page.insert_text((48, 630), "Figure 3. Example deep residual\nnetwork architecture for ImageNet.", fontsize=9)
        # 右栏：标准半栏多段正文与子标题（确保每行 x1 < 580 不越界）
        page.insert_text((315, 90), "Residual Network. Based on the plain\nnetwork above, we insert shortcuts\nacross identical feature dimensions.", fontsize=9.5)
        page.insert_text((315, 220), "3.4. Implementation", fontsize=12, fontname="hebo")
        page.insert_text((315, 255), "Our implementation for ImageNet follows\nstandard practice with random cropping\nand horizontal mirroring in training.", fontsize=9.5)
        page.insert_text((315, 420), "We adopt batch normalization right\nafter each convolution and before\nactivation to stabilize optimization.", fontsize=9.5)
        result = parse_pdf(doc.tobytes(), PDFParseOptions(strip_chart_text_debris=False), storage_root=tmp_path)

    md = result.markdown
    # 左栏的 Figure 3 图注必须在右栏所有正文之前输出，右栏内部不被左栏 '3x3 conv' 打断
    assert md.index("Figure 3. Example deep residual") < md.index("Residual Network.")
    assert md.index("Residual Network.") < md.index("### 3.4. Implementation") < md.index("We adopt batch normalization")
    between_right = md[md.index("Residual Network."):md.index("We adopt batch normalization")]
    assert "3x3 conv" not in between_right
    _assert_coordinates(result)


def test_post_references_sections_inline_numbers_small_caps_and_checklist_exclusion(tmp_path):
    """验证同基线编号拼接、Small-Caps 标题识别，以及 References 后无编号附录/Checklist 不泄漏。"""
    with pymupdf.open() as doc:
        p1 = doc.new_page(width=600, height=800)
        for idx in range(5):
            p1.insert_text((60, 80 + idx * 15), f"Standard ten point body sentence number {idx} for baseline estimation.", fontsize=10)
        # 模拟 ICLR Small-Caps 拆分的同基线 '1' (12pt) + 'INTRODUCTION' (首字母 12pt，其余 9.6pt 连续排字)
        p1.insert_text((60, 190), "1", fontsize=12)
        writer = pymupdf.TextWriter(p1.rect)
        font = pymupdf.Font("helv")
        writer.append((78, 190), "I", font=font, fontsize=12)
        writer.append(writer.last_point, "NTRODUCTION", font=font, fontsize=9.6)
        writer.write_text(p1)
        p1.insert_text((60, 220), "Main body prose under the small-caps introduction heading.", fontsize=10)
        # 模拟 ACL 同基线拆分的两个块：'2' + 'Related Work'
        p1.insert_text((60, 270), "2", fontsize=12, fontname="hebo")
        p1.insert_text((78, 270), "Related Work", fontsize=12, fontname="hebo")
        p1.insert_text((60, 300), "Discussion of prior multimodal retrieval systems.", fontsize=10)
        p1.insert_text((60, 360), "References", fontsize=12, fontname="hebo")
        p1.insert_text((60, 390), "[1] Vaswani et al., Attention Is All You Need, 2017.", fontsize=9.5)

        # 第 2 页：References 之后的附录出现与正文重名的 'Approach' 及 'NeurIPS Paper Checklist'
        p2 = doc.new_page(width=600, height=800)
        p2.insert_text((60, 80), "Approach", fontsize=12, fontname="hebo")
        p2.insert_text((60, 115), "Extended appendix implementation details that must stay excluded.", fontsize=10)
        p2.insert_text((60, 200), "NeurIPS Paper Checklist", fontsize=13, fontname="hebo")
        p2.insert_text((60, 235), "2. Limitations", fontsize=12, fontname="hebo")
        p2.insert_text((60, 265), "Checklist answer text that must also stay excluded.", fontsize=10)
        data = doc.tobytes()

    result = parse_pdf(data, storage_root=tmp_path)
    assert "## 1 INTRODUCTION" in result.markdown
    assert "## 2 Related Work" in result.markdown
    assert "References" not in result.markdown
    assert "Extended appendix implementation" not in result.markdown
    assert "NeurIPS Paper Checklist" not in result.markdown
    assert "Checklist answer text" not in result.markdown
    _assert_coordinates(result)


def test_multiline_11pt_title_author_band_hash_escape_and_table_header_guard(tmp_path):
    """验证 11pt 模板紧凑双行标题合并、双栏首页作者区分带、表格 Method 列头保护与行首 '#' 转义。"""
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        # 11pt 正文下 14.35pt (\Large, ratio ~1.30) 的紧凑双行主标题（松散框轻微重叠）
        page.insert_text((95, 75), "Striking Gold in Advertising: Standardization and Exploration", fontsize=14.35, fontname="hebo")
        page.insert_text((225, 90), "of Ad Text Generation", fontsize=14.35, fontname="hebo")
        # 双栏并排作者块（位于 Abstract 上方）
        page.insert_text((110, 128), "Alice Smith1   Bob Jones2", fontsize=12, fontname="hebo")
        page.insert_text((345, 128), "Carol White1   David Brown2", fontsize=12, fontname="hebo")
        page.insert_text((160, 150), "{alice, carol}@university.edu", fontsize=11)
        # 左栏 Abstract 与 1. Introduction（含段首粗体引导句与连字符断行）
        page.insert_text((140, 200), "Abstract", fontsize=12, fontname="hebo")
        page.insert_text((45, 228), "We study automatic ad text generation across diverse domains.\nOur benchmark covers multiple realistic evaluation protocols.", fontsize=11)
        page.insert_text((45, 310), "1. Introduction", fontsize=12, fontname="hebo")
        page.insert_text((45, 340), "Recent progress in language models enables scalable ad copywriting\nacross search and display channels.", fontsize=11)
        # 右栏：表格列头 'Method' | '# params' | 'Score' 与段首粗体词句子
        page.insert_text((320, 200), "Method", fontsize=11, fontname="hebo")
        page.insert_text((395, 200), "# params", fontsize=11, fontname="hebo")
        page.insert_text((485, 200), "Score", fontsize=11, fontname="hebo")
        page.insert_text((320, 225), "Baseline 110M 84.2", fontsize=11)
        page.insert_text((320, 280), "Data.", fontsize=11, fontname="hebo")
        page.insert_text((352, 280), "During our experiment, besides down-", fontsize=11)
        page.insert_text((320, 296), "loading public corpora, we audit every split carefully.", fontsize=11)
        result = parse_pdf(doc.tobytes(), storage_root=tmp_path)

    assert result.metadata["title"] == "Striking Gold in Advertising: Standardization and Exploration of Ad Text Generation"
    assert f"# {result.metadata['title']}" in result.markdown
    # 右侧作者必须在左栏 Abstract 和 1. Introduction 之前输出，且作者名不被误标为 ## 标题
    assert result.markdown.index("Carol White1") < result.markdown.index("## Abstract") < result.markdown.index("## 1. Introduction")
    assert "## Alice Smith1" not in result.markdown and "## Carol White1" not in result.markdown
    # 表格列头 'Method' 不得误标为 '## Method'，'# params' 必须转义为 '\# params'
    assert "## Method" not in result.markdown
    assert r"\# params" in result.markdown
    assert not any(line.startswith("# params") for line in result.markdown.splitlines())
    _assert_coordinates(result)


def test_full_width_three_line_text_table_divides_two_column_bands(tmp_path):
    """双栏页中的通栏三线原生文本表（table*）应阻断上下双栏串栏，并保持表内按行从左到右顺序。"""
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        page.insert_text((45, 70), "Upper left prose paragraph introduces the experimental setup in detail.", fontsize=10)
        page.insert_text((320, 70), "Upper right prose paragraph concludes Section 3 before the main table.", fontsize=10)
        # 绘制通栏三线表（toprule / midrule / bottomrule）+ 左对齐短表题
        page.insert_text((50, 165), "Table 1: Main comparison.", fontsize=10, fontname="hebo")
        for y in (176, 200, 250):
            page.draw_line((50, y), (550, y), width=1.0)
        page.insert_text((60, 192), "Model", fontsize=9.5)
        page.insert_text((360, 192), "Top-1 Acc", fontsize=9.5)
        page.insert_text((60, 218), "ResNet-50", fontsize=9.5)
        page.insert_text((360, 218), "76.15", fontsize=9.5)
        page.insert_text((60, 238), "ViT-B/16", fontsize=9.5)
        page.insert_text((360, 238), "77.91", fontsize=9.5)
        # 表格下方的双栏正文
        page.insert_text((45, 310), "Lower left prose paragraph analyzes the gains observed in Table 1.", fontsize=10)
        page.insert_text((320, 310), "Lower right prose paragraph discusses computational trade-offs.", fontsize=10)
        result = parse_pdf(doc.tobytes(), storage_root=tmp_path)

    md = result.markdown
    order = [
        "Upper left prose",
        "Upper right prose",
        "Table 1: Main comparison.",
        "Model",
        "Top-1 Acc",
        "ResNet-50",
        "76.15",
        "ViT-B/16",
        "77.91",
        "Lower left prose",
        "Lower right prose",
    ]
    positions = [md.index(token) for token in order]
    assert positions == sorted(positions)
    assert "ResNet-50 76.15\nViT-B/16 77.91" in md
    _assert_coordinates(result)


def test_large_illustration_keeps_the_visible_caption_below_it(tmp_path):
    with pymupdf.open() as doc:
        figure = doc.new_page(width=400, height=500)
        figure.insert_image((20, 20, 380, 350), stream=_raster((50, 120, 170)), keep_proportion=False)
        figure.insert_text((25, 375), "Figure 1. Native caption below the large illustration.")
        scan = doc.new_page(width=400, height=500)
        scan.insert_image(scan.rect, stream=_raster((160, 90, 40)), keep_proportion=False)
        scan.insert_text((25, 375), "A hidden OCR layer over the full-page image.", render_mode=3)
        result = parse_pdf(doc.tobytes(), storage_root=tmp_path)
    assert [page["kind"] for page in result.metadata["pages"]] == ["text", "scanned"]
    assert "Native caption below the large illustration" in result.markdown
    assert "hidden OCR layer" not in result.markdown
    _assert_coordinates(result)


@pytest.mark.parametrize("exclude_appendix", [False, True])
@pytest.mark.parametrize("exclude_references", [False, True])
def test_references_after_appendix_respect_independent_options(tmp_path, exclude_appendix, exclude_references):
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((60, 110), "Introduction", fontsize=14)
        page.insert_text((60, 140), "The introductory paragraph begins the paper.")
        page.insert_text((60, 270), "Appendix A. Supplementary Experiments", fontsize=14)
        page.insert_text((60, 300), "The appendix describes additional results.")
        other = doc.new_page()
        other.insert_text((60, 120), "References", fontsize=14)
        citation = "Publication. arXiv preprint arXiv:1607.01097, 2016."
        other.insert_text((60, 155), citation)
        options = PDFParseOptions(exclude_appendix=exclude_appendix, exclude_references=exclude_references)
        result = parse_pdf(doc.tobytes(), options, storage_root=tmp_path)
    assert ("additional results" in result.markdown) is not exclude_appendix
    assert (citation in result.markdown) is not exclude_references
    _assert_coordinates(result)


def test_page_number_sequence_removes_overlaid_footer_and_keeps_body_values(tmp_path):
    with pymupdf.open() as doc:
        for i, footer in enumerate(("15000", "5001", "5002"), 1):
            page = doc.new_page(width=420, height=590)
            page.insert_text((45, 120), f"Experiment {i} uses identifier 5001 in the body.")
            page.insert_text((203, 557), footer)
        result = parse_pdf(doc.tobytes(), storage_root=tmp_path)
    assert sum("uses identifier 5001" in block for block in _slices(result)) == 3
    assert not {"15000", "5001", "5002"}.intersection(_slices(result))
    _assert_coordinates(result)


def test_running_header_matching_homepage_title_preserves_only_the_title(tmp_path):
    title = "A Paper Title Shared with the Running Header"
    with pymupdf.open() as doc:
        doc.set_metadata({"title": title})
        for i in range(5):
            page = doc.new_page()
            if i == 0:
                page.insert_text((100, 105), title, fontsize=19, fontname="hebo")
            else:
                page.insert_text((190, 32), title, fontsize=9)
            page.insert_text((55, 165), f"Distinct text on page {i + 1} follows the heading.")
        result = parse_pdf(doc.tobytes(), storage_root=tmp_path)
    assert _slices(result)[0] == f"# {title}"
    assert result.markdown.count(title) == 1
    assert result.source_blocks[0].locator.bbox[1] > 0.08
    _assert_coordinates(result)


def test_table_captions_separate_equal_width_ruled_tables(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        for i, top in enumerate((100, 235), 1):
            page.insert_text((50, top - 9), f"Table {i}. Model comparison.", fontsize=10, fontname="hebo")
            for y in (top, top + 24, top + 82):
                page.draw_line((50, y), (540, y))
            for dy, label, value in ((17, "Method", "Score"), (42, f"Model Alpha {i}", "17.1"),
                                     (64, f"Model Beta {i}", "18.2")):
                page.insert_text((56, top + dy), label, fontsize=10)
                page.insert_text((390, top + dy), value, fontsize=10)
        result = parse_pdf(doc.tobytes(), storage_root=tmp_path)
    assert _slices(result) == [
        "Table 1. Model comparison.", "Method Score\nModel Alpha 1 17.1\nModel Beta 1 18.2",
        "Table 2. Model comparison.", "Method Score\nModel Alpha 2 17.1\nModel Beta 2 18.2",
    ]
    _assert_coordinates(result)


def test_native_digit_scripts_survive_pdf_and_markdown_normalization(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page()
        page.insert_text((50, 120), "224", fontsize=12)
        page.insert_text((50 + pymupdf.get_text_length("224", fontsize=12), 115), "2", fontsize=8)
        page.insert_text((50, 160), "Area 144² and identifier 2242.", fontsize=12)
        result = parse_pdf(doc.tobytes(), storage_root=tmp_path)
    assert _slices(result) == ["224²", "Area 144² and identifier 2242."]
    _assert_coordinates(result)


@pytest.mark.parametrize("fraction_rule", [True, False])
def test_numbered_display_fraction_uses_geometry_and_one_source_block(tmp_path, fraction_rule):
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        page.insert_text((60, 99), "A paragraph introducing the equation.")
        page.insert_text((231, 160), "x =", fontsize=12)
        page.insert_text((271, 153), "a", fontsize=10)
        page.insert_text((271, 169), "b", fontsize=10)
        page.insert_text((528, 160), "(7)", fontsize=12)
        if fraction_rule:
            page.draw_line((266, 157), (285, 157), width=0.5)
        page.insert_text((60, 210), "The next paragraph belongs outside the equation.")
        result = parse_pdf(doc.tobytes(), storage_root=tmp_path)
    if fraction_rule:
        assert _slices(result) == [
            "A paragraph introducing the equation.", "$$\nx =\\frac{a}{b} \\tag{7}\n$$",
            "The next paragraph belongs outside the equation.",
        ]
        assert result.source_blocks[1].locator.bbox[2] > 0.88
    else:
        assert "$$" not in result.markdown and "(7)" in result.markdown
    _assert_coordinates(result)


@pytest.mark.parametrize(("annotations", "rotation"), [(True, 0), (True, 90), (False, 0)])
def test_wrapped_visible_link_uses_matching_annotations_and_exact_offsets(tmp_path, annotations, rotation):
    full_url = "https://example.org/paper"
    with pymupdf.open() as doc:
        page = doc.new_page(width=400, height=500)
        page.insert_text((65, 120), "Code available at https://example.", fontsize=11)
        page.insert_text((65, 134), "org/paper. The repository includes the examples.", fontsize=11)
        if annotations:
            for rect in ((150, 108, 231, 123), (65, 123, 112, 137)):
                page.insert_link({"kind": pymupdf.LINK_URI, "from": pymupdf.Rect(rect), "uri": full_url})
        page.set_rotation(rotation)
        result = parse_pdf(doc.tobytes(), storage_root=tmp_path)
    assert (f"<{full_url}>. The repository" in result.markdown) is annotations
    assert ("https://example.\norg/paper." in result.markdown) is not annotations
    _assert_coordinates(result)


def test_multiline_table_caption_reaches_rules_without_eating_caption_text(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        page.insert_text((50, 62), "Table 1. Validation model scores.", fontsize=10)
        page.insert_text((50, 74), "The validation split is the same for every model.", fontsize=10)
        page.insert_text((50, 86), "Scores are expressed as percentages.", fontsize=10)
        page.insert_text((50, 98), "Each row represents one configuration.", fontsize=10)
        for y in (122, 144, 208):
            page.draw_line((50, y), (540, y))
        for y, label, score in ((136, "Method", "Score"), (160, "Alpha", "17.1"), (179, "Beta", "18.2")):
            page.insert_text((60, y), label, fontsize=10)
            page.insert_text((400, y), score, fontsize=10)
        result = parse_pdf(doc.tobytes(), storage_root=tmp_path)
    assert "Each row represents one configuration." in result.markdown
    assert "Method Score\nAlpha 17.1\nBeta 18.2" in _slices(result)
    _assert_coordinates(result)


@pytest.mark.parametrize("tagged", [True, False])
def test_display_assignment_recovers_subscript_without_fraction_rule(tmp_path, tagged):
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        page.insert_text((55, 114), "The following display gives the assigned value in this expression.")
        page.insert_text((264, 160), "f(x) = y", fontsize=12)
        x = 264 + pymupdf.get_text_length("f(x) = y", fontsize=12)
        page.insert_text((x, 163), "2", fontsize=8)
        if tagged:
            page.insert_text((528, 160), "(8)", fontsize=12)
        page.insert_text((55, 210), "The paragraph below the display still belongs in this column.")
        result = parse_pdf(doc.tobytes(), storage_root=tmp_path)
    trailer = r" \tag{8}" if tagged else ""
    assert f"$$\nf(x) = y_{{2}}{trailer}\n$$" in _slices(result)
    _assert_coordinates(result)


def test_incomplete_or_inline_assignment_does_not_become_display_math(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        page.insert_text((264, 150), "f(x)", fontsize=12)
        page.insert_text((280, 154), "2", fontsize=8)
        page.insert_text((296, 150), "=", fontsize=12)
        page.insert_text((250, 210), "g(x) = y", fontsize=12)
        page.insert_text((293, 214), "2", fontsize=8)
        page.insert_text((344, 210), "is the value used throughout our analysis.", fontsize=12)
        page.insert_text((241, 280), "z(x) = x", fontsize=12)
        page.insert_text((280, 283), "3", fontsize=8)
        page.insert_text((297, 268), "numerator", fontsize=10)
        page.insert_text((297, 294), "denominator", fontsize=10)
        page.insert_text((362, 280), "+ y", fontsize=12)
        page.insert_text((528, 280), "(9)", fontsize=12)
        result = parse_pdf(doc.tobytes(), storage_root=tmp_path)
    assert "$$" not in result.markdown
    assert "value used throughout our analysis." in result.markdown
    assert "numerator" in result.markdown and "denominator" in result.markdown
    _assert_coordinates(result)


def test_visible_prose_word_spacing_combines_one_small_gap_and_keeps_compound():
    text = "This par tial sentence contains a malformedspace boundary."
    glyphs = []
    x = 50.0
    for i, char in enumerate(text):
        if text[:i].endswith("malformed"):
            x += 3.7
        width = 5 if char != " " else (0.3 if text[:i].endswith("par") else 2.8)
        glyphs.append(({"c": char, "bbox": (x, 90, x + width, 100), "origin": (x, 100)}, 10.0))
        x += width
    assert pdf_backend._reflow_word_spaces(text, glyphs) == "This partial sentence contains a malformed space boundary."
    block = TextBlock(1, [TextLine(s, (0, 0, 80, 10), (10,), False) for s in (
        "Compare English-", "to-German translation and multi-", "plicative attention.",
    )], (0, 0, 80, 10))
    assert block.raw_text == "Compare English-to-German translation and multiplicative attention."
    title = TextBlock(2, [TextLine(s, (0, 0, 80, 10), (10,), False) for s in (
        "LARGE LAN-", "GUAGE MODELS",
    )], (0, 0, 80, 10), heading_level=1)
    assert title.text == "# LARGE LANGUAGE MODELS"


@pytest.mark.parametrize("render_succeeds", [True, False])
def test_tall_rotated_figure_removes_words_only_when_the_image_covers_them(tmp_path, monkeypatch, render_succeeds):
    if not render_succeeds:
        def fail(*args, **kwargs):
            raise ValueError("simulated crop failure")
        monkeypatch.setattr(pdf_backend, "render_jpeg", fail)
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        page.draw_rect((100, 105, 460, 580), color=(0.6, 0.6, 0.6))
        for row, bottom in enumerate((225, 515)):
            for column in range(9):
                page.insert_text((120 + column * 38, bottom), f"plotword{row}{column}", rotate=90, fontsize=9)
        page.insert_text((90, 610), "Figure 1: Two panels with rotated word labels.", fontsize=11)
        result = parse_pdf(doc.tobytes(), PDFParseOptions(render_vector_figures=True), storage_root=tmp_path)
    assert bool(result.images) is render_succeeds
    assert ("plotword00" in result.markdown) is not render_succeeds
    assert ("plotword18" in result.markdown) is not render_succeeds
    assert "Figure 1: Two panels with rotated word labels." in result.markdown
    if render_succeeds:
        _, top, _, bottom = result.images[0].source_locators[0].bbox
        assert top < 0.15 and bottom > 0.7
    _assert_coordinates(result)


def test_internal_table_rule_does_not_end_the_grid(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        columns = (61, 168, 256, 350, 445)
        for x, value in zip(columns, ("Method", "Fold", "Score", "Time", "Size"), strict=True):
            page.insert_text((x, 86), value, fontsize=10)
        for rule in (94, 122, 145):
            page.draw_line((50, rule), (510, rule))
        for n, y in enumerate((108, 134, 156, 168, 180, 192)):
            for x, value in zip(columns, (f"Model {n}", "2", f"{30+n}.1", "9", "24M"), strict=True):
                page.insert_text((x, y), value, fontsize=10)
        page.insert_text((50, 218), "Table 1: Scores for the validation set.", fontsize=10)
        page.insert_text((50, 258), "This paragraph discusses the method without belonging to the table.", fontsize=10)
        result = parse_pdf(doc.tobytes(), storage_root=tmp_path)
    table = next(block for block in _slices(result) if block.startswith("| Method"))
    assert "| Model 0 | 2 | 30.1 | 9 | 24M |" in table
    assert "| Model 5 | 2 | 35.1 | 9 | 24M |" in table
    assert "Table 1:" not in table and "This paragraph" not in table
    _assert_coordinates(result)


@pytest.mark.parametrize("render", [False, True])
def test_numbered_cases_stay_together_even_when_their_latex_is_ambiguous(tmp_path, render):
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        page.insert_text((55, 112), "The value is given by the following cases.")
        page.insert_text((160, 164), "f(x) =", fontsize=11)
        page.insert_text((221, 155), "0", fontsize=11)
        page.insert_text((248, 155), "if x = 0", fontsize=11)
        page.insert_text((221, 172), "1", fontsize=11)
        page.insert_text((248, 172), "otherwise.", fontsize=11)
        page.insert_text((525, 164), "(3)", fontsize=11)
        page.insert_text((55, 211), "This paragraph follows the display.")
        options = PDFParseOptions(render_vector_figures=render)
        result = parse_pdf(doc.tobytes(), options, storage_root=tmp_path)
    equation, = [block for block in _slices(result) if "(3)" in block]
    assert all(phrase in equation for phrase in ("f(x) =", "if x = 0", "otherwise."))
    assert "paragraph follows" not in equation
    assert bool(result.images) is render
    if render:
        assert result.images[0].image_source_type == "pdf_equation"
        assert "![Equation (3)](" in equation
    _assert_coordinates(result)


def test_linked_panels_with_long_labels_are_cropped_as_one_figure(tmp_path):
    with pymupdf.open() as doc:
        page = doc.new_page(width=600, height=800)
        for box in ((67, 95, 293, 329), (306, 95, 529, 188), (306, 201, 529, 339)):
            page.draw_rect(box, color=(0, 0, 0.4))
        page.insert_text((77, 234), "This long label explains an input to the flowchart.", fontsize=8)
        page.insert_text((315, 147), "This long label describes an intermediate step.", fontsize=8)
        page.insert_text((315, 313), "This long label describes the condition and output.", fontsize=8)
        page.insert_text((60, 360), "Figure 1: The complete multi-panel flowchart.", fontsize=10)
        page.insert_text((60, 390), "This paragraph belongs to the body of the paper.", fontsize=10)
        options = PDFParseOptions(render_vector_figures=True)
        result = parse_pdf(doc.tobytes(), options, storage_root=tmp_path)
    image, = result.images
    left, top, right, bottom = image.source_locators[0].bbox
    assert left <= 67 / 600 + 1e-4 and right >= 529 / 600 - 1e-4
    assert top <= 95 / 800 + 1e-4 and 339 / 800 - 1e-4 <= bottom < 350 / 800
    assert "long label" not in result.markdown
    assert "complete multi-panel flowchart" in result.markdown
    assert "belongs to the body" in result.markdown
    _assert_coordinates(result)
