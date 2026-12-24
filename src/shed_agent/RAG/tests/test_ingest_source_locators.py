import io
import json
import zipfile
from dataclasses import replace
from hashlib import sha256

import pytest
from PIL import Image

from shed_agent.RAG import CitationSource, SourceLocator
from shed_agent.RAG.ingest import (
    PageGeometry,
    PDFParseOptions,
    PreparedPDFDocument,
    SourceBlock,
    SourceIndex,
    assign_chunk_locators,
    build_prepared_document_from_mineru_zip,
    build_source_index,
    clean_quote,
    index_document_sources,
    locate_lines,
    page_blocks,
    parse_pdf,
    source_blocks_to_wire,
)
from shed_agent.RAG.ingest.doc_reader import ReadResult
from shed_agent.RAG.ingest.document_source import sanitize_read_result
from shed_agent.RAG.ingest.models import StoredImage
from shed_agent.RAG.ingest.source_locator import remap_edited_page_blocks
from shed_agent.RAG.ingest.source_remap import TextEdit, _link_destination_end, _normalized_markdown, remap_blocks_by_lines


@pytest.mark.parametrize(("rotation", "bbox"), [
    (0, (0.1, 0.1, 0.5, 0.2)),
    (90, (0.8, 0.1, 0.9, 0.5)),
    (180, (0.5, 0.8, 0.9, 0.9)),
    (270, (0.1, 0.5, 0.2, 0.9)),
])
def test_pdf_user_space_projects_into_rotated_crop(rotation, bbox):
    geometry = PageGeometry((100, 100, 300, 200), rotation)
    assert geometry.bbox((120, 180, 200, 190)) == bbox
    assert geometry.bbox((-200, -100, 400, 500)) == (0, 0, 1, 1)


def test_visual_order_uses_the_previous_hit_in_its_column():
    phrase = "same caption text in both columns"
    left = "first paragraph on the left"
    right = "first paragraph on the right"
    text = f"{left}\n{phrase}\n{right}\n{phrase}"
    lines = [left, right, phrase, phrase]
    boxes = [(10, 80, 100, 90), (120, 80, 220, 90), (10, 65, 100, 75), (120, 65, 220, 75)]
    assert locate_lines(text, lines, boxes) == [0, text.index(right), text.index(phrase), text.rindex(phrase)]
    assert locate_lines("rate 15.5%\nrate 5", ["15", "rate 5%", "rate 5"]) == [None, None, 11]


def test_page_blocks_group_visual_paragraphs_and_serialize_only_verified_regions():
    first = "1 Start of a long numbered paragraph"
    continuation = "finishes here."
    last = "2 Final paragraph."
    text = f"{first}\n{continuation}\nUnmatched evidence.\n{last}"
    lines = [
        {"text": first, "bbox": (10, 80, 140, 90)},
        {"text": continuation, "bbox": (10, 66, 60, 76)},
        {"text": last, "bbox": (10, 30, 100, 40)},
    ]
    blocks = page_blocks(text, 10, 4, lines, PageGeometry((0, 0, 200, 100)), source_hash="revision")
    assert [text[block.start - 10:block.end - 10].strip() for block in blocks] == [
        first + "\n" + continuation, "Unmatched evidence.", last,
    ]
    assert [block.locator.bbox for block in blocks] == [(0.05, 0.1, 0.7, 0.34), None, (0.05, 0.6, 0.5, 0.7)]
    wire = source_blocks_to_wire([*blocks, replace(blocks[0], start=-1), replace(blocks[0], end=2**32)])
    assert len(wire) == 3
    assert json.loads(wire[0].locator_json) == {
        "type": "pdf", "page": 4, "mapping": "exact", "source_hash": "revision",
        "source_id": f"pdf:4:0:{text.index('Unmatched')}", "bbox": [0.05, 0.1, 0.7, 0.34],
    }
    assert json.loads(wire[1].locator_json) == {"type": "pdf", "page": 4, "mapping": "exact", "source_hash": "revision"}


def test_remap_after_table_and_url_rewrites_binds_images_and_assigns_chunk_evidence():
    table = "<table><tr><td>阈值</td><td>&lt;1.5</td></tr></table>"
    old_image = "![第二页插图](images/p2.jpg)"
    old = table + "\r\n\r\n" + old_image + "\r\n\r\n增长率为5%。"
    image_url = "local://images/p2.jpg"
    new_table = "| 阈值 | <1.5 |\n| --- | --- |"
    final = f"{new_table}\n\n中间内容不可定位。\n\n![第二页插图]({image_url})\n\n增长率为50%。"
    ranges = [(0, len(table)), (old.index(old_image), old.index(old_image) + len(old_image)), (old.index("增长"), len(old))]
    blocks = tuple(SourceBlock(
        start=start, end=end, locator=SourceLocator(type="pdf", page=page, source_hash="revision"),
    ) for page, (start, end) in enumerate(ranges, 1))
    image = StoredImage(original_ref="images/p2.jpg", serving_url=image_url, mime_type="image/jpeg",
                        sha256="image", image_source_type="mineru_figure")
    doc = PreparedPDFDocument(markdown=old, source_blocks=blocks, images=(image,), file_hash="revision", metadata={})
    index, (bound_image,) = index_document_sources(doc, final)
    assert index is not None
    assert [block.locator.page for block in index.blocks] == [1, 2]
    assert bound_image.source_locators == (SourceLocator(type="pdf", page=2, source_hash="revision", mapping="exact"),)
    assert index.locators(final.index("增长"), len(final)) == ()

    chunk = CitationSource(chunk_id="chunk", knowledge_id="version", knowledge_base_id="lib", chunk_index=0,
                           start_at=0, end_at=len(final), text=final)
    (located,) = assign_chunk_locators(index, [chunk])
    assert located.source_locators is not None
    assert [locator.page for locator in located.source_locators] == [1, 2]
    assert all(locator.partial for locator in located.source_locators)
    assert located.source_locators[0].quote == "| 阈值 | <1.5 | | --- | --- |"
    assert located.source_locators[1].quote == ""


@pytest.mark.parametrize(("final", "expected_page"), [
    ("第一页正文。", 1),
    ("完全不同的文本", None),
    ("第一页正文。\n\n![图注已变更](local://p2.jpg)", 1),
])
def test_second_remap_clears_deleted_or_unmatched_image_locations(final, expected_page):
    original = "第一页正文。\n\n![第二页图片](local://p2.jpg)"
    locator = SourceLocator(type="pdf", page=2, bbox=(0.2, 0.2, 0.6, 0.6))
    blocks = (SourceBlock(start=0, end=len("第一页正文。"), locator=SourceLocator(type="pdf", page=1)),
              SourceBlock(start=original.index("!["), end=len(original), locator=locator))
    image = StoredImage(original_ref="p2.jpg", serving_url="local://p2.jpg", mime_type="image/jpeg",
                        sha256="image", image_source_type="pdf_embedded", source_locators=(locator,))
    doc = PreparedPDFDocument(markdown=original, source_blocks=blocks, images=(image,), file_hash="revision",
                              metadata={}, source_index=SourceIndex(original, blocks))
    index, (remapped_image,) = index_document_sources(doc, final)
    assert (index.blocks[0].locator.page if index else None) == expected_page
    assert remapped_image.source_locators == ()
    assert doc.images[0].source_locators == (locator,)


def test_source_remap_keeps_entity_after_unknown_ampersand():
    old, new = "a&bad&lt;1.5", "a&bad<1.5"
    original = SourceBlock(start=0, end=len(old), locator=SourceLocator(type="pdf", page=2))
    assert _normalized_markdown(old)[0] == "abad<1.5"
    assert remap_blocks_by_lines([original], old, new) == (
        SourceBlock(start=0, end=len(new), locator=SourceLocator(type="pdf", page=2, mapping="exact")),
    )


@pytest.mark.parametrize(("text", "key"), [
    ("<td>A&B</td><td>C;</td>", "abc"),
    ("<table><tr><td>R&D</td></tr></table>;", "rd"),
    ("R&D<b>bold</b>; end", "rdboldend"),
    ("R&D[link](https://a.co); end", "rdlinkend"),
    ("a&CounterClockwiseContourIntegral;b", "ab"),
    ("a&#" + "0" * 28 + "60;b", "a<b"),
    ("a&#x" + "0" * 27 + "3C;b", "a<b"),
    ("a &notAnEntity; b", "anotanentityb"),
])
def test_source_remap_entity_scanner_never_crosses_markup_boundaries(text, key):
    assert _normalized_markdown(text)[0] == key


def test_html_table_with_literal_ampersand_remaps_to_gfm():
    old = "<table><tr><td>A&B</td><td>C;</td></tr></table>"
    new = "| A&B | C; |\n| --- | --- |"
    locator = SourceLocator(type="pdf", page=2, bbox=(0.1, 0.2, 0.6, 0.6), mapping="exact")
    original = SourceBlock(start=0, end=len(old), locator=locator)
    assert remap_blocks_by_lines([original], old, new) == (SourceBlock(start=0, end=len(new), locator=locator),)


def test_chunk_projection_clears_old_locations_when_alignment_has_no_index():
    old_locator = SourceLocator(type="pdf", page=2, bbox=(0.2, 0.2, 0.6, 0.6))
    chunk = CitationSource(chunk_id="chunk", knowledge_id="version", knowledge_base_id="lib", chunk_index=0,
                           start_at=0, end_at=12, text="Old evidence", source_locators=(old_locator,))
    external = replace(chunk, chunk_id="external", start_at=None, end_at=None)
    projected, still_external = assign_chunk_locators(None, [chunk, external])
    assert projected.source_locators is None
    assert still_external.source_locators == chunk.source_locators == (old_locator,)


@pytest.mark.parametrize("shape", ['{} "fig title"', '<{}> "fig (title)"', r'{}\(tail\) "fig title"'])
def test_source_remap_skips_long_inline_image_destinations(shape):
    target = shape.format("data:image/png;base64," + "A" * 5000)
    old, new = f"![图注]({target})", "![图注](local://p2.jpg)"
    original = SourceBlock(start=0, end=len(old), locator=SourceLocator(type="pdf", page=2))
    image = StoredImage(original_ref="p2.jpg", serving_url="local://p2.jpg", mime_type="image/jpeg",
                        sha256="image", image_source_type="pdf_embedded")
    index, (attached,) = build_source_index(old, [original], new, [image])
    assert _normalized_markdown(old)[0] == "图注"
    assert index is not None and attached.source_locators[0].page == 2


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_source_remap_skips_single_line_break_in_destination_but_stops_at_blank_line(newline):
    old = f'详见[参考资料](https://example.com/a{newline}"ref title")说明。'
    new = "详见参考资料说明。"
    original = SourceBlock(start=0, end=len(old), locator=SourceLocator(type="pdf", page=2))
    [mapped] = remap_blocks_by_lines([original], old, new)
    assert new[mapped.start:mapped.end] == new
    assert _link_destination_end(old.replace(newline, newline + newline), old.index("](") + 1) is None
    large = "(" + "a" * (1 << 20)
    assert _link_destination_end(large[:-1] + ")", 0) == len(large)
    assert _link_destination_end(large + ")", 0) is None


def test_overlaps_use_half_open_ranges_and_keep_complete_clean_quotes():
    text = "<b>Alpha</b> ![figure](local://figure) [link](local://doc) " + "尾" * 400
    a = text.index("![")
    b = text.index("[link]")
    first = SourceLocator(type="pdf", page=5, mapping="exact")
    overlay = replace(first, page=6, bbox=(0.1, 0.1, 0.5, 0.5))
    blocks = [SourceBlock(start=b, end=len(text), locator=first), SourceBlock(start=a, end=b, locator=overlay),
              SourceBlock(start=0, end=len(text), locator=replace(first, page=4))]
    index = SourceIndex(text, blocks)
    assert [loc.page for loc in index.locators_at(b)] == [4, 5]
    assert [loc.page for loc in index.locators(a, b)] == [4, 6]
    assert index.locators(0, len(text))[0].quote == "Alpha link " + "尾" * 400
    assert len(clean_quote(text)) == 300

    blocks = [SourceBlock(start=0, end=a, locator=first), SourceBlock(start=b, end=len(text), locator=first)]
    [folded] = SourceIndex(text, blocks).locators(0, len(text))
    assert folded.quote == "Alpha link " + "尾" * 400
    assert not folded.partial


def test_precise_image_offsets_bind_repeated_asset_at_its_own_placement():
    serving = "local://shared.jpg"
    line = f"![shared]({serving})"
    final = f"{line}\n\n{line}"
    blocks = [SourceBlock(start=at, end=at + len(line), locator=SourceLocator(type="pdf", page=page))
              for page, at in enumerate((0, len(line) + 2), 1)]
    image = StoredImage(original_ref="shared.jpg", serving_url=serving, mime_type="image/jpeg",
                        sha256="shared", image_source_type="pdf_embedded")
    _, bound = build_source_index(final, blocks, final, (image, image),
                                  image_offsets=(final.index(serving), final.rindex(serving)))
    assert [item.source_locators[0].page for item in bound] == [1, 2]


@pytest.mark.parametrize("example", ["`{url}`", "~~~\n{url}\n~~~", "<pre>{url}</pre>"])
def test_implicit_image_offsets_skip_code_and_advance_per_url(example):
    url = "local://images/repeated.png"
    text = f"{example.format(url=url)}\n\n![left]({url})\n\n![right]({url})"
    blocks = tuple(SourceBlock(start=text.index(part), end=text.index(part) + len(part),
                               locator=SourceLocator(type="pdf", page=page))
                   for page, part in enumerate(text.split("\n\n"), 1))
    image = StoredImage(original_ref="repeated.png", serving_url=url, mime_type="image/png")
    doc = PreparedPDFDocument(markdown=text, source_blocks=blocks, images=(image,) * 3, file_hash="", metadata={})
    for index, images in (build_source_index(text, blocks, text, doc.images),
                          index_document_sources(doc, text + "\n")):
        assert index is not None
        assert [i.source_locators[0].page for i in images[:2]] == [2, 3]
        assert images[2].source_locators == ()


@pytest.mark.parametrize("invalid", ["\x00", "\ud800"])
@pytest.mark.parametrize("wire_blocks", [True, False])
def test_cleaning_text_keeps_repeated_image_pages_and_boxes(invalid, wire_blocks):
    url = "local://images/shared.png"
    line = f"![shared]({url})"
    text = f"{line}\n\nbad{invalid}text\n\n{line}"
    blocks = tuple(SourceBlock(start=at, end=at + len(line), locator=SourceLocator(
        type="pdf", page=page, bbox=(page / 10, 0.2, 0.7, 0.8),
    )) for at, page in [(0, 1), (text.rindex(line), 3)])
    images = tuple(StoredImage(original_ref="shared.png", serving_url=url, mime_type="image/png",
                               source_locators=(block.locator,)) for block in blocks)
    doc = PreparedPDFDocument(markdown=text, source_blocks=blocks, images=images, file_hash="", metadata={},
                              source_index=SourceIndex(text, blocks))
    cleaned = sanitize_read_result(ReadResult(markdown_content=text, prepared_document=doc,
                                              source_blocks=blocks if wire_blocks else ()))
    assert invalid not in cleaned.markdown_content
    assert cleaned.prepared_document.images == images
    assert cleaned.prepared_document.locator_blocks[-1].end == len(text) - 1


@pytest.mark.parametrize("transform", ["none", "hyphen", "link", "literal_heading"])
def test_local_pdf_wire_uses_paragraph_regions_after_rendering(tmp_path, transform):
    pymupdf = pytest.importorskip("pymupdf")
    first = "We state a short result."
    second = "The following paragraph explains the conditions for which the result is applicable."
    visible = second
    uri = "https://example.org/paper"
    if transform == "hyphen":
        visible = "The following paragraph explains the method based on atten-\ntion in our dataset."
        second = visible.replace("-\n", "")
    elif transform == "link":
        visible = "The following paragraph explains the method at https://example.\norg/paper in our dataset."
        second = visible.replace("https://example.\norg/paper", f"<{uri}>")
    elif transform == "literal_heading":
        visible = "# The following paragraph explains the conditions for this result to apply."
        second = "\\" + visible
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600, height=700)
        page.insert_text((40, 120), f"{first}\n{visible}", fontsize=10)
        if transform == "link":
            for fragment in ("https://example.", "org/paper"):
                [box] = page.search_for(fragment)
                page.insert_link({"kind": pymupdf.LINK_URI, "from": box, "uri": uri})
        page.set_rotation(270)
        data = pdf.tobytes()
    document = parse_pdf(data, PDFParseOptions(parser="pymupdf"), storage_root=tmp_path)
    assert len(document.source_blocks) == 1
    index, _ = index_document_sources(document)
    assert index is not None
    assert len(index.blocks) == 2
    assert all(block.locator.source_hash == document.file_hash for block in index.blocks)
    assert index.blocks[0].locator.bbox != index.blocks[1].locator.bbox
    wire = source_blocks_to_wire(document)
    assert [document.markdown[item.start:item.end].strip() for item in wire] == [first, second]
    assert json.loads(wire[1].locator_json)["bbox"] == list(index.blocks[1].locator.bbox)
    assert len(source_blocks_to_wire(blocks=document.source_blocks)) == 1


def test_exact_rendering_edit_spanning_paragraphs_projects_the_whole_replacement():
    left = SourceLocator(type="pdf", page=2, bbox=(0.1, 0.2, 0.6, 0.25), source_id="pdf:2:0:15")
    right = replace(left, bbox=(0.1, 0.3, 0.7, 0.35), source_id="pdf:2:15:35")
    spans = [SourceBlock(start=0, end=15, locator=left), SourceBlock(start=15, end=35, locator=right)]
    edit = TextEdit(10, 22, "<link>")
    [merged] = remap_edited_page_blocks(spans, [edit])
    assert (merged.start, merged.end, merged.locator.bbox) == (0, 29, (0.1, 0.2, 0.7, 0.35))
    assert merged.locator.source_id == "pdf:2:0:35"

    spans[1] = replace(spans[1], locator=replace(right, bbox=None))
    [page_only] = remap_edited_page_blocks(spans, [edit])
    assert page_only.locator.page == 2 and page_only.locator.bbox is None
    assert not page_only.locator.source_id


def test_local_pdf_keeps_original_box_when_repeated_short_lines_cannot_be_placed(tmp_path, monkeypatch):
    pymupdf = pytest.importorskip("pymupdf")
    from shed_agent.RAG.ingest import pdf_parser

    fine_blocks = []

    def capture_page_blocks(*args, **kwargs):
        blocks = page_blocks(*args, **kwargs)
        fine_blocks.extend(blocks)
        return blocks

    monkeypatch.setattr(pdf_parser, "page_blocks", capture_page_blocks)
    with pymupdf.open() as pdf:
        page = pdf.new_page(width=600, height=700)
        page.insert_text((40, 120), "N/A\nN/A", fontsize=10)
        data = pdf.tobytes()
    document = parse_pdf(data, PDFParseOptions(parser="pymupdf", detect_headings=False), storage_root=tmp_path)
    [fallback] = fine_blocks
    assert fallback.locator.bbox is None
    [original] = document.source_blocks
    assert original.locator.bbox is not None
    assert document.locator_blocks == (original,)
    [wire] = source_blocks_to_wire(document)
    assert json.loads(wire.locator_json)["bbox"] == list(original.locator.bbox)


@pytest.mark.parametrize("with_layout", [False, True])
def test_mineru_keeps_unverified_text_and_images_without_fabricating_pages(tmp_path, with_layout):
    pymupdf = pytest.importorskip("pymupdf")
    with pymupdf.open() as pdf:
        pdf.new_page()
        pdf.new_page()
        data = pdf.tobytes()
    with io.BytesIO() as encoded_image:
        Image.new("RGB", (16, 16)).save(encoded_image, format="PNG")
        image = encoded_image.getvalue()
    with io.BytesIO() as buffer:
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("full.md", "Unverified text.\n\n![diagram](images/figure.png)")
            archive.writestr("images/figure.png", image)
            if with_layout:
                archive.writestr("content_list.json", json.dumps([
                    {"type": "text", "text": "Unverified text."},
                    {"type": "image", "img_path": "images/figure.png", "page_idx": -1},
                    {"type": "text", "text": "Verified text.", "page_idx": 1},
                ]))
        result = build_prepared_document_from_mineru_zip(
            data, sha256(data).hexdigest(), buffer.getvalue(), PDFParseOptions(),
            storage_root=tmp_path, local_page_count=2,
        )
    assert "Unverified text." in result.markdown
    assert len(result.images) == 1 and not result.images[0].source_locators
    assert [block.locator.page for block in result.source_blocks] == ([2] if with_layout else [])
