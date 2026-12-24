"""WeKnora image_resolver 与 Markdown 扫描器的本地回归用例，不访问网络。"""

import asyncio
import base64
import io
import json
import os
import struct
import threading
import zipfile
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from PIL import Image

from shed_agent.RAG import (
    AmbiguousInlineImageError, DocumentProcessPayload, FileService, ImageRef, ImageResolver, Knowledge, KnowledgeBase,
    KnowledgeImageReader, KnowledgeService, LocalFileService, PDFDocReader, PDFParseOptions, ReadRequest, ReadResult,
    StoredImage,
    UnresolvedInlineImageError, resolve_process_config,
)
from shed_agent.RAG.ingest import (
    has_unresolved_inline_image, image_resolver, image_validation, inline_images, inline_payloads, mineru_parser,
    scan_markdown_image_targets, sort_images_by_position, split_markdown_image_target, strip_markdown_images,
    unwrap_linked_images,
)
from shed_agent.RAG.retrieval.image_evidence import filter_image_info_by_content_urls
from shed_agent.RAG.ingest.document_source import DocumentRejected, pass_through_text_blocks
from shed_agent.RAG.ingest.image_validation import gif_decode_budget, is_icon_image, validate_inline_image_data
from shed_agent.RAG.retrieval.search import ImageSearchResult


def raster(fmt="PNG", size=(128, 96), color="teal"):
    stream = io.BytesIO()
    with Image.new("RGB", size, color) as image:
        image.save(stream, fmt)
    return stream.getvalue()


def encode(data):
    return base64.b64encode(data).decode()


PNG = raster()
PAYLOAD = encode(PNG)
URI = "data:image/png;base64," + PAYLOAD
SVG = b'<?xml version="1.0"?><!--' + b"head " * 150 + b'--><svg xmlns="http://www.w3.org/2000/svg"><g/></svg>'
OMITTED = "[image omitted]"


class Store:
    def __init__(self, *, failure=None, fail_at=2):
        self.writes = {}
        self.deleted = []
        self.failure = failure
        self.fail_at = fail_at

    async def save_bytes(self, data, file_name, temp=False):
        assert not temp
        number = len(self.writes) + 1
        if self.failure and number == self.fail_at:
            raise self.failure
        url = f"local://exports/{number}.{file_name.rsplit('.', 1)[-1]}"
        self.writes[url] = data
        return url

    async def delete_file(self, url):
        self.deleted.append(url)
        del self.writes[url]


def run(text, refs=(), store=None):
    return asyncio.run(ImageResolver().resolve_and_store(
        ReadResult(markdown_content=text, image_refs=tuple(refs)), store or Store(),
    ))


def ref(path="foo.png", **options):
    return replace(ImageRef(filename="foo.png", original_ref=path, mime_type="image/png", image_data=PNG), **options)


@pytest.mark.parametrize("raw,expected", [
    (" foo.png ", " URL "),
    ('foo.png "图 1) 结果"', 'URL "图 1) 结果"'),
    ("foo.png\n  '说明'", "URL\n  '说明'"),
    ("foo.png (图 (1))", "URL (图 (1))"),
    (r'foo.png "图 \"1\""', r'URL "图 \"1\""'),
    ('<第 1 页 (1).png> "标题"', '<URL> "标题"'),
    ('第 1 页 (1).png', "URL"),
    ('foo.png "a\n\nb"', None),
    ('foo.png "a\r\n\r\nb"', None),
    ('<foo.png> "a\r\n \t\r\nb"', None),
    ('foo.png "a\r\nb"', 'URL "a\r\nb"'),
    ('<foo.png>suffix', None),
    ('other.png', None),
])
def test_destinations(raw, expected):
    split = split_markdown_image_target(raw, {"foo.png", "第 1 页 (1).png"})
    if expected is None:
        assert split is None
        return
    path, start, end = split
    assert raw[start:end] == path and raw[:start] + "URL" + raw[end:] == expected


def test_scanner_recovery_escape_and_linked_images():
    text = r'\![ex](keep) ![a](x "no close) after ![b](a_(b(c)).png "阶段 1)")'
    assert [text[lo:hi] for _, lo, hi in scan_markdown_image_targets(text)] == ['a_(b(c)).png "阶段 1)"']
    assert strip_markdown_images(text).endswith("after ")
    nested = "[![图](x_(1).png)](https://example.org/y_(z))"
    assert unwrap_linked_images(nested) == "![图](x_(1).png)"
    assert unwrap_linked_images(chr(96) + nested + chr(96)) == chr(96) + nested + chr(96)


@pytest.mark.parametrize("path", ["images/a '1' b.png", 'images/a "图 1)" b.png'])
def test_quotes_inside_filename_do_not_end_destination(path):
    text, (stored,) = run(f'![a]({path} "caption")', [ref(path)])
    assert text == f'![a]({stored.serving_url} "caption")'


@pytest.mark.parametrize("body", [
    "See: <pre>{uri}</pre>",
    "<pre>x</pre> <PRE class='example'>{uri}</pre >",
    "<code>\n\n{uri}\n\n</code>",
    "<CODE lang='md'>\r\n\r\n![a]({uri})\r\n\r\n</CODE >",
    'Before <pre>\n\n<img src="{uri}">\n\n</pre> after',
    "Before <pre>\n~~~\n{uri}\n</pre>",
    "Before <code>\n\n{uri}\n\n  </code>",
    '<pre>![](foo.png)</pre> and <pre><img src="foo.png"></pre>',
])
def test_html_literals_cover_whole_ranges_only(body):
    example = body.format(uri=URI)
    assert not has_unresolved_inline_image(example)
    assert run(example, [ref()]) == (example, ())
    store = Store()
    out, (image,) = run(f"{example} ![real]({URI})", [ref()], store)
    assert out == f"{example} ![real]({image.serving_url})"
    assert len(store.writes) == 1


def test_paired_html_code_with_opening_text_spans_markdown_paragraphs():
    text = f"<code>example\n\n![demo]({URI})\n\n</code>"
    assert not has_unresolved_inline_image(text)
    assert has_unresolved_inline_image(text, plain_pdf=True)
    assert run(text) == (text, ())


@pytest.mark.parametrize("marker", ["```", "~~~"])
@pytest.mark.parametrize("lang", ["python", ""])
@pytest.mark.parametrize("body", ["{marker}", "{marker}\n![code]({uri})\n{marker}", "Example:\n{marker}"])
def test_literal_fence_in_pre_cannot_consume_the_next_fence(marker, lang, body):
    example = body.format(marker=marker, uri=URI)
    text = f"<pre>\n{example}\n</pre>\n\n{marker}{lang}\n![example]({URI})\n{marker}"
    assert run(text) == (text, ())
    assert not has_unresolved_inline_image(text)
    out, (image,) = run(f"{text}\n\n![real]({URI})")
    assert out == f"{text}\n\n![real]({image.serving_url})"


@pytest.mark.parametrize("tag", ["code", "pre"])
@pytest.mark.parametrize("opening,after", [
    ("<{tag}>", "```html\n<{tag}>demo</{tag}>\n```"),
    ("<{tag}>", "~~~html\n</{tag}>\n~~~"),
    ("<{tag}>", "~~~html\n</{tag}>"),
    ("<{tag}>", "```\n</{tag}>\n```"),
    ("<{tag}>", "Close with `</{tag}>`."),
    ("<{tag}>", "Close with `` </{tag}> ``."),
    ("<{tag}/>", "<{tag}>demo</{tag}>"),
    ('<{tag} class="demo" />', "</{tag}>"),
    ("<{tag}>", "<{tag}>demo</{tag}>"),
])
def test_unpaired_html_cannot_borrow_a_literal_close(tag, opening, after):
    text = f"Discuss {opening} tag.\n\n![real]({URI})\n\n{after}".format(tag=tag)
    assert has_unresolved_inline_image(text)
    out, (image,) = run(text)
    assert out == text.replace(URI, image.serving_url)
    assert not has_unresolved_inline_image(out)


def test_unclosed_html_cannot_bypass_the_residual_guard():
    text = f"Discuss <code> tag.\n\nBASE64,{PAYLOAD}\n\nClose with `</code>`."
    with pytest.raises(UnresolvedInlineImageError):
        run(text)


@pytest.mark.parametrize("gap", ["\n", "\n\n"])
def test_quoted_closing_tag_inside_a_fence_cannot_mask_later_prose(gap):
    text = f"<pre>{gap}```\n`</pre>`\n```\n\n![real]({URI})"
    out, (image,) = run(text)
    assert out == text.replace(URI, image.serving_url)


def test_tag_inside_a_fenced_example_does_not_disable_another_fence():
    text = f"~~~html\n<pre>\n~~~\n\n~~~python\n![example]({URI})\n~~~\n\n</pre>"
    assert run(text) == (text, ())


@pytest.mark.parametrize("example", ["</code>", "before\n</code>\nafter", "prefix </code> suffix"])
def test_fenced_close_cannot_pair_with_html_even_without_blank_line(example):
    text = f"Discuss <code>\n![real]({URI})\n~~~html\n{example}\n~~~\n\n![after]({URI})"
    out, images = run(text)
    assert len(images) == 2
    assert URI not in out


def test_pre_opening_text_and_blank_line_before_the_fence_marker():
    text = f"<pre>Example\n\n![demo]({URI})\n~~~\n</pre>\n\n~~~\n![more]({URI})\n~~~"
    assert run(text) == (text, ())


@pytest.mark.parametrize("outer,inner", [("pre", "code"), ("code", "pre")])
@pytest.mark.parametrize("body", [
    "Example: <{inner}>\n![ex]({uri})",
    "```python\n<{inner}>",
    "![ex]({uri})\n<{outer}>\n<{outer}>",
    "![ex]({uri})\n<{outer}>\n<{outer}>\n<{outer}>",
])
def test_raw_block_ignores_literal_openers_independent_of_later_closers(outer, inner, body):
    example = f"<{outer}>\n{body.format(outer=outer, inner=inner, uri=URI)}\n</{outer}>"
    for suffix in ("", f"\n\n<{inner}>other</{inner}>"):
        text = f"{example}\n\n![real]({URI}){suffix}"
        assert has_unresolved_inline_image(text)
        out, (image,) = run(text)
        assert out == text.replace(f"![real]({URI})", f"![real]({image.serving_url})")
        assert not has_unresolved_inline_image(out)


@pytest.mark.parametrize("tag", ["pre", "code"])
@pytest.mark.parametrize("tail", [
    "```html\n</{tag}>\n```",
    "```html\n</{tag}>\n\n```",
    "~~~\n\n</{tag}>\n\ntext\n~~~~",
    "~~~~html\n~~~\n</{tag}>\n~~~~",
    "    </{tag}>",
    "\t</{tag}>",
    "Use `foo\n</{tag}>` here.",
    "Use ``foo\n</{tag}>`` here.",
    "<{tag}>\ndemo\n</{tag}>",
    "Another example:\n<{tag}>\ndemo\n</{tag}>",
])
def test_leading_unclosed_tag_cannot_consume_an_independent_close(tag, tail):
    text = f"<{tag}> is an HTML tag.\n\n![real]({URI})\n\n{tail.format(tag=tag)}"
    assert has_unresolved_inline_image(text)
    out, (image,) = run(text)
    assert out == text.replace(URI, image.serving_url)
    with pytest.raises(UnresolvedInlineImageError):
        run(text.replace(URI, f"BASE64,{PAYLOAD}"))


@pytest.mark.parametrize("tag", ["pre", "code"])
@pytest.mark.parametrize("marker", ["~~~", "```"])
def test_blank_inside_fence_does_not_expose_its_html_closer(tag, marker):
    text = f"<{tag}> is a tag.\n![real]({URI})\n{marker}html\n</{tag}>\n\n{marker}\n\n![after]({URI})"
    out, images = run(text)
    assert len(images) == 2 and "base64," not in out


@pytest.mark.parametrize("tag", ["code", "pre"])
@pytest.mark.parametrize("intro", ["Before", "Discuss"])
@pytest.mark.parametrize("body", ["{uri}", "BARE_REAL {uri}", "![ex]({uri})", "Text ![real]({uri})"])
def test_indented_closer_is_independent_of_prose_and_image_syntax(tag, intro, body):
    text = f"{intro} <{tag}>\n\n{body.format(uri=URI)}\n\n    </{tag}>"
    assert has_unresolved_inline_image(text)
    out, (image,) = run(text)
    assert out.endswith(f"\n\n    </{tag}>")
    assert image.serving_url in out and "base64," not in out
    assert not has_unresolved_inline_image(out)


@pytest.mark.parametrize("prefix", ["Before ", "<pre>inline</pre> ", "<pre>\nx\n</pre> "])
def test_trailing_html_opener_can_introduce_text_then_a_fence(prefix):
    text = f"{prefix}<pre>\nExample:\n```python\n</pre>\n\n![real]({URI})"
    assert has_unresolved_inline_image(text)
    out, (image,) = run(text)
    assert out == text.replace(URI, image.serving_url)


@pytest.mark.parametrize("tag", ["pre", "code"])
@pytest.mark.parametrize("tail", ["    ", "\t", " ```\n\n", " ```python\n\n", " ~~~\n\n", " > ```\n\n"])
def test_html_tail_does_not_restart_physical_line(tag, tail):
    text = f"<{tag}>\nx\n</{tag}>{tail}![real]({URI})"
    assert has_unresolved_inline_image(text)
    out, (image,) = run(text)
    assert out == text.replace(URI, image.serving_url)


@pytest.mark.parametrize("outer,inner", [("pre", "code"), ("code", "pre")])
@pytest.mark.parametrize("template", [
    "<{inner}>\nUse </{outer}> to close.\n</{inner}>",
    "<{inner}>Use </{outer}> to close.</{inner}>",
    "Also see <{inner}>Use </{outer}> to close.</{inner}>.",
    "    </{outer}>",
    "\t</{outer}>",
])
def test_unmatched_tag_cannot_cross_a_code_container(outer, inner, template):
    tail = template.format(outer=outer, inner=inner)
    text = f"Discuss <{outer}>\n\n![real]({URI})\n\n{tail}"
    assert has_unresolved_inline_image(text)
    out, (image,) = run(text)
    assert out == text.replace(URI, image.serving_url)
    with pytest.raises(UnresolvedInlineImageError):
        run(text.replace(URI, f"BASE64,{PAYLOAD}"))


@pytest.mark.parametrize("outer,inner", [("pre", "code"), ("code", "pre")])
def test_leading_unclosed_tag_cannot_borrow_the_inner_example_close(outer, inner):
    text = (f"<{outer}> example\n\n![real]({URI})\n\n"
            f"<{inner}>\nUse </{outer}> to close.\n</{inner}>")
    out, (image,) = run(text)
    assert out == text.replace(URI, image.serving_url)


@pytest.mark.parametrize("close", ["    </code>", "~~~html\n</code>\n~~~"])
def test_inline_opener_does_not_hide_an_image_after_prose(close):
    text = f"Discuss <code>\n\nText ![real]({URI})\n\n{close}"
    out, (image,) = run(text)
    assert out == text.replace(URI, image.serving_url)


@pytest.mark.parametrize("tag", ["pre", "code"])
@pytest.mark.parametrize("indent", ["    ", "\t"])
def test_indented_html_example_does_not_steal_outer_closer(tag, indent):
    text = f"<{tag}>\n\n{indent}<{tag}>\n\n![ex]({URI})\n\n</{tag}>"
    assert run(text) == (text, ())
    assert not has_unresolved_inline_image(text)


@pytest.mark.parametrize("tag", ["pre", "code"])
def test_single_line_then_multiline_html_blocks_keep_the_gap_visible(tag):
    text = f"<{tag}>first</{tag}>\n\n![real]({URI})\n\n<{tag}>second\n![demo]({URI})\n</{tag}>"
    out, (image,) = run(text)
    assert out == text.replace(URI, image.serving_url, 1)


@pytest.mark.parametrize("prefix", ["", " ", "> ", "  > > "])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
@pytest.mark.parametrize("body,fenced", [
    ("```python", "```\n![ex]({uri})\n```"),
    ("\n    indented\n```", "```\n![ex]({uri})\n```"),
    ("```", "````\n```\n![ex]({uri})\n```\n````"),
    ("~~~html", "~~~python\n![ex]({uri})\n~~~"),
    ("~~~html\n<code>", "~~~\n![ex]({uri})\n~~~"),
    ("~~~html\n<pre>", "~~~\n![ex]({uri})\n~~~"),
])
def test_raw_pre_owns_internal_markers_only(prefix, newline, body, fenced):
    md = f"<pre>\n{body}\n</pre>\n\n![real]({URI})\n\n{fenced.format(uri=URI)}"
    text = newline.join(prefix + line for line in md.splitlines())
    assert has_unresolved_inline_image(text)
    store = Store()
    out, (image,) = run(text, store=store)
    assert out == text.replace(f"![real]({URI})", f"![real]({image.serving_url})")
    assert not has_unresolved_inline_image(out) and len(store.writes) == 1


@pytest.mark.parametrize("src", [URI, "data:image/png;base64,invalid"])
def test_inline_markdown_in_html_attribute_never_creates_an_orphan(src):
    store = Store()
    text = f'<img alt="![a]({URI})" src="{src}">'
    out, images = run(text, store=store)
    assert len(images) == int(src == URI)
    assert set(store.writes) == {image.serving_url for image in images}
    assert out == (f"![image]({images[0].serving_url})" if images else OMITTED)
    assert not store.deleted


def assert_visible_images_only(text):
    """同时核对图片身份、数量和守卫，避免漏掉正文和误传示例恰好抵消。"""
    real = f"![real]({URI})"
    count = text.count(real)
    assert has_unresolved_inline_image(text) == bool(count)
    store = Store()
    out, images = run(text, store=store)
    assert len(images) == len(store.writes) == count
    for image in images:
        text = text.replace(real, f"![real]({image.serving_url})", 1)
    assert out == text
    assert not has_unresolved_inline_image(out)


@pytest.mark.parametrize("prefix", ["", "> "])
@pytest.mark.parametrize("outer,body", [
    ("pre", "<code>\ndemo\n</code>"),
    ("code", "<pre>\ndemo\n</pre>"),
    ("pre", "<pre>\nmore"),
    ("pre", "<pre>\nmore\n</pre>\n![ex]({uri})"),
    ("pre", "<code>"),
    ("code", "<pre>"),
    ("pre", "<code>\n```python"),
    ("pre", "<code>\n\n<pre>\nmore\n</pre>\n</code>"),
])
def test_html_outer_scope_survives_a_new_paragraph(prefix, outer, body):
    raw = f"<{outer}>\n![ex]({URI})\n\n{body.format(uri=URI)}\n</{outer}>\n\n![real]({URI})"
    assert_visible_images_only("\n".join(prefix + line for line in raw.splitlines()))


@pytest.mark.parametrize("tag", ["pre", "code"])
@pytest.mark.parametrize("prefix", ["", "> "])
def test_isolated_opener_cannot_take_a_later_same_name_block(tag, prefix):
    text = f"<{tag}>\n\n![real]({URI})\n\n<{tag}>\n![ex]({URI})\n</{tag}>"
    assert_visible_images_only("\n".join(prefix + line for line in text.splitlines()))


@pytest.mark.parametrize("outer,inner", [("pre", "code"), ("code", "pre")])
def test_inner_close_cannot_be_claimed_by_an_earlier_open_tag(outer, inner):
    text = f"Discuss <{outer}>\n\n![real]({URI})\n\n<{inner}>\n</{outer}>\n</{inner}>"
    assert_visible_images_only(text)


@pytest.mark.parametrize("later", [
    "Use `foo\n</code>`",
    "```html\n</code>\n```",
    "<pre>\nUse </code> here\n</pre>",
    "<code>\nother\n</code>",
])
def test_unclosed_inner_tag_cannot_claim_a_later_example(later):
    text = f"<pre>\n![ex]({URI})\n\n<code>\n</pre>\n\n![real]({URI})\n\n{later}"
    assert_visible_images_only(text)


@pytest.mark.parametrize("marker", ["```", "~~~"])
@pytest.mark.parametrize("lang", ["python", ""])
@pytest.mark.parametrize("gap", ["\n", "\n\n"])
def test_html_close_in_fence_stays_there_before_later_fences(marker, lang, gap):
    first = f"<pre> is a tag.\n\n![real]({URI})\n\n{marker}html\n</pre>\n\n{marker}"
    later = f"{marker}{lang}\n![ex]({URI})\n{marker}"
    assert_visible_images_only(first + gap + later)
    assert_visible_images_only(first + gap + later + gap + later)


@pytest.mark.parametrize("marker", ["```", "~~~"])
@pytest.mark.parametrize("gap", ["\n", "\n![real]({uri})\n", "\n\n![real]({uri})\n"])
@pytest.mark.parametrize("lang", ["python", ""])
def test_fence_after_raw_marker_does_not_require_blank_lines(marker, gap, lang):
    example = f"<pre>\n{marker}\n</pre>"
    following = f"{marker}{lang}\n![ex]({URI})\n{marker}"
    assert_visible_images_only(example + gap.format(uri=URI) + following)
    assert_visible_images_only(f"{example}\n\n![real]({URI})\n\n{example}\n\n{following}")


@pytest.mark.parametrize("tag", ["pre", "code"])
@pytest.mark.parametrize("close", [
    "`<{tag}>`</{tag}>",
    "Use `<{tag}>` to open and </{tag}> to close.",
    "Use `foo\n<{tag}>`</{tag}>",
])
@pytest.mark.parametrize("body", ["```python", "![ex]({uri})\n\n    indented"])
def test_inline_ticks_cannot_steal_real_html_closer(tag, close, body):
    text = f"<{tag}>\n{body.format(uri=URI)}\n{close.format(tag=tag)}\n\n![real]({URI})"
    assert_visible_images_only(text)


@pytest.mark.parametrize("tag", ["pre", "code"])
@pytest.mark.parametrize("prefix,tail", [("> ", ""), ("> > ", "> "), ("> ", "> ")])
def test_html_pairs_do_not_survive_leaving_the_quote(tag, prefix, tail):
    assert_visible_images_only(f"{prefix}<{tag}>\n\n![real]({URI})\n{tail}</{tag}>")
    assert_visible_images_only(f"{prefix}Discuss <{tag}> here\n![real]({URI})\n{tail}</{tag}>")


@pytest.mark.parametrize("prefix", ["Before <pre> x", "<pre>\na\n</pre><pre>x", "> Before <pre> x"])
@pytest.mark.parametrize("gap", ["\n", "\n\n"])
def test_pre_can_open_mid_line_before_more_text(prefix, gap):
    quote = "> " if prefix.startswith(">") else ""
    gap = gap.replace("\n", "\n" + quote)
    assert_visible_images_only(f"{prefix}{gap}```python{gap}</pre>\n\n![real]({URI})")


@pytest.mark.parametrize("prefix,newline", [("", "\n"), ("> ", "\r\n"), ("  > > ", "\n")])
@pytest.mark.parametrize("marker,between,following", [
    ("```", "![real]({uri})\n", "```python"),
    ("```python", "", "```"),
    ("```", "", "```"),
    ("  ````python", "![real]({uri})\n", "````"),
])
def test_inline_ticks_stop_before_a_fence_line(prefix, newline, marker, between, following):
    text = (f"<pre>\nUse `foo`\n{marker}\n</pre>\n{between.format(uri=URI)}"
            f"{following}\n![ex]({URI})\n{following.removesuffix('python')}")
    assert_visible_images_only(newline.join(prefix + line for line in text.splitlines()))


@pytest.mark.parametrize("outer,inner", [("pre", "code"), ("code", "pre")])
@pytest.mark.parametrize("body", [
    "See <{outer}> tag too.",
    "See <{inner}> tag too.",
    "<{outer}> tag too.",
    "<{outer}>\ndemo\n</{outer}>",
    "<{outer}>\n\n<{outer}>\n</{outer}>",
    "<{outer}>\n```python\n</{outer}>",
    "<{outer}>\n```html\n</{inner}>\n```\n</{outer}>",
    "  <{outer} class='example'>\nUse </{inner}> here\n  </{outer}>",
])
def test_inner_html_can_close_after_example_tags(outer, inner, body):
    example = body.format(outer=outer, inner=inner)
    text = (f"Discuss <{outer}>\n\n![real]({URI})\n\n<{inner}>\n"
            f"Use </{outer}> to close.\n{example}\n</{inner}>")
    assert_visible_images_only(text)


@pytest.mark.parametrize("outer,inner", [("pre", "code"), ("code", "pre")])
def test_outer_closer_can_follow_a_different_nested_block(outer, inner):
    text = (f"<{outer}>\n![ex]({URI})\n\n<{outer}>\ninner\n</{outer}>\n"
            f"![ex2]({URI})\n<{inner}>\nextra\n</{inner}>\n</{outer}>")
    assert_visible_images_only(text)


@pytest.mark.parametrize("outer,inner", [("pre", "code"), ("code", "pre")])
@pytest.mark.parametrize("prefix", ["", "> "])
def test_adjacent_different_html_block_keeps_its_literal_closer(outer, inner, prefix):
    text = f"<{outer}> is a tag.\n![real]({URI})\n<{inner}>\nUse </{outer}> to close.\n</{inner}>"
    assert_visible_images_only("\n".join(prefix + line for line in text.splitlines()))


@pytest.mark.parametrize("prefix,repeat,suffix,visible", [
    ("<pre> tag\n\n", "```html\n</pre>\n```\n\n", "", "<pre> tag"),
    ("<code> tag\n\n", "~~~html\n</code>\n~~~~\n\n", "", "<code> tag"),
    ("Discuss <pre>\n\n<code>\n", "</pre>\n", "</code>", "Discuss <pre>"),
    ("Discuss <pre>\n\n<code>\n", "Use `foo` then </pre>\n", "</code>", "Discuss <pre>"),
    ("<code> tag\n\n<pre>\n", "</code>\n", "</pre>", "<code> tag"),
])
def test_repeated_closers_bound_lookahead_by_line_count(monkeypatch, prefix, repeat, suffix, visible):
    """按实际前瞻行数约束扫描量，避免用机器相关的耗时阈值。"""
    following_lines = inline_images._following_lines
    visits = 0

    def counted_lines(*args):
        nonlocal visits
        for line in following_lines(*args):
            visits += 1
            yield line

    monkeypatch.setattr(inline_images, "_following_lines", counted_lines)
    for count in (64, 256):
        visits = 0
        text = prefix + repeat * count + suffix
        assert inline_images.without_code_literals(text).strip() == visible
        assert visits <= 2 * len(text.splitlines())


def test_pending_fence_cannot_change_the_next_raw_block():
    text = (f"<pre> tag\n\n![real]({URI})\n\n```html\n</pre>\n```\n\n"
            f"<pre>\n```\n</pre>\n![real]({URI})\n```python\n![ex]({URI})\n```")
    assert_visible_images_only(text)


def test_confirmed_closer_is_not_reused_inside_a_fence():
    text = f"<code>\n![ex]({URI})\n<pre>\n</code>\n~~~\n</code>\n~~~\n</pre>\n~~~~"
    assert_visible_images_only(text)


@pytest.mark.parametrize("shared", [True, False])
def test_later_edit_removes_covered_position_and_only_unreferenced_file(shared):
    async def exercise():
        store = Store()
        state = image_resolver._Resolution("x y", store)
        async with state.transaction():
            url, _ = await state.save(PNG, "image/png")
            second = url if shared else (await state.save(PNG, "image/png"))[0]
            first_image = StoredImage(original_ref="x", serving_url=url, mime_type="image/png")
            second_image = replace(first_image, original_ref="y", serving_url=second)
            state.apply([image_resolver.TextEdit(0, 1, url), image_resolver.TextEdit(2, 3, second)],
                        {0: first_image, 1: second_image})
            state.apply([image_resolver.TextEdit(0, len(url) + 1, "")])
            assert state.positions == [(0, second_image)]
        assert store.writes == {second: PNG}
        assert store.deleted == ([] if shared else [url])
    asyncio.run(exercise())


@pytest.mark.parametrize("prefix", ["data:image/png;base64,", "base64,"])
@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_bracket_after_final_payload_fragment(prefix, newline):
    wrapped = newline.join(PAYLOAD[i:i + 76] for i in range(0, len(PAYLOAD), 76))
    out, (image,) = run(f"[{prefix}{wrapped}]{newline}Documentation")
    assert out == f"[![image]({image.serving_url})]{newline}Documentation"


def test_cached_html_reference_returned_once_without_save_or_rollback():
    store = Store()
    cached = StoredImage(original_ref="foo.png", serving_url="local://exports/cached.png",
                         mime_type="image/png", newly_stored=True)
    cache = {"foo.png": cached}
    text = '<img src="foo.png"> <img src="foo.png">'
    out, images = asyncio.run(ImageResolver().resolve_relative_html_images(text, store, {"foo.png": ref()}, cache))
    assert out == text.replace("foo.png", cached.serving_url)
    assert images == (cached,) and not store.writes and not store.deleted


@pytest.mark.parametrize("first,second", [
    ("![a](foo.png)", "![b](./foo.png)"),
    ('<img src="foo.png">', "![b](./foo.png)"),
    ("![a](foo.png)", '<img src="./foo.png">'),
    ('<img src="foo.png">', '<img src="./foo.png">'),
])
def test_aliases_keep_document_order_and_exact_occurrences(first, second):
    # 第一个别名还会重复一次，不能按共享 URL 出现的次数猜测第二个别名的位置。
    text = f"前言 📖 ![内联]({URI})\n\nPara 1 {first}\n\nRepeat {first}\n\nPara 2 {second}"
    blocks = pass_through_text_blocks(text)
    result = ReadResult(markdown_content=text, source_blocks=blocks, image_refs=(ref("./foo.png"), ref()))
    store = Store()
    resolved = asyncio.run(ImageResolver().resolve_document(result, store))
    inline, first_ref, second_ref = resolved.images
    assert len(store.writes) == 2 and inline.inline
    assert first_ref.serving_url == second_ref.serving_url
    assert resolved.markdown_content.count(first_ref.serving_url) == 3
    assert [first_ref.original_ref, second_ref.original_ref] == ["foo.png", "./foo.png"]
    assert first_ref.newly_stored and not second_ref.newly_stored
    assert first_ref.source_locators == (blocks[1].locator,)
    assert second_ref.source_locators == (blocks[3].locator,)


def test_content_addressed_inline_images_keep_offsets_across_rewrite_passes():
    url = "local://images/" + sha256(PNG).hexdigest() + ".png"
    store = SimpleNamespace(save_bytes=AsyncMock(return_value=url), delete_file=AsyncMock())
    text = (f"`{url}`\n\nA {URI}\n\n![](foo.png)\n\nB ![one]({URI})\n\n"
            f'C <img src="{URI}">\n\nD ![two]({URI})\n\nE base64,{PAYLOAD}')
    blocks = pass_through_text_blocks(text)
    result = ReadResult(markdown_content=text, source_blocks=blocks, image_refs=(ref(),))
    resolved = asyncio.run(ImageResolver().resolve_document(result, store))
    assert len(resolved.images) == 6
    assert all(img.serving_url == url for img in resolved.images)
    assert [img.original_ref for img in resolved.images] == [
        "bare-data-uri", "foo.png", URI, "html-img-data-uri", URI, "bare-base64",
    ]
    assert [img.source_locators for img in resolved.images] == [(block.locator,) for block in blocks[1:]]


@pytest.mark.parametrize("literal", ["`{url}`", "~~~\n![]({url})\n~~~", "<code>{url}</code>"])
def test_storage_key_must_be_visible_and_located_outside_code(literal):
    url = "local://images/fig.png"
    saved = ref(storage_key=url, image_data=b"")
    example = literal.format(url=url)
    assert run(example, [saved]) == (example, ())
    text = f"{example}\n\n![fig]({url})"
    blocks = pass_through_text_blocks(text)
    result = ReadResult(markdown_content=text, image_refs=(saved,), source_blocks=blocks)
    resolved = asyncio.run(ImageResolver().resolve_document(result, Store()))
    assert len(resolved.images) == 1
    assert resolved.images[0].source_locators == (blocks[-1].locator,)


@pytest.mark.parametrize("name,ext", [
    (r"dir\sub.dir\noext", ".png"), ("foo.png?v=1", ".png"), ("foo.png ", ".png"),
    ("foo.abcdefghijklmnopq", ".png"), ("图.jpeg", ".jpeg"), (r"dir\图.WEBP", ".WEBP"),
])
def test_unknown_mime_uses_only_safe_filename_suffix(tmp_path, name, ext):
    store = LocalFileService(tmp_path)
    out, (image,) = run("![](foo.png)", [ref(filename=name, mime_type="application/octet-stream")], store)
    assert out == f"![]({image.serving_url})" and image.serving_url.endswith(ext)
    assert asyncio.run(store.get_file(image.serving_url)) == PNG


@pytest.mark.parametrize("separator,valid", [(" ", True), ("\t", True), ("\n", True), ("\u00a0", False)])
def test_html_src_same_contract_for_resolution_and_retrieval(separator, valid):
    text = f'<IMG data-src="keep"{separator}SRC="foo.png" alt="caption">'
    out, images = run(text, [ref()])
    assert bool(images) == valid
    address = images[0].serving_url if images else "foo.png"
    assert out == text.replace("foo.png", address)
    assert bool(filter_image_info_by_content_urls(out, json.dumps([{"url": address}]))) == valid


def test_mixed_syntax_document_order_aliases_and_storage_flags():
    store = Store()
    text = (f'base64,{PAYLOAD}\n\n[![图]({URI})](https://example.org)\n\n'
            '![a](<foo.png> "1)")\n\n![b](foo.png)\n\n'
            f'<img alt="svg" src="{URI}"/>\n\n<table><img src="./foo.png" width="10"></table>\n\n{URI}')
    result, images = run(text, [ref(), ref("./foo.png")], store)
    assert len(store.writes) == 5 and all(data == PNG for data in store.writes.values())
    assert [img.original_ref for img in images] == [
        "bare-base64", URI, "foo.png", "html-img-data-uri", "./foo.png", "bare-data-uri",
    ]
    assert images[2].newly_stored and not images[4].newly_stored
    assert images[2].serving_url == images[4].serving_url
    assert images[0].inline and not images[0].newly_stored
    assert result.count(images[2].serving_url) == 3
    assert f'<table><img src="{images[2].serving_url}" width="10"></table>' in result
    assert f'![a](<{images[2].serving_url}> "1)")' in result
    assert not has_unresolved_inline_image(result)
    assert "base64," not in result and "example.org" not in result


def test_stable_order_and_absent_images():
    def stored(url):
        return StoredImage(original_ref=url, serving_url=url, mime_type="image/png")

    images = [stored(u) for u in ("", "b", "x", "a")]
    assert sort_images_by_position("a b", images) is images
    assert [i.serving_url for i in images] == ["a", "b", "", "x"]


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "GIF", "WEBP", "BMP", "SVG"])
@pytest.mark.parametrize("width", [0, 63, 76, 81])
@pytest.mark.parametrize("prefix", ["base64,", "data:image/fake;base64,"])
def test_wrapped_or_raw_urlsafe_preserves_prose_and_bytes(fmt, width, prefix):
    data = SVG if fmt == "SVG" else raster(fmt)
    if fmt == "SVG" and prefix.startswith("data"):
        prefix = "data:image/svg+xml;base64,"
    payload = base64.urlsafe_b64encode(data).decode().rstrip("=")
    if width:
        payload = "\r\n".join(payload[i:i + width] for i in range(0, len(payload), width))
    store = Store()
    prose = ". Payment terms are net 30 (days).\nDocumentation\n中文正文"
    text, (image,) = run(prefix + payload + prose, store=store)
    assert text == f"![image]({image.serving_url})" + prose
    assert image.sha256 == sha256(data).hexdigest() and store.writes[image.serving_url] == data


@pytest.mark.parametrize("prefix", ["base64,", "data:image/png;base64,"])
@pytest.mark.parametrize("tail", ["Documentation", "AABB", "!1234", PAYLOAD[76:152] + " 后续"])
def test_ambiguous_continuation_rolls_back(prefix, tail):
    store = Store()
    text = f"[![]({URI})](url)\n\n{prefix}{PAYLOAD[:76]}\n{tail}\n正文"
    with pytest.raises(AmbiguousInlineImageError):
        run(text, store=store)
    assert not store.writes and store.deleted == ["local://exports/1.png"]


@pytest.mark.parametrize("tail", ["# Results", "中文", ""])
def test_unambiguous_truncation(tail):
    assert run("data:image/png;base64," + PAYLOAD[:76] + "\n" + tail) == (OMITTED + "\n" + tail, ())


@pytest.mark.parametrize("fmt", ["PNG", "JPEG", "GIF", "WEBP", "BMP", "SVG"])
def test_reject_invalid_images(fmt):
    data = SVG[:-5] if fmt == "SVG" else raster(fmt)[:-4]
    text = "data:image/" + fmt.lower() + ";base64," + encode(data)
    assert run(f'![]({text})\n<img src="{text}">') == (OMITTED + "\n" + OMITTED, ())


def test_png_crc_and_svg_integrity():
    damaged = bytearray(PNG)
    damaged[-13] ^= 1
    for data in [damaged, SVG + b"<svg/>", b"<outer>" + SVG + b"</outer>", b"<svg><g></svg>", b"\0" * 600]:
        assert validate_inline_image_data(bytes(data)) == (False, False)
        assert run("![](data:image/png;base64," + encode(data) + ")") == (OMITTED, ())
    xml = "base64," + encode(b"<document>" + b"x" * 700 + b"</document>")
    assert run(xml) == (xml, ())
    assert run("data:image/png;base64,example") == ("data:image/png;base64,example", ())


def test_icon_filter_and_original_bypass():
    tiny = raster(size=(63, 63))
    assert is_icon_image(tiny) and not is_icon_image(raster(size=(64, 1)))
    assert is_icon_image(b"x" * 511) and not is_icon_image(b"x" * 512)
    assert run("![](data:image/png;base64," + encode(tiny) + ")") == ("", ())
    assert run("![](foo.png)", [ref(image_data=tiny)]) == ("![](foo.png)", ())
    assert run("![](foo.png)", [ref(image_data=tiny, is_original=True)])[1][0].newly_stored
    emf = bytearray(88)
    struct.pack_into("<IIiiii", emf, 0, 1, 88, 1, 1, 64, 2)
    emf[40:44] = b" EMF"
    struct.pack_into("<I", emf, 48, 88)
    assert not is_icon_image(bytes(emf))
    wmf = bytearray(46)
    struct.pack_into("<I", wmf, 0, 0x9AC6CDD7)
    struct.pack_into("<hhH", wmf, 10, 96, 12, 96)
    struct.pack_into("<H", wmf, 24, 9)
    struct.pack_into("<I", wmf, 28, 12)
    checksum = 0
    for number in struct.unpack_from("<10H", wmf):
        checksum ^= number
    struct.pack_into("<H", wmf, 20, checksum)
    assert not is_icon_image(bytes(wmf))
    wmf[20] ^= 1
    assert is_icon_image(bytes(wmf))


def test_pixels_frames_and_byte_limits(monkeypatch):
    assert validate_inline_image_data(raster(size=(4097, 4096))) == (True, False)
    gif = raster("GIF")
    assert gif_decode_budget(gif) == (True, True)
    assert gif_decode_budget(gif[:-2] + b";") == (False, False)
    monkeypatch.setattr(image_validation, "MAX_INLINE_GIF_PIXELS", 100)
    assert validate_inline_image_data(gif) == (True, False)
    monkeypatch.setattr(image_validation, "MAX_INLINE_GIF_PIXELS", 32 * 1024 * 1024)
    monkeypatch.setattr(image_validation, "MAX_INLINE_GIF_FRAMES", 0)
    assert validate_inline_image_data(gif) == (True, False)
    monkeypatch.setattr(inline_payloads, "MAX_REMOTE_IMAGE_SIZE", len(PNG) - 1)
    assert run(f"![]({URI})") == (OMITTED, ())


def test_four_independent_multimodal_budgets_and_shared_storage_quota(monkeypatch):
    groups = (f"![]({URI})", f'<img src="{URI}">', URI, "base64," + PAYLOAD)
    text = "\n\n".join(group for group in groups for _ in range(31))
    result = asyncio.run(ImageResolver().resolve_document(ReadResult(markdown_content=text), Store()))
    assert len(result.images) == 124 and len(result.multimodal_images) == 120
    assert [i for i, image in enumerate(result.images) if image.skip_multimodal] == [30, 61, 92, 123]
    monkeypatch.setattr(image_resolver, "MAX_INLINE_IMAGES_PER_DOCUMENT", 2)
    # Markdown 和 HTML 语法优先，占满额度后，普通 ImageRefs 仍可保存。
    result, images = run("\n\n".join(reversed(groups)) + "\n\n![](foo.png)", [ref()])
    assert len(images) == 3 and result.startswith(OMITTED + "\n\n" + OMITTED)
    monkeypatch.setattr(image_resolver, "MAX_INLINE_BYTES_PER_DOCUMENT", len(PNG))
    result, images = run(f'![1]({URI})\n![2]({URI} "title")')
    assert len(images) == 1 and result.endswith("\n" + OMITTED)


@pytest.mark.parametrize("error", [OSError("disk full"), asyncio.CancelledError()])
def test_inline_save_error_and_cancellation_restore_input(error):
    store = Store(failure=error)
    text = f'![]({URI})\n\n<img src="{URI}">'
    result = ReadResult(markdown_content=text)
    with pytest.raises(type(error)):
        asyncio.run(ImageResolver().resolve_and_store(result, store))
    assert result.markdown_content == text and store.deleted == ["local://exports/1.png"] and not store.writes


def test_post_guard_removes_new_refs_and_inline_only():
    store = Store()
    existing = ref("old.png", filename="old.png", storage_key="local://images/old.png", image_data=b"")
    text = f"![]({URI})\n\n![](foo.png) ![](old.png)\n\nBASE64,{PAYLOAD}"
    with pytest.raises(UnresolvedInlineImageError):
        run(text, [ref(), existing], store)
    assert store.deleted == ["local://exports/1.png", "local://exports/2.png"]
    assert not store.writes


def test_ref_failure_is_nonfatal_and_unknown_urls_are_not_fetched():
    store = Store(failure=OSError("quota"), fail_at=1)
    text = "![](foo.png) ![](missing) ![](https://site/figure) ![](local://images/saved)"
    assert run(text, [ref(), ref("https://site/figure"), ref("local://images/saved")], store) == (text, ())
    assert not store.writes
    saved = ref(storage_key="local://images/fig.png", image_data=b"")
    out, (image,) = run("![](foo.png)", [saved])
    assert out == "![](local://images/fig.png)" and not image.newly_stored
    bad = ref(storage_key="local://../a", image_data=b"")
    assert run("![](foo.png)", [bad]) == ("![](foo.png)", ())


def test_literal_code_internal_escape_and_list_body():
    tick = chr(96)
    fenced = f"> ~~~html\n> <img src='{URI}'>\n> ~~~"
    examples = [
        fenced, f"{tick}[![]({URI})](url){tick}", f"<pre>{URI}</pre>", f"<code>base64,{PAYLOAD}</code>",
        f"    ![]({URI})", f"\t{URI}", f"- item\n\n      ![]({URI})", "~~~\n![](foo.png)\n~~~",
    ]
    for example in examples:
        assert run(example, [ref()]) == (example, ())
    text, (image,) = run(f"- item\n\n    ![]({URI})")
    assert text == f"- item\n\n    ![]({image.serving_url})"


def test_individual_passes_and_legacy_reference_cache():
    store = Store()
    resolver = ImageResolver()
    md = f'![a]](<{URI}> "1)")'
    html = f'<img src="{URI}"/>'
    text, (image,) = asyncio.run(resolver.resolve_data_uri_images(f"{md} {html}", store))
    assert text == f'![a]](<{image.serving_url}> "1)") {html}'
    text, (image,) = asyncio.run(resolver.resolve_html_data_uri_images(html, store))
    assert text == f"![image]({image.serving_url})"
    text, images = asyncio.run(resolver.resolve_bare_base64_content(f"{URI} base64,{PAYLOAD}", store))
    assert len(images) == 2 and not has_unresolved_inline_image(text)
    cache = {}
    text, (image,) = asyncio.run(resolver.resolve_relative_html_images(
        '<img data-src="keep" src=" foo.png "/>', store, {"foo.png": ref()}, cache,
    ))
    assert cache == {"foo.png": image}
    assert text == f'<img data-src="keep" src="{image.serving_url}"/>'


def test_local_service_lifecycle_and_restricted_mutations(tmp_path):
    async def exercise():
        root = tmp_path / "files"
        service = LocalFileService(root)
        assert isinstance(service, FileService)
        with pytest.raises(OSError):
            await service.check_connectivity()
        url = await service.save_bytes(PNG, "fig.png", temp=True)
        assert url.startswith("local://exports/fig_") and url.endswith(".png")
        await service.check_connectivity()
        async with service.open_image(url) as stream:
            assert b"".join([part async for part in stream]) == PNG
        original = await service.save_file(b"paper", "a.md", "book")
        assert await service.get_file(original) == b"paper"
        copy = await service.copy_file(url, "book")
        assert copy.startswith("local://book/") and await service.get_file_url(copy) == copy
        await service.delete_file(url)
        assert await service.get_file(copy) == PNG
        outside = tmp_path / "outside.png"
        outside.write_bytes(PNG)
        for path in ("../outside.png", "local://../outside.png", "s3://bucket/file.png", outside):
            with pytest.raises(DocumentRejected):
                await service.delete_file(path)
            with pytest.raises(DocumentRejected):
                await service.copy_file(path, "book")
        assert outside.read_bytes() == PNG
        for name in ["../p.png", "..", r"sub\p.png", "C:bad.png"]:
            with pytest.raises(DocumentRejected):
                await service.save_bytes(PNG, name)
    asyncio.run(exercise())


@pytest.mark.parametrize("long_path", [False, True])
def test_concurrent_first_writes_and_long_paths(tmp_path, long_path):
    async def exercise():
        root = tmp_path / "storage"
        if long_path:
            root = root / ("a" * 120) / ("b" * 120)
        request = ReadResult(markdown_content=f"![a]({URI})")
        results = await asyncio.gather(*(
            ImageResolver().resolve_and_store(request, LocalFileService(root)) for _ in range(8)
        ))
        urls = {images[0].serving_url for _, images in results}
        assert len(urls) == 8
        service = LocalFileService(root)
        for url in urls:
            assert await service.get_file(url) == PNG
            assert await service.get_file_url(url) == url
            await service.delete_file(url)
    asyncio.run(exercise())


@pytest.mark.skipif(os.name != "nt", reason="Windows extended-length path syntax")
def test_windows_extended_paths_compare_like_drive_paths(tmp_path, monkeypatch):
    service = LocalFileService(tmp_path)
    resolve = Path.resolve

    def extended(path, *args, **kwargs):
        resolved = resolve(path, *args, **kwargs)
        if resolved.is_relative_to(tmp_path) and not str(resolved).startswith("\\\\?\\"):
            return Path("\\\\?\\" + str(resolved))
        return resolved

    monkeypatch.setattr(Path, "resolve", extended)
    url = asyncio.run(service.save_bytes(PNG, "file.png"))
    assert asyncio.run(service.get_file(url)) == PNG
    assert asyncio.run(LocalFileService(tmp_path).get_file_url(url)) == url


@pytest.mark.skipif(os.name != "nt", reason="Windows extended-length path syntax")
@pytest.mark.parametrize("prefix_root", [True, False])
def test_pdf_storage_and_default_reader_share_windows_path_normalization(tmp_path, monkeypatch, prefix_root):
    root = tmp_path / "storage" / ("a" * 120) / ("b" * 120)
    resolve = Path.resolve
    monkeypatch.setenv("LOCAL_STORAGE_BASE_DIR", str(root))

    def extended(path, *args, **kwargs):
        resolved = resolve(path, *args, **kwargs)
        if resolved.is_relative_to(root) and (resolved == root) == prefix_root:
            return Path("\\\\?\\" + str(resolved))
        return resolved

    monkeypatch.setattr(Path, "resolve", extended)
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("full.md", "![](fig.png)")
        zf.writestr("fig.png", PNG)
    doc = mineru_parser.build_prepared_document_from_mineru_zip(
        b"%PDF-test", "0" * 64, archive.getvalue(), PDFParseOptions(), storage_root=root, local_page_count=1,
    )
    repo = SimpleNamespace(get_knowledge_base_by_id=AsyncMock(return_value=KnowledgeBase(id="kb")))
    row = ImageSearchResult(knowledge_base_id="kb", image_info=json.dumps([{"url": doc.images[0].serving_url}]))
    assert asyncio.run(KnowledgeImageReader(repo)(row)) == PNG
    outside = tmp_path / "outside.png"
    outside.write_bytes(PNG)
    with pytest.raises(ValueError, match="outside"):
        asyncio.run(KnowledgeImageReader(repo)(replace(row, image_info=json.dumps([
            {"url": "local://../../../outside.png"},
        ]))))


def test_local_writes_are_exclusive_even_when_timestamps_collide(tmp_path, monkeypatch):
    monkeypatch.setattr("shed_agent.RAG.ingest.document_source.time.time_ns", lambda: 12345)

    async def exercise():
        service = LocalFileService(tmp_path)
        payloads = [bytes([i]) for i in range(8)]
        urls = await asyncio.gather(*(service.save_bytes(data, ".png") for data in payloads))
        assert all(url.startswith("local://exports/_") and url.endswith(".png") for url in urls)
        originals = await asyncio.gather(*(service.save_file(data, ".png", "book") for data in payloads))
        copies = await asyncio.gather(*(service.copy_file(url, "book") for url in urls))
        assert len(set(urls + originals + copies)) == 3 * len(payloads)
        for group in (urls, originals, copies):
            for url, data in zip(group, payloads, strict=True):
                assert url.endswith(".png")
                assert await service.get_file(url.removeprefix("local://")) == data
    asyncio.run(exercise())


def test_scoped_local_url_through_knowledge_image_reader(tmp_path):
    async def exercise():
        service = LocalFileService(tmp_path)
        url = await service.save_bytes(PNG, "img.png")
        scoped = "storage://backend/" + url
        repo = SimpleNamespace(get_knowledge_base_by_id=AsyncMock(return_value=KnowledgeBase(id="kb")))
        row = ImageSearchResult(knowledge_base_id="kb", image_info=json.dumps([{"url": scoped}]))
        assert await KnowledgeImageReader(repo, default_service=service)(row) == PNG
        assert await service.get_file(scoped) == PNG
        assert await service.get_file(url.removeprefix("local://")) == PNG
        assert await service.get_file_url(scoped) == url
        copy = await service.copy_file(scoped, "paper")
        await service.delete_file(scoped)
        assert await service.get_file(copy) == PNG
    asyncio.run(exercise())


def test_local_relative_document_precedes_storage_fallback(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    root = tmp_path / "storage"
    root.mkdir()
    (root / "shadow.md").write_bytes(b"managed")
    Path("shadow.md").write_bytes(b"cwd")
    service = LocalFileService(root)
    assert asyncio.run(service.get_file("shadow.md")) == b"cwd"
    assert asyncio.run(service.get_file("local://shadow.md")) == b"managed"
    Path("shadow.md").unlink()
    assert asyncio.run(service.get_file("shadow.md")) == b"managed"


def test_trim_whitespace_before_storage_scope_and_path_validation(tmp_path):
    async def exercise():
        service = LocalFileService(tmp_path)
        url = await service.save_bytes(PNG, "img.png")
        assert await service.get_file(f"  {url}  ") == PNG
        scoped = f"\tstorage://backend/{url} \r\n"
        assert await service.get_file_url(scoped) == url
        copy = await service.copy_file(scoped, "book")
        await service.delete_file(scoped)
        assert await service.get_file(f"  {copy} ") == PNG
        with pytest.raises(DocumentRejected):
            await service.get_file("  local://../outside  ")
    asyncio.run(exercise())


@pytest.mark.parametrize("key", ["", ".", "local://", "local://.", "local:// ", "storage://backend/local://",
                                 "storage://backend/s3://bucket/a.png", "storage://backend/local://../foo"])
def test_reject_empty_or_invalid_managed_keys(tmp_path, key):
    async def exercise():
        service = LocalFileService(tmp_path)
        for op in (service.get_file_url, service.get_file, service.delete_file):
            with pytest.raises(DocumentRejected):
                await op(key)
        with pytest.raises(DocumentRejected):
            await service.copy_file(key, "book")
        assert tmp_path.is_dir()
    asyncio.run(exercise())


def test_managed_writes_cannot_follow_external_directory_links(tmp_path):
    root = tmp_path / "storage"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    if os.name == "nt":
        import _winapi

        _winapi.CreateJunction(str(outside), str(root / "exports"))
    else:
        (root / "exports").symlink_to(outside, target_is_directory=True)
    service = LocalFileService(root)
    with pytest.raises(DocumentRejected):
        asyncio.run(service.save_bytes(PNG, "image.png"))
    assert not list(outside.iterdir())


def test_convert_markdown_resolve_and_locate(tmp_path):
    async def exercise():
        path = tmp_path / "paper.md"
        raw = f'序言 📖\n\n[![图]({URI})](dest)\n\n<img src="{URI}">\n\n结尾。'
        path.write_text(raw, encoding="utf-8", newline="")
        kb = KnowledgeBase(id="kb")
        doc = Knowledge(id="d", knowledge_base_id=kb.id, file_path=path)
        payload = DocumentProcessPayload.from_knowledge(doc, resolve_process_config(kb))
        service = KnowledgeService(storage_root=tmp_path)
        original = await service.convert(payload, kb, doc)
        resolved = await service.resolve_images(original)
        assert original.markdown_content == raw and len(resolved.images) == 2
        assert len(resolved.source_blocks) == 4
        for image in resolved.images:
            assert await service.file_service.get_file(image.serving_url) == PNG
            (loc,) = image.source_locators
            assert URI in raw[loc.start:loc.end]
        block = resolved.source_blocks[-1]
        assert resolved.markdown_content[block.start:block.end] == "结尾。"
    asyncio.run(exercise())


@pytest.mark.parametrize("structured", [True, False])
def test_mineru_zip_mixed_assets_reuse_and_remap(tmp_path, monkeypatch, structured):
    archive = io.BytesIO()
    table = '<table><tr><td><img src="./images/sample%20(1).png"></td></tr></table>'
    caption = '![图](<images/sample (1).png> "原图 1)")'
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("images/sample (1).png", PNG)
        if structured:
            zf.writestr("paper_content_list.json", json.dumps([
                {"type": "image", "img_path": "images/sample (1).png", "page_idx": 0, "bbox": [10, 30, 900, 600]},
                {"type": "image", "img_path": URI, "page_idx": 0},
                {"type": "table", "table_body": table, "page_idx": 1},
                {"type": "text", "text": "End.", "page_idx": 1},
            ]))
        else:
            zf.writestr("full.md", f"{caption}\n\n![内联]({URI})\n\n{table}\n\nEnd.")
    monkeypatch.setattr(mineru_parser, "_prepare_pdf_bytes", lambda *_: (b"%PDF-test", "0" * 64, "test.pdf", 1))
    monkeypatch.setattr(mineru_parser, "_download_mineru_zip_async", AsyncMock(return_value=(archive.getvalue(), "x")))
    reader = PDFDocReader(storage_root=tmp_path, options=PDFParseOptions(parser="mineru", mineru_api_token="test"))
    original = asyncio.run(reader.read(ReadRequest(file_content=b"%PDF-test")))
    assert len(original.image_refs) == 2 and all(not ref.image_data for ref in original.image_refs)
    service = KnowledgeService(document_reader=reader)
    resolved = asyncio.run(service.resolve_images(original))
    assert len(resolved.images) == 3 and len(list(tmp_path.rglob("*.png"))) == 2
    first, last = original.prepared_document.images
    assert first.serving_url == last.serving_url and first.serving_url in resolved.markdown_content
    assert "base64," not in resolved.markdown_content
    assert f'<img src="{last.serving_url}">' in resolved.markdown_content
    if structured:
        assert first.source_locators[0].bbox == (0.01, 0.03, 0.9, 0.6)
        assert last.source_locators[0].page == 2
    else:
        assert f'![图](<{first.serving_url}> "原图 1)")' in resolved.markdown_content
    assert resolved.images[0] == first and resolved.images[2] == last and resolved.images[1].inline
    assert resolved.multimodal_images == resolved.images
    end = resolved.source_blocks[-1]
    assert resolved.markdown_content[end.start:end.end] == "End."


def test_cancel_during_local_write_cleans_up_after_background_thread(tmp_path, monkeypatch):
    service = LocalFileService(tmp_path)
    started, proceed = threading.Event(), threading.Event()
    original = service._write

    def delayed_write(*args):
        started.set()
        assert proceed.wait(5)
        return original(*args)

    monkeypatch.setattr(service, "_write", delayed_write)

    async def exercise():
        task = asyncio.create_task(service.save_bytes(PNG, "image.png"))
        assert await asyncio.to_thread(started.wait, 5)
        task.cancel()
        proceed.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert not list(tmp_path.rglob("*.png"))
    asyncio.run(exercise())


def test_real_document_limit_and_isolated_resolutions():
    async def exercise():
        resolver = ImageResolver()
        store = Store()
        result = ReadResult(markdown_content="\n".join([f"![]({URI})"] * 1001))
        second = ReadResult(markdown_content=f"![]({URI})")
        (text, images), (_, other) = await asyncio.gather(
            resolver.resolve_and_store(result, store), resolver.resolve_and_store(second, store),
        )
        assert len(images) == 1000 and text.endswith("\n" + OMITTED) and "base64," not in text
        assert len(other) == 1 and not other[0].skip_multimodal
        assert sum(not img.skip_multimodal for img in images) == 30
    asyncio.run(exercise())


def test_large_explicit_payload_omitted_before_decoding(monkeypatch):
    payload = "A" * (((10 * 1024 * 1024 + 2) // 3) * 4 + 1)

    def no_decode(*_):
        raise AssertionError("oversized payload decoded")

    monkeypatch.setattr(inline_payloads, "decode_base64_flexible", no_decode)
    assert run(f"![](data:image/png;base64,{payload})") == (OMITTED, ())


@pytest.mark.parametrize("width", [64, 76])
def test_wrapped_self_closing_svg_full_line(width):
    opening, closing = b'<svg data-note="', b'"/>'
    svg = opening + b"x" * (width * 9 - len(opening) - len(closing)) + closing
    payload = encode(svg)
    wrapped = "\n".join(payload[i:i + width] for i in range(0, len(payload), width))
    text, (image,) = run(f"base64,{wrapped}\nDocumentation")
    assert text == f"![image]({image.serving_url})\nDocumentation"


def test_mineru_inline_guard_still_protects_direct_pdf_preparation(tmp_path):
    archive = io.BytesIO()
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("full.md", f"![]({URI})")
    with pytest.raises(mineru_parser.PDFParseError, match="unresolved inline"):
        mineru_parser.build_prepared_document_from_mineru_zip(
            b"%PDF-test", "0" * 64, archive.getvalue(), PDFParseOptions(), storage_root=tmp_path, local_page_count=1,
        )
    assert not list(tmp_path.rglob("*.pdf"))


def test_mineru_preserves_code_and_does_not_resolve_remote_basenames(tmp_path):
    archive = io.BytesIO()
    text = f"    ![]({URI})\n\n~~~\n\n\n![](img.png)\n~~~\n\n![](https://example.org/img.png)"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("full.md", text)
        zf.writestr("img.png", PNG)
    doc = mineru_parser.build_prepared_document_from_mineru_zip(
        b"%PDF-test", "0" * 64, archive.getvalue(), PDFParseOptions(), storage_root=tmp_path, local_page_count=1,
    )
    assert doc.markdown == text and not doc.images


def test_mineru_skips_nested_html_edit_before_persisting_zip_assets(tmp_path):
    archive = io.BytesIO()
    text = '![outer](folder/<img src="inner.png">/outer.png)\n\n![next](next.png)'
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("full.md", text)
        for name in ("outer.png", "inner.png", "next.png"):
            zf.writestr(name, PNG)
    doc = mineru_parser.build_prepared_document_from_mineru_zip(
        b"%PDF-test", "0" * 64, archive.getvalue(), PDFParseOptions(), storage_root=tmp_path, local_page_count=1,
    )
    outer, following = doc.images
    assert doc.markdown == f"![outer]({outer.serving_url})\n\n![next]({following.serving_url})"
    assert not list(tmp_path.rglob("inner.png"))
