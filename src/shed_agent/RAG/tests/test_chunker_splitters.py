"""Source preservation and structural edge cases from WeKnora's splitter tests."""

from dataclasses import replace

import pytest

from shed_agent.RAG import SourceLocator
from shed_agent.RAG.chunker import (
    Chunk,
    HeadingHierarchy,
    SplitterConfig,
    chapter_patterns_for_langs,
    sentence_separators,
    split_parent_child,
    split_parent_child_with_diagnostics,
    split_text,
    split_text_parent_child,
)
from shed_agent.RAG.chunker.header_tracker import HeaderTracker, table_row_column_count
from shed_agent.RAG.chunker.heading_splitter import (
    coalesce_tiny_chunks,
    find_heading_boundaries,
    split_by_headings,
)
from shed_agent.RAG.chunker.heuristic_splitter import (
    Boundary,
    apply_overlap_aligned,
    drop_bounds_inside_spans,
    find_heuristic_boundaries,
    split_by_heuristics,
)
from shed_agent.RAG.chunker.models import SplitUnit
from shed_agent.RAG.chunker.overlap import compute_overlap, find_semantic_overlap_boundary
from shed_agent.RAG.chunker.units import Span, build_units_with_protection, protected_spans, split_by_separators
from shed_agent.RAG.ingest import SourceBlock, SourceIndex


def test_recursive_separators_keep_delimiters_and_only_recurse_on_oversized_pieces():
    text = "x\ny\n\nabc。\ndef。\n\nz"
    parts = split_by_separators(text, ["", "\n\n", "\n", "。"], 4)
    assert parts == ["x\ny", "\n\n", "abc。", "\n", "def。", "\n\n", "z"]
    assert "".join(parts) == text
    assert split_by_separators("a+b.c", ["+", "."], 0) == ["a", "+", "b.c"]
    assert split_by_separators("abc", [], 1) == ["abc"]
    assert split_by_separators("", ["\n"], 0) == [""]


def test_protected_spans_sorted_longest_first_and_ocr_brackets_are_bounded():
    expected = [
        "`a。 b`",
        "$$[b](link)\n公式$$",
        "![图](url)",
        "[x](y)",
        "```py\n`v`\n```",
        "|甲|乙|\n|---|---|\n",
        "|🙂|值|\n",
    ]
    text = "中文[\n" + "段落。\n".join(expected) + "[a\nb](link)\n[" + "x" * 201 + "](url)"
    spans = protected_spans(text)
    assert [text[s.start : s.end] for s in spans] == expected
    units = build_units_with_protection(text, spans, ["\n", "。"], 2)
    assert all(unit.text == text[unit.start : unit.end] for unit in units)
    assert "".join(unit.text for unit in units) == text
    assert all(part in [u.text for u in units] for part in expected)


@pytest.mark.parametrize(
    "text",
    ["a" * 16001, "$$" + "x" * 15997 + "$$", "```go\n" + "文 " * 8000 + "```"],
    ids=["plain", "formula", "code"],
)
def test_absolute_maximum_for_separatorless_and_protected_units(text):
    chunks = split_text(text, SplitterConfig(chunk_size=20000))
    assert max(len(c.content) for c in chunks) <= 7500
    assert "".join(c.content for c in chunks) == text
    assert all(c.content == text[c.start : c.end] for c in chunks)


@pytest.mark.parametrize(
    "text,min_end,tail",
    [
        ("第一句。第二句\n第三句\n\n最后一段", 0, "最后一段"),
        ("甲。乙。丙", 0, "乙。丙"),
        ("甲。\r\n\r\n乙", 0, "乙"),
        ("a。bc。XYZ", 4, "XYZ"),
        ("\n\nx? tail", 3, "tail"),
        ("a. b. c", 0, "b. c"),
        ("a. b. c\n\n ", 0, "b. c\n\n "),
        ("代码 `fmt.Println('hello. world')`", 0, None),
        ("```go\nfoo. bar\n``` other text", 0, None),
        ("公式 $$x. y$$ 后续内容", 0, None),
        ("see https://ex.com?q=1&foo=bar", 0, None),
        ("address 192.168.1.1", 0, None),
    ],
)
def test_semantic_overlap_eligibility_and_priority(text, min_end, tail):
    end = find_semantic_overlap_boundary(text, min_end)
    assert (text[end:] if end is not None else None) == tail


def test_overlap_lookbehind_and_synthetic_header_barrier():
    unit = SplitUnit("abcdefgh。尾巴内容", 100, 113)
    assert compute_overlap([unit], 4, 32, 8) == ([SplitUnit("尾巴内容", 109, 113)], 4)
    assert compute_overlap([unit], 8, 10, 8) == ([], 0)
    assert compute_overlap([SplitUnit("\r\n\r\nWXYZ", 0, 8)], 4, 32, 8) == ([SplitUnit("WXYZ", 4, 8)], 4)
    assert compute_overlap([unit, SplitUnit("标题。", 113, 113), SplitUnit("data", 113, 117)], 24, 32, 8) == ([], 0)


def test_heading_stack_preserves_hashes_and_skipped_levels():
    hierarchy = HeadingHierarchy()
    assert hierarchy.observe("# C# ###") == (1, "C#")
    assert hierarchy.observe("### F#\t") == (3, "F#")
    assert hierarchy.observe("normal") == (0, "")
    assert hierarchy.breadcrumb_with_hashes() == "# C#\n### F#"
    assert hierarchy.breadcrumb() == "C# > F#"
    assert hierarchy.depth() == 3
    hierarchy.observe("## topic###")
    assert hierarchy.breadcrumb() == "C# > topic###"
    hierarchy.reset()
    assert hierarchy.depth() == 0 and hierarchy.breadcrumb() == ""


def test_heading_scans_ignore_fenced_examples_and_keep_latest_deep_heading():
    filler = "clause body sentence that pads the section out. " * 20
    text = (
        "# Standard XYZ\n## Preface\n"
        + filler
        + "\n\n## 5 Classification\n"
        + filler
        + "\n\n### 5.9 Grade Nine\n"
        + filler
        + "\n\n#### 5.9.2 Clause Series\n"
        + filler
        + "\n\n~~~~md\n# Ignored\n### Fake\n~~~~\n"
        + "````py\n```\n## Fake\n````\n"
        + filler
        + "\n\nthe item users search for is MARKER_ITEM_23 graded here.\n\n"
        + "## Appendix A\n"
        + filler
        + "\n\n## Appendix B\n"
        + filler
    )
    assert len(find_heading_boundaries(text, 2)) == 5
    chunks = split_by_headings(text, SplitterConfig(300, separators=[". "]))
    marker = next(c for c in chunks if "MARKER_ITEM_23" in c.content)
    assert marker.context_header == "# Standard XYZ\n## 5 Classification\n### 5.9 Grade Nine\n#### 5.9.2 Clause Series"
    assert marker.embedding_content() == marker.context_header + "\n\n" + marker.content.strip()
    assert all(c.content == text[c.start : c.end] for c in chunks)


def test_coalescing_requires_adjacent_ranges_shared_ancestors_and_capacity():
    a = Chunk("ab", "# X\n## A", 0, 0, 2)
    b = Chunk("cd", "# X\n## B", 1, 2, 4)
    c = Chunk("ef", "# Y", 2, 4, 6)
    assert coalesce_tiny_chunks([a, b, c], 6) == [Chunk("abcd", "# X", 0, 0, 4), replace(c, seq=1)]
    assert coalesce_tiny_chunks([a, b], 3) == [a, b]
    assert len(coalesce_tiny_chunks([a, replace(b, start=1)], 6)) == 2


def test_heuristic_boundary_order_language_filter_and_protected_interiors():
    text = "Part 1: A\nChapter 2: B\n第3章 结果\n\n\nIV. Results\n$$\n1. step\n$$\f\n---\nPage 2 of 5"
    bounds = find_heuristic_boundaries(text, [])
    assert [b.priority for b in bounds] == [85, 85, 85, 90, 90, 100, 60, 50]
    assert [b.rune_start for b in bounds] == sorted({b.rune_start for b in bounds})
    assert find_heuristic_boundaries(text, ["zh"]) == bounds[2:]
    assert find_heuristic_boundaries(text, ["unknown"]) == bounds
    assert drop_bounds_inside_spans(bounds, protected_spans(text)) == bounds[:4] + bounds[5:]
    assert drop_bounds_inside_spans([Boundary(1), Boundary(2), Boundary(3)], [Span(1, 3)]) == [Boundary(1), Boundary(3)]


def test_unsupported_language_hints_cannot_enable_extra_heuristic_markers():
    text = "Kapitel 1: A\nAbschnitt II: B\nTeil 3 C\nÜBERBLICK:\nSeite 1 von 2\nPage 2 von 2"
    for hints in ([], ["de"], ["en", "zh"]):
        assert find_heuristic_boundaries(text, hints) == []
        assert chapter_patterns_for_langs(hints) == chapter_patterns_for_langs(["en", "zh"])
    assert sentence_separators("de") == sentence_separators("mixed")


def test_heuristic_overlap_prefers_previous_boundary_then_line_then_raw_target():
    text = "".join(f"\n\n{i}. " + "alpha beta gamma. " * 4 for i in range(1, 13))
    chunks = split_by_heuristics(text, SplitterConfig(200, 80, [". "]))
    assert any(a.end - b.start >= 20 for a, b in zip(chunks, chunks[1:]))
    assert all(c.content == text[c.start : c.end] for c in chunks)
    assert apply_overlap_aligned("123\n56789", 9, 4, [Boundary(2), Boundary(9)]) == 2
    assert apply_overlap_aligned("123\n56789", 9, 4, [Boundary(9)]) == 4
    assert apply_overlap_aligned("123456789", 9, 4, []) == 5


def test_table_header_lifecycle_rewrite_escaped_pipes_and_breaks():
    tracker = HeaderTracker()
    tracker.update("||\n| --- | --- |\n")
    tracker.update("| A | B |\n")
    header = "| A | B |\n| --- | --- |\n"
    assert tracker.get_headers() == header
    assert table_row_column_count(r"| a \| b | c |") == 2
    assert table_row_column_count(r"| a \\| b | c |") == 3
    tracker.update("| a \\| b | c |\n\n")
    assert tracker.pending_table_break and tracker.get_headers() == header
    tracker.update("| x | y |\n")
    assert not tracker.get_headers() and tracker.header_ended_this_unit
    tracker.update(header)
    tracker.update("| 1 | 2 | 3 |\n")
    assert not tracker.get_headers() and tracker.header_ended_this_unit


@pytest.mark.parametrize(
    "newline,row", [("\n", "| apple | red |"), ("\n", "| 苹果🍎 | 北京 |"), ("\r\n", "| 苹果🍎 | 北京 |")]
)
@pytest.mark.parametrize("child_size", [12, 50, 160])
def test_repeated_table_parent_child_offsets_complete_source_and_citations(newline, row, child_size):
    header = f"| Item | City |{newline}| --- | --- |{newline}"
    prefix = f"Intro{newline}" + header + (row + newline) * 12
    last_row = "| last | row |" + newline
    text = prefix + last_row
    first = SourceLocator(type="sheet", sheet="Sheet1", row_start=1, row_end=13)
    last = replace(first, row_start=14, row_end=14)
    index = SourceIndex(
        text,
        [
            SourceBlock(start=0, end=len(prefix), locator=first),
            SourceBlock(start=len(prefix), end=len(text), locator=last),
        ],
    )
    parent = SplitterConfig(80, 5, ["\n\n", "\n"], "legacy")
    child = replace(parent, chunk_size=child_size)
    assert any(len(c.content) > c.end - c.start for c in split_text(text, parent))
    result, diag = split_parent_child_with_diagnostics(text, parent, child)
    assert diag.selected_tier == "legacy"
    assert result == split_text_parent_child(text, parent, child) == split_parent_child(text, parent, child)
    restored = ""
    for i, c in enumerate(result.children):
        assert c.seq == i and 0 <= c.start < c.end <= len(text)
        assert c.content.endswith(text[c.start : c.end])
        assert c.start <= len(restored)
        if c.end > len(restored):
            restored += c.content[-(c.end - len(restored)) :]
        if c.parent_index >= 0:
            p = result.parents[c.parent_index]
            assert p.start <= c.start < c.end <= p.end
        if child_size == 160 and row in c.content:
            assert c.parent_index == -1 and header in c.content
    assert restored == text
    if child_size == 12:
        last_chunk = next(c for c in result.children if c.content == last_row)
        assert index.locators(last_chunk.start, last_chunk.end) == (replace(last, quote=last_row.strip()),)
