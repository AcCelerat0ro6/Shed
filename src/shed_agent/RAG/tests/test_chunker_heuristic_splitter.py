"""Tier 2 regressions. Exact offsets and contents checked against WeKnora's Go chunker."""

from unittest.mock import patch

import pytest

from shed_agent.RAG.chunker import (
    Boundary,
    Chunk,
    DocProfile,
    Span,
    SplitText,
    SplitWithDiagnostics,
    SplitterConfig,
    StrategyTier,
    TierRejection,
    WeKnoraSplitterBackend,
    allRuneIndices,
    appendChunk,
    appendOversizeBlock,
    applyOverlapAligned,
    default_config,
    dropBoundsInsideSpans,
    findHeuristicBoundaries,
    protected_spans,
    protectedSpans,
    protectedSpansRune,
    runTier,
    split_by_heuristics,
    split_by_heuristics_impl,
    splitByHeuristicsImpl,
    use_splitter_backend,
)
from shed_agent.RAG.chunker import heuristic_splitter as heuristics


def source_chunks(text, ranges):
    return [Chunk(text[start:end], seq=i, start=start, end=end) for i, (start, end) in enumerate(ranges)]


def test_rune_indices_and_competing_boundaries_include_the_end_of_blank_runs():
    assert allRuneIndices("中🙂\fe\u0301🙂\f", "\f") == [2, 6]
    assert allRuneIndices("中🙂\fe\u0301🙂\f", "🙂") == [1, 5]
    assert allRuneIndices("abc", "") == allRuneIndices("abc", "bc") == []

    text = "导🙂\r\n\n\n\n1. Intro\r\n\n\n\f\nPart II: Alpha\n第 2 節 乙\nMETHODS:\n===\nPage 2 oF 7\n页码 3 / 7\n\n\n"
    # Numbered headings and form feeds win ties with blank runs at 7 and 19.
    expected = [
        Boundary(7, 90),
        Boundary(19, 100),
        Boundary(21, 85),
        Boundary(36, 85),
        Boundary(44, 70),
        Boundary(53, 60),
        Boundary(57, 50),
        Boundary(69, 50),
        Boundary(80, 40),
    ]
    assert findHeuristicBoundaries(text, None) == expected
    assert findHeuristicBoundaries(text, ["unknown"]) == expected
    assert findHeuristicBoundaries(text, ["zh"]) == expected[:2] + expected[3:]
    assert findHeuristicBoundaries(text, ["en"]) == expected[:3] + expected[4:]


def test_backtick_toggle_only_suppresses_line_markers_before_span_filtering():
    text = "导🙂\n   ```go\n1. hidden\n\n\ntext\f\n```\n~~~\nII. visible\n~~~\n    ```tail\n123. hide\n ```\n4. end"
    bounds = findHeuristicBoundaries(text)
    assert bounds == [Boundary(24, 40), Boundary(28, 100), Boundary(38, 90), Boundary(81, 90)]
    assert dropBoundsInsideSpans(bounds, protected_spans(text)) == bounds[2:]


def test_all_protected_patterns_preserve_utf8_byte_and_rune_coordinates():
    text = (
        "中🙂\n$$\n1. formula\n\n\nx\f\n$$\n![图\f](a) [x](b\f) `a\fb`\n"
        "|名|值|\n|---|---|\n|🙂|\f|\n```py\n1. hidden\n\n\nx\f\n```\nIV. end"
    )
    byte_spans = protectedSpans(text)
    assert byte_spans == [
        Span(8, 29),
        Span(30, 40),
        Span(41, 48),
        Span(49, 54),
        Span(55, 75),
        Span(75, 84),
        Span(84, 108),
    ]
    spans = protectedSpansRune(text, byte_spans)
    assert (
        spans
        == protected_spans(text)
        == [Span(3, 24), Span(25, 33), Span(34, 41), Span(42, 47), Span(48, 64), Span(64, 70), Span(70, 94)]
    )
    assert dropBoundsInsideSpans(findHeuristicBoundaries(text), spans) == [Boundary(95, 90)]
    edges = [Boundary(i) for i in (94, 70, 69, 64, 49, 48, 24, 3)]
    assert dropBoundsInsideSpans(edges, spans) == [Boundary(i) for i in (94, 70, 64, 48, 24, 3)]
    assert splitByHeuristicsImpl(text, SplitterConfig(60)) == source_chunks(text, [(0, 48), (48, 95), (95, 102)])


def test_byte_span_conversion_consumes_whole_runes_and_stops_at_document_end():
    assert protectedSpansRune("中🙂a", []) == []
    assert protectedSpansRune("中🙂a", [Span(1, 4), Span(7, 100)]) == [Span(1, 2), Span(2, 3)]
    link = "[" + "词" * 200 + "](" + "🙂" * 500 + ")"
    assert protectedSpans(link) == [Span(0, len(link.encode()))]
    assert protectedSpans(link.replace("[", "[词")) == []


@pytest.mark.parametrize(
    "text,cur_end,overlap,positions,expected",
    [
        ("123456789", 9, -1, [5], 9),
        ("123456789", 9, 0, [5], 9),
        ("123456789", 9, 4, [9, 3, 8, 1, 5], 8),
        ("123\n56789", 9, 4, [9, 1], 1),  # Inclusive window start for semantic boundaries.
        ("1\n3456789", 9, 4, [9, 0], 5),  # Exclusive window start for LF fallback.
        ("12345\n789", 9, 4, [9], 6),
        ("123\n56\n89", 9, 4, [], 4),
        ("中🙂", 2, 8, [2], 0),
        ("short", 12, 2, [], 10),
    ],
)
def test_overlap_window_and_fallback_order(text, cur_end, overlap, positions, expected):
    bounds = [Boundary(pos) for pos in positions]
    assert applyOverlapAligned(text, cur_end, overlap, bounds) == expected


def test_short_unstructured_and_fully_protected_documents_delegate_with_the_raw_config():
    cfg = SplitterConfig(25, -1, ["。"], "heuristic", languages=["zh"])
    docs = ["第一章\n" + "甲" * 21, "plain text. " * 8, "$$\n1. step\n" + "乙" * 30 + "\n$$"]
    with patch.object(heuristics, "split_text", wraps=SplitText) as legacy:
        assert splitByHeuristicsImpl("", default_config()) == []
        legacy.assert_not_called()
        for text in docs:
            assert splitByHeuristicsImpl(text, cfg) == SplitText(text, cfg)
            legacy.assert_called_once_with(text, cfg)
            legacy.reset_mock()


def test_raw_slice_and_oversize_append_skip_empty_ranges_and_only_trim_for_embedding():
    out = []
    appendChunk(out, "\u3000\n\f", 0, 3)
    appendChunk(out, "text", 3, 3)
    appendOversizeBlock(out, "text", 2, 1, default_config())
    appendChunk(out, "x 甲🙂\r\ny", 1, 6)
    assert out == [Chunk(" 甲🙂\r\n", start=1, end=6)]
    assert out[0].embedding_content() == "甲🙂"


@pytest.mark.parametrize(
    "size,preamble,ends",
    [(80, 49, [129, 180]), (80, 50, [50, 130, 181]), (300, 74, [374, 425]), (300, 75, [75, 375, 426])],
)
def test_greedy_flush_minimum_is_the_larger_of_fifty_and_a_quarter(size, preamble, ends):
    text = "a" * preamble + "\f" + "b" * (size - 1) + "\f" + "c" * 50
    assert splitByHeuristicsImpl(text, SplitterConfig(size)) == source_chunks(text, zip([0] + ends[:-1], ends))


def test_trailing_blank_run_and_end_sentinel_are_both_processed():
    text = "\f\n" + "甲" * 58 + "\n1. 结果\n" + "乙" * 90 + "\n\n\n"
    cfg = SplitterConfig(100, 9, ["\n"])
    assert splitByHeuristicsImpl(text, cfg) == source_chunks(text, [(0, 61), (52, 160), (151, 160)])


def test_oversize_block_uses_scoped_legacy_backend_and_resets_overlap():
    calls = []

    class RecordingBackend(WeKnoraSplitterBackend):
        def split_text(self, text, cfg):
            calls.append((text, cfg))
            return super().split_text(text, cfg)

    huge = "2. 数据\n" + "甲乙丙丁。\n" * 32
    text = "序🙂\n1. 开始\n" + "啊" * 50 + "\n" + huge + "3. 尾声\n" + "尾" * 61
    cfg = SplitterConfig(84, 20, ["\n", "。"], "heuristic")
    with use_splitter_backend(RecordingBackend()):
        chunks = runTier(StrategyTier.HEURISTIC, text, cfg, None)
    assert calls == [(huge, cfg)]
    assert chunks == source_chunks(text, [(0, 60), (60, 144), (126, 210), (192, 258), (258, 325)])


def test_oversize_table_repeats_header_without_changing_source_ranges_and_can_be_rejected():
    header, row = "|名|量|\n|---|---|\n", "|苹果|二|\n"
    text = "序🙂\n1. 数据\n" + header + row * 6 + "2. 尾声\n尾"
    cfg = SplitterConfig(33, 3, ["\n"], "heuristic")
    chunks = splitByHeuristicsImpl(text, cfg)
    assert chunks[:3] == source_chunks(text, [(0, 3), (3, 9), (9, 25)])
    for i in range(6):
        start = 25 + i * len(row)
        assert chunks[i + 3] == Chunk(header + row, "", i + 3, start, start + len(row))
    assert chunks[-1] == Chunk("2. 尾声\n尾", "", 9, 67, 74)
    routed, diag = SplitWithDiagnostics(text, cfg)
    assert diag.selected_tier == StrategyTier.LEGACY
    assert diag.rejected == [
        TierRejection(StrategyTier.HEURISTIC, "too many tiny chunks"),
        TierRejection(StrategyTier.LEGACY, "too many tiny chunks"),
    ]
    assert routed == SplitText(text, cfg)


def test_auto_and_direct_tier_use_configured_language_even_with_a_conflicting_profile():
    text = "".join(f"第{i}章\n" + "文" * 56 + "\n" for i in range(1, 5))
    cfg = SplitterConfig(120, 36, ["\n"], "auto", languages=["zh"])
    expected = source_chunks(text, [(0, 61), (0, 122), (61, 183), (122, 244)])
    assert split_by_heuristics is split_by_heuristics_impl is splitByHeuristicsImpl
    assert splitByHeuristicsImpl(text, cfg, DocProfile(detected_langs=["en"])) == expected
    chunks, diag = SplitWithDiagnostics(text, cfg)
    assert chunks == expected
    assert diag.selected_tier == StrategyTier.HEURISTIC
    assert diag.tier_chain == [StrategyTier.HEURISTIC, StrategyTier.LEGACY]
    assert diag.profile.chinese_chapter_count == 4


def test_strategy_applies_token_limit_before_tier_dispatch():
    text = "前" * 50 + "\f" + "中" * 49 + "\f" + "尾" * 49
    cfg = SplitterConfig(200, 15, ["\n"], "heuristic", 55, ["zh"])
    assert splitByHeuristicsImpl(text, cfg) == source_chunks(text, [(0, 84), (84, 150)])
    chunks, diag = SplitWithDiagnostics(text, cfg)
    assert diag.selected_tier == StrategyTier.HEURISTIC
    assert chunks == source_chunks(text, [(0, 50), (35, 100), (85, 150)])
