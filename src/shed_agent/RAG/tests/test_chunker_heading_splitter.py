"""Direct Tier 1 behavior and integration with the WeKnora strategy chain."""

from unittest.mock import patch

import pytest

from shed_agent.RAG.chunker import (
    Chunk,
    DocProfile,
    HeadingBoundary,
    HeadingHierarchy,
    SectionBreadcrumb,
    SplitText,
    SplitWithDiagnostics,
    SplitterConfig,
    StrategyTier,
    WeKnoraSplitterBackend,
    default_config,
    findHeadingBoundaries,
    profile_document,
    splitByHeadingsImpl,
    use_splitter_backend,
)
from shed_agent.RAG.chunker import heading_splitter as headings


@pytest.mark.parametrize(
    "opener,inside,closer",
    [
        ("````md", "```", "````"),
        ("   ~~~md `info`", "```", "  ~~~~ \t"),
        ("```py", "``` trailing", "```"),
        ("```", "    ```", "```"),
        ("~~~", "\t~~~", "~~~"),
        ("~~~", "~~", ""),
    ],
)
def test_all_heading_scans_share_fence_rules(opener, inside, closer):
    text = f"# Real\r\n{opener}\r\n{inside}\r\n# Fake\r\n## Fake sub"
    bounds = [HeadingBoundary(0, "# Real\r")]
    paths = [SectionBreadcrumb(0, "# Real")]
    if closer:
        text += f"\r\n{closer}\r\n# Next\r\n## Real sub"
        bounds.append(HeadingBoundary(text.index("# Next"), "# Next\r"))
        paths.append(SectionBreadcrumb(text.index("## Real sub"), "# Real\n## Real sub"))
    assert findHeadingBoundaries(text, 1) == bounds
    assert profile_document(text).md_heading_total == (3 if closer else 1)

    seed = HeadingHierarchy()
    seed.observe("# Real")
    assert headings.section_breadcrumbs(text, 1, seed) == paths
    assert seed.breadcrumb_with_hashes() == "# Real"
    headings.observe_sub_headings(text, 1, seed)
    assert seed.breadcrumb_with_hashes() == paths[-1].breadcrumb


def test_preamble_can_have_two_breadcrumb_entries_at_zero():
    assert findHeadingBoundaries("", 1) == [HeadingBoundary(0)]
    section = "### C# ###\n正文🙂\n## F#\n"
    doc = section + "# First"
    assert findHeadingBoundaries(doc, 1) == [HeadingBoundary(0), HeadingBoundary(len(section), "# First")]
    offset = section.index("## F#")
    entries = headings.section_breadcrumbs(section, 1, HeadingHierarchy())
    assert entries == [SectionBreadcrumb(0, ""), SectionBreadcrumb(0, "### C#"), SectionBreadcrumb(offset, "## F#")]
    assert headings.breadcrumb_at_offset([], 0, "fallback") == "fallback"
    assert headings.breadcrumb_at_offset(entries, -1, "fallback") == "fallback"
    assert headings.breadcrumb_at_offset(entries, 0, "fallback") == "### C#"
    assert headings.breadcrumb_at_offset(entries, offset - 1, "") == "### C#"
    assert headings.breadcrumb_at_offset(entries, offset, "") == "## F#"


def test_auto_reuses_profile_and_explicit_profile_controls_fallback():
    text = "# A\nbody\n# B\nbody\n# C\nbody"
    with patch.object(headings, "profile_document", side_effect=AssertionError("unexpected rescan")):
        assert splitByHeadingsImpl("", default_config()) == []
        assert splitByHeadingsImpl(text, default_config(), DocProfile()) == [Chunk(text, end=len(text))]
        chunks, diag = SplitWithDiagnostics(text, SplitterConfig(strategy="auto"))
    assert diag.selected_tier == StrategyTier.HEADING
    assert diag.profile == profile_document(text)
    assert [c.context_header for c in chunks] == ["# A", "# B", "# C"]


@pytest.mark.parametrize(
    "text,cut",
    [("段落。\n" * 180, 512), ("# Only\n" + "正文。\n" * 180, 511)],
    ids=["no-heading", "single-heading"],
)
def test_no_usable_boundary_preserves_raw_legacy_config(text, cut):
    raw = SplitterConfig()
    assert splitByHeadingsImpl(text, raw) == SplitText(text, raw) == [Chunk(text, end=len(text))]
    cfg = SplitterConfig(chunk_overlap=-1, separators=["\n"])
    chunks = splitByHeadingsImpl(text, cfg)
    assert chunks == SplitText(text, cfg)
    assert chunks == [Chunk(text[:cut], end=cut), Chunk(text[cut:], seq=1, start=cut, end=len(text))]


def test_fit_threshold_and_full_legacy_budget_use_the_scoped_backend():
    calls = []

    class RecordingBackend(WeKnoraSplitterBackend):
        def split_text(self, text, cfg):
            calls.append((text, cfg))
            return super().split_text(text, cfg)

    preamble = "0123456789\n"
    fit, too_long, last = "# A\nxx\n", "# B\nxxx\n", "# C"
    text = preamble + fit + too_long + last
    cfg = SplitterConfig(12, 2, ["\n"], "heading")
    with use_splitter_backend(RecordingBackend()):
        chunks = headings.split_by_headings(text, cfg)
    assert calls == [(preamble, cfg), (too_long, cfg)]
    assert [c.content for c in chunks] == [preamble, fit, too_long, last]


def test_nested_crlf_offsets_at_overlapping_chunk_starts():
    # Exact ranges from splitByHeadingsImpl. The first subchunk contains "## A"
    # but the heading only becomes active for the chunk starting at offset 13.
    text = "前言🙂\r\n# 一\r\n甲\r\n## A\r\n甲乙丙丁。\r\n### 深\r\n一二三四。五六七八。九十。\r\n# 二\r\n尾\r\n# 三"
    cfg = SplitterConfig(16, 6, ["\r\n", "。"], "heading")
    spans = [
        (0, 5, ""),
        (5, 19, "# 一"),
        (13, 26, "# 一\n## A"),
        (26, 33, "# 一\n## A\n### 深"),
        (33, 48, "# 一\n## A\n### 深"),
        (48, 56, "# 二"),
        (56, 59, "# 三"),
    ]
    assert splitByHeadingsImpl(text, cfg) == [
        Chunk(text[start:end], header, i, start, end) for i, (start, end, header) in enumerate(spans)
    ]
    chunks, diag = SplitWithDiagnostics(text, cfg)
    assert diag.selected_tier == StrategyTier.LEGACY
    assert diag.rejected[0].reason == "too many tiny chunks"
    assert chunks == SplitText(text, cfg)


def test_repeated_table_header_is_excluded_from_global_source_offsets():
    header, row = "|名|量|\n|---|---|\n", "|苹果|二|\n"
    text = "说明🙂\n# 顶部\n" + header + row * 6 + "# 末章\n尾"
    chunks = splitByHeadingsImpl(text, SplitterConfig(33, 3, ["\n"]))
    assert chunks[:2] == [Chunk("说明🙂\n", end=4), Chunk("# 顶部\n" + header, "# 顶部", 1, 4, 25)]
    for i in range(6):
        start = 25 + i * len(row)
        assert chunks[i + 2] == Chunk(header + row, "# 顶部", i + 2, start, start + len(row))
    assert chunks[-1] == Chunk("# 末章\n尾", "# 末章", 8, 67, 73)


@pytest.mark.parametrize("size,target", [(300, 200), (500, 250)])
def test_coalescing_stops_at_target_and_preserves_raw_heading_lines(size, target):
    first = "# Log\n## A\n"
    first += "文" * (target - len(first) - 1) + "\n"
    second = "## B\n小节\n## C\n小节\n"
    last = "# Another\n"
    text = first + second + last
    chunks = splitByHeadingsImpl(text, SplitterConfig(chunk_size=size))
    assert [c.content for c in chunks] == [first, second, last]
    assert [c.context_header for c in chunks] == ["# Log", "# Log", "# Another"]
    assert [c.seq for c in chunks] == [0, 1, 2]
    assert all(text[c.start : c.end] == c.content for c in chunks)
