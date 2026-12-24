"""Behavioral checks ported from WeKnora's strategy, diagnostics and budget tests."""

from dataclasses import replace

import pytest

from shed_agent.RAG import DeriveParentChildConfigs, Split, SplitParentChild
from shed_agent.RAG.chunker import (
    Chunk,
    Diagnostics,
    ParentChildResult,
    SplitterConfig,
    StrategyTier,
    TierRejection,
    approx_token_count,
    chars_for_token_limit,
    default_config,
    derive_parent_child_configs,
    detect_language,
    merge_breadcrumbs,
    normalize_line_endings,
    normalize_splitter_config,
    split,
    split_parent_child,
    split_parent_child_with_diagnostics,
    split_text,
    split_with_diagnostics,
    token_budget_language,
    validate_chunks,
)
from shed_agent.RAG.chunker.budget import enforce_chunk_budget
from shed_agent.RAG.chunker.strategy import default_chunk_size_and_overlap, ensure_defaults


def test_ingestion_defaults_are_separate_from_budget_clamping_and_config_derivation():
    raw = SplitterConfig()
    assert normalize_splitter_config(raw) == default_config() == SplitterConfig(512, 80, ["\n\n", "\n", "。"])
    assert raw == SplitterConfig()
    assert normalize_splitter_config(SplitterConfig(chunk_size=90)).chunk_overlap == 0
    assert normalize_splitter_config(SplitterConfig(90, -1)).chunk_overlap == 80
    assert ensure_defaults(SplitterConfig(90, -1)).chunk_overlap == 45
    assert derive_parent_child_configs(raw)[0].chunk_overlap == 0

    base = SplitterConfig(1000, 350, ["\n", "。"], "heading", 200, ["zh", "en"])
    parent, child = DeriveParentChildConfigs(base, -1, 0)
    assert parent == SplitterConfig(4096, 350, ["\n", "。"], "heading", 0, ["zh", "en"])
    assert child == SplitterConfig(384, 76, ["\n", "。"], "heading", 200, ["zh", "en"])
    assert derive_parent_child_configs(base, 1025, 134)[1].chunk_overlap == 26
    assert ensure_defaults(base) == replace(base, chunk_size=306, chunk_overlap=153)
    assert base.chunk_size == 1000 and base.chunk_overlap == 350
    assert normalize_line_endings("a\r\nb\rc\n") == "a\nb\nc\n"
    assert Split("a\r\nb", raw) == [Chunk("a\r\nb", end=4)]


def test_empty_input_and_standalone_child():
    cfg = default_config()
    assert split_with_diagnostics("", cfg) == ([], Diagnostics())
    assert split_parent_child_with_diagnostics("", cfg, cfg) == (ParentChildResult(), Diagnostics())
    result = SplitParentChild("🙂\n", cfg, cfg)
    assert not result.parents
    assert [(c.seq, c.parent_index, c.start, c.end) for c in result.children] == [(0, -1, 0, 2)]
    assert result.children[0].embedding_content() == "🙂"


@pytest.mark.parametrize("strategy", ["", "legacy", "recursive", "heading", "heuristic", "auto", "future"])
def test_strategy_resolution_and_diagnostics(strategy):
    text = "".join(f"# H{i}\n" + "x" * 80 + "\n" for i in range(3))
    cfg = SplitterConfig(chunk_size=200, strategy=strategy)
    chunks, diag = split_with_diagnostics(text, cfg)
    assert chunks == Split(text, cfg)
    assert (diag.profile is not None) == (strategy in {"auto", "future"})
    if strategy in {"", "legacy", "recursive"}:
        assert diag.tier_chain == ["legacy"]
        assert chunks == split_text(text, normalize_splitter_config(cfg))
    elif strategy == "heuristic":
        assert diag.tier_chain == ["heuristic", "legacy"]
    else:
        assert diag.tier_chain == ["heading", "legacy"]
        assert [c.context_header for c in chunks] == ["# H0", "# H1", "# H2"]
    assert diag.selected_tier == diag.tier_chain[0]
    assert not diag.rejected


@pytest.mark.parametrize(
    "text,language,detected",
    [
        ("Kapitel 1: Einführung\nAbschnitt II: Test\nTeil 3 Schluss\nÜBERBLICK:\nSeite 1 von 2", "en", ["en"]),
        ("When cells die in culture, neurons die too.", "en", ["en"]),
        ("中英 abc", "mixed", ["en", "zh"]),
    ],
)
def test_auto_uses_only_english_and_chinese_markers(text, language, detected):
    assert detect_language(text) == language
    _, diag = split_with_diagnostics(text, SplitterConfig(strategy="auto"))
    assert diag.profile is not None
    assert diag.profile.detected_langs == detected
    assert diag.profile.german_chapter_count == diag.profile.all_caps_short_line_count == 0
    assert diag.profile.repeated_footer_count == 0
    assert diag.tier_chain == ["legacy"]


@pytest.mark.parametrize("normalize", [default_chunk_size_and_overlap, normalize_splitter_config, ensure_defaults])
def test_normalized_config_owns_its_lists(normalize):
    base = SplitterConfig(separators=["\n"], languages=["zh"])
    normalized = normalize(base)
    normalized.separators.clear()
    normalized.languages.append("en")
    assert base.separators == ["\n"]
    assert base.languages == ["zh"]


def test_rejected_heading_advances_to_heuristic_and_preserves_exact_offsets():
    text = "# A\n# B\n# C\n# D\n\nChapter 1: Top\n" + "text\n" * 34
    chunks, diag = split_with_diagnostics(text, SplitterConfig(100, 20, strategy="auto"))
    assert diag.tier_chain == ["heading", "heuristic", "legacy"]
    assert diag.selected_tier == StrategyTier.HEURISTIC
    assert diag.rejected == [TierRejection(StrategyTier.HEADING, "too many tiny chunks")]
    assert [(c.start, c.end) for c in chunks] == [(0, 17), (17, 117), (97, 197), (177, 202)]
    assert all(c.content == text[c.start : c.end] for c in chunks)


def test_last_legacy_output_is_retained_even_when_rejected():
    text = "中" * 400
    chunks, diag = split_with_diagnostics(text, SplitterConfig(100, strategy="heading"))
    assert chunks == [Chunk(text, end=len(text))]
    assert diag.selected_tier == StrategyTier.LEGACY
    assert diag.rejected == [TierRejection(tier, "single chunk for large document") for tier in diag.tier_chain]
    assert diag.tier_chain == ["heading", "legacy"]


@pytest.mark.parametrize(
    "lengths,total,size,reason",
    [
        ([], 100, 20, "no chunks produced"),
        ([100], 201, 100, "single chunk for large document"),
        ([10, 1, 49, 100], 160, 100, "too many tiny chunks"),
        ([60, 60], 600, 500, "all chunks far below target size"),
        ([201, 100], 301, 100, "chunk exceeds 2x target size"),
        ([51, 52, 2], 105, 100, ""),
        ([50, 200], 250, 100, ""),
    ],
)
def test_validation_thresholds(lengths, total, size, reason):
    result = validate_chunks([Chunk("a" * n) for n in lengths], total, size)
    assert result.ok == (not reason)
    assert result.reason == reason


@pytest.mark.parametrize(
    "parent,child,expected",
    [
        ("", "## Sub", "## Sub"),
        ("# Top", "", "# Top"),
        ("# Top", "# Top", "# Top"),
        ("# Top", "## Sub", "# Top\n## Sub"),
        ("# Top\n## A", "  ## A  \n### X", "# Top\n## A\n### X"),
        ("# Top\n## A", "# Top\n## A", "# Top\n## A\n# Top\n## A"),
        ("# Top", "# Top\n", "# Top\n"),
    ],
)
def test_merge_breadcrumbs_only_deduplicates_the_seam(parent, child, expected):
    assert merge_breadcrumbs(parent, child) == expected


def test_child_reprofiles_parent_and_diagnostics_describe_parent_only():
    body = "Lorem ipsum dolor sit amet. " * 8
    text = "# Book\n" + "".join(f"## Part {i}\n{body}\n\n" for i in range(3))
    parent = SplitterConfig(4096, strategy="legacy")
    child = SplitterConfig(160, 16, ["\n\n", "\n", ". "], "auto")
    result, diag = split_parent_child_with_diagnostics(text, parent, child)
    assert result == split_parent_child(text, parent, child)
    assert diag.tier_chain == ["legacy"] and diag.profile is None
    assert len(result.parents) == 1 and result.parents[0].content == text
    assert any(c.context_header == "# Book\n## Part 2" for c in result.children)
    assert all(c.seq == i and c.parent_index == 0 for i, c in enumerate(result.children))
    assert all(c.content == text[c.start : c.end] for c in result.children)


def test_kept_parent_index_is_distinct_from_original_seq():
    text = "# Small\nend\n# Big\n" + ("second body. " * 20) + "\n# Last\nend"
    parent = SplitterConfig(500, strategy="heading")
    child = SplitterConfig(85, separators=[". "])
    result = split_parent_child(text, parent, child)
    assert [p.seq for p in result.parents] == [1]
    assert result.children[0].parent_index == result.children[-1].parent_index == -1
    assert all(c.parent_index == 0 and c.context_header == "# Big" for c in result.children[1:-1])
    assert result.children[-1].seq == len(result.children) - 1


@pytest.mark.parametrize("lang,budget", [("zh", 306), ("en", 720), ("de", 540), ("mixed", 540), ("unknown", 540)])
def test_explicit_budget_language_is_the_first_configured_language(lang, budget):
    assert chars_for_token_limit(200, lang) == budget
    assert token_budget_language(SplitterConfig(languages=[lang, "zh"])) == lang
    assert token_budget_language(SplitterConfig()) == "mixed"
    assert approx_token_count("abcdef", "en") == 2
    assert approx_token_count("", lang) == 0
    assert approx_token_count("🙂", lang) == 1


@pytest.mark.parametrize("strategy", ["legacy", "recursive", "heading", "heuristic", "auto"])
def test_explicit_budget_includes_breadcrumbs_and_protected_content(strategy):
    text = (
        "# 第一章 总览\n\n"
        + "这是一段没有分隔符的连续中文内容用于验证预算。" * 30
        + "\n\n## 1.1 代码示例\n\n```go\n"
        + 'fmt.Println("long protected code block")\n' * 40
        + "```\n\n| 列A | 列B |\n| --- | --- |\n"
        + "| 数据A | 数据B |\n" * 40
    )
    cfg = SplitterConfig(10000, 80, strategy=strategy, token_limit=200, languages=["zh"])
    chunks, _ = split_with_diagnostics(text, cfg)
    assert chunks == split(text, cfg)
    assert len(chunks) > 1
    restored = ""
    for i, c in enumerate(chunks):
        assert c.seq == i
        assert len(c.embedding_content()) <= 306
        assert c.content.endswith(text[c.start : c.end])
        assert c.start <= len(restored)
        restored += c.content[-(c.end - len(restored)) :] if c.end > len(restored) else ""
    assert restored == text


def test_budget_reapplied_after_parent_breadcrumb_merge():
    heading = "# " + "题" * 20
    text = heading + "\n" + "正" * 220 + "\n# 结尾\n短正文"
    parent = SplitterConfig(4096, strategy="heading")
    child = SplitterConfig(512, token_limit=32, languages=["zh"])
    result = split_parent_child(text, parent, child)
    assert result.parents[0].context_header == heading
    assert all(len(c.embedding_content()) <= 48 for c in result.children)
    assert "".join(c.content for c in result.children) == text
    assert all(c.content == text[c.start : c.end] for c in result.children)


def test_synthetic_only_and_excessive_context_do_not_shift_the_source():
    assert enforce_chunk_budget([Chunk("表头" * 20, start=7, end=7)], 5) == []
    chunk = Chunk("虚拟表头" + "中文🙂", "# Long", start=9, end=12)
    pieces = enforce_chunk_budget([chunk], 1)
    assert pieces == [Chunk(char, seq=i, start=9 + i, end=10 + i) for i, char in enumerate("中文🙂")]
    assert chunk.context_header == "# Long"
    pieces = enforce_chunk_budget([Chunk("ABC" + "012345", start=2, end=8)], 5)
    assert [c.content for c in pieces] == ["ABC01", "23", "45"]
    assert [(c.start, c.end) for c in pieces] == [(2, 4), (4, 6), (6, 8)]
