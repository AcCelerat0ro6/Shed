"""Strategy contracts for the built-in splitter and scoped backend overrides."""

from dataclasses import replace
from unittest.mock import call, create_autospec

import pytest

from shed_agent.RAG.chunker import (
    ChildChunk,
    Chunk,
    DeriveParentChildConfigs,
    Diagnostics,
    ParentChildResult,
    Split,
    SplitParentChild,
    SplitParentChildWithDiagnostics,
    SplitText,
    SplitWithDiagnostics,
    SplitterBackend,
    SplitterConfig,
    StrategyTier,
    TierRejection,
    default_config,
    runTier,
    split_text_parent_child,
    use_splitter_backend,
)


def test_built_in_backend_serves_all_entry_points_without_binding():
    cfg = SplitterConfig()
    assert Split("", cfg) == []
    assert SplitWithDiagnostics("", cfg) == ([], Diagnostics())
    assert SplitParentChild("", cfg, cfg) == ParentChildResult()
    plain = [Chunk("text", end=4)]
    assert runTier(StrategyTier.HEADING, "text", cfg, None) == plain
    assert SplitText("text", cfg) == Split("text", cfg) == plain
    assert SplitParentChild("text", cfg, cfg) == ParentChildResult(children=[ChildChunk("text", end=4)])


@pytest.mark.parametrize("preview", [False, True])
@pytest.mark.parametrize("last", [None, []], ids=["nil", "empty"])
def test_only_nil_final_legacy_slice_calls_split_text(preview, last):
    backend = create_autospec(SplitterBackend, instance=True)
    cfg = SplitterConfig(strategy="heading", token_limit=10, languages=["zh"])
    expected_cfg = replace(cfg, chunk_size=15, chunk_overlap=7, separators=default_config().separators)
    text = "表" * 39
    fallback = [Chunk(text, end=len(text))]
    backend.run_tier.side_effect = [None, last]
    backend.split_text.return_value = fallback

    with use_splitter_backend(backend):
        if preview:
            chunks, diag = SplitWithDiagnostics(text, cfg)
            assert diag.selected_tier == StrategyTier.LEGACY
            assert diag.rejected == [TierRejection(t, "no chunks produced") for t in diag.tier_chain]
        else:
            chunks = Split(text, cfg)
    assert backend.run_tier.call_args_list == [
        call(StrategyTier.HEADING, text, expected_cfg, None),
        call(StrategyTier.LEGACY, text, expected_cfg, None),
    ]
    if last is None:
        backend.split_text.assert_called_once_with(text, expected_cfg)
        assert chunks is fallback  # The defensive fallback is returned directly.
    else:
        backend.split_text.assert_not_called()
        assert chunks is last


def test_nil_split_text_is_normalized_at_the_backend_boundary():
    backend = create_autospec(SplitterBackend, instance=True)
    backend.run_tier.return_value = None
    backend.split_text.return_value = None
    cfg = default_config()
    with use_splitter_backend(backend):
        assert SplitText("x", cfg) == []
        assert Split("x", cfg) == []
        assert SplitWithDiagnostics("x", cfg)[0] == []
        assert SplitParentChild("x", cfg, cfg) == ParentChildResult()
        empty = []
        backend.split_text.return_value = empty
        assert SplitText("x", cfg) is empty


@pytest.mark.parametrize("split_pair", [SplitParentChild, split_text_parent_child])
def test_nil_child_result_does_not_discard_later_siblings(split_pair):
    backend = create_autospec(SplitterBackend, instance=True)
    backend.run_tier.return_value = None
    backend.split_text.side_effect = [
        [Chunk("前", end=1), Chunk("后", seq=1, start=1, end=2)],
        None,
        [Chunk("后", end=1)],
    ]
    cfg = default_config()
    with use_splitter_backend(backend):
        result = split_pair("前后", cfg, cfg)
    assert result == ParentChildResult(children=[ChildChunk("后", start=1, end=2, seq=0, parent_index=-1)])


def test_backend_mutations_are_local_to_each_attempt_and_fallback():
    backend = create_autospec(SplitterBackend, instance=True)
    cfg = SplitterConfig(100, 10, ["。"], "heading", languages=["zh"])

    def mutate_config(attempt):
        assert attempt.separators == ["。"]
        assert attempt.languages == ["zh"]
        attempt.separators.clear()
        attempt.languages[0] = "en"

    def reject(tier, text, attempt, profile):
        mutate_config(attempt)
        return None

    def fallback(text, attempt):
        mutate_config(attempt)
        return [Chunk(text, end=len(text))]

    backend.run_tier.side_effect = reject
    backend.split_text.side_effect = fallback
    with use_splitter_backend(backend):
        assert Split("内容", cfg) == [Chunk("内容", end=2)]
        assert [c.args[0] for c in backend.run_tier.call_args_list] == ["heading", "legacy"]
        backend.split_text.assert_called_once()
        SplitText("直接切分", cfg)
    assert cfg.separators == ["。"]
    assert cfg.languages == ["zh"]


def test_parent_and_child_auto_do_not_select_a_tier_for_unsupported_markers():
    backend = create_autospec(SplitterBackend, instance=True)
    text = "Kapitel 1: Results\nWhen cells die in culture."
    backend.run_tier.return_value = [Chunk(text, end=len(text))]
    cfg = SplitterConfig(strategy="auto")
    with use_splitter_backend(backend):
        SplitParentChild(text, cfg, cfg)
    assert len(backend.run_tier.call_args_list) == 2
    for attempt in backend.run_tier.call_args_list:
        tier, _, _, profile = attempt.args
        assert tier == StrategyTier.LEGACY
        assert profile.detected_langs == ["en"]
        assert profile.german_chapter_count == 0


def test_auto_reuses_one_profile_and_validates_after_budgeting_each_tier(caplog):
    backend = create_autospec(SplitterBackend, instance=True)
    text = "# A\n# B\n# C\nChapter 1: Top\n" + "中" * 400
    cfg = SplitterConfig(strategy="auto", token_limit=100, languages=["zh"])
    backend.run_tier.side_effect = [[], [Chunk(text, end=len(text))]]
    with use_splitter_backend(backend), caplog.at_level("DEBUG", logger="shed_agent.RAG.chunker.strategy"):
        chunks, diag = SplitWithDiagnostics(text, cfg)
    assert diag.tier_chain == ["heading", "heuristic", "legacy"]
    assert diag.profile and diag.profile.md_heading_total == 3
    assert diag.selected_tier == StrategyTier.HEURISTIC
    assert diag.rejected == [TierRejection(StrategyTier.HEADING, "no chunks produced")]
    assert "chunker: tier heading rejected: no chunks produced" in caplog.messages
    assert [c.args[0] for c in backend.run_tier.call_args_list] == diag.tier_chain[:2]
    assert all(c.args[3] is diag.profile for c in backend.run_tier.call_args_list)
    assert all(len(c.content) <= 153 for c in chunks)
    assert "".join(c.content for c in chunks) == text
    backend.split_text.assert_not_called()


def test_rejected_legacy_keeps_rebudgeted_chunks_and_sequence():
    backend = create_autospec(SplitterBackend, instance=True)
    text = "🙂" * 61
    backend.run_tier.return_value = [Chunk(text, seq=9, end=len(text))]
    with use_splitter_backend(backend):
        chunks, diag = SplitWithDiagnostics(text, SplitterConfig(token_limit=10, languages=["zh"]))
    assert diag.rejected == [TierRejection(StrategyTier.LEGACY, "too many tiny chunks")]
    assert [(c.seq, c.start, c.end) for c in chunks] == [(0, 0, 15), (1, 15, 30), (2, 30, 45), (3, 45, 60), (4, 60, 61)]
    backend.split_text.assert_not_called()


def test_child_reprofiling_mapping_breadcrumbs_and_retained_parent_indices():
    backend = create_autospec(SplitterBackend, instance=True)
    parent_cfg, child_cfg = DeriveParentChildConfigs(SplitterConfig(strategy="auto"))
    parent_cfg.strategy = "recursive"
    heading = "# A\n# B\n# C\n"
    first = Chunk("前言🙂", "# Book", end=3)
    second = Chunk(heading + "语文", "# Book\n# C", 1, 3, 5)
    third = Chunk("尾声", "# End", 2, 5, 7)
    text = first.content + "语文" + third.content
    backend.run_tier.side_effect = [
        [first, second, third],
        [Chunk(first.content, end=3)],
        [Chunk(heading, end=len(heading)), Chunk("语文", " # C \n## D", 1, len(heading), len(heading) + 2)],
        [Chunk(third.content, end=2)],
    ]
    with use_splitter_backend(backend):
        result, diag = SplitParentChildWithDiagnostics(text, parent_cfg, child_cfg)
    assert diag == Diagnostics(tier_chain=[StrategyTier.LEGACY])
    attempts = [c.args for c in backend.run_tier.call_args_list]
    assert [a[0] for a in attempts] == ["legacy", "legacy", "heading", "legacy"]
    assert [a[1] for a in attempts] == [text, first.content, second.content, third.content]
    assert attempts[0][3] is None
    assert [a[3].total_chars for a in attempts[1:]] == [3, len(second.content), 2]
    assert result.parents == [second]  # A single changed child still needs its parent.
    assert result.children == [
        ChildChunk("前言🙂", "# Book", 0, 0, 3, -1),
        ChildChunk("语文", "# Book\n# C\n## D", 1, 3, 5, 0),
        ChildChunk("尾声", "# End", 2, 5, 7, -1),
    ]


def test_backend_scope_restored_on_failure_without_silent_fallback():
    outer = create_autospec(SplitterBackend, instance=True)
    inner = create_autospec(SplitterBackend, instance=True)
    outer.run_tier.return_value = [Chunk("ok", end=2)]
    inner.run_tier.side_effect = RuntimeError("backend failed")
    with use_splitter_backend(outer):
        with pytest.raises(RuntimeError, match="backend failed"), use_splitter_backend(inner):
            Split("fail", SplitterConfig(strategy="heading"))
        assert Split("ok", SplitterConfig()) == outer.run_tier.return_value
    inner.split_text.assert_not_called()
    assert Split("restored", SplitterConfig()) == [Chunk("restored", end=8)]
    outer.run_tier.assert_called_once()
