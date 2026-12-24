import json
from dataclasses import asdict

import pytest

from shed_agent.RAG import DocProfile, StrategyTier, profile_document, select_strategy


def test_profile_counts_weknora_markers_and_serializes_empty_profile():
    empty = profile_document("")
    assert empty == DocProfile()
    assert json.loads(json.dumps(asdict(empty)))["detected_langs"] is None

    text = (
        "# C#\n### A ###\n###### B\n"
        "2.3 Methods\nIV. Results\n２. Ignored\n"
        "Section IV. Methods\n第 1 章 引言\n"
        "INTRODUCTION:\n___\nPage 1 of 2\n页码 2 / 2\n"
        "\u3000| a |\u2003\n\n\n\n\n\n"
    )
    profile = profile_document(text)
    assert profile.total_chars == len(text)
    assert profile.total_lines == len(text.split("\n"))
    assert profile.md_heading_counts == {1: 1, 3: 1, 6: 1}
    assert profile.dominant_heading_level() == 6
    assert profile.numbered_section_count == 2
    assert (profile.english_chapter_count, profile.chinese_chapter_count) == (1, 1)
    assert profile.all_caps_short_line_count == 1
    assert profile.visual_sep_count == 1
    assert profile.repeated_footer_count == 2
    assert profile.blank_paragraph_breaks == 2
    assert profile.has_tables
    assert profile.heuristic_marker_total() == 6
    assert select_strategy(profile) == [StrategyTier.HEADING, StrategyTier.HEURISTIC, StrategyTier.LEGACY]


def test_fence_preserves_raw_line_statistics_and_global_form_feeds():
    code_lines = ["# hidden\r", "~~~\r", "``` trailing\r", "| fake |\f\r", "    ````\r"]
    text = "\n".join(["# A\r", "   ````md\r", *code_lines, "  ````` \t\r", "body\r", ""])
    profile = profile_document(text)

    assert profile.total_lines == 10
    assert profile.md_heading_counts == {1: 1}
    assert profile.avg_line_len == 3.0
    assert profile.std_line_len == pytest.approx((14 / 3) ** 0.5)
    assert profile.has_code
    assert profile.code_ratio == sum(map(len, code_lines)) / len(text)
    assert not profile.has_tables
    assert profile.form_feed_count == 1
    assert select_strategy(profile) == [StrategyTier.HEURISTIC, StrategyTier.LEGACY]


def test_fence_rejects_backtick_in_info_string_and_keeps_unclosed_tildes():
    text = "```md `bad`\n# A\n~~~md `ok`\n## Hidden\n"
    profile = profile_document(text)
    assert profile.has_code
    assert profile.md_heading_counts == {1: 1}
    assert profile.code_ratio == len("## Hidden") / len(text)


@pytest.mark.parametrize(
    ("text", "languages"),
    [
        ("." * 4094 + "文", ["en", "zh"]),
        ("." * 4093 + "文", ["zh"]),
        ("Forschung und Qualität", ["en"]),
        ("a" * 17 + "文" * 3, ["en", "zh"]),
        ("a" * 18 + "文" * 2, ["en"]),
        ("\U00031350\uff9d\U0001b132", ["zh"]),
        ("ー\uff70\u3099", ["en", "zh"]),
    ],
)
def test_language_uses_utf8_byte_limits_and_go_script_properties(text, languages):
    assert profile_document(text).detected_langs == languages


def test_german_markers_and_old_profile_counts_do_not_trigger_heuristic_chunking():
    text = "Kapitel 1: Einstieg\nAbschnitt II: Methoden\nTeil 3 Schluss\nÜBERBLICK:\nSeite 1 von 2\nPage 2 von 2"
    profile = profile_document(text)
    assert profile.german_chapter_count == 0
    assert profile.repeated_footer_count == 0
    assert profile.heuristic_marker_total() == 0
    assert select_strategy(profile) == [StrategyTier.LEGACY]

    old_profile = DocProfile(german_chapter_count=5)
    assert old_profile.heuristic_marker_total() == 0
    assert select_strategy(old_profile) == [StrategyTier.LEGACY]


def test_strategy_thresholds_and_fallback_order():
    headings = "# Alpha\n## Beta\n## Gamma\n"
    assert select_strategy(None) == [StrategyTier.LEGACY]
    assert select_strategy(profile_document(headings + "body\n" * 595)) == [StrategyTier.HEADING, StrategyTier.LEGACY]
    assert select_strategy(profile_document(headings + "body\n" * 596)) == [StrategyTier.LEGACY]
    assert select_strategy(profile_document("---\n" * 4 + "Page 1 of 1")) == [StrategyTier.LEGACY]
    assert select_strategy(profile_document("---\n" * 5)) == [StrategyTier.HEURISTIC, StrategyTier.LEGACY]
    assert select_strategy(profile_document("Chapter 1:")) == [StrategyTier.HEURISTIC, StrategyTier.LEGACY]
