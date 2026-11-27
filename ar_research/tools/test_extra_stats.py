"""Tests for extra_stats.py (invented strings only)."""

import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from extra_stats import (  # noqa: E402
    meta_summary,
    parse_labelled,
    pred_summary,
    render_table,
    unknown_token_line,
    untranslated_line,
)


def test_untranslated_true_for_english_only():
    assert untranslated_line("alpha beta") is True


def test_untranslated_true_for_digits_and_letters():
    assert untranslated_line("1. ok") is True


def test_untranslated_false_for_japanese_only():
    assert untranslated_line("甲乙丙") is False


def test_untranslated_false_for_mixed_japanese_and_english():
    assert untranslated_line("gamma 漢字 delta") is False


def test_untranslated_false_for_hiragana_and_katakana():
    assert untranslated_line("あいう") is False
    assert untranslated_line("カタカナ") is False


def test_untranslated_false_for_halfwidth_katakana():
    assert untranslated_line("ｶﾀｶﾅ") is False


def test_untranslated_false_for_empty_and_blank():
    assert untranslated_line("") is False
    assert untranslated_line("   ") is False


def test_untranslated_false_for_punctuation_only():
    assert untranslated_line("...!?") is False


def test_untranslated_false_for_digits_only():
    assert untranslated_line("12345") is False


def test_unknown_token_detected():
    assert unknown_token_line("alpha ⁇") is True
    assert unknown_token_line("⁇") is True


def test_unknown_token_absent():
    assert unknown_token_line("alpha") is False
    assert unknown_token_line("甲") is False


def test_pred_summary_counts(tmp_path):
    path = tmp_path / "p.jsonl"
    rows = [
        {"id": 1, "lines": ["alpha", "甲", ""]},
        {"id": 2, "lines": ["beta ⁇", "乙"]},
    ]
    path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    s = pred_summary(str(path))
    assert s["songs"] == 2
    assert s["lines"] == 5
    assert s["untranslated"] == 2  # "alpha" and "beta ⁇" (ASCII letters, no Japanese)
    assert s["unknown_token"] == 1
    assert s["untranslated_pct"] == 40.0


def test_meta_summary_counts(tmp_path):
    path = tmp_path / "p.meta.jsonl"
    rows = [
        {"id": 1, "count_match": True, "seconds": 2.0},
        {"id": 2, "count_match": False, "seconds": 4.0},
    ]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    s = meta_summary(str(path))
    assert s == {"songs": 2, "count_match_songs": 1, "mean_seconds": 3.0}


def test_parse_labelled_splits_on_first_equals():
    assert parse_labelled("v2=/a/b=c.jsonl") == ("v2", "/a/b=c.jsonl")


def test_render_table_has_header_and_rows():
    text = render_table(["label", "lines"], [["v2", 10], ["gemma", 9]])
    lines = text.splitlines()
    assert lines[0] == "| label | lines |"
    assert lines[1].startswith("|")
    assert lines[2] == "| v2 | 10 |"
    assert lines[3] == "| gemma | 9 |"
