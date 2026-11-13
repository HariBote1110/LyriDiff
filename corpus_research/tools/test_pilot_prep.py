"""Tests for pilot_prep (synthetic lines only; no real lyrics)."""

import pytest

from pilot_prep import EXPLICIT_EXACT, EXPLICIT_PREFIXES, explicit_line_flags, prepare


def test_square_bracket_section_marker_is_dropped():
    lines, stats, reject = prepare(["[Chorus]"] + ["synthetic line"] * 8)
    assert "[Chorus]" not in lines
    assert stats["dropped_square"] == 1
    assert reject is None


def test_unclosed_square_bracket_is_kept():
    lines, stats, _ = prepare(["[not closed"] + ["synthetic line"] * 8)
    assert lines[0] == "[not closed"
    assert stats["dropped_square"] == 0


@pytest.mark.parametrize("line", ["x2", "2x", "(Repeat 3 times)", "repeat"])
def test_repeat_directive_only_lines_are_dropped(line):
    lines, stats, _ = prepare([line] + ["synthetic line"] * 8)
    assert line not in lines
    assert stats["dropped_repeat"] == 1


def test_round_bracket_line_is_kept_and_counted():
    lines, stats, _ = prepare(["(yeah yeah)"] + ["synthetic line"] * 8)
    assert lines[0] == "(yeah yeah)"
    assert stats["kept_round"] == 1
    assert stats["dropped_repeat"] == 0


def test_trailing_repeat_suffix_is_stripped():
    lines, stats, _ = prepare(["la la la (x4)"] + ["synthetic line"] * 8)
    assert lines[0] == "la la la"
    assert stats["stripped_suffix"] == 1


def test_plain_line_is_untouched():
    lines, stats, _ = prepare(["alpha beta"] + ["synthetic line"] * 8)
    assert lines[0] == "alpha beta"
    assert stats == {"dropped_square": 0, "dropped_repeat": 0, "kept_round": 0, "stripped_suffix": 0}


def test_too_few_lines_after_prep_is_rejected():
    _, _, reject = prepare(["[Verse]", "x2"] + ["synthetic line"] * 6)
    assert reject == "too_few_lines"


def test_eight_lines_is_accepted():
    _, _, reject = prepare(["synthetic line"] * 8)
    assert reject is None


def test_line_over_100_characters_is_rejected():
    _, _, reject = prepare(["a" * 101] + ["synthetic line"] * 8)
    assert reject == "long_line"


def test_line_of_exactly_100_characters_is_accepted():
    _, _, reject = prepare(["a" * 100] + ["synthetic line"] * 8)
    assert reject is None


def test_explicit_list_size_is_about_thirty():
    assert 25 <= len(EXPLICIT_EXACT) + len(EXPLICIT_PREFIXES) <= 40


def test_square_bracket_wins_over_repeat_for_bracketed_x():
    lines, stats, _ = prepare(["[x4]"] + ["synthetic line"] * 8)
    assert stats["dropped_square"] == 1 and stats["dropped_repeat"] == 0


def test_explicit_prefix_match_and_exact_match():
    flags = explicit_line_flags(["fuckin' tonight", "shitty day", "assist me", "ass"])
    assert flags == [True, True, False, True]


def test_in_apostrophe_normalised_to_ing():
    # "fuckin'" becomes "fucking", which matches the "fuck" prefix
    assert explicit_line_flags(["fuckin'"]) == [True]
    # "singin'" becomes "singing", which matches nothing
    assert explicit_line_flags(["singin'"]) == [False]
