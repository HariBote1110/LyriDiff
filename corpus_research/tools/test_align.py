"""Tests for align.extract_lines (synthetic text only; no real lyrics)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import align  # noqa: E402


def test_count_match_returns_lines_in_number_order():
    out = align.extract_lines("1. あ\n2. い\n3. う", 3)
    assert out == {"lines": ["あ", "い", "う"], "method": "count_match"}


def test_repeated_number_is_taken_by_position_in_appearance_order():
    out = align.extract_lines("1. あ\n2. い\n2. う", 3)
    assert out == {"lines": ["あ", "い", "う"], "method": "position"}


def test_skipped_number_is_taken_by_position():
    out = align.extract_lines("1. あ\n2. い\n4. う", 3)
    assert out == {"lines": ["あ", "い", "う"], "method": "position"}


def test_fewer_item_lines_than_n_in_is_unusable():
    assert align.extract_lines("1. あ\n2. い", 3) == {"lines": None, "method": None}


def test_extra_non_item_line_makes_position_unusable():
    assert align.extract_lines("1. あ\n2. い\n3. う\nnote", 3) == {"lines": None, "method": None}


def test_empty_item_text_makes_position_unusable():
    assert align.extract_lines("1. あ\n2.\n2. う\n3. え", 3) == {"lines": None, "method": None}


def test_full_width_digits_are_normalised():
    out = align.extract_lines("１. あ\n２. い\n２. う", 3)
    assert out == {"lines": ["あ", "い", "う"], "method": "position"}


def test_empty_text_is_unusable():
    assert align.extract_lines("", 3) == {"lines": None, "method": None}


def test_none_text_is_unusable():
    assert align.extract_lines(None, 2) == {"lines": None, "method": None}


def test_non_positive_n_in_is_unusable():
    assert align.extract_lines("1. あ", 0) == {"lines": None, "method": None}
