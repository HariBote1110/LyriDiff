"""Tests for review_page.py (invented strings only; output written to tmp_path)."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from review_page import build_html, is_allowed_out, main  # noqa: E402

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def test_cells_are_html_escaped():
    sources = [{"id": 1, "lines": ["<script>alpha()</script>"]}]
    html = build_html(sources, {}, [])
    assert "&lt;script&gt;alpha()&lt;/script&gt;" in html
    assert "<script>alpha" not in html


def test_column_order_is_source_teacher_then_cols_in_given_order():
    sources = [{"id": 1, "lines": ["alpha"]}]
    teacher = {1: ["teacher one"]}
    cols = [("zeta", {1: ["zeta one"]}), ("eta", {1: ["eta one"]})]
    html = build_html(sources, teacher, cols)
    headers = [h for h in ["原文", "教師", "zeta", "eta"]]
    positions = [html.index(f"<th>{h}</th>") for h in headers]
    assert positions == sorted(positions)
    assert html.index("zeta one") < html.index("eta one")


def test_song_missing_from_teacher_gives_empty_cells_and_still_renders():
    sources = [{"id": 9, "lines": ["alpha", "beta"]}]
    html = build_html(sources, {}, [("v2", {9: ["甲", "乙"]})])
    assert "曲 9" in html
    assert "甲" in html and "乙" in html


def test_missing_predictions_give_empty_cells():
    sources = [{"id": 3, "lines": ["alpha"]}]
    html = build_html(sources, {3: ["teacher"]}, [("v2", {})])
    assert "teacher" in html
    assert "<td class=\"c\"></td>" in html


def test_page_declares_utf8_and_dark_mode():
    html = build_html([{"id": 1, "lines": ["alpha"]}], {}, [])
    assert '<meta charset="utf-8">' in html
    assert "prefers-color-scheme: dark" in html


def test_out_path_under_data_is_allowed():
    assert is_allowed_out(os.path.join(REPO, "data", "eval", "review.html")) is True


def test_out_path_outside_data_is_refused(tmp_path):
    assert is_allowed_out(str(tmp_path / "review.html")) is False


def test_main_refuses_out_path_outside_data_before_reading_inputs(tmp_path):
    out = tmp_path / "review.html"
    code = main([
        "--source", str(tmp_path / "missing.jsonl"),
        "--teacher", str(tmp_path / "missing_teacher.jsonl"),
        "--col", "v2=" + str(tmp_path / "missing_preds.jsonl"),
        "--out", str(out),
    ])
    assert code != 0
    assert not out.exists()
