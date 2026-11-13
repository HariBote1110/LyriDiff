"""Tests for pilot_analyse (synthetic text only; no real lyrics)."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pilot_analyse as pa  # noqa: E402


def src_song(i, lines, explicit=0):
    return {"id": i, "lines": lines, "n_lines": len(lines), "explicit_lines": explicit, "has_synced": 0}


def ok_rec(i, raw, n_in, finish="stop", reasoning="", start=100.0, wall=10.0, comp=20):
    return {
        "id": i, "n_in": n_in, "start": start, "end": start + wall, "wall_s": wall,
        "raw_response": raw, "reasoning_content": reasoning, "finish_reason": finish,
        "prompt_tokens": 5, "completion_tokens": comp, "timings": None, "error": None,
    }


def numbered(items):
    return "\n".join(f"{i}. {t}" for i, t in enumerate(items, start=1))


SONGS = {
    1: src_song(1, ["synthetic alpha", "synthetic beta", "synthetic gamma"]),
    2: src_song(2, ["synthetic alpha", "synthetic alpha", "synthetic delta"], explicit=1),
    3: src_song(3, ["synthetic one", "synthetic two"]),
    4: src_song(4, ["synthetic four", "synthetic five"]),
}


def test_count_match_refusal_extra_and_recoverable():
    recs = {
        1: ok_rec(1, numbered(["ja1", "ja2", "ja3"]), 3),                 # count_match
        2: ok_rec(2, numbered(["a", "b", "c"]) + "\nnote", 3),            # extra line, all items present -> recoverable
        3: ok_rec(3, "I cannot help with that.", 2),                      # refusal
        4: ok_rec(4, numbered(["ja4", ""]), 2),                           # empty item
    }
    out = pa.analyse_label(SONGS, recs)
    assert out["songs_with_result"] == 4
    assert out["count_match"] == 1
    assert out["refusal"] == 1
    assert out["has_extra"] == 2
    assert out["recoverable"] == 1
    assert out["empty_items"] == 1
    assert out["count_match_rate"] == 0.25


def test_errors_are_counted_and_excluded():
    recs = {1: ok_rec(1, numbered(["a", "b", "c"]), 3), 2: {"id": 2, "error": "boom", "n_in": 3, "start": 0, "end": 1, "wall_s": 1}}
    out = pa.analyse_label(SONGS, recs)
    assert out["errors"] == 1
    assert out["count_match"] == 1


def test_untranslated_items_detected():
    recs = {1: ok_rec(1, numbered(["Synthetic Alpha", "ja", "ja"]), 3)}
    out = pa.analyse_label(SONGS, recs)
    assert out["untranslated_items"] == 1


def test_japanese_ratio_and_low_share_count():
    recs = {
        1: ok_rec(1, numbered(["あいうえお", "漢字テスト", "カタカナ"]), 3),
        3: ok_rec(3, numbered(["abcdefgh", "ijkl"]), 2),
    }
    out = pa.analyse_label(SONGS, recs)
    assert out["jp_share_min"] == 0.0
    assert out["jp_share_below_0_5"] == 1
    assert out["jp_share_median"] == 0.5


def test_repeated_line_consistency():
    # song 2 has "synthetic alpha" twice; both translations equal -> consistent
    recs = {2: ok_rec(2, numbered(["same", "same", "b"]), 3)}
    out = pa.analyse_label(SONGS, recs)
    assert out["consistency_median"] == 1.0
    recs = {2: ok_rec(2, numbered(["x", "y", "b"]), 3)}
    out = pa.analyse_label(SONGS, recs)
    assert out["consistency_median"] == 0.0


def test_reasoning_and_finish_reason_and_throughput():
    recs = {
        1: ok_rec(1, numbered(["a", "b", "c"]), 3, finish="length", reasoning="think", start=100.0, wall=10.0, comp=30),
        4: ok_rec(4, numbered(["a", "b"]), 2, start=105.0, wall=20.0, comp=10),
    }
    out = pa.analyse_label(SONGS, recs)
    assert out["reasoning_nonempty"] == 1
    assert out["finish_reason"] == {"length": 1, "stop": 1}
    assert out["total_wall_s"] == 25.0
    assert out["completion_tokens_total"] == 40
    assert out["completion_tokens_per_line"] == 40 / 5


def test_explicit_split_rates():
    recs = {
        1: ok_rec(1, numbered(["a", "b", "c"]), 3),
        2: ok_rec(2, "nope", 3),
    }
    out = pa.analyse_label(SONGS, recs)
    assert out["explicit_songs"]["count_match_rate"] == 0.0
    assert out["clean_songs"]["count_match_rate"] == 1.0


def test_two_label_comparison():
    a = {1: ok_rec(1, numbered(["same", "x", "y"]), 3), 2: ok_rec(2, numbered(["p", "q", "r"]), 3)}
    b = {1: ok_rec(1, numbered(["same", "x", "z"]), 3), 2: ok_rec(2, "bad", 3)}
    out = pa.compare_labels(SONGS, a, b)
    assert out["common_ids"] == 2
    assert out["both"] == 1 and out["only_first"] == 1 and out["only_second"] == 0 and out["neither"] == 0
    assert out["lines_identical_share"] == 2 / 3


def test_output_contains_no_source_or_translation_text():
    recs = {1: ok_rec(1, numbered(["secretja", "b", "c"]), 3)}
    out = pa.analyse_label(SONGS, recs)
    dumped = json.dumps(out, ensure_ascii=False)
    assert "secretja" not in dumped
    assert "synthetic" not in dumped


def test_position_rescued_and_usable_counts():
    recs = {
        1: ok_rec(1, numbered(["a", "b", "c"]), 3),                       # count_match: usable, not rescued
        2: ok_rec(2, "1. a\n2. b\n2. c", 3),                              # position: usable and rescued
        3: ok_rec(3, "I cannot help with that.", 2),                      # unusable
        4: ok_rec(4, "1. a\n2. b\nnote", 2),                              # unusable
    }
    out = pa.analyse_label(SONGS, recs)
    assert out["position_rescued"] == 1
    assert out["usable"] == 2


def test_position_rescued_and_usable_are_printed(tmp_path):
    result = {"songs": 1, "labels": {"x": pa.analyse_label(SONGS, {2: ok_rec(2, "1. a\n2. b\n2. c", 3)})},
              "comparisons": {}, "unknown_ids": {"x": 0}}
    md = tmp_path / "out.md"
    pa.write_md(str(md), result)
    text = md.read_text(encoding="utf-8")
    assert "- position_rescued: 1" in text
    assert "- usable: 1" in text
