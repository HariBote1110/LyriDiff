"""Tests for lyridiff.pairs_io (shared readers for pair TSV and song JSONL, and length statistics)."""

import json

import numpy as np
import pytest

from lyridiff.pairs_io import iter_song_segments, iter_tsv_pairs, length_stats

SECRET = "ZZSECRETLYRIC"


def test_tsv_yields_each_well_formed_pair_in_order(tmp_path):
    path = tmp_path / "pairs.tsv"
    path.write_text("Hello there\tこんにちは\nGood night\tおやすみ\n", encoding="utf-8")
    assert list(iter_tsv_pairs(path)) == [("Hello there", "こんにちは"), ("Good night", "おやすみ")]


def test_tsv_strips_only_the_trailing_newline(tmp_path):
    path = tmp_path / "pairs.tsv"
    path.write_text("  spaced out \t 空白 \n", encoding="utf-8")
    assert list(iter_tsv_pairs(path)) == [("  spaced out ", " 空白 ")]


def test_tsv_skips_lines_without_exactly_one_tab(tmp_path):
    path = tmp_path / "pairs.tsv"
    path.write_text(
        "no tab here\n"
        "a\tb\n"
        "a\tb\tc\n"
        "\n"
        "last\t最後\n",
        encoding="utf-8",
    )
    assert list(iter_tsv_pairs(path)) == [("a", "b"), ("last", "最後")]


def test_tsv_reads_utf8_without_trailing_newline(tmp_path):
    path = tmp_path / "pairs.tsv"
    path.write_bytes("first\t一\nsecond\t二".encode("utf-8"))
    assert list(iter_tsv_pairs(path)) == [("first", "一"), ("second", "二")]


def _write_jsonl(path, lines):
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")


def test_jsonl_yields_src_and_tgt_per_object(tmp_path):
    path = tmp_path / "songs.jsonl"
    _write_jsonl(path, [
        json.dumps({"id": 1, "seg": 0, "src": ["a", "b"], "tgt": ["x", "y"]}),
        json.dumps({"id": 2, "seg": 3, "src": ["c"], "tgt": ["z"]}),
    ])
    assert list(iter_song_segments(path)) == [(["a", "b"], ["x", "y"]), (["c"], ["z"])]


@pytest.mark.parametrize("record", [
    {"id": 1, "seg": 0, "src": ["a", "b"], "tgt": ["x"]},   # lengths differ
    {"id": 1, "seg": 0, "src": [], "tgt": []},               # zero lines
])
def test_jsonl_rejects_bad_lengths_with_line_number_and_no_text(tmp_path, record):
    path = tmp_path / "songs.jsonl"
    good = json.dumps({"id": 0, "seg": 0, "src": ["ok"], "tgt": ["ok"]})
    bad = json.dumps(dict(record, src=[SECRET] + record["src"]) if record["src"] else record)
    _write_jsonl(path, [good, good, bad])
    with pytest.raises(ValueError) as info:
        list(iter_song_segments(path))
    message = str(info.value)
    assert "line 3" in message
    assert SECRET not in message


def test_jsonl_invalid_json_reports_line_number_without_text(tmp_path):
    path = tmp_path / "songs.jsonl"
    _write_jsonl(path, [json.dumps({"id": 0, "seg": 0, "src": ["ok"], "tgt": ["ok"]}),
                        '{"src": ["' + SECRET])
    with pytest.raises(ValueError) as info:
        list(iter_song_segments(path))
    message = str(info.value)
    assert "line 2" in message
    assert SECRET not in message


def test_length_stats_matches_numpy_values():
    rng = np.random.default_rng(7)
    lengths = rng.integers(0, 90, size=5000)
    stats = length_stats(lengths)

    assert stats["n"] == 5000
    assert stats["mean"] == pytest.approx(float(np.mean(lengths)))
    assert stats["p50"] == pytest.approx(float(np.percentile(lengths, 50)))
    assert stats["p90"] == pytest.approx(float(np.percentile(lengths, 90)))
    assert stats["p99"] == pytest.approx(float(np.percentile(lengths, 99)))
    assert stats["p999"] == pytest.approx(float(np.percentile(lengths, 99.9)))
    assert stats["max"] == int(np.max(lengths))
    assert set(stats["over"]) == {"24", "32", "40", "48", "64"}
    for slot, share in stats["over"].items():
        assert share == pytest.approx(float(np.mean(lengths > int(slot))))


def test_length_stats_custom_slot_candidates():
    lengths = np.array([1, 2, 3, 10])
    stats = length_stats(lengths, slot_candidates=(2,))
    assert set(stats["over"]) == {"2"}
    assert stats["over"]["2"] == pytest.approx(0.5)


def test_length_stats_types_are_plain_python():
    stats = length_stats(np.array([4, 5, 6], dtype=np.int64))
    assert type(stats["n"]) is int
    assert type(stats["max"]) is int
    assert type(stats["mean"]) is float
    assert type(stats["p50"]) is float
    assert all(type(v) is float for v in stats["over"].values())
    json.dumps(stats)  # must be serialisable as-is


def test_length_stats_empty_input_gives_zeros():
    stats = length_stats(np.zeros(0, dtype=np.int64))
    assert stats["n"] == 0
    assert stats["mean"] == 0.0
    assert stats["p50"] == 0.0
    assert stats["p90"] == 0.0
    assert stats["p99"] == 0.0
    assert stats["p999"] == 0.0
    assert stats["max"] == 0
    assert stats["over"] == {"24": 0.0, "32": 0.0, "40": 0.0, "48": 0.0, "64": 0.0}
