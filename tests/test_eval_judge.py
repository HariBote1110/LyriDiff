"""Unit tests for train_research/tools/eval_judge.py."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "train_research" / "tools"))

import eval_judge as ej  # noqa: E402


def test_parse_pointwise_valid_and_clamps_invalid_lines():
    raw = json.dumps({
        "accuracy": 4,
        "naturalness": 3,
        "context": 5,
        "tone": 4,
        "overall": 4,
        "severe_lines": [
            {"line": 4, "type": "gibberish"},
            {"line": 4, "type": "gibberish"},  # duplicate ignored
            {"line": 99, "type": "omission"},  # out of range ignored
            {"line": 2, "type": "unknown_tag"},  # coerced to mistranslation
        ],
    })
    parsed = ej.parse_pointwise(raw, n_lines=10)
    assert parsed is not None
    assert parsed["accuracy"] == 4 and parsed["context"] == 5
    assert parsed["severe_lines"] == [
        {"line": 4, "type": "gibberish"},
        {"line": 2, "type": "mistranslation"},
    ]


def test_parse_pointwise_rejects_out_of_range_score():
    bad = json.dumps({
        "accuracy": 6, "naturalness": 4, "context": 4, "tone": 4, "overall": 4, "severe_lines": []
    })
    assert ej.parse_pointwise(bad, n_lines=10) is None


def test_parse_pairwise_and_system_mapping():
    raw = json.dumps({
        "accuracy": "A",
        "naturalness": "B",
        "context": "tie",
        "tone": "A",
        "overall": "A",
        "severe_a": 1,
        "severe_b": 3,
    })
    v = ej.parse_pairwise(raw)
    assert v is not None
    mapped = ej.map_pairwise_verdict(v, shown_a="slerp", shown_b="same_basin")
    assert mapped["accuracy"] == "slerp"
    assert mapped["naturalness"] == "same_basin"
    assert mapped["context"] == "tie"
    assert mapped["severe"] == {"slerp": 1, "same_basin": 3}


def test_summarize_pointwise_aggregates_means_and_clean_rate():
    recs = [
        {
            "id": "1", "n_lines": 10, "error": None,
            "scores": {"accuracy": 4, "naturalness": 5, "context": 5, "tone": 4, "overall": 5, "severe_lines": []},
        },
        {
            "id": "2", "n_lines": 10, "error": None,
            "scores": {
                "accuracy": 2, "naturalness": 1, "context": 3, "tone": 2, "overall": 2,
                "severe_lines": [{"line": 4, "type": "gibberish"}],
            },
        },
    ]
    s = ej.summarize_pointwise(recs)
    assert s["songs"] == 2
    assert s["mean_scores"]["overall"] == 3.5
    assert s["clean_songs"] == 1
    assert s["clean_song_pct"] == 50.0
    assert s["severe_lines_total"] == 1
    assert s["severe_by_type"]["gibberish"] == 1
