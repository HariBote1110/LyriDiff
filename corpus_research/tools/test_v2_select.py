"""Tests for v2_select (in-memory SQLite with the real column names; synthetic text only)."""

import json
import sqlite3

import pytest

from pilot_select import held_out_from_parts, run_selection
from v1_select import PilotMismatch, split_for_artist
from v2_select import (
    V2Error,
    advance,
    check_artist_splits,
    finalise,
    new_state,
    verify_and_split,
    write_outputs,
)

COLS = (
    "track_id INTEGER PRIMARY KEY, lyrics_id, name, artist, artist_key, title_key, "
    "duration, has_synced, n_lines, n_unique_lines, ascii_ratio, en_stop_ratio, "
    "text_sha1, lines_json"
)


def make_db(rows):
    conn = sqlite3.connect(":memory:")
    conn.execute(f"CREATE TABLE songs ({COLS})")
    for r in rows:
        lines = r["lines"]
        conn.execute(
            "INSERT INTO songs (track_id, lyrics_id, name, artist, artist_key, title_key, "
            "duration, has_synced, n_lines, n_unique_lines, ascii_ratio, en_stop_ratio, "
            "text_sha1, lines_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                r["id"], None, "n", "a", r["artist_key"], f"t{r['id']}",
                1, 0, len(lines), len(set(lines)), 1.0, 0.3,
                f"sha{r['id']}", json.dumps(lines),
            ),
        )
    return conn


def english_row(i, artist_key):
    return {"id": i, "artist_key": artist_key, "lines": [f"synthetic english {i} line {k}" for k in range(10)]}


def fake_detect(text):
    return ("en", 0.9) if "english" in text else ("fr", 0.3)


HELD = held_out_from_parts(set(), [])


def walk_all(conn, order, target_total, budget):
    """Drive advance() in chunks of `budget` positions until target_total songs or the order ends."""
    state = new_state()
    records = []
    while state["accepted"] < target_total and state["next_index"] < len(order):
        records += advance(conn, order, HELD, fake_detect, state, budget=budget, target_total=target_total)
    return records, state


def synthetic_order_rows():
    # 40 songs across 10 artists, with a few non-English and short songs mixed in
    rows = []
    for i in range(1, 41):
        rows.append(english_row(i, f"artist{i % 10}"))
    rows.append({"id": 41, "artist_key": "fr", "lines": [f"synthetic french {k}" for k in range(10)]})
    rows.append({"id": 42, "artist_key": "short", "lines": ["synthetic english only"]})
    return rows


def test_continuation_in_chunks_equals_a_fresh_walk():
    conn = make_db(synthetic_order_rows())
    order = list(range(1, 43))
    # 10 artists with a cap of 2 allow at most 20 songs
    fresh, _ = run_selection(conn, order, HELD, fake_detect, target=20, cap=2)
    chunked, state = walk_all(conn, order, target_total=20, budget=7)
    assert [r["id"] for r in chunked] == [r["id"] for r in fresh]
    assert len(chunked) == 20
    assert state["accepted"] == 20


def test_continuation_reproduces_the_first_walk_as_a_prefix():
    conn = make_db(synthetic_order_rows())
    order = list(range(1, 43))
    first, _ = walk_all(conn, order, target_total=10, budget=5)
    longer, _ = walk_all(conn, order, target_total=20, budget=5)
    assert [r["id"] for r in longer[:10]] == [r["id"] for r in first]


def test_artist_cap_is_counted_across_v1_and_v2():
    rows = [english_row(i, "same") for i in range(1, 7)] + [english_row(7, "other")]
    conn = make_db(rows)
    order = [1, 2, 3, 4, 5, 6, 7]
    state = new_state()
    # the "v1" part: one song from the artist "same"
    v1_part = advance(conn, order, HELD, fake_detect, state, budget=7, target_total=1)
    # the "v2" part continues the same state; the artist cap of 2 must include v1's song
    v2_part = advance(conn, order, HELD, fake_detect, state, budget=7, target_total=10)
    ids = [r["id"] for r in v1_part + v2_part]
    assert ids == [1, 2, 7]
    assert state["per_artist"]["same"] == 2
    assert state["stats"]["skipped"]["artist_cap"] == 4


def test_advance_stops_exactly_at_the_target():
    conn = make_db(synthetic_order_rows())
    order = list(range(1, 43))
    state = new_state()
    got = advance(conn, order, HELD, fake_detect, state, budget=42, target_total=3)
    assert len(got) == 3
    assert state["accepted"] == 3
    assert state["next_index"] == got[-1]["id"]  # walked positions equal the ids here (ids == order)


def test_verify_and_split_accepts_a_matching_prefix_and_splits_the_rest():
    v1 = [{"id": 1, "split": split_for_artist("a")}]
    walk = [
        {"id": 1, "_artist_key": "a", "lines": ["x"]},
        {"id": 2, "_artist_key": "a", "lines": ["y"]},
        {"id": 3, "_artist_key": "b", "lines": ["z"]},
    ]
    new = verify_and_split(walk, v1)
    assert [r["id"] for r in new] == [2, 3]
    assert new[0]["split"] == split_for_artist("a")
    assert new[1]["split"] == split_for_artist("b")


def test_verify_and_split_rejects_a_mismatched_prefix():
    v1 = [{"id": 1, "split": "train"}, {"id": 2, "split": "train"}]
    walk = [{"id": 2, "_artist_key": "a"}, {"id": 1, "_artist_key": "b"}, {"id": 3, "_artist_key": "c"}]
    with pytest.raises(PilotMismatch):
        verify_and_split(walk, v1)


def test_verify_and_split_rejects_a_stored_split_that_disagrees():
    wrong = "val" if split_for_artist("a") != "val" else "train"
    v1 = [{"id": 1, "split": wrong}]
    walk = [{"id": 1, "_artist_key": "a"}, {"id": 2, "_artist_key": "a"}]
    with pytest.raises(V2Error):
        verify_and_split(walk, v1)


def test_check_artist_splits_rejects_an_artist_in_two_splits():
    records = [
        {"id": 1, "_artist_key": "a", "split": "train"},
        {"id": 2, "_artist_key": "a", "split": "test"},
    ]
    with pytest.raises(V2Error):
        check_artist_splits(records)


def test_check_artist_splits_passes_when_each_artist_has_one_split():
    records = [
        {"id": 1, "_artist_key": "a", "split": "train"},
        {"id": 2, "_artist_key": "a", "split": "train"},
        {"id": 3, "_artist_key": "b", "split": "val"},
    ]
    check_artist_splits(records)


def test_write_outputs_round_robin_shards_and_public_shape(tmp_path):
    records = [
        {"id": i, "lines": ["l"], "n_lines": 1, "split": "train", "_artist_key": f"x{i}", "_prep": {}}
        for i in range(10)
    ]
    write_outputs(tmp_path, records, shards=4)
    songs = [json.loads(ln) for ln in open(tmp_path / "songs.jsonl", encoding="utf-8")]
    assert [s["id"] for s in songs] == list(range(10))
    assert all("_artist_key" not in s and "_prep" not in s for s in songs)
    shard_ids = []
    for k in range(4):
        shard = [json.loads(ln)["id"] for ln in open(tmp_path / "shards" / f"k{k}.jsonl", encoding="utf-8")]
        shard_ids.append(shard)
    assert shard_ids[0] == [0, 4, 8]
    assert shard_ids[1] == [1, 5, 9]
    assert shard_ids[2] == [2, 6]
    assert shard_ids[3] == [3, 7]


def test_finalise_writes_nothing_on_prefix_mismatch(tmp_path):
    v1 = [{"id": 1, "split": "train"}, {"id": 2, "split": "train"}]
    walk = [{"id": 2, "_artist_key": "a"}, {"id": 1, "_artist_key": "b"}]
    with pytest.raises(PilotMismatch):
        finalise(walk, v1, tmp_path)
    assert not (tmp_path / "songs.jsonl").exists()
    assert not (tmp_path / "shards").exists()


def test_finalise_writes_only_the_new_songs(tmp_path):
    v1 = [{"id": 1, "split": split_for_artist("a")}]
    walk = [
        {"id": 1, "_artist_key": "a", "lines": ["x"], "n_lines": 1, "_prep": {}},
        {"id": 2, "_artist_key": "a", "lines": ["y"], "n_lines": 1, "_prep": {}},
    ]
    new = finalise(walk, v1, tmp_path)
    assert [r["id"] for r in new] == [2]
    songs = [json.loads(ln) for ln in open(tmp_path / "songs.jsonl", encoding="utf-8")]
    assert [s["id"] for s in songs] == [2]
