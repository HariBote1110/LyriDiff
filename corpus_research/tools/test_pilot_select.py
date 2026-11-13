"""Tests for pilot_select (in-memory SQLite with the real column names; synthetic text only)."""

import hashlib
import json
import sqlite3

import pytest

from pilot_select import (
    eligible_ids,
    held_out_from_parts,
    load_held_out,
    ordered_ids,
    run_langcheck,
    run_selection,
    walk_key,
)

COLS = (
    "track_id INTEGER PRIMARY KEY, lyrics_id, name, artist, artist_key, title_key, "
    "duration, has_synced, n_lines, n_unique_lines, ascii_ratio, en_stop_ratio, "
    "text_sha1, lines_json"
)


def make_db(rows):
    conn = sqlite3.connect(":memory:")
    conn.execute(f"CREATE TABLE songs ({COLS})")
    conn.execute("CREATE INDEX ix_artist ON songs(artist_key)")
    for r in rows:
        lines = r["lines"]
        conn.execute(
            "INSERT INTO songs (track_id, lyrics_id, name, artist, artist_key, title_key, "
            "duration, has_synced, n_lines, n_unique_lines, ascii_ratio, en_stop_ratio, "
            "text_sha1, lines_json) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                r["id"], None, "n", "a", r["artist_key"], r.get("title_key", f"t{r['id']}"),
                1, r.get("has_synced", 0), len(lines), len(set(lines)), 1.0, 0.3,
                r.get("sha1", f"sha{r['id']}"), json.dumps(lines),
            ),
        )
    return conn


def lines_for(tag, n=10):
    return [f"synthetic {tag} line {i}" for i in range(n)]


def english_row(i, artist_key=None, **kw):
    return {"id": i, "artist_key": artist_key or f"artist{i}", "lines": lines_for("english", kw.pop("n", 10)), **kw}


def fake_detect(text):
    return ("en", 0.9) if "english" in text else ("fr", 0.3)


def test_walk_key_uses_seed_prefix():
    expected = int(hashlib.sha1(b"lyridiff-pilot-1:7").hexdigest()[:16], 16)
    assert walk_key("lyridiff-pilot-1", 7) == expected
    assert walk_key("lyridiff-langcheck-1", 7) != expected


def test_ordered_ids_deterministic_and_seed_dependent():
    ids = list(range(1, 200))
    a = ordered_ids(ids, "lyridiff-pilot-1")
    assert a == ordered_ids(ids, "lyridiff-pilot-1")
    assert a != ordered_ids(ids, "lyridiff-langcheck-1")
    assert sorted(a) == ids
    keys = [walk_key("lyridiff-pilot-1", i) for i in a]
    assert keys == sorted(keys)


def test_eligible_ids_respects_line_bounds():
    rows = [english_row(1, n=7), english_row(2, n=8), english_row(3, n=120), english_row(4, n=121)]
    conn = make_db(rows)
    assert sorted(eligible_ids(conn)) == [2, 3]


def test_artist_cap_limits_accepted_songs_per_artist():
    rows = [english_row(i, artist_key="same") for i in range(1, 5)]
    conn = make_db(rows)
    accepted, stats = run_selection(conn, [1, 2, 3, 4], held_out_from_parts(set(), []), fake_detect, target=10, cap=2)
    assert [s["id"] for s in accepted] == [1, 2]
    assert stats["skipped"]["artist_cap"] == 2


def test_heldout_sha1_rule_skips_matching_song():
    rows = [english_row(1, sha1="HELD"), english_row(2)]
    conn = make_db(rows)
    held = held_out_from_parts({"HELD"}, [])
    accepted, stats = run_selection(conn, [1, 2], held, fake_detect, target=10)
    assert [s["id"] for s in accepted] == [2]
    assert stats["heldout"]["sha1"] == 1


def test_heldout_title_rule_matches_whole_stem_and_parts():
    rows = [
        english_row(1, title_key="some artist - some title"),
        english_row(2, title_key="some title"),
        english_row(3, title_key="another song"),
    ]
    conn = make_db(rows)
    held = held_out_from_parts(set(), ["Some Artist - Some Title"])
    accepted, stats = run_selection(conn, [1, 2, 3], held, fake_detect, target=10)
    assert [s["id"] for s in accepted] == [3]
    assert stats["heldout"]["title"] == 2
    assert stats["heldout"]["any"] == 2


def test_skip_reasons_are_counted():
    rows = [
        english_row(1, n=5),
        {"id": 2, "artist_key": "x2", "lines": ["a" * 101] + lines_for("english", 9)},
        {"id": 3, "artist_key": "x3", "lines": lines_for("french", 10)},
        english_row(4),
    ]
    conn = make_db(rows)
    accepted, stats = run_selection(conn, [1, 2, 3, 4], held_out_from_parts(set(), []), fake_detect, target=10)
    assert [s["id"] for s in accepted] == [4]
    assert stats["skipped"]["too_few_lines"] == 1
    assert stats["skipped"]["long_line"] == 1
    assert stats["skipped"]["non_english"] == 1
    assert stats["non_english_codes"] == {"fr": 1}
    assert stats["walked"] == 4


def test_selection_stops_at_target():
    rows = [english_row(i) for i in range(1, 6)]
    conn = make_db(rows)
    accepted, stats = run_selection(conn, [1, 2, 3, 4, 5], held_out_from_parts(set(), []), fake_detect, target=3)
    assert len(accepted) == 3
    assert stats["walked"] == 3


def test_accepted_record_shape_and_pre_processed_lines():
    lines = ["[Chorus]", "la la (x4)"] + lines_for("english", 8)
    rows = [{"id": 9, "artist_key": "z", "lines": lines, "has_synced": 1}]
    conn = make_db(rows)
    accepted, _ = run_selection(conn, [9], held_out_from_parts(set(), []), fake_detect, target=5)
    rec = accepted[0]
    assert rec["lines"][0] == "la la"
    assert "[Chorus]" not in rec["lines"]
    assert rec["n_lines"] == len(rec["lines"]) == 9
    assert rec["has_synced"] == 1
    assert rec["explicit_lines"] == 0
    assert rec["lang_conf_en"] == pytest.approx(0.9)


def test_langcheck_counts_english_and_other_codes():
    rows = [english_row(1), english_row(2), english_row(3), {"id": 4, "artist_key": "f", "lines": lines_for("french", 10)}]
    conn = make_db(rows)
    stats = run_langcheck(conn, [1, 2, 3, 4], fake_detect, n=10)
    assert stats["sampled"] == 4
    assert stats["english"] == 3
    assert stats["share"] == pytest.approx(0.75)
    assert stats["other_codes"] == {"fr": 1}
    assert stats["conf_p1"] == pytest.approx(0.3)


def test_load_held_out_reads_non_translation_files(tmp_path):
    (tmp_path / "Artist One - Title Two.lrc").write_text("[00:01.00]synthetic one\nsynthetic two\n", encoding="utf-8")
    (tmp_path / "Ignored.ja.lrc").write_text("synthetic japanese\n", encoding="utf-8")
    held = load_held_out(str(tmp_path))
    assert held.n_files == 2
    assert len(held.sha1s) == 1
    assert "title two" in held.title_keys
    assert "artist one" in held.title_keys
    assert "ignored.ja" not in held.title_keys
    assert "artist one - title two" in held.title_keys
