"""Tests for lyrics_text (synthetic text only; no real lyrics are used here)."""

import sqlite3

import pytest

from lyrics_text import (
    apply_dedupe,
    ascii_ratio,
    key_normalise,
    choose_source_text,
    classify,
    en_stop_ratio,
    song_lines,
    text_sha1,
)


# ---------- source choice ----------

def test_plain_used_when_non_empty():
    lines = song_lines("line alpha\nline beta", "[00:01.00]synced only")
    assert lines == ["line alpha", "line beta"]


def test_synced_used_when_plain_is_blank():
    lines = song_lines("  \n \n", "[00:01.00]synced one\n[00:03.50]synced two")
    assert lines == ["synced one", "synced two"]


def test_synced_used_when_plain_is_none():
    assert song_lines(None, "[00:01.00]only synced") == ["only synced"]


def test_choose_source_text_returns_plain_verbatim():
    assert choose_source_text("abc\n def ", "[00:01.00]x") == "abc\n def "


def test_both_blank_gives_no_lines():
    assert song_lines("", "") == []
    assert song_lines(None, None) == []


# ---------- timestamp and word-tag stripping ----------

@pytest.mark.parametrize(
    "tag",
    ["[00:12.34]", "[01:02.345]", "[1:05]", "[12:03.9]", "[00:07:55]"],
)
def test_timestamp_forms_are_stripped(tag):
    assert song_lines(None, f"{tag}Synthetic line") == ["Synthetic line"]


def test_word_level_tags_are_stripped():
    synced = "[00:12.34]<00:12.34>He <00:12.80>llo <00:13.100>there"
    assert song_lines(None, synced) == ["He llo there"]


def test_word_tag_with_minutes_and_millis():
    assert song_lines(None, "[00:01.00]<1:05.123>abc<1:06>def") == ["abcdef"]


# ---------- metadata lines and duplicates ----------

def test_metadata_lines_are_dropped():
    synced = "[ar:Synthetic Artist]\n[ti:Synthetic Title]\n[00:01.00]Line one"
    assert song_lines(None, synced) == ["Line one"]


def test_bracketed_section_label_is_kept():
    # [Chorus] has no colon, so it is not LRC metadata.
    assert song_lines("[Chorus]\nla la", None) == ["[Chorus]", "la la"]


def test_duplicates_and_order_are_kept():
    assert song_lines("Same\nSame\nOther\nSame", None) == [
        "Same",
        "Same",
        "Other",
        "Same",
    ]


def test_empty_lines_are_dropped_and_lines_stripped():
    assert song_lines("  a  \n\n\t\n b", None) == ["a", "b"]


# ---------- ascii_ratio and en_stop_ratio ----------

ENGLISH = ["I know you want me", "and it is what we do"]
SPANISH_LIKE = ["El corazón late fuerte cuando te veo pasar"]
JAPANESE_LIKE = ["夜空の星がきれいだね君と見上げた"]


def test_ascii_ratio_english_is_one():
    assert ascii_ratio(ENGLISH) == 1.0


def test_ascii_ratio_spanish_like_is_high_but_below_one():
    value = ascii_ratio(SPANISH_LIKE)
    assert 0.9 < value < 1.0


def test_ascii_ratio_japanese_like_is_zero():
    assert ascii_ratio(JAPANESE_LIKE) == 0.0


def test_ascii_ratio_empty_is_zero():
    assert ascii_ratio([]) == 0.0


def test_en_stop_ratio_english_is_high():
    # tokens: i know you want me and it is what we do (11), stop words: 9
    assert en_stop_ratio(ENGLISH) == pytest.approx(9 / 11)


def test_en_stop_ratio_spanish_like_is_zero():
    assert en_stop_ratio(SPANISH_LIKE) == 0.0


def test_en_stop_ratio_japanese_like_is_zero():
    assert en_stop_ratio(JAPANESE_LIKE) == 0.0


def test_en_stop_ratio_counts_contractions():
    # "don't" and "i'm" are both in the fixed set
    assert en_stop_ratio(["don't i'm"]) == 1.0


def test_en_stop_ratio_no_tokens_is_zero():
    assert en_stop_ratio(["123 456 !!!"]) == 0.0


def test_en_stop_ratio_is_case_insensitive():
    assert en_stop_ratio(["THE And YOU"]) == 1.0


# ---------- candidate / strict thresholds at their boundaries ----------

def test_candidate_boundaries_inclusive():
    # ascii >= 0.90, stop >= 0.15, 4 <= n <= 400
    assert classify(0.90, 0.15, 4) == (True, False)
    assert classify(0.90, 0.15, 400) == (True, False)


def test_candidate_just_outside_boundaries():
    assert classify(0.8999, 0.15, 10)[0] is False
    assert classify(0.95, 0.1499, 10)[0] is False
    assert classify(0.95, 0.15, 3)[0] is False
    assert classify(0.95, 0.15, 401)[0] is False


def test_strict_boundaries():
    # ascii > 0.97 (exclusive), stop >= 0.25, 8 <= n <= 200
    assert classify(0.9701, 0.25, 8) == (True, True)
    assert classify(0.9701, 0.25, 200) == (True, True)


def test_strict_just_outside_boundaries():
    assert classify(0.97, 0.30, 50) == (True, False)  # ascii must be > 0.97
    assert classify(0.99, 0.2499, 50) == (True, False)
    assert classify(0.99, 0.30, 7) == (True, False)
    assert classify(0.99, 0.30, 201) == (True, False)
    assert classify(0.99, 0.30, 401) == (False, False)


# ---------- text_sha1 ----------

def test_text_sha1_ignores_case_punctuation_whitespace():
    a = text_sha1(["Hello, World!", "  Foo  bar"])
    b = text_sha1(["hello world", "foobar"])
    assert a == b


def test_text_sha1_differs_for_different_words():
    assert text_sha1(["alpha beta"]) != text_sha1(["alpha gamma"])


# ---------- dedupe rule ----------

def _make_songs(rows):
    conn = sqlite3.connect(":memory:")
    conn.execute(
        "CREATE TABLE songs (track_id INTEGER PRIMARY KEY, artist_key TEXT, "
        "title_key TEXT, has_synced INTEGER, n_lines INTEGER, text_sha1 TEXT, "
        "strict INTEGER)"
    )
    conn.executemany("INSERT INTO songs VALUES (?,?,?,?,?,?,?)", rows)
    return conn


def _keep_map(conn):
    return dict(conn.execute("SELECT track_id, keep FROM songs").fetchall())


def test_dedupe_prefers_synced_then_longer_then_smaller_id():
    conn = _make_songs([
        (1, "a", "t", 0, 50, "s1", 1),  # unsynced, long: loses to synced rows
        (2, "a", "t", 1, 10, "s2", 1),  # synced, shorter
        (3, "a", "t", 1, 20, "s3", 1),  # synced, longer: wins the group
    ])
    apply_dedupe(conn)
    assert _keep_map(conn) == {1: 0, 2: 0, 3: 1}


def test_dedupe_tie_break_uses_smaller_track_id():
    conn = _make_songs([
        (5, "a", "t", 1, 20, "s5", 1),
        (4, "a", "t", 1, 20, "s4", 1),
    ])
    apply_dedupe(conn)
    assert _keep_map(conn) == {4: 1, 5: 0}


def test_dedupe_text_step_runs_on_title_winners_only():
    conn = _make_songs([
        (7, "c", "u", 1, 30, "Y", 1),  # title winner of group (c,u), sha Y
        (8, "c", "u", 1, 5, "Z", 1),   # loses title step, must stay 0
        (1, "d", "v", 1, 12, "Y", 1),  # title winner of (d,v), same sha Y
    ])
    apply_dedupe(conn)
    # 1 and 7 both survive step 1 with sha Y; smallest id (1) is kept.
    assert _keep_map(conn) == {1: 1, 7: 0, 8: 0}


def test_dedupe_non_strict_rows_are_never_kept():
    conn = _make_songs([
        (1, "a", "t", 1, 20, "s1", 0),
        (2, "a", "t", 1, 20, "s2", 1),
    ])
    apply_dedupe(conn)
    assert _keep_map(conn) == {1: 0, 2: 1}


def test_dedupe_is_idempotent():
    conn = _make_songs([
        (1, "a", "t", 1, 20, "s1", 1),
        (2, "b", "u", 1, 20, "s1", 1),
    ])
    apply_dedupe(conn)
    first = _keep_map(conn)
    apply_dedupe(conn)
    assert _keep_map(conn) == first == {1: 1, 2: 0}


# ---------- key normalisation ----------

def test_key_normalise_lowercases_and_collapses_whitespace():
    assert key_normalise("  Synthetic   Name\tHere ") == "synthetic name here"


def test_key_normalise_none_is_empty():
    assert key_normalise(None) == ""


def test_dedupe_batched_matches_single_batch():
    rows = [
        (1, "a", "t", 0, 50, "s1", 1),
        (2, "a", "t", 1, 10, "s2", 1),
        (3, "a", "t", 1, 20, "s3", 1),
        (4, "b", "u", 1, 9, "s3", 1),
        (5, "c", "v", 1, 9, "s5", 0),
        (6, "d", "w", 1, 12, "s6", 1),
        (7, "e", "x", 1, 12, "s6", 1),
    ]
    single = _make_songs(rows)
    apply_dedupe(single)
    batched = _make_songs(rows)
    apply_dedupe(batched, batch_size=1)
    assert _keep_map(batched) == _keep_map(single)
    assert _keep_map(batched) == {1: 0, 2: 0, 3: 1, 4: 0, 5: 0, 6: 1, 7: 0}


def test_dedupe_sets_zero_not_null_when_keep_column_exists_with_nulls():
    # The first extract run added keep without a DEFAULT, so rows hold NULL.
    conn = _make_songs([
        (1, "a", "t", 1, 20, "s1", 1),
        (2, "b", "u", 1, 20, "s2", 1),
        (3, "a", "t", 0, 5, "s3", 1),  # loses the title step
    ])
    conn.execute("ALTER TABLE songs ADD COLUMN keep INTEGER")
    apply_dedupe(conn)
    assert _keep_map(conn) == {1: 1, 2: 1, 3: 0}
    assert conn.execute("SELECT count(*) FROM songs WHERE keep IS NULL").fetchone()[0] == 0
