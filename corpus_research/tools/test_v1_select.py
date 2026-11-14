"""Tests for v1_select (pure functions only; synthetic values, no database, no lyric text)."""

import hashlib

import pytest

from v1_select import (
    PilotMismatch,
    assign_shards,
    check_pilot_prefix,
    split_for_artist,
    split_counts,
    todo_records,
)


def expected_bucket(artist_key):
    digest = hashlib.sha1(("lyridiff-split-1:" + artist_key).encode("utf-8")).hexdigest()
    return int(digest, 16) % 100


def find_key_with_bucket(bucket):
    for i in range(10000):
        key = f"synthetic-artist-{i}"
        if expected_bucket(key) == bucket:
            return key
    raise AssertionError("no key found for bucket")


def test_split_is_deterministic():
    assert split_for_artist("synthetic artist") == split_for_artist("synthetic artist")


def test_split_bucket_zero_is_test():
    key = find_key_with_bucket(0)
    assert split_for_artist(key) == "test"


def test_split_bucket_one_is_val():
    key = find_key_with_bucket(1)
    assert split_for_artist(key) == "val"


def test_split_other_buckets_are_train():
    for bucket in (2, 50, 99):
        key = find_key_with_bucket(bucket)
        assert split_for_artist(key) == "train"


def test_split_uses_seed_prefix():
    # Find a key whose unseeded bucket differs from its seeded bucket, so the prefix matters.
    for i in range(10000):
        key = f"synthetic-artist-{i}"
        plain = int(hashlib.sha1(key.encode("utf-8")).hexdigest(), 16) % 100
        if plain != expected_bucket(key):
            break
    else:
        raise AssertionError("no distinguishing key found")
    bucket = expected_bucket(key)
    label = {0: "test", 1: "val"}.get(bucket, "train")
    assert split_for_artist(key) == label


def test_assign_shards_round_robin_by_walk_position():
    records = [{"id": i} for i in range(10)]
    shards = assign_shards(records, 4)
    assert len(shards) == 4
    assert [r["id"] for r in shards[0]] == [0, 4, 8]
    assert [r["id"] for r in shards[1]] == [1, 5, 9]
    assert [r["id"] for r in shards[2]] == [2, 6]
    assert [r["id"] for r in shards[3]] == [3, 7]


def test_assign_shards_keeps_every_record_once():
    records = [{"id": i} for i in range(101)]
    shards = assign_shards(records, 4)
    assert sorted(r["id"] for s in shards for r in s) == list(range(101))


def test_todo_excludes_pilot_ids_and_keeps_walk_order():
    accepted = [{"id": i} for i in [5, 3, 9, 1, 7]]
    todo = todo_records(accepted, pilot_ids=[5, 1])
    assert [r["id"] for r in todo] == [3, 9, 7]


def test_pilot_prefix_passes_when_first_ids_match_in_order():
    accepted_ids = [10, 20, 30, 40]
    check_pilot_prefix(accepted_ids, [10, 20, 30])


def test_pilot_prefix_fails_when_order_differs():
    with pytest.raises(PilotMismatch):
        check_pilot_prefix([10, 30, 20, 40], [10, 20, 30])


def test_pilot_prefix_fails_when_an_id_differs():
    with pytest.raises(PilotMismatch):
        check_pilot_prefix([10, 21, 30, 40], [10, 20, 30])


def test_pilot_prefix_fails_when_too_few_accepted():
    with pytest.raises(PilotMismatch):
        check_pilot_prefix([10, 20], [10, 20, 30])


def test_split_counts_songs_and_lines_per_split():
    records = [
        {"split": "train", "n_lines": 10},
        {"split": "train", "n_lines": 20},
        {"split": "val", "n_lines": 5},
        {"split": "test", "n_lines": 7},
    ]
    counts = split_counts(records)
    assert counts == {
        "train": {"songs": 2, "lines": 30},
        "val": {"songs": 1, "lines": 5},
        "test": {"songs": 1, "lines": 7},
    }
