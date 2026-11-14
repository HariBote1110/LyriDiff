"""Tests for lyridiff.shards (model-spec section 6.1)."""

import json

import numpy as np
import pytest

from lyridiff.shards import Bundle, write_bundle


def make_songs(seed: int, n_songs: int, max_lines: int = 4, max_len: int = 6):
    rng = np.random.default_rng(seed)
    songs = []
    for _ in range(n_songs):
        n = int(rng.integers(1, max_lines + 1))
        src, tgt = [], []
        for _ in range(n):
            src.append(rng.integers(0, 65536, size=int(rng.integers(0, max_len + 1))).tolist())
            tgt.append(rng.integers(0, 65536, size=int(rng.integers(0, max_len + 1))).tolist())
        songs.append((src, tgt))
    return songs


def test_round_trip_every_line_of_every_song(tmp_path):
    songs = make_songs(seed=1, n_songs=30)
    write_bundle(tmp_path / "b", songs)
    bundle = Bundle(tmp_path / "b")

    assert bundle.n_songs == len(songs)
    assert bundle.n_lines == sum(len(s) for s, _ in songs)

    line = 0
    for j, (src, tgt) in enumerate(songs):
        first, end = bundle.song_slice(j)
        assert (first, end) == (line, line + len(src))
        for k in range(len(src)):
            assert bundle.src_line(line).tolist() == src[k]
            assert bundle.tgt_line(line).tolist() == tgt[k]
            line += 1
    assert line == bundle.n_lines


def test_files_dtypes_and_offsets(tmp_path):
    songs = make_songs(seed=2, n_songs=10)
    out = tmp_path / "b"
    write_bundle(out, songs)

    src_ids = np.load(out / "src_ids.npy")
    tgt_ids = np.load(out / "tgt_ids.npy")
    assert src_ids.dtype == np.uint16 and src_ids.ndim == 1
    assert tgt_ids.dtype == np.uint16 and tgt_ids.ndim == 1

    src_off = np.load(out / "src_line_offsets.npy")
    tgt_off = np.load(out / "tgt_line_offsets.npy")
    song_off = np.load(out / "song_line_offsets.npy")
    n_lines = sum(len(s) for s, _ in songs)
    for off in (src_off, tgt_off):
        assert off.dtype == np.int64
        assert off.shape == (n_lines + 1,)
        assert off[0] == 0
    assert src_off[-1] == src_ids.shape[0]
    assert tgt_off[-1] == tgt_ids.shape[0]
    assert song_off.dtype == np.int64
    assert song_off.shape == (len(songs) + 1,)
    assert song_off.tolist()[0] == 0 and song_off.tolist()[-1] == n_lines

    # concatenated tokens match the flattened input
    flat_src = [t for s, _ in songs for line in s for t in line]
    assert src_ids.tolist() == flat_src


def test_meta_counts_and_extra_keys(tmp_path):
    songs = make_songs(seed=3, n_songs=7)
    out = tmp_path / "b"
    returned = write_bundle(out, songs, meta={"tokenizer_sha256": "abc", "source": "test"})

    on_disk = json.loads((out / "meta.json").read_text())
    assert on_disk == returned
    n_lines = sum(len(s) for s, _ in songs)
    assert on_disk["n_songs"] == 7
    assert on_disk["n_lines"] == n_lines
    assert on_disk["n_src_tokens"] == sum(len(line) for s, _ in songs for line in s)
    assert on_disk["n_tgt_tokens"] == sum(len(line) for _, t in songs for line in t)
    assert on_disk["tokenizer_sha256"] == "abc"
    assert on_disk["source"] == "test"


def test_meta_without_extra_keys(tmp_path):
    write_bundle(tmp_path / "b", make_songs(seed=4, n_songs=2))
    on_disk = json.loads((tmp_path / "b" / "meta.json").read_text())
    assert {"n_songs", "n_lines", "n_src_tokens", "n_tgt_tokens"} <= set(on_disk)


def test_lengths_arrays(tmp_path):
    songs = make_songs(seed=5, n_songs=12)
    write_bundle(tmp_path / "b", songs)
    bundle = Bundle(tmp_path / "b")
    src_expected = [len(line) for s, _ in songs for line in s]
    tgt_expected = [len(line) for _, t in songs for line in t]
    assert bundle.src_lengths.dtype == np.int64
    assert bundle.tgt_lengths.dtype == np.int64
    assert bundle.src_lengths.tolist() == src_expected
    assert bundle.tgt_lengths.tolist() == tgt_expected


def test_accepts_generator(tmp_path):
    songs = make_songs(seed=6, n_songs=5)
    write_bundle(tmp_path / "b", (song for song in songs))
    bundle = Bundle(tmp_path / "b")
    assert bundle.n_songs == 5


def test_creates_out_dir_and_leaves_no_temp_files(tmp_path):
    out = tmp_path / "nested" / "b"
    write_bundle(out, make_songs(seed=7, n_songs=2))
    names = sorted(p.name for p in out.iterdir())
    assert "meta.json" in names and "src_ids.npy" in names
    assert not [n for n in names if n.endswith(".tmp") or n.startswith(".")]


def test_mismatched_line_counts_raise(tmp_path):
    bad = [([[1, 2]], [[3], [4]])]
    with pytest.raises(ValueError):
        write_bundle(tmp_path / "b", bad)


def test_empty_song_raises(tmp_path):
    with pytest.raises(ValueError):
        write_bundle(tmp_path / "b", [([], [])])


def test_id_above_uint16_raises(tmp_path):
    with pytest.raises(ValueError):
        write_bundle(tmp_path / "b", [([[65536]], [[1]])])


def test_negative_id_raises(tmp_path):
    with pytest.raises(ValueError):
        write_bundle(tmp_path / "b", [([[-1]], [[1]])])


def test_max_id_allowed(tmp_path):
    write_bundle(tmp_path / "b", [([[65535]], [[0]])])
    assert Bundle(tmp_path / "b").src_line(0).tolist() == [65535]
