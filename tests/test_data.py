"""Tests for lyridiff.data (model-spec section 6.2)."""

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, Dataset

from lyridiff.config import PAD_ID, CanvasConfig
from lyridiff.data import MixedDataset, PairPackDataset, SongWindowDataset, collate
from lyridiff.shards import Bundle, write_bundle

K, S = 3, 4
CANVAS = CanvasConfig(k_lines=K, slot_len=S)


def make_songs(seed: int, n_songs: int, max_lines: int = 5, max_len: int = 6):
    """Songs of random lines. The first token of every non-empty line is unique, so a
    line can be identified from the packed output (line g has first token 1000 + 2 g for
    src and 1001 + 2 g for tgt, where g counts lines across the whole bundle)."""
    rng = np.random.default_rng(seed)
    songs = []
    g = 0
    for _ in range(n_songs):
        n = int(rng.integers(1, max_lines + 1))
        src, tgt = [], []
        for _ in range(n):
            for side, base, out in ((0, 1000, src), (1, 1001, tgt)):
                length = int(rng.integers(0, max_len + 1))
                if length:
                    body = rng.integers(2, 900, size=length - 1).tolist()
                    out.append([base + 2 * g] + body)
                else:
                    out.append([])
            g += 1
        songs.append((src, tgt))
    return songs


def build(tmp_path, songs, name="bundle") -> Bundle:
    write_bundle(tmp_path / name, songs)
    return Bundle(tmp_path / name)


def ref_pack(lines, canvas=CANVAS):
    """Independent reference for the canvas layout."""
    out = np.full(canvas.length, PAD_ID, dtype=np.int64)
    for k, line in enumerate(lines):
        out[k * canvas.slot_len : k * canvas.slot_len + len(line)] = line
    return out


def ref_windows(songs, k=K, s=S):
    items, excluded = [], 0
    for src, tgt in songs:
        n = len(src)
        for start in range(n):
            end = min(start + k, n)
            win_src, win_tgt = src[start:end], tgt[start:end]
            if any(len(x) > s for x in win_src + win_tgt):
                excluded += 1
                continue
            items.append((win_src, win_tgt, end - start))
    return items, excluded


# ---------------------------------------------------------------- SongWindowDataset


def test_song_window_matches_reference(tmp_path):
    songs = make_songs(seed=10, n_songs=40)
    bundle = build(tmp_path, songs)
    ds = SongWindowDataset(bundle, CANVAS)
    items, excluded = ref_windows(songs)

    assert len(ds) == len(items)
    assert ds.n_excluded == excluded
    assert excluded > 0 and len(items) > 0  # the case exercises both paths

    for idx, (win_src, win_tgt, n) in enumerate(items):
        item = ds[idx]
        assert item["n_lines"] == n
        assert torch.equal(item["src"], torch.from_numpy(ref_pack(win_src)))
        assert torch.equal(item["tgt"], torch.from_numpy(ref_pack(win_tgt)))


def test_song_window_never_crosses_song_boundary(tmp_path):
    songs = [([[1000], [1002]], [[1001], [1003]]), ([[2000]], [[2001]])]
    bundle = build(tmp_path, songs)
    ds = SongWindowDataset(bundle, CANVAS)
    assert len(ds) == 3  # song 0: starts 0,1 ; song 1: start 0
    assert ds.n_excluded == 0
    assert ds[1]["n_lines"] == 1  # short window at the end of song 0
    assert ds[2]["n_lines"] == 1
    assert ds[2]["src"][0].item() == 2000


def test_song_window_excludes_overlong_src_or_tgt(tmp_path):
    long_src = [1, 2, 3, 4, 5]  # longer than S = 4
    songs = [
        ([[1000], long_src, [1004]], [[1001], [1005], [1007]]),  # src overlong at line 1
        ([[2000], [2002]], [[2001], [2003, 2, 3, 4, 5]]),  # tgt overlong at line 1
    ]
    bundle = build(tmp_path, songs)
    ds = SongWindowDataset(bundle, CANVAS)
    items, excluded = ref_windows(songs)
    # song 0: only its last line (start 2) survives; song 1: both windows contain the overlong tgt
    assert len(ds) == len(items) == 1
    assert ds.n_excluded == excluded == 4
    assert [it[2] for it in items] == [1]
    assert ds[0]["n_lines"] == 1
    assert ds[0]["src"][0].item() == 1004


def test_song_window_tensor_format(tmp_path):
    bundle = build(tmp_path, make_songs(seed=11, n_songs=5, max_len=4))
    ds = SongWindowDataset(bundle, CANVAS)
    assert len(ds) > 0
    item = ds[0]
    assert item["src"].dtype == torch.int64 and item["tgt"].dtype == torch.int64
    assert item["src"].shape == (K * S,) and item["tgt"].shape == (K * S,)
    assert isinstance(item["n_lines"], int)


CANVAS8 = CanvasConfig(k_lines=8, slot_len=4)


def lined_songs(sizes, overlong=()):
    """Songs with the given line counts. Line g (counted over the bundle) has first token 1000 + 2 g
    on the source side and 1001 + 2 g on the target side; lines g in `overlong` have 5 tokens (> S = 4)."""
    songs, g = [], 0
    for n in sizes:
        src, tgt = [], []
        for _ in range(n):
            length = 5 if g in overlong else 2
            src.append([1000 + 2 * g] + [7] * (length - 1))
            tgt.append([1001 + 2 * g] + [7] * (length - 1))
            g += 1
        songs.append((src, tgt))
    return songs


def ref_stride_windows(songs, k, s, stride):
    """Plain-Python reference for stride windows: (song index, start, end) in song-local lines,
    plus the number of excluded windows. Starts: {0} | {m * stride : m >= 1, m * stride + k <= n}
    | {n - k} when n > k (the tail window), deduplicated and sorted."""
    windows, excluded = [], 0
    for j, (src, tgt) in enumerate(songs):
        n = len(src)
        start_set = {0} | {m * stride for m in range(1, n + 1) if m * stride + k <= n}
        if n > k:
            start_set.add(n - k)
        for start in sorted(start_set):
            end = min(start + k, n)
            if any(len(x) > s for x in src[start:end] + tgt[start:end]):
                excluded += 1
                continue
            windows.append((j, start, end))
    return windows, excluded


def test_song_window_stride_gives_expected_windows(tmp_path):
    songs = lined_songs([3, 10, 25])
    bundle = build(tmp_path, songs)
    ds = SongWindowDataset(bundle, CANVAS8, stride=4)
    # global line ranges: song 0 = [0, 3), song 1 = [3, 13), song 2 = [13, 38)
    # song 0 (3 lines, not longer than K): starts {0} -> [0, 3).
    # song 1 (10 lines): starts {0} and the tail 10 - 8 = 2 -> song-local [0, 8), [2, 10).
    # song 2 (25 lines): starts {0, 4, 8, 12, 16} and the tail 25 - 8 = 17 -> six full windows.
    expected = [
        (0, 3),
        (3, 11), (5, 13),
        (13, 21), (17, 25), (21, 29), (25, 33), (29, 37), (30, 38),
    ]
    assert len(ds) == len(expected) == 9
    assert ds.n_excluded == 0
    assert [(int(s), int(e)) for s, e in zip(ds._starts, ds._ends)] == expected


def test_song_window_stride_tail_start_not_a_multiple(tmp_path):
    # n = 10, K = 8, s = 4: the stride starts are {0}; the tail start 10 - 8 = 2 is added.
    bundle = build(tmp_path, lined_songs([10]))
    ds = SongWindowDataset(bundle, CANVAS8, stride=4)
    assert [(int(s), int(e)) for s, e in zip(ds._starts, ds._ends)] == [(0, 8), (2, 10)]
    assert ds.n_excluded == 0


def test_song_window_stride_tail_start_already_a_multiple(tmp_path):
    # n = 12, K = 8, s = 4: the stride starts are {0, 4}; the tail start 12 - 8 = 4 is a duplicate.
    bundle = build(tmp_path, lined_songs([12]))
    ds = SongWindowDataset(bundle, CANVAS8, stride=4)
    assert [(int(s), int(e)) for s, e in zip(ds._starts, ds._ends)] == [(0, 8), (4, 12)]
    assert ds.n_excluded == 0


def test_song_window_stride_matches_reference(tmp_path):
    songs = lined_songs([3, 10, 25, 40, 9])
    bundle = build(tmp_path, songs)
    ds = SongWindowDataset(bundle, CANVAS8, stride=4)
    windows, excluded = ref_stride_windows(songs, k=8, s=4, stride=4)
    assert len(ds) == len(windows) and ds.n_excluded == excluded
    for idx, (j, start, end) in enumerate(windows):
        item = ds[idx]
        assert item["n_lines"] == end - start
        assert torch.equal(item["src"], torch.from_numpy(ref_pack(songs[j][0][start:end], CANVAS8)))
        assert torch.equal(item["tgt"], torch.from_numpy(ref_pack(songs[j][1][start:end], CANVAS8)))


def test_song_window_stride_excludes_exactly_windows_with_overlong_line(tmp_path):
    songs = lined_songs([25], overlong={17})  # global line 17 is song-local line 17
    bundle = build(tmp_path, songs)
    ds = SongWindowDataset(bundle, CANVAS8, stride=4)
    # starts are 0, 4, 8, 12, 16 and the tail 17; starts 12 ([12, 20)), 16 ([16, 24)) and 17 ([17, 25))
    # contain line 17
    assert ds.n_excluded == 3
    assert len(ds) == 3
    assert [(int(s), int(e)) for s, e in zip(ds._starts, ds._ends)] == [(0, 8), (4, 12), (8, 16)]


def test_song_window_stride_none_matches_old_enumeration(tmp_path):
    songs = make_songs(seed=12, n_songs=30)
    bundle = build(tmp_path, songs)
    ds = SongWindowDataset(bundle, CANVAS, stride=None)
    items, excluded = ref_windows(songs)
    assert len(ds) == len(items) and ds.n_excluded == excluded


def test_song_window_stride_below_one_raises(tmp_path):
    bundle = build(tmp_path, lined_songs([3]))
    with pytest.raises(ValueError):
        SongWindowDataset(bundle, CANVAS8, stride=0)
    with pytest.raises(ValueError):
        SongWindowDataset(bundle, CANVAS8, stride=-2)


# ---------------------------------------------------------------- PairPackDataset


def test_pair_pack_uses_eligible_pairs_once_per_epoch(tmp_path):
    songs = make_songs(seed=20, n_songs=30)
    bundle = build(tmp_path, songs)
    flat_src = [s for song, _ in songs for s in song]
    flat_tgt = [t for _, song in songs for t in song]
    eligible = {
        g
        for g in range(len(flat_src))
        if 1 <= len(flat_src[g]) <= S and 1 <= len(flat_tgt[g]) <= S
    }
    ds = PairPackDataset(bundle, CANVAS, seed=5)
    assert ds.n_eligible == len(eligible)
    assert len(ds) == len(eligible) // K

    for epoch in (0, 1):
        ds.set_epoch(epoch)
        seen = []
        for idx in range(len(ds)):
            item = ds[idx]
            assert item["n_lines"] == K
            assert item["src"].dtype == torch.int64 and item["src"].shape == (K * S,)
            for k in range(K):
                src_slot = item["src"][k * S : (k + 1) * S].tolist()
                g = (src_slot[0] - 1000) // 2
                seen.append(g)
                # slot k holds the same pair on both sides
                assert torch.equal(
                    item["src"][k * S : (k + 1) * S], torch.from_numpy(ref_pack([flat_src[g]]))[:S]
                )
                assert torch.equal(
                    item["tgt"][k * S : (k + 1) * S], torch.from_numpy(ref_pack([flat_tgt[g]]))[:S]
                )
        assert set(seen) <= eligible
        assert len(seen) == len(set(seen))  # at most once per epoch
        assert len(seen) == len(ds) * K


def test_pair_pack_epoch_grouping_is_deterministic(tmp_path):
    bundle = build(tmp_path, make_songs(seed=21, n_songs=40))

    def epoch_items(seed, epoch):
        ds = PairPackDataset(bundle, CANVAS, seed=seed)
        ds.set_epoch(epoch)
        return [ds[i]["src"].clone() for i in range(len(ds))]

    a = epoch_items(seed=7, epoch=3)
    b = epoch_items(seed=7, epoch=3)
    c = epoch_items(seed=7, epoch=4)
    d = epoch_items(seed=8, epoch=3)
    assert len(a) == len(b) and all(torch.equal(x, y) for x, y in zip(a, b))
    assert not all(torch.equal(x, y) for x, y in zip(a, c))
    assert not all(torch.equal(x, y) for x, y in zip(a, d))


def test_pair_pack_default_epoch_zero_matches_explicit(tmp_path):
    bundle = build(tmp_path, make_songs(seed=22, n_songs=20))
    default = PairPackDataset(bundle, CANVAS, seed=1)
    explicit = PairPackDataset(bundle, CANVAS, seed=1)
    explicit.set_epoch(0)
    for i in range(len(default)):
        assert torch.equal(default[i]["src"], explicit[i]["src"])


# ---------------------------------------------------------------- MixedDataset


class Tagged(Dataset):
    def __init__(self, tag, n):
        self.tag, self.n = tag, n
        self.epochs = []

    def __len__(self):
        return self.n

    def __getitem__(self, idx):
        return {"tag": self.tag, "idx": idx}

    def set_epoch(self, epoch):
        self.epochs.append(epoch)


def test_mixed_ratio_zero_gives_primary_only():
    primary, secondary = Tagged("P", 50), Tagged("S", 5)
    ds = MixedDataset(primary, secondary, ratio=0.0, seed=0)
    assert len(ds) == 50
    assert all(ds[i]["tag"] == "P" and ds[i]["idx"] == i for i in range(50))


def test_mixed_ratio_half_share_and_reproducible():
    primary, secondary = Tagged("P", 20000), Tagged("S", 37)
    ds = MixedDataset(primary, secondary, ratio=0.5, seed=3)
    tags = [ds[i]["tag"] for i in range(len(ds))]
    share = tags.count("S") / len(tags)
    assert abs(share - 0.5) < 0.02

    again = MixedDataset(Tagged("P", 20000), Tagged("S", 37), ratio=0.5, seed=3)
    assert [again[i]["tag"] for i in range(len(again))] == tags


def test_mixed_secondary_index_in_range_and_epoch_forwarded():
    primary, secondary = Tagged("P", 3000), Tagged("S", 4)
    ds = MixedDataset(primary, secondary, ratio=0.9, seed=1)
    ds.set_epoch(2)
    assert primary.epochs == [2] and secondary.epochs == [2]
    for i in range(len(ds)):
        item = ds[i]
        if item["tag"] == "S":
            assert 0 <= item["idx"] < 4
        else:
            assert item["idx"] == i


def test_mixed_epoch_changes_choices():
    ds = MixedDataset(Tagged("P", 500), Tagged("S", 10), ratio=0.5, seed=0)
    ds.set_epoch(0)
    e0 = [ds[i]["tag"] for i in range(500)]
    ds.set_epoch(1)
    e1 = [ds[i]["tag"] for i in range(500)]
    assert e0 != e1


def test_mixed_rejects_bad_ratio():
    for bad in (1.0, -0.1, 1.5):
        try:
            MixedDataset(Tagged("P", 1), Tagged("S", 1), ratio=bad)
        except ValueError:
            continue
        raise AssertionError(f"ratio {bad} was accepted")


# ---------------------------------------------------------------- collate / DataLoader


def test_collate_shapes_and_dtypes():
    batch = [
        {"src": torch.arange(K * S), "tgt": torch.arange(K * S) + 1, "n_lines": 2},
        {"src": torch.zeros(K * S, dtype=torch.int64), "tgt": torch.ones(K * S, dtype=torch.int64), "n_lines": K},
    ]
    out = collate(batch)
    assert out["src"].shape == (2, K * S) and out["src"].dtype == torch.int64
    assert out["tgt"].shape == (2, K * S) and out["tgt"].dtype == torch.int64
    assert out["n_lines"].shape == (2,) and out["n_lines"].dtype == torch.int64
    assert out["n_lines"].tolist() == [2, K]
    assert torch.equal(out["tgt"][0], torch.arange(K * S) + 1)


def test_dataloader_yields_one_batch(tmp_path):
    bundle = build(tmp_path, make_songs(seed=30, n_songs=20))
    ds = SongWindowDataset(bundle, CANVAS)
    loader = DataLoader(ds, batch_size=4, num_workers=0, collate_fn=collate)
    batch = next(iter(loader))
    assert batch["src"].shape == (4, K * S)
    assert batch["tgt"].shape == (4, K * S)
    assert batch["n_lines"].shape == (4,)
