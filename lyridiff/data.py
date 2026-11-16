"""PyTorch datasets over the bundle format (see markdown/model-spec.md, section 6.2).

Every item is {"src": int64 (K*S,), "tgt": int64 (K*S,), "n_lines": int}. Masking is done by the
training loop, not here.
"""

import numpy as np
import torch
from torch.utils.data import Dataset

from lyridiff.canvas import pack_lines
from lyridiff.config import CanvasConfig
from lyridiff.shards import Bundle


def _item(src_lines, tgt_lines, canvas: CanvasConfig) -> dict:
    return {
        "src": torch.from_numpy(pack_lines(src_lines, canvas)),
        "tgt": torch.from_numpy(pack_lines(tgt_lines, canvas)),
        "n_lines": len(src_lines),
    }


class SongWindowDataset(Dataset):
    """Every (song, start line) window lines[start : min(start + K, song end)].

    Windows containing a line longer than S on either side are excluded (counted in n_excluded).

    stride=None enumerates every start line. stride=s (s >= 1) uses, per song of m lines, the starts
    {0} | {j * s : j >= 1, j * s + K <= m} | {m - K if m > K}, deduplicated and sorted, so that the
    song is covered by windows s lines apart and its last lines are in a window too.
    """

    def __init__(self, bundle: Bundle, canvas: CanvasConfig, stride: int | None = None):
        if stride is not None and stride < 1:
            raise ValueError(f"stride must be None or >= 1, got {stride}")
        self.bundle = bundle
        self.canvas = canvas
        self.stride = stride
        n = bundle.n_lines
        song_ends = np.fromiter(
            (bundle.song_slice(j)[1] for j in range(bundle.n_songs)),
            dtype=np.int64,
            count=bundle.n_songs,
        )
        song_counts = np.diff(np.concatenate([[0], song_ends]))
        line_end = np.repeat(song_ends, song_counts)

        overlong = (bundle.src_lengths > canvas.slot_len) | (bundle.tgt_lengths > canvas.slot_len)
        cum = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(overlong, out=cum[1:])

        if stride is None:
            starts = np.arange(n, dtype=np.int64)
        else:
            K = canvas.k_lines
            parts = []
            for j in range(bundle.n_songs):
                a, b = bundle.song_slice(j)
                m = b - a
                if m == 0:
                    continue
                n_full = max(0, (m - K) // stride)  # multiples j * stride with j >= 1 and j * stride + K <= m
                offsets = np.arange(0, n_full + 1, dtype=np.int64) * stride
                if m > K:  # tail window, so the last lines of the song are covered too
                    offsets = np.unique(np.append(offsets, m - K))
                parts.append(a + offsets)
            starts = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
        ends = np.minimum(starts + canvas.k_lines, line_end[starts])
        bad = (cum[ends] - cum[starts]) > 0

        self._starts = starts[~bad]
        self._ends = ends[~bad]
        self.n_excluded = int(bad.sum())

    def __len__(self) -> int:
        return int(self._starts.size)

    def __getitem__(self, idx) -> dict:
        i, e = int(self._starts[idx]), int(self._ends[idx])
        src = [self.bundle.src_line(k) for k in range(i, e)]
        tgt = [self.bundle.tgt_line(k) for k in range(i, e)]
        return _item(src, tgt, self.canvas)


class PairPackDataset(Dataset):
    """Packs K independent eligible sentence pairs (one per slot) into each example."""

    def __init__(self, bundle: Bundle, canvas: CanvasConfig, seed: int = 0):
        self.bundle = bundle
        self.canvas = canvas
        self.seed = seed
        s_len, t_len, S = bundle.src_lengths, bundle.tgt_lengths, canvas.slot_len
        eligible = (s_len >= 1) & (s_len <= S) & (t_len >= 1) & (t_len <= S)
        self._eligible = np.nonzero(eligible)[0]
        self.n_eligible = int(self._eligible.size)
        self.set_epoch(0)

    def set_epoch(self, epoch: int) -> None:
        rng = np.random.default_rng([self.seed, epoch])
        self._order = self._eligible[rng.permutation(self.n_eligible)]
        self._epoch = epoch

    def __len__(self) -> int:
        return self.n_eligible // self.canvas.k_lines

    def __getitem__(self, idx) -> dict:
        K = self.canvas.k_lines
        group = self._order[idx * K : (idx + 1) * K]
        src = [self.bundle.src_line(int(g)) for g in group]
        tgt = [self.bundle.tgt_line(int(g)) for g in group]
        return _item(src, tgt, self.canvas)


class MixedDataset(Dataset):
    """Length of primary; each item comes from secondary with probability ratio, else primary."""

    def __init__(self, primary: Dataset, secondary: Dataset, ratio: float, seed: int = 0):
        if not 0 <= ratio < 1:
            raise ValueError(f"ratio must be in [0, 1), got {ratio}")
        if ratio > 0 and len(secondary) == 0:
            raise ValueError("secondary dataset is empty but ratio > 0")
        self.primary = primary
        self.secondary = secondary
        self.ratio = float(ratio)
        self.seed = seed
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = epoch
        for child in (self.primary, self.secondary):
            if hasattr(child, "set_epoch"):
                child.set_epoch(epoch)

    def __len__(self) -> int:
        return len(self.primary)

    def __getitem__(self, idx):
        if self.ratio > 0:
            rng = np.random.default_rng([self.seed, self._epoch, int(idx)])
            if rng.random() < self.ratio:
                return self.secondary[int(rng.integers(len(self.secondary)))]
        return self.primary[idx]


def collate(batch: list[dict]) -> dict:
    return {
        "src": torch.stack([b["src"] for b in batch]),
        "tgt": torch.stack([b["tgt"] for b in batch]),
        "n_lines": torch.tensor([int(b["n_lines"]) for b in batch], dtype=torch.int64),
    }
