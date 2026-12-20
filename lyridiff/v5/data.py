"""PyTorch dataset for LyriDiff v5 (Dual-ModernBERT).

Source (EN):
  Contiguous packed lines: `[CLS] line_0 \n line_1 \n ... \n line_{n-1} [SEP] [PAD]...`
  padded to `l_src` with `EN_PAD_ID=50283`.
  `src_line_ids` holds `0..n-1` on each line's tokens and `max_lines` on `[CLS]`/`[SEP]`/`\n`/`[PAD]`.

Target (JA):
  Fixed 2D slot canvas of shape `(k_lines * slot_len,)`:
  line `k` occupies `[k * slot_len, (k + 1) * slot_len)`, left-aligned, rest is `JA_PAD_ID=3`.
  `tgt_line_ids` holds `k` on slot `k` (all `slot_len` positions).
"""

from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset

from lyridiff.shards import Bundle
from lyridiff.v5.vocab import EN_CLS_ID, EN_NL_ID, EN_PAD_ID, EN_SEP_ID, JA_PAD_ID


def pack_v5_source(
    src_lines: list[np.ndarray | list[int]],
    l_src: int,
    max_lines: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack English lines contiguously into (l_src,) with matching line IDs."""
    ids = np.full(l_src, EN_PAD_ID, dtype=np.int64)
    line_ids = np.full(l_src, max_lines, dtype=np.int64)
    pos = 0
    if pos < l_src:
        ids[pos] = EN_CLS_ID
        pos += 1
    for k, line in enumerate(src_lines):
        if k > 0 and pos < l_src - 1:
            ids[pos] = EN_NL_ID
            pos += 1
        arr = np.asarray(line, dtype=np.int64).reshape(-1)
        avail = max(0, (l_src - 1) - pos)
        take = min(arr.size, avail)
        if take > 0:
            ids[pos : pos + take] = arr[:take]
            line_ids[pos : pos + take] = k
            pos += take
        if pos >= l_src - 1:
            break
    if pos < l_src:
        ids[pos] = EN_SEP_ID
    return ids, line_ids


def pack_v5_target(
    tgt_lines: list[np.ndarray | list[int]],
    k_lines: int,
    slot_len: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Pack Japanese lines into (k_lines * slot_len,) fixed slot canvas."""
    total = k_lines * slot_len
    ids = np.full(total, JA_PAD_ID, dtype=np.int64)
    line_ids = np.repeat(np.arange(k_lines, dtype=np.int64), slot_len)
    for k, line in enumerate(tgt_lines[:k_lines]):
        arr = np.asarray(line, dtype=np.int64).reshape(-1)
        take = min(arr.size, slot_len)
        start = k * slot_len
        if take > 0:
            ids[start : start + take] = arr[:take]
    return ids, line_ids


class V5SongWindowDataset(Dataset):
    """Sliding windows of up to `k_lines` consecutive lines from a v5 Bundle."""

    def __init__(
        self,
        bundle: Bundle,
        k_lines: int = 8,
        slot_len: int = 32,
        l_src: int = 256,
        max_lines: int = 64,
        stride: int | None = None,
        en_tok_path: str | None = None,
        en_case_aug_prob: float = 0.0,
    ):
        self.bundle = bundle
        self.k_lines = k_lines
        self.slot_len = slot_len
        self.l_src = l_src
        self.max_lines = max_lines
        self.en_tok_path = en_tok_path
        self.en_case_aug_prob = float(en_case_aug_prob)
        self._en_tok = None

        n = bundle.n_lines
        song_ends = np.fromiter(
            (bundle.song_slice(j)[1] for j in range(bundle.n_songs)),
            dtype=np.int64,
            count=bundle.n_songs,
        )
        song_counts = np.diff(np.concatenate([[0], song_ends]))
        line_end = np.repeat(song_ends, song_counts)

        overlong_tgt = bundle.tgt_lengths > slot_len
        cum_bad = np.zeros(n + 1, dtype=np.int64)
        np.cumsum(overlong_tgt, out=cum_bad[1:])

        if stride is None:
            starts = np.arange(n, dtype=np.int64)
        else:
            parts = []
            for j in range(bundle.n_songs):
                a, b = bundle.song_slice(j)
                m = b - a
                if m == 0:
                    continue
                n_full = max(0, (m - k_lines) // stride)
                offsets = np.arange(0, n_full + 1, dtype=np.int64) * stride
                if m > k_lines:
                    offsets = np.unique(np.append(offsets, m - k_lines))
                parts.append(a + offsets)
            starts = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)

        ends = np.minimum(starts + k_lines, line_end[starts])
        bad = (cum_bad[ends] - cum_bad[starts]) > 0
        self._starts = starts[~bad]
        self._ends = ends[~bad]
        self.n_excluded = int(bad.sum())

    def _get_en_tok(self):
        if self._en_tok is None and self.en_tok_path:
            from tokenizers import Tokenizer

            self._en_tok = Tokenizer.from_file(self.en_tok_path)
        return self._en_tok

    def _maybe_case_augment(self, src_lines: list[np.ndarray]) -> list[np.ndarray | list[int]]:
        if self.en_case_aug_prob <= 0.0 or not self.en_tok_path:
            return src_lines
        if float(torch.rand(1).item()) >= self.en_case_aug_prob:
            return src_lines
        tok = self._get_en_tok()
        if tok is None:
            return src_lines
        texts = tok.decode_batch([arr.tolist() for arr in src_lines], skip_special_tokens=True)
        u = float(torch.rand(1).item())
        if u < 0.60:
            aug_texts = [t.lower() for t in texts]
        elif u < 0.85:
            aug_texts = [(t[0].upper() + t[1:].lower()) if len(t) > 1 else t.upper() for t in texts]
        else:
            aug_texts = [t.upper() for t in texts]
        encs = tok.encode_batch(aug_texts, add_special_tokens=False)
        return [e.ids for e in encs]

    def __len__(self) -> int:
        return int(self._starts.size)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | int]:
        i, e = int(self._starts[idx]), int(self._ends[idx])
        src_lines = [self.bundle.src_line(k) for k in range(i, e)]
        src_lines = self._maybe_case_augment(src_lines)
        tgt_lines = [self.bundle.tgt_line(k) for k in range(i, e)]
        src_ids, src_line_ids = pack_v5_source(src_lines, self.l_src, self.max_lines)
        tgt_ids, tgt_line_ids = pack_v5_target(tgt_lines, self.k_lines, self.slot_len)
        return {
            "src_ids": torch.from_numpy(src_ids),
            "src_line_ids": torch.from_numpy(src_line_ids),
            "tgt_ids": torch.from_numpy(tgt_ids),
            "tgt_line_ids": torch.from_numpy(tgt_line_ids),
            "n_lines": e - i,
        }


class MixedV5Dataset(Dataset):
    """Stochastically mixes an auxiliary targeted dataset into a primary dataset."""

    def __init__(self, primary: Dataset, aux: Dataset, aux_prob: float = 0.08):
        self.primary = primary
        self.aux = aux
        self.aux_prob = float(aux_prob)

    def __len__(self) -> int:
        return len(self.primary)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor | int]:
        if len(self.aux) > 0 and self.aux_prob > 0.0 and float(torch.rand(1).item()) < self.aux_prob:
            aux_idx = int(torch.randint(0, len(self.aux), (1,)).item())
            return self.aux[aux_idx]
        return self.primary[idx]


def collate_v5(batch: list[dict]) -> dict[str, torch.Tensor]:
    return {
        "src_ids": torch.stack([b["src_ids"] for b in batch]),
        "src_line_ids": torch.stack([b["src_line_ids"] for b in batch]),
        "tgt_ids": torch.stack([b["tgt_ids"] for b in batch]),
        "tgt_line_ids": torch.stack([b["tgt_line_ids"] for b in batch]),
        "n_lines": torch.tensor([int(b["n_lines"]) for b in batch], dtype=torch.int64),
    }
