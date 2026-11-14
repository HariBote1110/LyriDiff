"""On-disk format for tokenised songs (see markdown/model-spec.md, section 6.1).

A bundle is a directory holding:
  src_ids.npy, tgt_ids.npy                uint16, all lines concatenated
  src_line_offsets.npy, tgt_line_offsets.npy   int64, length n_lines + 1
  song_line_offsets.npy                   int64, length n_songs + 1
  meta.json

numpy only. Token ids are plain ints; this module never sees text.
"""

import json
import os
from collections.abc import Iterable, Sequence
from pathlib import Path

import numpy as np

MAX_TOKEN_ID = 65535

_SRC_IDS = "src_ids.npy"
_TGT_IDS = "tgt_ids.npy"
_SRC_OFF = "src_line_offsets.npy"
_TGT_OFF = "tgt_line_offsets.npy"
_SONG_OFF = "song_line_offsets.npy"
_META = "meta.json"


def _as_ids(line: Sequence[int], where: str) -> np.ndarray:
    arr = np.asarray(line, dtype=np.int64).reshape(-1)
    if arr.size and (arr.min() < 0 or arr.max() > MAX_TOKEN_ID):
        raise ValueError(f"{where}: token id outside [0, {MAX_TOKEN_ID}]")
    return arr


def _save_atomic(directory: Path, name: str, arr: np.ndarray) -> None:
    tmp = directory / f".{name}.tmp"
    with open(tmp, "wb") as f:
        np.save(f, arr)
    os.replace(tmp, directory / name)


def _flatten(arrays: list[np.ndarray], dtype) -> tuple[np.ndarray, np.ndarray]:
    lengths = np.fromiter((a.size for a in arrays), dtype=np.int64, count=len(arrays))
    offsets = np.zeros(len(arrays) + 1, dtype=np.int64)
    np.cumsum(lengths, out=offsets[1:])
    if arrays:
        ids = np.concatenate(arrays).astype(dtype)
    else:
        ids = np.zeros(0, dtype=dtype)
    return ids, offsets


def write_bundle(out_dir, songs: Iterable, meta: dict | None = None) -> dict:
    """Write songs, each (src_lines, tgt_lines), as a bundle directory; return the meta dict."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    src_lines: list[np.ndarray] = []
    tgt_lines: list[np.ndarray] = []
    song_counts: list[int] = []

    for j, (src, tgt) in enumerate(songs):
        src, tgt = list(src), list(tgt)
        if len(src) == 0:
            raise ValueError(f"song {j} has no lines")
        if len(src) != len(tgt):
            raise ValueError(f"song {j}: {len(src)} source lines but {len(tgt)} target lines")
        src_lines.extend(_as_ids(line, f"song {j} src") for line in src)
        tgt_lines.extend(_as_ids(line, f"song {j} tgt") for line in tgt)
        song_counts.append(len(src))

    src_ids, src_off = _flatten(src_lines, np.uint16)
    tgt_ids, tgt_off = _flatten(tgt_lines, np.uint16)
    song_off = np.zeros(len(song_counts) + 1, dtype=np.int64)
    np.cumsum(np.asarray(song_counts, dtype=np.int64), out=song_off[1:])

    result = dict(meta or {})
    result.update(
        n_songs=len(song_counts),
        n_lines=len(src_lines),
        n_src_tokens=int(src_ids.size),
        n_tgt_tokens=int(tgt_ids.size),
    )

    _save_atomic(out, _SRC_IDS, src_ids)
    _save_atomic(out, _TGT_IDS, tgt_ids)
    _save_atomic(out, _SRC_OFF, src_off)
    _save_atomic(out, _TGT_OFF, tgt_off)
    _save_atomic(out, _SONG_OFF, song_off)
    tmp_meta = out / f".{_META}.tmp"
    tmp_meta.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp_meta, out / _META)
    return result


def _load_tokens(path: Path) -> np.ndarray:
    # numpy cannot memory-map a zero-size array, so fall back to a plain load for it.
    arr = np.load(path, mmap_mode="r")
    return arr if arr.size else np.load(path)


class Bundle:
    """Read-only view of a bundle; offsets are loaded fully, token arrays are memory-mapped."""

    def __init__(self, path):
        self.path = Path(path)
        self.meta: dict = json.loads((self.path / _META).read_text(encoding="utf-8"))
        self._src_off = np.load(self.path / _SRC_OFF)
        self._tgt_off = np.load(self.path / _TGT_OFF)
        self._song_off = np.load(self.path / _SONG_OFF)
        self._src = _load_tokens(self.path / _SRC_IDS)
        self._tgt = _load_tokens(self.path / _TGT_IDS)
        self.n_songs = int(self._song_off.shape[0] - 1)
        self.n_lines = int(self._src_off.shape[0] - 1)
        self.src_lengths = np.diff(self._src_off)
        self.tgt_lengths = np.diff(self._tgt_off)

    def song_slice(self, j: int) -> tuple[int, int]:
        return int(self._song_off[j]), int(self._song_off[j + 1])

    def src_line(self, i: int) -> np.ndarray:
        return self._src[self._src_off[i] : self._src_off[i + 1]]

    def tgt_line(self, i: int) -> np.ndarray:
        return self._tgt[self._tgt_off[i] : self._tgt_off[i + 1]]
