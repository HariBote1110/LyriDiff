"""Packing token lines into fixed canvas slots (see markdown/model-spec.md, section 3).

Line k occupies positions [k * S, (k + 1) * S). Tokens are left-aligned; the rest of the
slot is PAD_ID. Empty slots are all PAD_ID. No BOS/EOS is added. numpy only.
"""

from collections.abc import Sequence

import numpy as np

from lyridiff.config import MASK_ID, PAD_ID, CanvasConfig


def lines_fit(lengths: Sequence[int], canvas: CanvasConfig) -> bool:
    """Return True if every line length is at most the slot length S."""
    return all(int(n) <= canvas.slot_len for n in lengths)


def pack_lines(lines: Sequence[Sequence[int]], canvas: CanvasConfig) -> np.ndarray:
    """Pack up to K lines into an int64 array of shape (K * S,)."""
    lines = list(lines)
    if len(lines) > canvas.k_lines:
        raise ValueError(f"{len(lines)} lines exceed k_lines={canvas.k_lines}")
    out = np.full(canvas.length, PAD_ID, dtype=np.int64)
    for k, line in enumerate(lines):
        tokens = np.asarray(line, dtype=np.int64).reshape(-1)
        if tokens.shape[0] > canvas.slot_len:
            raise ValueError(
                f"line {k} has {tokens.shape[0]} tokens, longer than slot_len={canvas.slot_len}"
            )
        start = k * canvas.slot_len
        out[start : start + tokens.shape[0]] = tokens
    return out


def unpack_lines(ids, n_lines: int, canvas: CanvasConfig) -> list[list[int]]:
    """Inverse of pack_lines: return the first n_lines slots with PAD and MASK removed."""
    grid = np.asarray(ids).reshape(canvas.k_lines, canvas.slot_len)
    result = []
    for k in range(n_lines):
        row = grid[k]
        keep = row[(row != PAD_ID) & (row != MASK_ID)]
        result.append([int(t) for t in keep])
    return result
