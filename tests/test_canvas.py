"""Tests for lyridiff.canvas (model-spec section 3)."""

import numpy as np
import pytest

from lyridiff.canvas import lines_fit, pack_lines, unpack_lines
from lyridiff.config import MASK_ID, PAD_ID, CanvasConfig

CANVAS = CanvasConfig(k_lines=3, slot_len=4)


def test_pack_exact_layout():
    packed = pack_lines([[10, 11], [12, 13, 14, 15], []], CANVAS)
    assert packed.dtype == np.int64
    assert packed.shape == (CANVAS.length,)
    expected = [10, 11, PAD_ID, PAD_ID, 12, 13, 14, 15, PAD_ID, PAD_ID, PAD_ID, PAD_ID]
    assert packed.tolist() == expected


def test_missing_lines_become_all_pad():
    packed = pack_lines([[7]], CANVAS)
    assert packed.tolist() == [7, 0, 0, 0] + [0] * 4 + [0] * 4


def test_pack_no_lines_is_all_pad():
    packed = pack_lines([], CANVAS)
    assert packed.shape == (CANVAS.length,)
    assert (packed == PAD_ID).all()


def test_empty_line_occupies_empty_slot():
    packed = pack_lines([[5], [], [6, 7]], CANVAS)
    assert packed.tolist() == [5, 0, 0, 0, 0, 0, 0, 0, 6, 7, 0, 0]


def test_pack_rejects_too_many_lines():
    with pytest.raises(ValueError):
        pack_lines([[1], [2], [3], [4]], CANVAS)


def test_pack_rejects_overlong_line():
    with pytest.raises(ValueError):
        pack_lines([[1, 2, 3, 4, 5]], CANVAS)


def test_round_trip_random_lines():
    rng = np.random.default_rng(0)
    for _ in range(200):
        n = int(rng.integers(0, CANVAS.k_lines + 1))
        lines = []
        for _ in range(n):
            length = int(rng.integers(0, CANVAS.slot_len + 1))
            # ids 1..3 and 6.. avoid PAD (0) and MASK (4)
            ids = rng.choice([1, 2, 3, 6, 7, 100, 30000], size=length).tolist()
            lines.append(ids)
        packed = pack_lines(lines, CANVAS)
        assert unpack_lines(packed, len(lines), CANVAS) == lines


def test_unpack_removes_mask_and_pad_anywhere_in_slot():
    # slot 0 has a MASK in the middle and PAD inside; slot 1 is all MASK
    ids = np.array(
        [9, MASK_ID, 8, PAD_ID, MASK_ID, MASK_ID, MASK_ID, MASK_ID, 0, 0, 0, 0],
        dtype=np.int64,
    )
    assert unpack_lines(ids, 2, CANVAS) == [[9, 8], []]


def test_unpack_only_reads_requested_lines():
    ids = np.array([1, 2, 0, 0, 3, 0, 0, 0, 5, 5, 5, 5], dtype=np.int64)
    assert unpack_lines(ids, 1, CANVAS) == [[1, 2]]
    assert unpack_lines(ids, 0, CANVAS) == []


def test_lines_fit():
    assert lines_fit([0, 1, 4], CANVAS) is True
    assert lines_fit([], CANVAS) is True
    assert lines_fit([4, 5], CANVAS) is False
