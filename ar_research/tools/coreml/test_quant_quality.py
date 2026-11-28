"""Tests for quant_quality.py: block quantiser round trip, sizes and int4 packing. Pure torch and numpy, no model."""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import quant_quality as qq  # noqa: E402


def test_int8_round_trip_error_is_bounded_by_half_a_step():
    torch.manual_seed(0)
    w = torch.randn(16, 96) * 0.3
    codes, scales = qq.block_quantise(w, block=32, bits=8)
    assert codes.dtype == torch.int8 and codes.shape == w.shape
    assert scales.shape == (16, 3)
    back = qq.block_dequantise(codes, scales, block=32)
    per_elem_scale = scales.repeat_interleave(32, dim=1).float()
    assert ((back - w).abs() <= per_elem_scale * 0.51 + 1e-6).all()
    assert codes.abs().max().item() <= 127


def test_int4_codes_stay_in_symmetric_range_and_error_is_bounded():
    torch.manual_seed(1)
    w = torch.randn(8, 64)
    codes, scales = qq.block_quantise(w, block=32, bits=4)
    assert codes.min().item() >= -7 and codes.max().item() <= 7
    back = qq.block_dequantise(codes, scales, block=32)
    per_elem_scale = scales.repeat_interleave(32, dim=1).float()
    assert ((back - w).abs() <= per_elem_scale * 0.51 + 1e-6).all()


def test_zero_block_does_not_divide_by_zero():
    w = torch.zeros(2, 32)
    codes, scales = qq.block_quantise(w, block=32, bits=8)
    assert torch.isfinite(scales).all()
    assert (qq.block_dequantise(codes, scales, block=32) == 0).all()


def test_storage_bytes_counts_codes_and_fp16_scales():
    # int8: one byte per element; int4: half a byte per element; one fp16 scale per block.
    assert qq.storage_bytes(n_elements=256, block=32, bits=8) == 256 + 2 * (256 // 32)
    assert qq.storage_bytes(n_elements=256, block=32, bits=4) == 128 + 2 * (256 // 32)
    # Odd element counts round up to whole bytes.
    assert qq.storage_bytes(n_elements=3, block=1, bits=4) == 2 + 2 * 3


def test_int4_pack_round_trip_and_nbytes():
    codes = torch.tensor([[-7, -1, 0, 7], [3, -3, 6, -6]], dtype=torch.int8)
    packed = qq.pack_int4(codes)
    assert isinstance(packed, np.ndarray) and packed.dtype == np.uint8
    assert packed.nbytes == codes.numel() // 2
    assert torch.equal(qq.unpack_int4(packed, codes.shape), codes)


def test_chunked_fake_quantise_equals_whole_tensor_result():
    torch.manual_seed(2)
    w = torch.randn(40, 64).to(torch.bfloat16)
    whole = qq.fake_quantise(w, block=32, bits=4)
    chunked = qq.fake_quantise(w, block=32, bits=4, chunk_rows=7)
    assert torch.equal(whole, chunked)
    assert whole.dtype == torch.bfloat16


def test_table_report_sizes_match_layout():
    rep = qq.table_report(rows=10, cols=64, block=32)
    assert rep["bf16_bytes"] == 10 * 64 * 2
    assert rep["int8_bytes"] == 10 * 64 + 2 * 10 * 2
    assert rep["int4_bytes"] == 10 * 64 // 2 + 2 * 10 * 2
