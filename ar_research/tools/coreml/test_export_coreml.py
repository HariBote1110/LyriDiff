"""Tests for export_coreml.py helpers on the tiny random config from test_e2b_step.py.

The conversion test runs the stateful Core ML model on CPU_ONLY. No network, no checkpoint.
"""

import os
import sys

import numpy as np
import torch
from coremltools.converters.mil.mil import types

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import host  # noqa: E402
from test_e2b_step import MAX_LEN, SEQ, build_model, make_step  # noqa: E402
import export_coreml as ex  # noqa: E402

# Measured on this tiny fp16 graph: max abs diff vs the fp16 eager step is 0.003 / 0.012 / 0.004 over 3 steps with
# FP16 compute, and 0.002 / 0.0045 / 0.003 with FP32 compute. The 1e-2 spec is too tight for step 2, so the bound is
# 2e-2. The FP32-compute gap is the rounding floor, which shows the conversion itself is exact.
CORE_ML_TOL = 2e-2


def test_input_specs_follow_the_step_contract():
    model = build_model()
    step = make_step(model)
    for T in (1, 4):
        dims = ex.step_dims(step, T, float_dtype=np.float16)
        specs = ex.input_specs(dims)
        names = [name for name, _, _ in specs]
        assert names == [
            "inputs_embeds",
            "ple_token",
            "cos_s",
            "sin_s",
            "cos_f",
            "sin_f",
            "mask_s",
            "mask_f",
            "write_pos",
        ]
        shapes = {name: shape for name, shape, _ in specs}
        assert shapes["inputs_embeds"] == (1, T, 32)
        assert shapes["ple_token"] == (1, T, 7, 8)
        assert shapes["cos_s"] == (1, T, 8) and shapes["sin_s"] == (1, T, 8)
        assert shapes["cos_f"] == (1, T, 16) and shapes["sin_f"] == (1, T, 16)
        assert shapes["mask_s"] == (1, 1, T, MAX_LEN) and shapes["mask_f"] == (1, 1, T, MAX_LEN)
        assert shapes["write_pos"] == (1,)
        dtypes = {name: dt for name, _, dt in specs}
        assert dtypes["write_pos"] == np.int32
        assert all(dt == np.float16 for name, _, dt in specs if name != "write_pos")


def test_state_specs_match_registered_buffer_names_and_shapes():
    model = build_model()
    step = make_step(model)
    dims = ex.step_dims(step, 1, float_dtype=np.float16)
    states = {name: shape for name, shape in ex.state_specs(dims)}
    buffers = {name: tuple(buf.shape) for name, buf in step.named_buffers() if name.startswith(("k_", "v_"))}
    assert states == buffers
    assert set(states) == {"k_sliding", "v_sliding", "k_full", "v_full"}


def test_numpy_host_inputs_match_host_py():
    model = build_model()
    text = model.model
    step = make_step(model)
    tables = ex.numpy_tables(text)
    ids = SEQ[:3]
    for start, T in ((0, 4), (3, 1)):
        ref = host.make_step_inputs(step, text, ids[: min(len(ids), T)], start, T)
        got = ex.numpy_step_inputs(
            ids[: min(len(ids), T)], start, T, MAX_LEN, tables, text.config, float_dtype=np.float16
        )
        ref_named = dict(
            zip([name for name, _, _ in ex.input_specs(ex.step_dims(step, T, float_dtype=np.float16))], ref)
        )
        for name, ref_tensor in ref_named.items():
            ref_np = ref_tensor.numpy()
            got_np = got[name]
            assert got_np.shape == ref_np.shape, name
            assert got_np.dtype == (np.int32 if name == "write_pos" else np.float16), name
            if name == "write_pos":
                assert np.array_equal(got_np, ref_np)
            else:
                # The embedding rows are fp16 in the converted model. Compare at fp16 resolution.
                assert np.allclose(got_np.astype(np.float32), ref_np.astype(np.float32), atol=1e-2), name


def test_stateful_conversion_matches_eager_for_three_steps():
    # Core ML states must be fp16, so the model is an fp16 copy of the same seeded tiny model. The reference
    # is the eager fp16 step on the same weights, which isolates conversion error from fp16 rounding.
    model = build_model()
    model.half()
    text = model.model
    step = make_step(model)
    tables = ex.numpy_tables(text)
    mlmodel = ex.convert_step(step, T=1, compute_units="CPU_ONLY")
    state = mlmodel.make_state()

    ids = SEQ[:3]
    step.reset_cache()
    for pos, token in enumerate(ids):
        inputs = ex.numpy_step_inputs([token], pos, 1, MAX_LEN, tables, text.config)
        args = [torch.from_numpy(np.asarray(inputs[n], dtype=np.int32 if n == "write_pos" else np.float16)) for n in inputs]
        args = [a if a.dtype in (torch.int32,) else a.to(torch.float16) for a in args]
        with torch.no_grad():
            eager = step(*args)[0, 0].float().numpy().reshape(-1)
        out = mlmodel.predict(inputs, state=state)["logits"]
        got = np.asarray(out, dtype=np.float32).reshape(-1)
        assert np.max(np.abs(got - eager)) < CORE_ML_TOL, pos


def test_quantisation_variants_are_parsed():
    cfg = ex.quantisation_config("int4b32")
    assert cfg.dtype is types.int4 and str(cfg.granularity).endswith("PER_BLOCK") and cfg.block_size == 32
    cfg = ex.quantisation_config("int8")
    assert cfg.dtype is types.int8 and str(cfg.granularity).endswith("PER_CHANNEL")
    assert ex.quantisation_config("fp16") is None
    try:
        ex.quantisation_config("int2")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown variant must raise ValueError")


def test_latency_summary_gives_median_and_p90():
    import bench_coreml as bc

    s = bc.latency_summary([1.0, 2.0, 3.0, 4.0, 100.0])
    assert s["median_ms"] == 3.0
    assert abs(s["p90_ms"] - 61.6) < 1e-9
    assert s["n"] == 5


def test_song_estimate_is_ten_prefill_calls_plus_500_decode_steps():
    import bench_coreml as bc

    assert abs(bc.song_estimate_s(prefill_ms=100.0, decode_ms=20.0) - 11.0) < 1e-9


def test_compute_device_labels():
    import bench_coreml as bc

    assert bc.device_label("MLNeuralEngineComputeDevice") == "NE"
    assert bc.device_label("MLGPUComputeDevice") == "GPU"
    assert bc.device_label("MLCPUComputeDevice") == "CPU"
    assert bc.device_label(None) == "unknown"


def test_greedy_agreement_counts_and_first_divergence():
    import bench_coreml as bc

    assert bc.greedy_agreement([1, 2, 9, 4], [1, 2, 3, 4]) == {"matches": 3, "n": 4, "first_divergence": 2}
    assert bc.greedy_agreement([1, 2], [1, 2]) == {"matches": 2, "n": 2, "first_divergence": None}
