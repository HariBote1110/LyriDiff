"""Tests for export_coreml.py helpers on the tiny random config from test_e2b_step.py.

The conversion test runs the stateful Core ML model on CPU_ONLY. No network, no checkpoint.
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import host  # noqa: E402
from test_e2b_step import MAX_LEN, SEQ, build_model, make_step  # noqa: E402
import export_coreml as ex  # noqa: E402

CORE_ML_TOL = 1e-2


def test_input_specs_follow_the_step_contract():
    model = build_model()
    step = make_step(model)
    for T in (1, 4):
        dims = ex.step_dims(step, T)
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
    dims = ex.step_dims(step, 1)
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
        ref_named = dict(zip([name for name, _, _ in ex.input_specs(ex.step_dims(step, T))], ref))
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
    model = build_model()
    text = model.model
    step = make_step(model)
    tables = ex.numpy_tables(text)
    mlmodel = ex.convert_step(step, T=1, compute_units="CPU_ONLY", float_dtype=np.float32)
    state = mlmodel.make_state()

    ids = SEQ[:6]
    step.reset_cache()
    for pos, token in enumerate(ids[:3]):
        inputs = ex.numpy_step_inputs([token], pos, 1, MAX_LEN, tables, text.config, float_dtype=np.float32)
        eager = step(*host.make_step_inputs(step, text, [token], pos, 1))[0, 0].numpy()
        out = mlmodel.predict(inputs, state=state)["logits"]
        got = np.asarray(out).reshape(-1)
        assert np.max(np.abs(got - eager.reshape(-1))) < CORE_ML_TOL, pos


def test_quantisation_variants_are_parsed():
    cfg = ex.quantisation_config("int4b32")
    assert cfg.dtype == "int4" and cfg.granularity == "per_block" and cfg.block_size == 32
    cfg = ex.quantisation_config("int8")
    assert cfg.dtype == "int8" and cfg.granularity == "per_channel"
    assert ex.quantisation_config("fp16") is None
    try:
        ex.quantisation_config("int2")
    except ValueError:
        pass
    else:
        raise AssertionError("unknown variant must raise ValueError")
