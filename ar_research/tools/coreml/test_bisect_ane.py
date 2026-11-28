"""Tests for bisect_ane.py on the tiny random config from test_e2b_step.py (CPU only, no checkpoint).

Each component builder must convert to Core ML and, on CPU_ONLY, match the eager PyTorch module. The bound is
CORE_ML_TOL times max(1, max |eager output|): fp16 accumulation over a few layers is about 1% of the output scale
on this config, so an absolute 2e-2 is too tight for stacks. Inputs use the real RoPE tables and causal masks from
export_coreml.numpy_step_inputs; the PLE input has magnitude 0.5 (a PLE of about 1e-6 underflows SafeRMSNorm in fp16).
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_e2b_step import MAX_LEN, build_model  # noqa: E402
import bisect_ane as ba  # noqa: E402
import host  # noqa: E402
import export_coreml as ex  # noqa: E402
from test_e2b_step import SEQ  # noqa: E402

CORE_ML_TOL = 2e-2


def _assert_close(got, ref, label=""):
    scale = max(1.0, float(np.max(np.abs(ref))))
    err = float(np.max(np.abs(np.asarray(got, np.float32) - np.asarray(ref, np.float32))))
    assert err <= CORE_ML_TOL * scale, (label, err, scale)


def _component_inputs(model, specs, pos, layers=None, seed=0):
    """Valid step inputs for one component: real embeddings, RoPE and causal masks; PLE of magnitude 0.5; zero caches."""
    d = ex.numpy_step_inputs([SEQ[pos]], pos, 1, MAX_LEN, ex.numpy_tables(model.model), model.config, np.float16)
    rng = np.random.default_rng(seed)
    out = {
        "h": d["inputs_embeds"],
        "inputs_embeds": d["inputs_embeds"],
        "ple_token": d["ple_token"],
        "cos_s": d["cos_s"], "sin_s": d["sin_s"], "cos_f": d["cos_f"], "sin_f": d["sin_f"],
        "mask_s": d["mask_s"], "mask_f": d["mask_f"], "write_pos": d["write_pos"],
    }
    if layers is not None:
        out["ple"] = (rng.standard_normal((1, 1, len(layers), model.config.hidden_size_per_layer_input)) * 0.5).astype(np.float16)
    for name, shape, dt in specs:
        if name not in out:
            out[name] = np.zeros(shape, dtype=np.float16)
    return {name: out[name] for name, _, _ in specs}  # only the model's own inputs


def _half_model():
    model = build_model()
    model.half()
    return model


def _random_step_inputs(specs, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for name, shape, dt in specs:
        if dt == np.int32:
            out[name] = np.zeros(shape, dtype=np.int32)
        elif name.startswith("mask"):
            out[name] = np.zeros(shape, dtype=np.float16)
        else:
            out[name] = (rng.standard_normal(shape) * 0.5).astype(np.float16)
    return out


def _eager_args(inputs, names):
    import torch as _t

    args = []
    for n in names:
        arr = inputs[n]
        if arr.dtype == np.int32:
            args.append(_t.from_numpy(arr.copy()))
        else:
            args.append(_t.from_numpy(arr.astype(np.float16)))
    return args


def test_component_layer_table_matches_e2b_structure():
    assert ba.component_layers("C1") == [0]
    assert ba.component_layers("C2") == [4]
    assert ba.component_layers("C3") == [15]
    assert ba.component_layers("C4") == [19]
    assert ba.component_layers("C7") == list(range(8))
    assert ba.component_layers("C5") is None and ba.component_layers("C6") is None


def test_layer_stack_remaps_slots_within_the_component():
    model = build_model()
    # Tiny layers: 0 sliding producer, 1 sliding producer, 2 full producer, 3 sliding shared, 6 full shared.
    shared = ba.LayerStack(model.model, [3], MAX_LEN)
    assert shared.state_names() == ["k_sliding", "v_sliding"]
    assert shared.read_slots == [0] and shared.write_slots == [-1]

    stack = ba.LayerStack(model.model, [0, 1, 2], MAX_LEN)
    assert stack.state_names() == ["k_sliding", "v_sliding", "k_full", "v_full"]
    assert stack.write_slots == [0, 1, 0]
    assert stack.read_slots == [0, 1, 0]


def test_layer_stack_split_head_is_exact_in_fp32():
    model = build_model()
    text = model.model
    plain = ba.LayerStack(text, [2], MAX_LEN, split_head=False).eval()
    split = ba.LayerStack(text, [2], MAX_LEN, split_head=True).eval()
    specs = plain.input_specs(1)
    inputs = _random_step_inputs(specs, seed=3)
    names = [n for n, _, _ in specs]
    args = [torch.from_numpy(inputs[n].astype(np.float32)) if inputs[n].dtype != np.int32 else torch.from_numpy(inputs[n]) for n in names]
    plain.reset_state()
    a = plain(*args)
    split.reset_state()
    b = split(*args)
    assert (a - b).abs().max().item() < 1e-5


def test_final_head_slices_are_exact_in_fp32():
    model = build_model()
    h = torch.randn(1, 1, model.config.hidden_size) * 0.5
    one = ba.FinalHead(model.model, model.lm_head.weight, n_slices=1).eval()
    four = ba.FinalHead(model.model, model.lm_head.weight, n_slices=4).eval()
    with torch.no_grad():
        assert (one(h) - four(h)).abs().max().item() < 1e-5


def _check_stateful(model, layers, steps=3):
    stack = ba.LayerStack(model.model, layers, MAX_LEN).half().eval()
    specs = stack.input_specs(1)
    names = [n for n, _, _ in specs]
    mlmodel = ba.convert_component(stack, specs, stack.state_specs(), compute_units="CPU_ONLY")
    state = mlmodel.make_state()
    stack.reset_state()
    for pos in range(steps):
        inputs = _component_inputs(model, specs, pos, layers)
        with torch.no_grad():
            eager = stack(*_eager_args(inputs, names))
        got = mlmodel.predict(inputs, state=state)["h_out"]
        _assert_close(got, eager.float().numpy(), f"layers {layers} step {pos}")


def test_stateful_layer_components_convert_and_match_eager_on_cpu():
    model = _half_model()
    for layers in ([0], [2], [3], [6], [0, 1, 2]):
        _check_stateful(model, layers)


def test_stateless_layer_matches_eager_and_returns_updated_cache():
    model = _half_model()
    stack = ba.LayerStack(model.model, [0], MAX_LEN, stateless=True).half().eval()
    specs = stack.input_specs(1)
    names = [n for n, _, _ in specs]
    mlmodel = ba.convert_component(stack, specs, (), compute_units="CPU_ONLY")
    inputs = _component_inputs(model, specs, 1, [0], seed=7)
    with torch.no_grad():
        eager_out = stack(*_eager_args(inputs, names))
    got = mlmodel.predict(inputs)
    assert "h_out" in got and "k_sliding_out" in got and "v_sliding_out" in got
    _assert_close(got["h_out"], eager_out[0].float().numpy(), "stateless")


def test_final_head_converts_and_matches_eager_with_slices():
    model = _half_model()
    head = ba.FinalHead(model.model, model.lm_head.weight, n_slices=4).half().eval()
    specs = head.input_specs(1)
    names = [n for n, _, _ in specs]
    mlmodel = ba.convert_component(head, specs, (), compute_units="CPU_ONLY")
    inputs = _component_inputs(model, specs, 2)
    with torch.no_grad():
        eager = head(*_eager_args(inputs, names)).float().numpy()
    _assert_close(mlmodel.predict(inputs)["logits"], eager, "final head")


def test_ple_context_converts_and_matches_eager():
    model = _half_model()
    ple = ba.PleContext(model.model).half().eval()
    specs = ple.input_specs(1)
    names = [n for n, _, _ in specs]
    mlmodel = ba.convert_component(ple, specs, (), compute_units="CPU_ONLY")
    inputs = _component_inputs(model, specs, 3)
    with torch.no_grad():
        eager = ple(*_eager_args(inputs, names)).float().numpy()
    _assert_close(mlmodel.predict(inputs)["ple_out"], eager, "ple context")


def test_landing_rule_requires_every_non_const_op_on_neural_engine():
    assert ba.lands_on_ne({"NE": 12, "GPU": 0, "CPU": 0})
    assert not ba.lands_on_ne({"NE": 12, "GPU": 0, "CPU": 1})
    assert not ba.lands_on_ne({"NE": 0, "GPU": 0, "CPU": 0})


def test_variant_ladder_per_component_follows_the_decided_order():
    assert ba.variant_ladder("C1") == ["stateless", "max_len_512"]
    assert ba.variant_ladder("C2") == ["stateless", "split_head", "max_len_512"]
    assert ba.variant_ladder("C4") == ["stateless", "split_head", "max_len_512"]
    assert ba.variant_ladder("C5") == ["vocab_slices_4", "vocab_slices_8"]
    assert ba.variant_ladder("C6") == []


def test_no_scatter_layer_with_host_cache_write_matches_stateful_layer_over_three_steps():
    # v5: the layer never writes a cache. It attends over concat(cache_in, new kv) and returns only the new k and v,
    # and the host writes them. Over three steps this must equal the stateful layer (fp32, tiny config).
    model = build_model()
    text = model.model
    stateful = ba.LayerStack(text, [0], MAX_LEN).eval()
    no_scatter = ba.LayerStack(text, [0], MAX_LEN, stateless=True, no_scatter=True).eval()
    stateful.reset_state()
    head_dim = int(text.layers[0].self_attn.head_dim)
    k_host = torch.zeros(1, 1, MAX_LEN, head_dim)
    v_host = torch.zeros(1, 1, MAX_LEN, head_dim)
    rng = np.random.default_rng(4)
    for pos in range(3):
        d = ex.numpy_step_inputs([SEQ[pos]], pos, 1, MAX_LEN, ex.numpy_tables(text), model.config, np.float32)
        ple = (rng.standard_normal((1, 1, 1, model.config.hidden_size_per_layer_input)) * 0.5).astype(np.float32)
        base = {"h": d["inputs_embeds"], "ple": ple, "cos_s": d["cos_s"], "sin_s": d["sin_s"],
                "cos_f": d["cos_f"], "sin_f": d["sin_f"], "mask_f": d["mask_f"],
                "write_pos": d["write_pos"]}
        as_t = {k: torch.from_numpy(np.ascontiguousarray(v)) for k, v in base.items()}
        ref = stateful(as_t["h"], as_t["ple"], as_t["cos_s"], as_t["sin_s"], as_t["cos_f"], as_t["sin_f"],
                       torch.from_numpy(d["mask_s"]), as_t["mask_f"], as_t["write_pos"])
        # The cache slot at pos is not yet written in the host cache, so hide it; the new token is the last slot.
        mask = d["mask_s"].copy()
        mask[..., pos] = host.MASK_VALUE
        mask = np.concatenate([mask, np.zeros(mask.shape[:-1] + (1,), dtype=mask.dtype)], axis=-1)
        h_new, k_new, v_new = no_scatter(
            as_t["h"], as_t["ple"], as_t["cos_s"], as_t["sin_s"], as_t["cos_f"], as_t["sin_f"],
            torch.from_numpy(mask), torch.from_numpy(np.concatenate(
                [d["mask_f"], np.zeros(d["mask_f"].shape[:-1] + (1,), dtype=d["mask_f"].dtype)], axis=-1)),
            as_t["write_pos"], k_host, v_host)
        assert max_abs_diff(h_new, ref) < 1e-4, pos
        k_host[0, 0, pos] = k_new[0, 0, 0]
        v_host[0, 0, pos] = v_new[0, 0, 0]


def max_abs_diff(a, b):
    return float((a - b).abs().max())
