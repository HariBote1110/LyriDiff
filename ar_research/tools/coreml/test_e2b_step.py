"""Tests for e2b_step.py and host.py on a tiny random Gemma 4 text config (fp32, CPU).

The reference is transformers' Gemma4ForCausalLM. No network, no checkpoint.
"""

import os
import sys

import torch
import torch.nn as nn
from transformers import Gemma4ForCausalLM, Gemma4TextConfig
from transformers.masking_utils import sliding_window_causal_mask_function

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import host  # noqa: E402
from e2b_step import E2BStep  # noqa: E402

MAX_LEN = 32
SLIDING_WINDOW = 4
TOL = 1e-4
# 7 layers; layers 3..6 are KV-shared (reuse layer 1 for sliding, layer 2 for full).
LAYER_TYPES = [
    "sliding_attention",
    "sliding_attention",
    "full_attention",
    "sliding_attention",
    "sliding_attention",
    "full_attention",
    "full_attention",
]
SEQ = [5, 17, 33, 2, 60, 9, 41, 12, 88, 3, 27, 70]  # 12 token ids, all < vocab_size


def tiny_config_kwargs():
    # Field names copied from the E2B text_config; only sizes are overridden.
    return dict(
        attention_bias=False,
        attention_dropout=0.0,
        attention_k_eq_v=False,
        bos_token_id=2,
        eos_token_id=1,
        pad_token_id=0,
        enable_moe_block=False,
        expert_intermediate_size=None,
        final_logit_softcapping=30.0,
        global_head_dim=16,
        head_dim=8,
        hidden_activation="gelu_pytorch_tanh",
        hidden_size=32,
        hidden_size_per_layer_input=8,
        initializer_range=0.02,
        intermediate_size=48,
        layer_types=list(LAYER_TYPES),
        max_position_embeddings=128,
        num_attention_heads=2,
        num_experts=None,
        num_global_key_value_heads=None,
        num_hidden_layers=7,
        num_key_value_heads=1,
        num_kv_shared_layers=4,
        rms_norm_eps=1e-6,
        sliding_window=SLIDING_WINDOW,
        tie_word_embeddings=True,
        top_k_experts=None,
        use_bidirectional_attention=None,
        use_cache=True,
        use_double_wide_mlp=True,
        vocab_size=101,
        vocab_size_per_layer_input=101,
        rope_parameters={
            "full_attention": {
                "partial_rotary_factor": 0.25,
                "rope_theta": 1000000.0,
                "rope_type": "proportional",
            },
            "sliding_attention": {"rope_theta": 10000.0, "rope_type": "default"},
        },
    )


def build_model(seed=0):
    torch.manual_seed(seed)
    config = Gemma4TextConfig(**tiny_config_kwargs())
    config._attn_implementation = "eager"
    model = Gemma4ForCausalLM(config)
    with torch.no_grad():
        for p in model.parameters():
            if p.dim() >= 2:
                # std 0.1 made fp32 rounding alone reach ~3e-4 at one position (fp64 agrees to 1e-15);
                # 0.05 keeps the fp32 error ~2e-6 while the no-window control still differs by ~1.
                p.normal_(0.0, 0.05)
            else:
                p.uniform_(0.5, 1.5)
        for layer in model.model.layers:
            layer.layer_scalar.fill_(0.8)
    return model.eval()


def make_step(model):
    return E2BStep.from_hf(model.model, model.lm_head.weight, max_len=MAX_LEN)


def hf_logits(model, ids):
    with torch.no_grad():
        return model(input_ids=torch.tensor([ids]), use_cache=False).logits[0]


def stepwise_logits(step, text_model, ids, chunk_T, sliding_window=None):
    step.reset_cache()
    outs = []
    for start in range(0, len(ids), chunk_T):
        chunk = ids[start : start + chunk_T]
        logits = host.run_chunk(step, text_model, chunk, start, chunk_T, sliding_window=sliding_window)
        outs.append(logits[: len(chunk)])
    return torch.cat(outs)


def max_abs(a, b):
    return (a - b).abs().max().item()


def test_sliding_mask_rule_matches_transformers():
    # transformers: visible iff kv <= q and kv > q - sliding_window (masking_utils.py:94, :130).
    mask_fn = sliding_window_causal_mask_function(SLIDING_WINDOW)
    mask_s, mask_f = host.build_masks(
        q_positions=torch.arange(MAX_LEN),
        L=MAX_LEN,
        valid_len=MAX_LEN,
        sliding_window=SLIDING_WINDOW,
        dtype=torch.float32,
    )
    for q in range(MAX_LEN):
        for kv in range(MAX_LEN):
            expected = bool(mask_fn(0, 0, torch.tensor(q), torch.tensor(kv)))
            assert (mask_s[0, 0, q, kv] == 0).item() == expected, (q, kv)
            assert (mask_f[0, 0, q, kv] == 0).item() == (kv <= q), (q, kv)
    # A query at position 4 sees keys 1..4 (the window holds SLIDING_WINDOW keys, itself included).
    assert (mask_s[0, 0, SLIDING_WINDOW, 0] < 0).item()
    assert (mask_s[0, 0, SLIDING_WINDOW, 1] == 0).item()


def test_full_sequence_stepwise_parity():
    model = build_model()
    step = make_step(model)
    got = stepwise_logits(step, model.model, SEQ, chunk_T=1)
    ref = hf_logits(model, SEQ)
    assert max_abs(got, ref) < TOL


def test_chunked_prefill_parity():
    model = build_model()
    step = make_step(model)
    got = stepwise_logits(step, model.model, SEQ, chunk_T=4)
    ref = hf_logits(model, SEQ)
    assert max_abs(got, ref) < TOL


def test_padded_last_chunk_then_three_greedy_tokens():
    model = build_model()
    text = model.model
    step = make_step(model)
    ids = SEQ[:10]  # prefill_T 4: chunks [0:4], [4:8], [8:10] padded to 4

    got = []
    step.reset_cache()
    for start in (0, 4, 8):
        chunk = ids[start : start + 4]
        logits = host.run_chunk(step, text, chunk, start, 4)
        got.append(logits[: len(chunk)])
    got = torch.cat(got)
    assert max_abs(got, hf_logits(model, ids)) < TOL

    seq = list(ids)
    ref_tokens = []
    for _ in range(3):
        token = int(hf_logits(model, seq)[-1].argmax())
        ref_tokens.append(token)
        seq.append(token)
    assert host.greedy_generate(step, text, ids, 3, prefill_T=4) == ref_tokens


def test_sliding_window_boundary_parity_and_sensitivity():
    # 12 > 2 * SLIDING_WINDOW. Key 0 is first dropped for the query at position SLIDING_WINDOW.
    model = build_model()
    text = model.model
    step = make_step(model)
    ref = hf_logits(model, SEQ)
    got = stepwise_logits(step, text, SEQ, chunk_T=1)
    assert max_abs(got[SLIDING_WINDOW:], ref[SLIDING_WINDOW:]) < TOL

    # Sensitivity: with the window disabled the same positions must differ from HF.
    unwindowed = stepwise_logits(step, text, SEQ, chunk_T=1, sliding_window=10**6)
    assert max_abs(unwindowed[SLIDING_WINDOW:], ref[SLIDING_WINDOW:]) > 1e-3


def test_kv_shared_layers_do_not_use_their_own_kv_projections():
    model = build_model()
    text = model.model
    injected = []
    shared = [3, 4, 5, 6]
    for i in shared:
        attn = text.layers[i].self_attn
        width = model.config.num_key_value_heads * attn.head_dim
        # HF does not create k/v projections for shared layers; inject random ones to prove they are unused.
        attn.k_proj = nn.Linear(model.config.hidden_size, width, bias=False)
        attn.v_proj = nn.Linear(model.config.hidden_size, width, bias=False)
        with torch.no_grad():
            attn.k_proj.weight.normal_(0.0, 0.5)
            attn.v_proj.weight.normal_(0.0, 0.5)
        injected += [attn.k_proj.weight, attn.v_proj.weight]

    step = make_step(model)
    proj_layers = {int(n.split(".")[1]) for n, _ in step.named_parameters() if ".k_proj." in n}
    assert proj_layers == {0, 1, 2}  # only KV-producing layers hold K/V projections

    args = host.make_step_inputs(step, text, SEQ, 0, len(SEQ))
    step.reset_cache()
    out_before = step(*args)
    with torch.no_grad():
        for w in injected:
            w.zero_()
    step.reset_cache()
    out_after = step(*args)
    assert max_abs(out_before, out_after) == 0.0


def test_module_holds_no_embedding_or_ple_lookup_table():
    model = build_model()
    step = make_step(model)
    tensors = dict(list(step.named_parameters()) + list(step.named_buffers()))

    def aliases(weight):
        return sorted(
            n for n, t in tensors.items() if t.shape == weight.shape and t.data_ptr() == weight.data_ptr()
        )

    assert aliases(model.model.embed_tokens_per_layer.weight) == []
    # The tied output projection is the only alias of the token table; there is no lookup table.
    assert aliases(model.model.embed_tokens.weight) == ["lm_head_weight"]
    assert not any("embed" in name for name, _ in step.named_modules())


def test_traced_forward_matches_eager_for_t1_and_t4():
    for T in (1, 4):
        model = build_model()
        text = model.model
        step = make_step(model)
        args = host.make_step_inputs(step, text, SEQ[:T], 0, T)
        step.reset_cache()
        eager = step(*args)
        traced = torch.jit.trace(step, args)
        step.reset_cache()
        assert max_abs(traced(*args), eager) < TOL

        # Different token values through the same traced graph must still match eager.
        other = list(reversed(SEQ))[:T]
        args2 = host.make_step_inputs(step, text, other, 0, T)
        step.reset_cache()
        eager2 = step(*args2)
        step.reset_cache()
        assert max_abs(traced(*args2), eager2) < TOL


def test_safe_rms_norm_matches_gemma_norm_and_survives_fp16_overflow():
    # Gemma4RMSNorm squares its input. In fp16 a BOS-token residual of a few hundred overflows (300^2 > 65504),
    # which turned the converted Core ML graph into NaN. SafeRMSNorm divides by the per-token max first.
    from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm

    from e2b_step import SafeRMSNorm

    torch.manual_seed(1)
    norm = Gemma4RMSNorm(16, eps=1e-6)
    with torch.no_grad():
        norm.weight.uniform_(0.5, 1.5)
    safe = SafeRMSNorm(norm)

    x = torch.randn(1, 3, 16)
    assert max_abs(safe(x), norm(x)) < 1e-5

    big = (torch.randn(1, 2, 16) * 300.0).half()
    out = safe(big)
    assert torch.isfinite(out).all()
    assert max_abs(out.float(), norm(big.float()).half().float()) < 1e-2


def test_safe_rms_norm_fp16_matches_fp32_reference_across_magnitudes():
    # A residual with max|x| below about 2e-4 made s*s underflow in fp16 (eps/0 = inf), so the output was 0. The
    # reference is the fp32 Gemma norm on the same fp16 input, so only the norm's own arithmetic is under test.
    from transformers.models.gemma4.modeling_gemma4 import Gemma4RMSNorm

    from e2b_step import SafeRMSNorm

    torch.manual_seed(2)
    ref = Gemma4RMSNorm(16, eps=1e-6)
    with torch.no_grad():
        ref.weight.uniform_(0.5, 1.5)
    half = Gemma4RMSNorm(16, eps=1e-6)
    half.load_state_dict(ref.state_dict())
    half.half()
    safe = SafeRMSNorm(half)

    for target in (1e-5, 1e-2, 1.0, 1e3, 6e4):
        x = torch.randn(2, 3, 16)
        x = x / x.abs().max() * target
        x16 = x.half()
        with torch.no_grad():
            expected = ref(x16.float())
            got = safe(x16).float()
        assert torch.isfinite(got).all(), target
        rel = ((got - expected).abs().max() / expected.abs().max()).item()
        assert rel < 1e-3, (target, rel)
