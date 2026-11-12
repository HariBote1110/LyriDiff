"""model.py の振る舞いを定義するテスト（先に書く。Red）。"""

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from model import PRESETS, build_pair, count_unique_params, LayerNormANE

TARGETS = {"s130": 130e6, "s195": 195e6, "s400": 400e6}


@pytest.mark.parametrize("name", list(TARGETS))
def test_preset_param_count_within_15_percent(name):
    enc, dec = build_pair(name, style="ane", output="logits")
    n = count_unique_params(enc, dec)
    target = TARGETS[name]
    assert abs(n - target) / target <= 0.15, f"{name}: {n} params"


@pytest.mark.parametrize("style", ["ane", "plain"])
@pytest.mark.parametrize("output", ["logits", "argmax"])
def test_debug_preset_output_shapes(style, output):
    enc, dec = build_pair("debug", style=style, output=output)
    src = torch.randint(0, 1000, (1, 16), dtype=torch.int32)
    mem = enc(src)
    expected_mem = (1, 128, 1, 16) if style == "ane" else (1, 16, 128)
    assert tuple(mem.shape) == expected_mem

    tgt = torch.randint(0, 1000, (1, 16), dtype=torch.int32)
    out = dec(tgt, mem)
    if output == "logits":
        assert tuple(out.shape) == (1, 16, 1000)
    else:
        ids, conf = out
        assert tuple(ids.shape) == (1, 16) and ids.dtype == torch.int32
        assert tuple(conf.shape) == (1, 16) and conf.dtype == torch.float32


def test_ane_layernorm_matches_nn_layernorm_per_token():
    torch.manual_seed(1)
    C, L = 64, 10
    ln_ane = LayerNormANE(C)
    ln_ref = nn.LayerNorm(C, eps=1e-5)
    w = torch.randn(C)
    b = torch.randn(C)
    with torch.no_grad():
        ln_ane.weight.copy_(w.view(1, C, 1, 1))
        ln_ane.bias.copy_(b.view(1, C, 1, 1))
        ln_ref.weight.copy_(w)
        ln_ref.bias.copy_(b)
    x = torch.randn(1, L, C) * 3.0 + 1.0           # (B, L, C)
    ref = ln_ref(x)
    got = ln_ane(x.transpose(1, 2).unsqueeze(2))  # (B, C, 1, L)
    got = got.squeeze(2).transpose(1, 2)
    assert (ref - got).abs().max().item() < 1e-5


@pytest.mark.parametrize("style", ["ane", "plain"])
def test_argmax_mode_equals_logits_mode(style):
    enc, dec_logits = build_pair("debug", style=style, output="logits")
    _, dec_argmax = build_pair("debug", style=style, output="argmax")
    dec_argmax.load_state_dict(dec_logits.state_dict())

    src = torch.randint(0, 1000, (1, 16), dtype=torch.int32)
    tgt = torch.randint(0, 1000, (1, 16), dtype=torch.int32)
    mem = enc(src)
    logits = dec_logits(tgt, mem)
    ids, conf = dec_argmax(tgt, mem)

    expected_ids = logits.argmax(dim=-1)
    expected_conf = F.softmax(logits, dim=-1).max(dim=-1).values
    assert torch.equal(ids.long(), expected_ids)
    assert torch.allclose(conf, expected_conf, atol=1e-6)
