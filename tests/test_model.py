"""lyridiff/model.py の形状・重み共有・勾配・参照実装との一致を検査する。"""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from lyridiff.config import CanvasConfig, ModelConfig, preset
from lyridiff.model import Denoiser, Encoder, LyriDiffModel, count_unique_params

REF_TOOLS_DIR = Path(__file__).resolve().parents[1] / "ane_export_research" / "tools"

VOCAB = 500
CANVAS = CanvasConfig(k_lines=2, slot_len=8)  # L = 16


@pytest.fixture
def tiny_cfg():
    return preset("tiny", vocab=VOCAB, canvas=CANVAS)


@pytest.fixture
def model(tiny_cfg):
    torch.manual_seed(0)
    return LyriDiffModel(tiny_cfg)


def _ids(cfg, batch=2, seed=0):
    g = torch.Generator().manual_seed(seed)
    return torch.randint(0, cfg.vocab, (batch, cfg.canvas.length), generator=g)


def expected_params(cfg: ModelConfig) -> int:
    """共有埋め込みを 1 回だけ数えた総パラメータ数を式で求める。

    - Linear は重みとバイアスを持つ。自己注意・cross-attention の q/k/v/o は各 d*d + d。
    - FFN は d -> 4d -> d で、(d*4d + 4d) + (4d*d + d) = 8d^2 + 5d。
    - LayerNorm は 2d（重みとバイアス）。
    - Encoder ブロック = LN×2 + 注意×1 + FFN = 2d+2d + 4(d^2+d) + 8d^2+5d = 12d^2 + 13d。
    - Denoiser ブロック = LN×3 + 注意×2 + FFN = 6d + 8(d^2+d) + 8d^2+5d = 16d^2 + 19d。
    - 位置埋め込みは各 L*d、最終 LN は各 2d、埋め込みは V*d（1 回だけ）。
    """
    d, L, V = cfg.d, cfg.canvas.length, cfg.vocab
    enc_block = 12 * d * d + 13 * d
    dec_block = 16 * d * d + 19 * d
    encoder = L * d + cfg.enc_layers * enc_block + 2 * d
    decoder = L * d + cfg.dec_layers * dec_block + 2 * d
    return V * d + encoder + decoder


def test_output_shapes(tiny_cfg, model):
    src = _ids(tiny_cfg, batch=2, seed=1)
    tgt = _ids(tiny_cfg, batch=2, seed=2)
    L, d, V = tiny_cfg.canvas.length, tiny_cfg.d, tiny_cfg.vocab

    memory = model.encoder(src)
    assert isinstance(model.encoder, Encoder)
    assert memory.shape == (2, L, d)

    logits = model.denoiser(tgt, memory)
    assert isinstance(model.denoiser, Denoiser)
    assert logits.shape == (2, L, V)

    full = model(src, tgt)
    assert full.shape == (2, L, V)
    assert torch.allclose(full, logits)


def test_embedding_is_shared_and_output_layer_is_tied(tiny_cfg, model):
    assert model.encoder.tok is model.tok
    assert model.denoiser.tok is model.tok

    src = _ids(tiny_cfg, batch=1, seed=3)
    tgt = _ids(tiny_cfg, batch=1, seed=4)
    with torch.no_grad():
        before = model(src, tgt).clone()
        model.tok.weight.add_(0.5)  # 同じ Parameter を in place で変える
        after = model(src, tgt)
    assert not torch.allclose(before, after)


def test_count_unique_params_counts_shared_embedding_once(tiny_cfg, model):
    expected = expected_params(tiny_cfg)
    assert count_unique_params(model) == expected
    assert count_unique_params(model) == sum(p.numel() for p in set(model.parameters()))

    # 共有を数えずに各モジュールの総和を取ると、埋め込みは 3 回数えられる
    # （tok 直下・encoder の中・denoiser の中）ので、余分に 2 * V * d だけ多くなる。
    naive = sum(p.numel() for p in model.tok.parameters())
    naive += sum(p.numel() for p in model.encoder.parameters())
    naive += sum(p.numel() for p in model.denoiser.parameters())
    assert naive == expected + 2 * tiny_cfg.vocab * tiny_cfg.d


@pytest.mark.parametrize(
    ("name", "low", "high"),
    [("s130", 125e6, 135e6), ("s195", 190e6, 200e6)],
)
def test_reference_scale_parameter_counts(name, low, high):
    cfg = preset(name)
    # meta デバイスで構築する。形状と数だけを見るので実メモリを使わない。
    with torch.device("meta"):
        m = LyriDiffModel(cfg)
    n = count_unique_params(m)
    assert low <= n <= high
    assert n == expected_params(cfg)


def test_bidirectional_attention(tiny_cfg, model):
    src = _ids(tiny_cfg, batch=1, seed=5)
    tgt = _ids(tiny_cfg, batch=1, seed=6)
    tgt_changed = tgt.clone()
    tgt_changed[:, -1] = (tgt[:, -1] + 1) % tiny_cfg.vocab
    with torch.no_grad():
        a = model(src, tgt)
        b = model(src, tgt_changed)
    # 末尾の token を変えると、先頭位置のロジットも変わる（因果マスクなし）。
    assert (a[:, 0] - b[:, 0]).abs().max() > 1e-6


def test_logits_depend_on_source(tiny_cfg, model):
    src = _ids(tiny_cfg, batch=1, seed=7)
    tgt = _ids(tiny_cfg, batch=1, seed=8)
    src_changed = (src + 1) % tiny_cfg.vocab
    with torch.no_grad():
        a = model(src, tgt)
        b = model(src_changed, tgt)
    assert (a - b).abs().max() > 1e-6


def test_gradients_reach_encoder_denoiser_and_embedding(tiny_cfg, model):
    src = _ids(tiny_cfg, batch=2, seed=9)
    tgt = _ids(tiny_cfg, batch=2, seed=10)
    logits = model(src, tgt)
    logits.square().mean().backward()

    groups = {
        "encoder": list(model.encoder.parameters()),
        "denoiser": list(model.denoiser.parameters()),
        "embedding": [model.tok.weight],
    }
    for group, params in groups.items():
        assert params, group
        for p in params:
            assert p.grad is not None, group
            assert p.grad.abs().sum() > 0, group


def test_construction_is_deterministic_given_seed(tiny_cfg):
    torch.manual_seed(123)
    m1 = LyriDiffModel(tiny_cfg)
    torch.manual_seed(123)
    m2 = LyriDiffModel(tiny_cfg)
    sd1, sd2 = m1.state_dict(), m2.state_dict()
    assert sd1.keys() == sd2.keys()
    for k in sd1:
        assert torch.equal(sd1[k], sd2[k]), k


def test_head_dim_must_divide_d():
    bad = ModelConfig(d=100, enc_layers=1, dec_layers=1, vocab=VOCAB, canvas=CANVAS)
    with pytest.raises(AssertionError):
        LyriDiffModel(bad)


def _load_reference_weights(model, ref_enc, ref_dec):
    """参照実装の名前（tok / pos / blocks.N.* / ln_f）を写す。tok は 1 回だけ写す。"""
    ref_enc_sd = ref_enc.state_dict()
    ref_dec_sd = ref_dec.state_dict()
    ours_keys = list(model.state_dict().keys())

    # 参照側の全キーが、こちらのどこかに対応していることを確かめる。
    enc_ours = {k[len("encoder."):] for k in ours_keys if k.startswith("encoder.") and ".tok." not in k}
    dec_ours = {k[len("denoiser."):] for k in ours_keys if k.startswith("denoiser.") and ".tok." not in k}
    assert enc_ours == {k for k in ref_enc_sd if not k.startswith("tok.")}
    assert dec_ours == {k for k in ref_dec_sd if not k.startswith("tok.")}

    new = {}
    for key in ours_keys:
        if key in ("tok.weight", "encoder.tok.weight", "denoiser.tok.weight"):
            new[key] = ref_enc.tok.weight.detach().clone()
        elif key.startswith("encoder."):
            new[key] = ref_enc_sd[key[len("encoder."):]].detach().clone()
        elif key.startswith("denoiser."):
            new[key] = ref_dec_sd[key[len("denoiser."):]].detach().clone()
        else:
            raise AssertionError(f"unmapped key {key}")
    model.load_state_dict(new)


def test_parity_with_reference_implementation():
    sys.path.insert(0, str(REF_TOOLS_DIR))
    try:
        import model as ref  # ane_export_research/tools/model.py（計測済みの plain 構成）
    finally:
        sys.path.remove(str(REF_TOOLS_DIR))

    ref_enc, ref_dec = ref.build_pair("debug", "plain", "logits")  # d=128, 1+1 層, V=1000, S=T=16
    cfg = ModelConfig(d=128, enc_layers=1, dec_layers=1, vocab=1000, canvas=CanvasConfig(k_lines=2, slot_len=8))
    assert cfg.canvas.length == 16

    torch.manual_seed(0)
    model = LyriDiffModel(cfg)
    _load_reference_weights(model, ref_enc, ref_dec)
    model.eval()

    g = torch.Generator().manual_seed(42)
    src = torch.randint(0, cfg.vocab, (3, 16), generator=g)
    tgt = torch.randint(0, cfg.vocab, (3, 16), generator=g)
    with torch.no_grad():
        ref_mem = ref_enc(src)
        ref_logits = ref_dec(tgt, ref_mem)
        mem = model.encoder(src)
        logits = model(src, tgt)

    assert (mem - ref_mem).abs().max() < 1e-5
    assert (logits - ref_logits).abs().max() < 1e-5


# ---------------------------------------------------------------- hidden / project split


def _manual_denoiser_logits(denoiser, tgt_ids, memory):
    """Reference: the forward pass written out from the submodules (tied output layer)."""
    x = denoiser.tok(tgt_ids) + denoiser.pos
    for blk in denoiser.blocks:
        x = blk(x, memory)
    x = denoiser.ln_f(x)
    return F.linear(x, denoiser.tok.weight)


def test_denoiser_forward_equals_project_of_hidden(tiny_cfg, model):
    src = _ids(tiny_cfg, batch=2, seed=20)
    tgt = _ids(tiny_cfg, batch=2, seed=21)
    with torch.no_grad():
        memory = model.encoder(src)
        h = model.denoiser.hidden(tgt, memory)
        assert h.shape == (2, tiny_cfg.canvas.length, tiny_cfg.d)
        full = model.denoiser(tgt, memory)
        assert torch.equal(full, _manual_denoiser_logits(model.denoiser, tgt, memory))
        assert torch.equal(full, model.denoiser.project(h))


def test_project_accepts_any_leading_shape(tiny_cfg, model):
    with torch.no_grad():
        h = torch.randn(3, 5, tiny_cfg.d)
        assert model.denoiser.project(h).shape == (3, 5, VOCAB)
        assert model.denoiser.project(h[0, 1]).shape == (VOCAB,)
        assert torch.equal(model.denoiser.project(h[1, :2]), model.denoiser.project(h)[1, :2])


def test_forward_hidden_is_encoder_then_denoiser_hidden(tiny_cfg, model):
    src = _ids(tiny_cfg, batch=2, seed=22)
    tgt = _ids(tiny_cfg, batch=2, seed=23)
    with torch.no_grad():
        h = model.forward_hidden(src, tgt)
        assert h.shape == (2, tiny_cfg.canvas.length, tiny_cfg.d)
        assert torch.equal(h, model.denoiser.hidden(tgt, model.encoder(src)))
        assert torch.equal(model(src, tgt), model.denoiser.project(h))
