"""Regression tests for LyriDiff v5 (Dual-ModernBERT MDLM)."""

from __future__ import annotations

import torch

from lyridiff.v5.model import LyriDiffV5, V5Config
from lyridiff.v5.train import mdlm_loss
from lyridiff.v5.translate import (
    _has_adjacent_dup,
    _is_collapsed_text,
    _is_token_pair_defect,
    _line_defect_count,
    _norm_dedupe_key,
    clean_doubled_punct,
    sample_window,
    strip_line_timestamp,
)
from lyridiff.v5.vocab import EN_PAD_ID, JA_MASK_ID, JA_PAD_ID


def _tiny_cfg(use_line_bias: bool = False) -> V5Config:
    return V5Config(
        en_vocab=128,
        en_d=32,
        en_layers=3,
        en_heads=4,
        en_inter=64,
        en_pad_id=0,
        en_max_len=64,
        ja_vocab=128,
        ja_d=32,
        ja_layers=3,
        ja_heads=4,
        ja_inter=64,
        ja_pad_id=JA_PAD_ID,
        ja_mask_id=JA_MASK_ID,
        local_window=16,
        global_every=3,
        cross_every=1,
        max_lines=8,
        slot_len=8,
        use_line_bias=use_line_bias,
    )


def _dummy_batch(cfg: V5Config, b: int = 2, k_lines: int = 4, l_src: int = 24) -> dict[str, torch.Tensor]:
    seq = k_lines * cfg.slot_len
    src_ids = torch.randint(10, cfg.en_vocab, (b, l_src))
    src_ids[:, -4:] = cfg.en_pad_id
    src_line_ids = torch.zeros((b, l_src), dtype=torch.long)
    for i in range(l_src - 4):
        src_line_ids[:, i] = min(k_lines - 1, i // 5)
    src_line_ids[:, -4:] = cfg.max_lines

    tgt_ids = torch.randint(18, cfg.ja_vocab, (b, seq))
    tgt_ids[:, 6::cfg.slot_len] = cfg.ja_pad_id
    tgt_ids[:, 7::cfg.slot_len] = cfg.ja_pad_id
    tgt_line_ids = torch.repeat_interleave(torch.arange(k_lines), cfg.slot_len).unsqueeze(0).expand(b, -1).clone()
    n_lines = torch.full((b,), k_lines, dtype=torch.long)
    return {
        "src_ids": src_ids,
        "src_line_ids": src_line_ids,
        "tgt_ids": tgt_ids,
        "tgt_line_ids": tgt_line_ids,
        "n_lines": n_lines,
    }


def test_v5_config_roundtrip() -> None:
    cfg = _tiny_cfg(use_line_bias=True)
    restored = V5Config.from_dict(cfg.to_dict())
    assert restored == cfg


def test_v5_forward_shapes_and_zero_gate_invariant() -> None:
    torch.manual_seed(0)
    cfg = _tiny_cfg(use_line_bias=True)
    model = LyriDiffV5(cfg).eval()
    batch = _dummy_batch(cfg)

    with torch.no_grad():
        logits = model(
            batch["src_ids"],
            batch["src_line_ids"],
            batch["tgt_ids"],
            batch["tgt_line_ids"],
        )
        assert logits.shape == (2, 4 * cfg.slot_len, cfg.ja_vocab)
        assert torch.isfinite(logits).all()

        # Flamingo zero-gate invariant: at init (cross_gate == 0), changing memory cannot change logits
        src_pad_mask = batch["src_ids"] == cfg.en_pad_id
        mem_a = model.encode(batch["src_ids"], batch["src_line_ids"], src_pad_mask=src_pad_mask)
        mem_b = torch.randn_like(mem_a) * 10.0
        out_a = model.denoise(
            batch["tgt_ids"], mem_a, batch["tgt_line_ids"],
            src_pad_mask=src_pad_mask, src_line_ids=batch["src_line_ids"],
        )
        out_b = model.denoise(
            batch["tgt_ids"], mem_b, batch["tgt_line_ids"],
            src_pad_mask=src_pad_mask, src_line_ids=batch["src_line_ids"],
        )
        assert torch.allclose(out_a, out_b, atol=1e-6)


def test_v5_stage_freezing_and_param_groups() -> None:
    cfg = _tiny_cfg(use_line_bias=True)
    model = LyriDiffV5(cfg)

    model.set_stage(1)
    for name, p in model.named_parameters():
        assert p.requires_grad == model.is_cross_param(name)

    model.set_stage(2)
    assert all(p.requires_grad for p in model.parameters())
    groups = model.param_groups(backbone_lr=1e-5, cross_lr=1e-4, weight_decay=0.01)
    assert len(groups) == 4
    total_grouped = sum(len(g["params"]) for g in groups)
    assert total_grouped == sum(1 for _ in model.parameters())


def test_v5_mdlm_loss_with_v54_objectives() -> None:
    torch.manual_seed(7)
    cfg = _tiny_cfg(use_line_bias=True)
    model = LyriDiffV5(cfg)
    model.set_stage(2)
    batch = _dummy_batch(cfg)

    loss, metrics = mdlm_loss(
        model,
        batch,
        device=torch.device("cpu"),
        pad_weight=0.25,
        p_no_context=0.5,
        line_t_prob=0.5,
        unlikelihood_weight=0.15,
        low_t_prob=0.5,
        span_mask_prob=0.5,
        span_max_len=3,
        tgt_corrupt_rate=0.10,
        repair_ce_weight=0.2,
    )
    assert torch.isfinite(loss)
    assert float(loss.item()) > 0.0
    assert {"loss", "tok_ce", "pad_ce", "ul", "repair_ce"} <= set(metrics.keys())

    loss.backward()
    grad_norms = [p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None]
    assert len(grad_norms) > 0 and sum(grad_norms) > 0.0


def test_v5_sample_window_smoke() -> None:
    torch.manual_seed(1)
    cfg = V5Config(
        en_vocab=50368,
        en_d=16,
        en_layers=1,
        en_heads=2,
        en_inter=32,
        en_pad_id=EN_PAD_ID,
        en_max_len=64,
        ja_vocab=128,
        ja_d=16,
        ja_layers=1,
        ja_heads=2,
        ja_inter=32,
        ja_pad_id=JA_PAD_ID,
        ja_mask_id=JA_MASK_ID,
        local_window=16,
        global_every=3,
        cross_every=1,
        max_lines=8,
        slot_len=8,
        use_line_bias=True,
    )
    model = LyriDiffV5(cfg).eval()
    src_lines_ids = [[12, 15, 19], [20, 21], [30, 31, 32, 33]]

    out_ids, out_confs = sample_window(
        model,
        src_lines_ids,
        device=torch.device("cpu"),
        k_lines=4,
        slot_len=cfg.slot_len,
        l_src=24,
        steps=4,
        remask_steps=1,
        remask_non_adjacent=True,
        remask_text_only=True,
        boundary_trunc_repair=True,
        polish_lines=1,
        polish_steps=2,
        polish_candidates=2,
    )
    assert len(out_ids) == 3
    assert len(out_confs) == 3
    for row in out_ids:
        assert all(tid not in (JA_PAD_ID, JA_MASK_ID) for tid in row)


def test_v5_translate_helpers() -> None:
    assert strip_line_timestamp("[01:23.45] hello") == "hello"
    assert strip_line_timestamp("[00:12:34][00:13.00] line") == "line"
    assert clean_doubled_punct("あ、、い。。う、。え") == "あ、い。う。え"
    assert _norm_dedupe_key("  Hello   World ") == "hello world"
    assert _has_adjacent_dup([10, 20, 20, 30]) is True
    assert _has_adjacent_dup([10, 20, 30]) is False
    assert _is_token_pair_defect("が", "に") is True
    assert _is_token_pair_defect("の", "の") is True
    assert _is_collapsed_text("ああああああ", src_token_len=3) is True
    assert _line_defect_count([], None) == 1
    assert _line_defect_count([10, 10], None) == 1
    assert EN_PAD_ID == 50283
