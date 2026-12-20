"""Unit tests for MDLM-SimPO preference optimization and pair mining helpers."""

from __future__ import annotations

import torch

from lyridiff.v5.model import LyriDiffV5, V5Config
from lyridiff.v5.train_simpo import _active_tokens_with_boundary_pad, simpo_pair_loss
from lyridiff.v5.vocab import JA_MASK_ID, JA_PAD_ID


def test_v5_simpo_pair_loss_and_grad() -> None:
    torch.manual_seed(11)
    cfg = V5Config(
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
        use_line_bias=True,
    )
    model = LyriDiffV5(cfg)
    model.set_stage(2)

    b, k_lines, l_src = 1, 4, 24
    seq = k_lines * cfg.slot_len
    src_ids = torch.randint(10, cfg.en_vocab, (b, l_src))
    src_ids[:, -4:] = cfg.en_pad_id
    src_line_ids = torch.zeros((b, l_src), dtype=torch.long)
    for i in range(l_src - 4):
        src_line_ids[:, i] = min(k_lines - 1, i // 5)
    src_line_ids[:, -4:] = cfg.max_lines

    yw = torch.randint(18, cfg.ja_vocab, (b, seq))
    yw[:, 6::cfg.slot_len] = cfg.ja_pad_id
    yw[:, 7::cfg.slot_len] = cfg.ja_pad_id
    yl = yw.clone()
    yl[0, cfg.slot_len : 2 * cfg.slot_len - 2] = 42
    yl[0, 3 * cfg.slot_len : 4 * cfg.slot_len] = cfg.ja_pad_id
    def_mask = torch.tensor([[False, True, False, True]], dtype=torch.bool)

    active_w = _active_tokens_with_boundary_pad(yw, k_lines, cfg.slot_len)
    active_l = _active_tokens_with_boundary_pad(yl, k_lines, cfg.slot_len)
    assert active_w.shape == yw.shape
    assert bool(active_l[0, 3 * cfg.slot_len]) is True

    pair = {
        "src_ids": src_ids,
        "src_line_ids": src_line_ids,
        "yw_ids": yw,
        "yl_ids": yl,
        "n_lines": torch.tensor([k_lines], dtype=torch.long),
        "defect_line_mask": def_mask,
    }
    loss, m = simpo_pair_loss(model, pair, device=torch.device("cpu"), beta=2.0, gamma=0.5, nll_weight=0.25)
    assert torch.isfinite(loss)
    assert float(loss.item()) > 0.0
    assert {"simpo_loss", "rw", "rl", "margin", "pref_acc", "nll_w"} <= set(m.keys())
    loss.backward()
    grad_sum = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
    assert grad_sum > 0.0
