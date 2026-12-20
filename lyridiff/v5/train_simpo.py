"""Reference-free MDLM-SimPO + Full-Corpus MDLM-CE Anchor training for LyriDiff v5.

Designed for 8 GB VRAM (RTX 3070 Ti):
  - Reference-free SimPO margin objective (no second reference model in VRAM).
  - Shared Encoder forward pass between chosen (y_w) and rejected (y_l) in each pair.
  - Interleaved full-corpus MDLM-CE anchor micro-batches to prevent distribution drift.
  - Zero lyrics or song metadata are ever logged.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from lyridiff.shards import Bundle
from lyridiff.v5.data import V5SongWindowDataset, collate_v5
from lyridiff.v5.model import LyriDiffV5, V5Config
from lyridiff.v5.train import evaluate, mdlm_loss, prune_step_ckpts, save_ckpt
from lyridiff.v5.vocab import JA_MASK_ID, JA_PAD_ID


class SimPOPairDataset(Dataset):
    def __init__(self, pt_path: str | Path):
        data = torch.load(pt_path, map_location="cpu", weights_only=False)
        self.meta = data.get("meta", {})
        self.src_ids = data["src_ids"]
        self.src_line_ids = data["src_line_ids"]
        self.yw_ids = data["yw_ids"]
        self.yl_ids = data["yl_ids"]
        self.n_lines = data["n_lines"]
        self.defect_line_mask = data["defect_line_mask"]
        self.k_lines = int(self.defect_line_mask.shape[1])
        self.slot_len = int(self.yw_ids.shape[1] // self.k_lines)

    def __len__(self) -> int:
        return int(self.src_ids.shape[0])

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        return {
            "src_ids": self.src_ids[idx].long(),
            "src_line_ids": self.src_line_ids[idx].long(),
            "yw_ids": self.yw_ids[idx].long(),
            "yl_ids": self.yl_ids[idx].long(),
            "n_lines": self.n_lines[idx].long(),
            "defect_line_mask": self.defect_line_mask[idx].bool(),
        }


def _active_tokens_with_boundary_pad(ids: torch.Tensor, k_lines: int, slot_len: int) -> torch.Tensor:
    """Return bool mask (B, seq) covering non-PAD tokens plus the first PAD token after text in each line."""
    b, seq = ids.shape
    grid = ids.view(b, k_lines, slot_len)
    is_txt = (grid != JA_PAD_ID) & (grid != JA_MASK_ID)
    # First PAD immediately following a text token
    prev_txt = F.pad(is_txt[:, :, :-1], (1, 0), value=False)
    boundary_pad = (grid == JA_PAD_ID) & prev_txt
    # Also include slot 0 if entire line is empty (so omissions get penalized)
    empty_line = ~is_txt.any(dim=-1, keepdim=True)
    slot0 = torch.zeros_like(is_txt)
    slot0[:, :, 0] = True
    return (is_txt | boundary_pad | (empty_line & slot0)).reshape(b, seq)


def simpo_pair_loss(
    model: LyriDiffV5,
    pair: dict[str, torch.Tensor],
    device: torch.device,
    beta: float = 2.0,
    gamma: float = 0.5,
    nll_weight: float = 0.25,
    t_min: float = 0.20,
    t_max: float = 0.85,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute reference-free MDLM-SimPO loss on defective lines with shared Encoder pass."""
    src_ids = pair["src_ids"].to(device, non_blocking=True)
    src_line_ids = pair["src_line_ids"].to(device, non_blocking=True)
    yw_ids = pair["yw_ids"].to(device, non_blocking=True)
    yl_ids = pair["yl_ids"].to(device, non_blocking=True)
    defect_lines = pair["defect_line_mask"].to(device, non_blocking=True)

    b, seq = yw_ids.shape
    slot_len = model.cfg.slot_len
    k_lines = seq // slot_len
    tgt_line_ids = (
        torch.repeat_interleave(torch.arange(k_lines, device=device, dtype=torch.long), slot_len)
        .unsqueeze(0)
        .expand(b, -1)
    )

    def_slot = defect_lines.unsqueeze(-1).expand(b, k_lines, slot_len).reshape(b, seq)
    active_w = _active_tokens_with_boundary_pad(yw_ids, k_lines, slot_len) & def_slot
    active_l = _active_tokens_with_boundary_pad(yl_ids, k_lines, slot_len) & def_slot

    # Sample per-line masking ratio t ~ Uniform(t_min, t_max)
    t_line = torch.empty(b, k_lines, 1, device=device).uniform_(t_min, t_max)
    t_pos = t_line.expand(b, k_lines, slot_len).reshape(b, seq)

    # Coupled uniform draws so y_w and y_l see comparable masking density
    u = torch.rand(b, seq, device=device)
    mask_w = (u < t_pos) & active_w
    mask_l = (u < t_pos) & active_l

    # Guarantee at least 1 masked token per batch element for both w and l
    for bi in range(b):
        if not bool(mask_w[bi].any()):
            cand = active_w[bi].nonzero(as_tuple=True)[0]
            if cand.numel() > 0:
                mask_w[bi, cand[0]] = True
            else:
                mask_w[bi, 0] = True
        if not bool(mask_l[bi].any()):
            cand = active_l[bi].nonzero(as_tuple=True)[0]
            if cand.numel() > 0:
                mask_l[bi, cand[0]] = True
            else:
                mask_l[bi, 0] = True

    # Non-defective lines serve as clean context (y_w) in both branches
    yl_with_clean_ctx = torch.where(def_slot, yl_ids, yw_ids)
    noisy_w = torch.where(mask_w, torch.full_like(yw_ids, JA_MASK_ID), yw_ids)
    noisy_l = torch.where(mask_l, torch.full_like(yl_with_clean_ctx, JA_MASK_ID), yl_with_clean_ctx)

    src_pad_mask = src_ids == model.cfg.en_pad_id
    memory = model.encode(src_ids, src_line_ids, src_pad_mask=src_pad_mask)

    logits_w = model.denoise(
        noisy_w, memory, tgt_line_ids, src_pad_mask=src_pad_mask, src_line_ids=src_line_ids
    )
    logits_l = model.denoise(
        noisy_l, memory, tgt_line_ids, src_pad_mask=src_pad_mask, src_line_ids=src_line_ids
    )

    nll_w = F.cross_entropy(logits_w.view(-1, logits_w.size(-1)), yw_ids.view(-1), reduction="none").view(b, seq)
    nll_l = F.cross_entropy(
        logits_l.view(-1, logits_l.size(-1)), yl_with_clean_ctx.view(-1), reduction="none"
    ).view(b, seq)

    # Length-normalized average log-likelihoods (per example)
    mw_f = mask_w.float()
    ml_f = mask_l.float()
    r_w = -(nll_w * mw_f).sum(dim=1) / mw_f.sum(dim=1).clamp(min=1.0)
    r_l = -(nll_l * ml_f).sum(dim=1) / ml_f.sum(dim=1).clamp(min=1.0)

    margin = r_w - r_l
    simpo_loss = -F.logsigmoid(beta * margin - gamma).mean()
    nll_reg = (-r_w).mean()
    loss = simpo_loss + nll_weight * nll_reg

    return loss, {
        "simpo_loss": float(simpo_loss.item()),
        "rw": float(r_w.mean().item()),
        "rl": float(r_l.mean().item()),
        "margin": float(margin.mean().item()),
        "pref_acc": float((margin > 0).float().mean().item()),
        "nll_w": float(nll_reg.item()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train LyriDiff v5 with MDLM-SimPO + CE Anchor.")
    ap.add_argument("--init-from", required=True)
    ap.add_argument("--init-use-ema", action="store_true")
    ap.add_argument("--pairs-pt", required=True)
    ap.add_argument("--train-bundle", default="data/v5/bundles/lyrics_train_d4")
    ap.add_argument("--val-bundle", default="data/v5/bundles/lyrics_val")
    ap.add_argument("--en-tok", default="data/v5/en_tok/tokenizer.json")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--warmup-steps", type=int, default=100)
    ap.add_argument("--simpo-accum", type=int, default=8, help="SimPO pair micro-batches (B=1) per step")
    ap.add_argument("--ce-accum", type=int, default=8, help="Full-corpus CE anchor micro-batches per step")
    ap.add_argument("--ce-batch-size", type=int, default=2)
    ap.add_argument("--simpo-weight", type=float, default=1.0)
    ap.add_argument("--ce-weight", type=float, default=1.0)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--gamma", type=float, default=0.5)
    ap.add_argument("--nll-weight", type=float, default=0.25)
    ap.add_argument("--cross-lr", type=float, default=2e-5)
    ap.add_argument("--backbone-lr", type=float, default=5e-6)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--pad-weight", type=float, default=0.25)
    ap.add_argument("--en-case-aug-prob", type=float, default=0.30)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--ema-every", type=int, default=4)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--save-every", type=int, default=400)
    ap.add_argument("--keep-ckpts", type=int, default=2)
    ap.add_argument("--log-every", type=int, default=25)
    ap.add_argument("--amp", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--ema-cpu", action="store_true")
    ap.add_argument("--seed", type=int, default=202612)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.amp]

    ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
    cfg = V5Config.from_dict(ck["cfg"])
    model = LyriDiffV5(cfg)
    key = "ema" if (args.init_use_ema and "ema" in ck) else "model"
    model.load_state_dict(ck[key])
    del ck

    model.set_stage(2)
    if args.grad_ckpt:
        model.set_gradient_checkpointing(True)
    model.to(device)

    ema_state: dict[str, torch.Tensor] | None = None
    if args.ema_decay > 0:
        ema_dev = torch.device("cpu") if args.ema_cpu else device
        ema_state = {k: v.detach().to(ema_dev).clone() for k, v in model.state_dict().items()}

    pair_ds = SimPOPairDataset(args.pairs_pt)
    k_lines = pair_ds.k_lines
    slot_len = pair_ds.slot_len
    l_src = int(pair_ds.src_ids.shape[1])

    ce_ds = V5SongWindowDataset(
        Bundle(args.train_bundle),
        k_lines=k_lines,
        slot_len=slot_len,
        l_src=l_src,
        max_lines=cfg.max_lines,
        stride=max(1, k_lines // 2),
        en_tok_path=args.en_tok,
        en_case_aug_prob=args.en_case_aug_prob,
    )
    val_ds = V5SongWindowDataset(
        Bundle(args.val_bundle),
        k_lines=k_lines,
        slot_len=slot_len,
        l_src=l_src,
        max_lines=cfg.max_lines,
        stride=k_lines,
    )

    pair_loader = DataLoader(pair_ds, batch_size=1, shuffle=True, drop_last=False, num_workers=0)
    ce_loader = DataLoader(
        ce_ds,
        batch_size=args.ce_batch_size,
        shuffle=True,
        drop_last=True,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_v5,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=2,
        shuffle=False,
        drop_last=False,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_v5,
    )

    print(
        json.dumps(
            {
                "init_from": args.init_from,
                "pairs": len(pair_ds),
                "ce_windows": len(ce_ds),
                "val_windows": len(val_ds),
                "beta": args.beta,
                "gamma": args.gamma,
                "nll_weight": args.nll_weight,
                "steps": args.steps,
            }
        ),
        flush=True,
    )

    groups = model.param_groups(
        backbone_lr=args.backbone_lr, cross_lr=args.cross_lr, weight_decay=args.weight_decay
    )
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))

    def lr_scale(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(args.warmup_steps, 1))
        prog = float(step - args.warmup_steps) / float(max(args.steps - args.warmup_steps, 1))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    base_lrs = [g["lr"] for g in opt.param_groups]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.jsonl"

    # Initial baseline validation check before step 1
    init_val = evaluate(model, val_loader, device, amp_dtype, args.pad_weight)
    best_val = init_val["tok_ce"]
    init_rec = {"step": 0, "val": {k: round(v, 4) for k, v in init_val.items()}}
    print(json.dumps(init_rec), flush=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(init_rec) + "\n")

    pair_it = iter(pair_loader)
    ce_it = iter(ce_loader)
    t0 = time.perf_counter()
    model.train()

    for step in range(1, args.steps + 1):
        scale = lr_scale(step - 1)
        for g, blr in zip(opt.param_groups, base_lrs):
            g["lr"] = blr * scale

        opt.zero_grad(set_to_none=True)
        s_acc = {"simpo_loss": 0.0, "rw": 0.0, "rl": 0.0, "margin": 0.0, "pref_acc": 0.0, "nll_w": 0.0}
        c_acc = {"loss": 0.0, "tok_ce": 0.0, "pad_ce": 0.0}

        # 1. MDLM-SimPO micro-batches
        for _ in range(args.simpo_accum):
            try:
                pair = next(pair_it)
            except StopIteration:
                pair_it = iter(pair_loader)
                pair = next(pair_it)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                sloss, sm = simpo_pair_loss(
                    model,
                    pair,
                    device,
                    beta=args.beta,
                    gamma=args.gamma,
                    nll_weight=args.nll_weight,
                )
                scaled = (args.simpo_weight * sloss) / max(args.simpo_accum, 1)
            scaled.backward()
            for k in s_acc:
                s_acc[k] += sm[k] / max(args.simpo_accum, 1)

        # 2. Full-corpus MDLM-CE anchor micro-batches
        for _ in range(args.ce_accum):
            try:
                batch = next(ce_it)
            except StopIteration:
                ce_it = iter(ce_loader)
                batch = next(ce_it)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                closs, cm = mdlm_loss(
                    model,
                    batch,
                    device,
                    pad_weight=args.pad_weight,
                    p_no_context=0.5,
                    ctx_fixed_prob=0.5,
                    ctx_fixed_lines=16,
                    ctx_corrupt_rate=0.05,
                    line_t_prob=0.30,
                )
                scaled = (args.ce_weight * closs) / max(args.ce_accum, 1)
            scaled.backward()
            for k in c_acc:
                c_acc[k] += cm[k] / max(args.ce_accum, 1)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if ema_state is not None and (step % max(args.ema_every, 1) == 0 or step == args.steps):
            eff_decay = args.ema_decay ** max(args.ema_every, 1)
            d = min(eff_decay, (1 + step) / (10 + step))
            with torch.no_grad():
                for k, mp in model.state_dict().items():
                    ep = ema_state[k]
                    if ep.is_floating_point():
                        ep.lerp_(mp.detach().to(ep.device, dtype=ep.dtype), 1.0 - d)
                    else:
                        ep.copy_(mp.detach().to(ep.device))

        if step % args.log_every == 0 or step == 1:
            dt = time.perf_counter() - t0
            rec = {
                "step": step,
                "simpo_loss": round(s_acc["simpo_loss"], 4),
                "rw": round(s_acc["rw"], 4),
                "rl": round(s_acc["rl"], 4),
                "margin": round(s_acc["margin"], 4),
                "pref_acc": round(s_acc["pref_acc"], 3),
                "ce_tok": round(c_acc["tok_ce"], 4),
                "ce_pad": round(c_acc["pad_ce"], 4),
                "lr": opt.param_groups[0]["lr"],
                "sec": round(dt, 1),
            }
            print(json.dumps(rec), flush=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

        if step % args.eval_every == 0 or step == args.steps:
            if ema_state is not None:
                backup = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.load_state_dict({k: v.to(device) for k, v in ema_state.items()})
                val_m = evaluate(model, val_loader, device, amp_dtype, args.pad_weight)
                model.load_state_dict({k: v.to(device) for k, v in backup.items()})
                del backup
            else:
                val_m = evaluate(model, val_loader, device, amp_dtype, args.pad_weight)
            rec = {"step": step, "val": {k: round(v, 4) for k, v in val_m.items()}}
            print(json.dumps(rec), flush=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")
            if val_m["tok_ce"] < best_val:
                best_val = val_m["tok_ce"]
                save_ckpt(out_dir / "best.pt", model, None, step, 2, vars(args), ema_state=ema_state)

        if step % args.save_every == 0 or step == args.steps:
            save_ckpt(out_dir / f"step_{step:06d}.pt", model, None, step, 2, vars(args), ema_state=ema_state)
            prune_step_ckpts(out_dir, args.keep_ckpts)


if __name__ == "__main__":
    main()
