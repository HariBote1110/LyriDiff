"""Training loop for LyriDiff v5 (Dual-ModernBERT MDLM).

Supports:
  - Stage 1 (`--stage 1`): Freeze EN/JA ModernBERT backbones, train bridge + Cross-Attention (20.4M params).
  - Stage 2 (`--stage 2`): Unfreeze all 266.2M params with differential LR (`--backbone-lr`, `--cross-lr`).
  - MDLM absorbing-mask cross-entropy loss with `JA_MASK_ID=5` and `JA_PAD_ID=3`,
    pad-slot weighting (`--pad-weight`), `1/t` ELBO weighting (optional `--weight-inv-t`),
    BF16/FP16 AMP, gradient checkpointing, gradient accumulation, cosine LR, CPU/GPU EMA,
    deterministic validation masking, and checkpoint rotation (`--keep-ckpts`).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from lyridiff.shards import Bundle
from lyridiff.v5.data import MixedV5Dataset, V5SongWindowDataset, collate_v5
from lyridiff.v5.model import LyriDiffV5, V5Config
from lyridiff.v5.vocab import JA_MASK_ID, JA_PAD_ID


def _sample_span_mask(
    b: int,
    k_lines: int,
    slot_len: int,
    t_pos: torch.Tensor,
    target_slot: torch.Tensor,
    span_mask_prob: float,
    span_max_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Sample token masks with optional contiguous span masking (2..span_max_len) per example."""
    seq = k_lines * slot_len
    rand = torch.rand(b, seq, device=device)
    masked = (rand < t_pos) & target_slot
    if span_mask_prob <= 0.0 or span_max_len < 2:
        return masked

    use_span = torch.rand(b, device=device) < span_mask_prob
    if not use_span.any():
        return masked

    t_lines = t_pos.view(b, k_lines, slot_len)[:, :, 0]
    tgt_lines = target_slot.view(b, k_lines, slot_len)[:, :, 0]
    span_mask = torch.zeros(b, k_lines, slot_len, dtype=torch.bool, device=device)
    for i in use_span.nonzero(as_tuple=True)[0].tolist():
        for l_idx in tgt_lines[i].nonzero(as_tuple=True)[0].tolist():
            tl = float(t_lines[i, l_idx].item())
            if tl <= 0.0:
                continue
            budget = max(1, int(round(tl * slot_len)))
            covered = 0
            for _ in range(budget):
                if covered >= budget:
                    break
                slen = int(torch.randint(2, span_max_len + 1, (1,), device=device).item())
                start = int(torch.randint(0, max(1, slot_len - slen + 1), (1,), device=device).item())
                span_mask[i, l_idx, start : start + slen] = True
                covered = int(span_mask[i, l_idx].sum().item())
    span_mask_flat = span_mask.reshape(b, seq) & target_slot
    return torch.where(use_span.view(b, 1), span_mask_flat, masked)


def mdlm_loss(
    model: LyriDiffV5,
    batch: dict[str, torch.Tensor],
    device: torch.device,
    pad_weight: float = 0.25,
    t_min: float = 0.05,
    weight_inv_t: bool = False,
    p_no_context: float = 1.0,
    ctx_fixed_prob: float = 0.0,
    ctx_fixed_lines: int = 16,
    ctx_corrupt_rate: float = 0.0,
    line_t_prob: float = 0.0,
    line_t_clean_prob: float = 0.25,
    line_t_full_prob: float = 0.15,
    unlikelihood_weight: float = 0.0,
    low_t_prob: float = 0.0,
    low_t_max: float = 0.35,
    span_mask_prob: float = 0.0,
    span_max_len: int = 5,
    tgt_corrupt_rate: float = 0.0,
    repair_ce_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    src_ids = batch["src_ids"].to(device, non_blocking=True)
    src_line_ids = batch["src_line_ids"].to(device, non_blocking=True)
    tgt_ids = batch["tgt_ids"].to(device, non_blocking=True)
    tgt_line_ids = batch["tgt_line_ids"].to(device, non_blocking=True)
    n_lines = batch["n_lines"].to(device, non_blocking=True)

    b, seq = tgt_ids.shape
    slot_len = model.cfg.slot_len
    k_lines = seq // slot_len

    # Prefix context line counts (0 for standard s1/s2 when p_no_context=1.0)
    n_ctx = torch.zeros(b, dtype=torch.long, device=device)
    if p_no_context < 1.0:
        for i in range(b):
            ni = int(n_lines[i].item())
            if ni <= 1:
                continue
            if torch.rand(1, device=device).item() < p_no_context:
                continue
            if ctx_fixed_prob > 0.0 and ni > ctx_fixed_lines and torch.rand(1, device=device).item() < ctx_fixed_prob:
                n_ctx[i] = ctx_fixed_lines
            else:
                n_ctx[i] = int(torch.randint(1, ni, (1,), device=device).item())

    line_idx = torch.arange(k_lines, device=device).view(1, k_lines, 1)
    context_slot = (line_idx < n_ctx.view(b, 1, 1)).expand(b, k_lines, slot_len).reshape(b, seq)
    target_slot = ((line_idx >= n_ctx.view(b, 1, 1)) & (line_idx < n_lines.view(b, 1, 1))).expand(
        b, k_lines, slot_len
    ).reshape(b, seq)

    # Sample t ~ Uniform(t_min, 1.0) with optional low-t concentration (v5.4) and per-line noise
    t_scalar = torch.empty(b, 1, device=device).uniform_(t_min, 1.0)
    if low_t_prob > 0.0:
        t_low = torch.empty(b, 1, device=device).uniform_(t_min, max(t_min + 1e-3, low_t_max))
        use_low = torch.rand(b, 1, device=device) < low_t_prob
        t_scalar = torch.where(use_low, t_low, t_scalar)

    if line_t_prob > 0.0:
        t_lines = t_scalar.expand(b, k_lines).clone()
        use_line_t = torch.rand(b, device=device) < line_t_prob
        if use_line_t.any():
            u = torch.rand(b, k_lines, device=device)
            t_rand = torch.empty(b, k_lines, device=device).uniform_(t_min, 1.0)
            if low_t_prob > 0.0:
                t_rand_low = torch.empty(b, k_lines, device=device).uniform_(t_min, max(t_min + 1e-3, low_t_max))
                t_rand = torch.where(torch.rand(b, k_lines, device=device) < low_t_prob, t_rand_low, t_rand)
            per_line = torch.where(
                u < line_t_clean_prob,
                torch.zeros_like(t_rand),
                torch.where(u < (line_t_clean_prob + line_t_full_prob), torch.ones_like(t_rand), t_rand),
            )
            t_lines = torch.where(use_line_t.view(b, 1), per_line, t_lines)
            # Ensure at least one target line per example has t > 0
            tgt_line_mask = (torch.arange(k_lines, device=device).view(1, k_lines) >= n_ctx.view(b, 1)) & (
                torch.arange(k_lines, device=device).view(1, k_lines) < n_lines.view(b, 1)
            )
            all_clean = ((t_lines > 0) & tgt_line_mask).sum(dim=1) == 0
            if all_clean.any():
                for i in all_clean.nonzero(as_tuple=True)[0].tolist():
                    c_i = int(n_ctx[i].item())
                    n_i = int(n_lines[i].item())
                    pick = int(torch.randint(c_i, max(c_i + 1, n_i), (1,), device=device).item())
                    t_lines[i, pick] = t_scalar[i, 0]
        t_pos = t_lines.unsqueeze(-1).expand(b, k_lines, slot_len).reshape(b, seq)
    else:
        t_pos = t_scalar.expand(b, seq)

    masked = _sample_span_mask(
        b=b,
        k_lines=k_lines,
        slot_len=slot_len,
        t_pos=t_pos,
        target_slot=target_slot,
        span_mask_prob=span_mask_prob,
        span_max_len=span_max_len,
        device=device,
    )

    # Guarantee at least 1 masked token per example in target slots
    no_mask = masked.sum(dim=1) == 0
    if no_mask.any():
        for i in no_mask.nonzero(as_tuple=True)[0].tolist():
            masked[i, int(n_ctx[i].item()) * slot_len] = True

    tgt_in = tgt_ids.clone()
    if ctx_corrupt_rate > 0.0 and context_slot.any():
        corrupt_mask = context_slot & (tgt_ids != JA_PAD_ID) & (torch.rand(b, seq, device=device) < ctx_corrupt_rate)
        if corrupt_mask.any():
            rand_toks = torch.randint(18, model.cfg.ja_vocab, (b, seq), device=device, dtype=tgt_ids.dtype)
            tgt_in = torch.where(corrupt_mask, rand_toks, tgt_in)

    # v5.4 Edit-Denoising: inject realistic non-mask corruptions into unmasked non-PAD target tokens
    tgt_corrupt_mask = torch.zeros(b, seq, dtype=torch.bool, device=device)
    if tgt_corrupt_rate > 0.0:
        unmasked_txt = target_slot & (~masked) & (tgt_ids != JA_PAD_ID)
        tgt_corrupt_mask = unmasked_txt & (torch.rand(b, seq, device=device) < tgt_corrupt_rate)
        if tgt_corrupt_mask.any():
            mode_u = torch.rand(b, seq, device=device)
            rand_toks = torch.randint(18, model.cfg.ja_vocab, (b, seq), device=device, dtype=tgt_ids.dtype)
            left_nbr = torch.cat([tgt_ids[:, :1], tgt_ids[:, :-1]], dim=1)
            right_nbr = torch.cat([tgt_ids[:, 1:], tgt_ids[:, -1:]], dim=1)
            pos_mod = torch.arange(seq, device=device) % slot_len
            has_left = (pos_mod > 0).unsqueeze(0) & (left_nbr != JA_PAD_ID)
            has_right = (pos_mod < slot_len - 1).unsqueeze(0) & (right_nbr != JA_PAD_ID)
            corrupted = torch.where(
                (mode_u < 0.50) & has_left,
                left_nbr,
                torch.where((mode_u < 0.75) & has_right, right_nbr, rand_toks),
            )
            tgt_in = torch.where(tgt_corrupt_mask, corrupted, tgt_in)

    noisy_tgt = torch.where(masked, torch.full_like(tgt_in, JA_MASK_ID), tgt_in)
    logits = model(src_ids, src_line_ids, noisy_tgt, tgt_line_ids)

    ce = F.cross_entropy(logits.view(-1, logits.size(-1)), tgt_ids.view(-1), reduction="none").view(b, seq)
    is_pad = tgt_ids == JA_PAD_ID
    tok_w = torch.where(is_pad, torch.full_like(ce, pad_weight), torch.ones_like(ce))
    tok_w = tok_w * masked.float()
    if weight_inv_t:
        tok_w = tok_w / t_pos.clamp(min=0.1)

    denom = tok_w.sum().clamp(min=1.0)
    loss = (ce * tok_w).sum() / denom

    repair_ce_val = 0.0
    if repair_ce_weight > 0.0 and tgt_corrupt_mask.any():
        repair_ce = (ce * tgt_corrupt_mask.float()).sum() / tgt_corrupt_mask.float().sum().clamp(min=1.0)
        loss = loss + repair_ce_weight * repair_ce
        repair_ce_val = float(repair_ce.item())

    ul_val = 0.0
    if unlikelihood_weight > 0.0 and seq >= 2:
        pos_idx = torch.arange(seq, device=device)
        non_pad_masked = masked & (~is_pad)
        ul_terms = []
        # Penalize predicting left unmasked non-PAD neighbor within the same line when target differs
        same_l = (pos_idx[1:] % slot_len) != 0
        nbr_l = noisy_tgt[:, :-1]
        valid_l = (
            non_pad_masked[:, 1:]
            & same_l.unsqueeze(0)
            & (nbr_l != JA_MASK_ID)
            & (nbr_l != JA_PAD_ID)
            & (nbr_l != tgt_ids[:, 1:])
        )
        if valid_l.any():
            bl, pl = valid_l.nonzero(as_tuple=True)
            probs_l = F.softmax(logits[bl, pl + 1].float(), dim=-1)
            p_neg_l = probs_l.gather(-1, nbr_l[bl, pl].unsqueeze(-1)).squeeze(-1)
            ul_terms.append(-torch.log((1.0 - p_neg_l).clamp(min=1e-5)))
        # Penalize predicting right unmasked non-PAD neighbor within the same line when target differs
        same_r = ((pos_idx[:-1] + 1) % slot_len) != 0
        nbr_r = noisy_tgt[:, 1:]
        valid_r = (
            non_pad_masked[:, :-1]
            & same_r.unsqueeze(0)
            & (nbr_r != JA_MASK_ID)
            & (nbr_r != JA_PAD_ID)
            & (nbr_r != tgt_ids[:, :-1])
        )
        if valid_r.any():
            br, pr = valid_r.nonzero(as_tuple=True)
            probs_r = F.softmax(logits[br, pr].float(), dim=-1)
            p_neg_r = probs_r.gather(-1, nbr_r[br, pr].unsqueeze(-1)).squeeze(-1)
            ul_terms.append(-torch.log((1.0 - p_neg_r).clamp(min=1e-5)))
        if ul_terms:
            ul_loss = torch.cat(ul_terms).mean()
            loss = loss + unlikelihood_weight * ul_loss
            ul_val = float(ul_loss.item())

    with torch.no_grad():
        non_pad_mask = masked & (~is_pad)
        non_pad_ce = (ce * non_pad_mask.float()).sum() / non_pad_mask.float().sum().clamp(min=1.0)
        pad_mask = masked & is_pad
        pad_ce = (ce * pad_mask.float()).sum() / pad_mask.float().sum().clamp(min=1.0)

    return loss, {
        "loss": float(loss.item()),
        "tok_ce": float(non_pad_ce.item()),
        "pad_ce": float(pad_ce.item()),
        "ul": ul_val,
        "repair_ce": repair_ce_val,
    }


@torch.no_grad()
def evaluate(
    model: LyriDiffV5,
    loader: DataLoader,
    device: torch.device,
    amp_dtype: torch.dtype,
    pad_weight: float,
    max_batches: int = 50,
    eval_seed: int = 12345,
) -> dict[str, float]:
    # Save/restore RNG state so validation masking is 100% deterministic across steps
    cpu_state = torch.random.get_rng_state()
    cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
    torch.manual_seed(eval_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(eval_seed)

    model.eval()
    sums = {"loss": 0.0, "tok_ce": 0.0, "pad_ce": 0.0}
    n = 0
    try:
        for i, batch in enumerate(loader):
            if i >= max_batches:
                break
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                _, m = mdlm_loss(model, batch, device, pad_weight=pad_weight)
            for k in sums:
                sums[k] += m[k]
            n += 1
    finally:
        model.train()
        torch.random.set_rng_state(cpu_state)
        if cuda_state is not None:
            torch.cuda.set_rng_state(cuda_state, device)
    return {k: v / max(n, 1) for k, v in sums.items()}


def save_ckpt(
    path: Path,
    model: LyriDiffV5,
    opt,
    step: int,
    stage: int,
    args_dict: dict,
    ema_state: dict[str, torch.Tensor] | None = None,
):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "cfg": model.cfg.to_dict(),
        "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "optimizer": opt.state_dict() if opt is not None else None,
        "step": step,
        "stage": stage,
        "args": args_dict,
    }
    if ema_state is not None:
        payload["ema"] = {k: v.detach().cpu() for k, v in ema_state.items()}
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def prune_step_ckpts(out_dir: Path, keep: int) -> None:
    if keep <= 0:
        return
    ckpts = sorted(out_dir.glob("step_*.pt"))
    for old in ckpts[:-keep]:
        try:
            old.unlink()
        except OSError:
            pass


def main() -> None:
    ap = argparse.ArgumentParser(description="Train LyriDiff v5 (Dual-ModernBERT MDLM).")
    ap.add_argument("--vocab-map", required=True, help="data/v5/ja_tok_32k/vocab_map.json")
    ap.add_argument("--train-bundle", required=True)
    ap.add_argument("--val-bundle", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--init-from", default=None, help="Optional v5 checkpoint to initialize from (e.g. Stage 1 -> Stage 2)")
    ap.add_argument("--init-use-ema", action="store_true", help="Load EMA weights when initializing from --init-from")
    ap.add_argument("--use-line-bias", action="store_true", help="Enable per-head relative line-distance Cross-Attention bias (v5.1)")
    ap.add_argument("--stage", type=int, choices=[1, 2], default=1)
    ap.add_argument("--k-lines", type=int, default=8)
    ap.add_argument("--slot-len", type=int, default=32)
    ap.add_argument("--l-src", type=int, default=256)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--warmup-steps", type=int, default=500)
    ap.add_argument("--cross-lr", type=float, default=3e-4)
    ap.add_argument("--backbone-lr", type=float, default=3e-5)
    ap.add_argument("--weight-decay", type=float, default=0.01)
    ap.add_argument("--pad-weight", type=float, default=0.25)
    ap.add_argument("--p-no-context", type=float, default=1.0)
    ap.add_argument("--ctx-fixed-prob", type=float, default=0.0)
    ap.add_argument("--ctx-fixed-lines", type=int, default=16)
    ap.add_argument("--ctx-corrupt-rate", type=float, default=0.0)
    ap.add_argument("--line-t-prob", type=float, default=0.0)
    ap.add_argument("--line-t-clean-prob", type=float, default=0.25)
    ap.add_argument("--line-t-full-prob", type=float, default=0.15)
    ap.add_argument("--en-tok", default=None, help="EN tokenizer.json for online case augmentation")
    ap.add_argument("--en-case-aug-prob", type=float, default=0.0, help="Probability of online EN case augmentation")
    ap.add_argument("--aux-bundle", default=None, help="Optional targeted auxiliary bundle to mix into training")
    ap.add_argument("--aux-prob", type=float, default=0.08, help="Sampling probability for --aux-bundle")
    ap.add_argument("--unlikelihood-weight", type=float, default=0.0, help="Adjacent-repeat unlikelihood loss weight")
    ap.add_argument("--low-t-prob", type=float, default=0.0, help="Probability of sampling t from [t_min, low_t_max] (v5.4)")
    ap.add_argument("--low-t-max", type=float, default=0.35, help="Upper bound for low-t sampling (v5.4)")
    ap.add_argument("--span-mask-prob", type=float, default=0.0, help="Probability of contiguous span masking per example (v5.4)")
    ap.add_argument("--span-max-len", type=int, default=5, help="Max contiguous span mask length (v5.4)")
    ap.add_argument("--tgt-corrupt-rate", type=float, default=0.0, help="Non-mask token corruption rate on unmasked target tokens (v5.4)")
    ap.add_argument("--repair-ce-weight", type=float, default=0.0, help="Auxiliary CE weight for repairing corrupted target tokens (v5.4)")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--amp", choices=["bf16", "fp16", "fp32"], default="bf16")
    ap.add_argument("--ema-decay", type=float, default=0.999)
    ap.add_argument("--ema-cpu", action="store_true", help="Store EMA weights on CPU to save ~1.1GB VRAM")
    ap.add_argument("--ema-every", type=int, default=1, help="Update EMA every N steps")
    ap.add_argument("--eval-every", type=int, default=500)
    ap.add_argument("--save-every", type=int, default=2000)
    ap.add_argument("--keep-ckpts", type=int, default=3, help="Keep last N step_*.pt files (0 = keep all)")
    ap.add_argument("--log-every", type=int, default=50)
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    amp_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.amp]
    use_scaler = device.type == "cuda" and args.amp == "fp16"

    if args.init_from:
        ck = torch.load(args.init_from, map_location="cpu", weights_only=False)
        cfg_dict = dict(ck["cfg"])
        upgraded_line_bias = bool(args.use_line_bias and not cfg_dict.get("use_line_bias", False))
        if args.use_line_bias:
            cfg_dict["use_line_bias"] = True
        cfg = V5Config.from_dict(cfg_dict)
        model = LyriDiffV5(cfg)
        key = "ema" if (args.init_use_ema and "ema" in ck) else "model"
        if upgraded_line_bias:
            res = model.load_state_dict(ck[key], strict=False)
            assert res.unexpected_keys == [], f"Unexpected keys: {res.unexpected_keys}"
            assert res.missing_keys == ["denoiser.line_dist_bias"], f"Missing keys: {res.missing_keys}"
            print(f"[v5] warm-started from {args.init_from} ({key}, step={ck.get('step')}) + initialized line_dist_bias", flush=True)
        else:
            model.load_state_dict(ck[key])
            print(f"[v5] initialized from {args.init_from} ({key}, step={ck.get('step')})", flush=True)
        del ck
    else:
        vmap = json.loads(Path(args.vocab_map).read_text(encoding="utf-8"))
        cfg = V5Config(ja_vocab=len(vmap["new_to_old"]), use_line_bias=args.use_line_bias)
        model = LyriDiffV5.from_pretrained(args.vocab_map, cfg=cfg)

    model.set_stage(args.stage)
    if args.grad_ckpt:
        model.set_gradient_checkpointing(True)
    model.to(device)

    ema_state: dict[str, torch.Tensor] | None = None
    if args.ema_decay > 0:
        ema_dev = torch.device("cpu") if args.ema_cpu else device
        ema_state = {k: v.detach().to(ema_dev).clone() for k, v in model.state_dict().items()}

    n_total = sum(p.numel() for p in model.parameters())
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"[v5] stage={args.stage} device={device} total={n_total/1e6:.2f}M "
        f"trainable={n_train/1e6:.2f}M ema_cpu={args.ema_cpu}",
        flush=True,
    )

    primary_ds = V5SongWindowDataset(
        Bundle(args.train_bundle),
        k_lines=args.k_lines,
        slot_len=args.slot_len,
        l_src=args.l_src,
        max_lines=model.cfg.max_lines,
        stride=args.stride,
        en_tok_path=args.en_tok,
        en_case_aug_prob=args.en_case_aug_prob,
    )
    if args.aux_bundle:
        aux_ds = V5SongWindowDataset(
            Bundle(args.aux_bundle),
            k_lines=args.k_lines,
            slot_len=args.slot_len,
            l_src=args.l_src,
            max_lines=model.cfg.max_lines,
            stride=max(1, args.k_lines // 2),
            en_tok_path=args.en_tok,
            en_case_aug_prob=args.en_case_aug_prob,
        )
        train_ds = MixedV5Dataset(primary_ds, aux_ds, aux_prob=args.aux_prob)
        print(f"[v5] aux_bundle={args.aux_bundle} aux_windows={len(aux_ds):,} aux_prob={args.aux_prob}", flush=True)
    else:
        train_ds = primary_ds
    val_ds = V5SongWindowDataset(
        Bundle(args.val_bundle),
        k_lines=args.k_lines,
        slot_len=args.slot_len,
        l_src=args.l_src,
        max_lines=model.cfg.max_lines,
        stride=args.k_lines,
    )
    print(f"[v5] train_windows={len(train_ds):,} val_windows={len(val_ds):,} case_aug={args.en_case_aug_prob} ul_w={args.unlikelihood_weight}", flush=True)

    train_loader = DataLoader(
        train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"), collate_fn=collate_v5,
    )
    val_loader = DataLoader(
        val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False,
        num_workers=args.num_workers, pin_memory=(device.type == "cuda"), collate_fn=collate_v5,
    )

    groups = model.param_groups(
        backbone_lr=args.backbone_lr, cross_lr=args.cross_lr, weight_decay=args.weight_decay
    )
    opt = torch.optim.AdamW(groups, betas=(0.9, 0.95))
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    def lr_scale(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(args.warmup_steps, 1))
        prog = float(step - args.warmup_steps) / float(max(args.steps - args.warmup_steps, 1))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(prog, 1.0)))

    base_lrs = [g["lr"] for g in opt.param_groups]
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train.jsonl"

    it = iter(train_loader)
    t0 = time.perf_counter()
    best_val = float("inf")
    model.train()

    for step in range(1, args.steps + 1):
        scale = lr_scale(step - 1)
        for g, blr in zip(opt.param_groups, base_lrs):
            g["lr"] = blr * scale

        opt.zero_grad(set_to_none=True)
        acc = {"loss": 0.0, "tok_ce": 0.0, "pad_ce": 0.0, "ul": 0.0, "repair_ce": 0.0}
        for _ in range(args.grad_accum):
            try:
                batch = next(it)
            except StopIteration:
                it = iter(train_loader)
                batch = next(it)
            with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                loss, m = mdlm_loss(
                    model,
                    batch,
                    device,
                    pad_weight=args.pad_weight,
                    p_no_context=args.p_no_context,
                    ctx_fixed_prob=args.ctx_fixed_prob,
                    ctx_fixed_lines=args.ctx_fixed_lines,
                    ctx_corrupt_rate=args.ctx_corrupt_rate,
                    line_t_prob=args.line_t_prob,
                    line_t_clean_prob=args.line_t_clean_prob,
                    line_t_full_prob=args.line_t_full_prob,
                    unlikelihood_weight=args.unlikelihood_weight,
                    low_t_prob=args.low_t_prob,
                    low_t_max=args.low_t_max,
                    span_mask_prob=args.span_mask_prob,
                    span_max_len=args.span_max_len,
                    tgt_corrupt_rate=args.tgt_corrupt_rate,
                    repair_ce_weight=args.repair_ce_weight,
                )
                loss = loss / args.grad_accum
            if use_scaler:
                scaler.scale(loss).backward()
            else:
                loss.backward()
            for k in acc:
                acc[k] += m[k] / args.grad_accum

        if use_scaler:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
        else:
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
            gate_abs = float(
                torch.stack([l.cross_gate.detach().abs().mean() for l in model.denoiser.layers if l.has_cross]).mean().item()
            )
            rec = {
                "step": step,
                "loss": round(acc["loss"], 4),
                "tok_ce": round(acc["tok_ce"], 4),
                "pad_ce": round(acc["pad_ce"], 4),
                "ul": round(acc["ul"], 4),
                "repair_ce": round(acc["repair_ce"], 4),
                "gate_abs": round(gate_abs, 5),
                "lr": opt.param_groups[0]["lr"],
                "sec": round(dt, 1),
            }
            if model.denoiser.line_dist_bias is not None:
                lb = model.denoiser.line_dist_bias.detach().mean(dim=0).tolist()
                rec["line_bias"] = [round(v, 3) for v in lb]
            print(json.dumps(rec), flush=True)
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec) + "\n")

        if step % args.eval_every == 0 or step == args.steps:
            if ema_state is not None:
                # Temporarily swap EMA weights into model for eval without extra GPU memory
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
                # Omit optimizer state in best.pt (~2.1GB vs ~4.0GB); step_*.pt retains full optimizer state
                save_ckpt(out_dir / "best.pt", model, None, step, args.stage, vars(args), ema_state=ema_state)

        if step % args.save_every == 0 or step == args.steps:
            save_ckpt(out_dir / f"step_{step:06d}.pt", model, opt, step, args.stage, vars(args), ema_state=ema_state)
            prune_step_ckpts(out_dir, args.keep_ckpts)


if __name__ == "__main__":
    main()
