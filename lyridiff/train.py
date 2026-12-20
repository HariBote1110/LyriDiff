"""Training loop: AdamW, EMA, checkpoints, sentinel files and validation (model-spec section 7).

Data order and masking are pure functions of (seed, step), so a resumed run reproduces a straight run.
"""

import dataclasses
import itertools
import json
import math
import os
import shutil
import time
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from lyridiff.config import VOCAB_SIZE, CanvasConfig, preset
from lyridiff.data import MixedDataset, PairPackDataset, SongWindowDataset, collate
from lyridiff.diffusion import (
    corrupt,
    corrupt_context,
    line_positions,
    masked_loss_sums,
    mdlm_loss_masked,
    sample_context,
    sample_line_t,
    sample_t,
)
from lyridiff.model import LyriDiffModel, set_gradient_checkpointing
from lyridiff.shards import Bundle

VAL_T_GRID = (0.1, 0.3, 0.5, 0.7, 0.9)


@dataclass
class TrainConfig:
    ckpt_dir: str
    train_bundle: str
    total_steps: int
    preset: str = "s195"
    vocab: int = 32000
    k_lines: int = 8
    slot_len: int = 32
    train_mode: str = "songs"
    general_bundle: str | None = None
    mix_general: float = 0.0
    val_bundle: str | None = None
    val_mode: str = "songs"
    init_from: str | None = None
    batch_size: int = 64
    lr: float = 3e-4
    warmup_steps: int = 4000
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    ema_decay: float = 0.9999
    log_every: int = 50
    val_every: int = 2000
    val_batches: int = 50
    ckpt_every: int = 2000
    keep_ckpts: int = 3
    seed: int = 0
    window_stride: int = 0  # 0 = every start line (v1); > 0 = SongWindowDataset stride (songs mode only)
    p_no_context: float = 0.5  # probability that a training example has no context lines
    ctx_fixed_prob: float = 0.0  # with this probability a drawn context has ctx_fixed_lines lines
    ctx_fixed_lines: int = 16
    ctx_corrupt_rate: float = 0.0  # per-token replacement probability for context target tokens
    line_t_prob: float = 0.0  # probability that an example uses per-line noise levels
    line_t_clean_prob: float = 0.15  # per target line under per-line noise: probability of level 0
    line_t_full_prob: float = 0.15  # per target line under per-line noise: probability of level 1
    grad_accum: int = 1
    grad_checkpoint: bool = False
    ema_cpu: bool = False
    ema_every: int = 1
    compile: bool = False
    pad_loss_weight: float = 1.0
    num_workers: int = 0
    device: str = "auto"


def lr_at(step: int, cfg: TrainConfig) -> float:
    """Learning rate for the update numbered `step` (0-based count of completed updates)."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.total_steps - cfg.warmup_steps)
    return cfg.lr * 0.5 * (1 + math.cos(math.pi * progress))


def param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """Decay group: nn.Linear weights. No-decay group: everything else. Each parameter appears once."""
    linear_weights = {id(m.weight) for m in model.modules() if isinstance(m, nn.Linear)}
    decay, no_decay = [], []
    for p in model.parameters():  # de-duplicated, so the tied embedding appears once
        (decay if id(p) in linear_weights else no_decay).append(p)
    return [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]


@torch.no_grad()
def ema_update(ema: dict, model: nn.Module, decay: float) -> None:
    """ema[k] = decay * ema[k] + (1 - decay) * param, for every floating tensor of the state dict."""
    for k, v in model.state_dict().items():
        if v.is_floating_point():
            ema[k].mul_(decay).add_(v.detach().to(ema[k].device), alpha=1 - decay)


def step_generator(seed: int, step: int) -> torch.Generator:
    g = torch.Generator(device="cpu")
    g.manual_seed(seed * 1_000_003 + step)
    return g


def training_batch(
    batch: dict,
    canvas: CanvasConfig,
    generator: torch.Generator,
    p_no_context: float = 0.5,
    *,
    ctx_fixed_prob: float = 0.0,
    ctx_fixed_lines: int = 16,
    ctx_corrupt_rate: float = 0.0,
    line_t_prob: float = 0.0,
    line_t_clean_prob: float = 0.15,
    line_t_full_prob: float = 0.15,
    vocab_size: int = VOCAB_SIZE,
) -> dict:
    """Draw context lines, positions and noise levels, then corrupt the target (model-spec 5.1).

    The context recipe of model-spec 11.4 is off by default; with every option at its
    default, the draws from `generator` — and therefore the returned batch — are
    exactly those of the v2 recipe. Draws happen in a fixed order: context count,
    scalar noise level, per-line noise levels, context corruption, corruption.
    Context corruption changes only the input the model sees; the returned "tgt"
    (the loss target) is always the original batch target. The returned "t" is (B,)
    normally and (B, K * S) per-position levels when line_t_prob > 0. Lines drawn
    at level 0 under per-line noise are clean: they leave target_pos and are never
    masked.
    """
    n_lines = batch["n_lines"]
    n_ctx = sample_context(
        n_lines, generator, p_none=p_no_context, p_fixed=ctx_fixed_prob, fixed_lines=ctx_fixed_lines
    )
    context_pos, target_pos = line_positions(n_lines, n_ctx, canvas)
    t = sample_t(int(n_lines.shape[0]), generator)
    t_out: torch.Tensor = t
    if line_t_prob > 0:
        t_pos = sample_line_t(
            n_lines, n_ctx, canvas, t, generator,
            line_t_prob, line_t_clean_prob, line_t_full_prob,
        )
        target_pos = target_pos & (t_pos > 0)
        t_out = t_pos
    tgt_in = batch["tgt"]
    if ctx_corrupt_rate > 0:
        tgt_in = corrupt_context(tgt_in, context_pos, ctx_corrupt_rate, generator, vocab=vocab_size)
    noisy, masked = corrupt(tgt_in, target_pos, t_out, generator)
    return {
        "src": batch["src"],
        "tgt": batch["tgt"],
        "noisy": noisy,
        "masked": masked,
        "target_pos": target_pos,
        "t": t_out,
    }


def resolve_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_model(cfg: TrainConfig) -> LyriDiffModel:
    canvas = CanvasConfig(k_lines=cfg.k_lines, slot_len=cfg.slot_len)
    return LyriDiffModel(preset(cfg.preset, vocab=cfg.vocab, canvas=canvas))


POSITION_KEYS = ("encoder.pos", "denoiser.pos")


def expand_positions(state: dict, old_k: int, new_k: int, slot_len: int, seed: int) -> dict:
    """Return a copy of `state` with the position embeddings widened from old_k to new_k lines (model-spec 10.3).

    Row k * slot_len + j becomes old[(k % old_k) * slot_len + j] + e[k]. e[k] is zero for k < old_k and,
    for k >= old_k, one N(0, 0.02^2) vector shared by the slot_len positions of line k. The vectors come
    from one generator seeded with `seed`, so the same seed gives the same values for every key.
    Other entries are copied by reference; `state` is not mutated.
    """
    if new_k < old_k:
        raise ValueError(f"cannot shrink k_lines from {old_k} to {new_k}")
    out = dict(state)
    if new_k == old_k:
        return out
    d = state[POSITION_KEYS[0]].shape[1]
    g = torch.Generator().manual_seed(seed)
    e = torch.randn(new_k, d, generator=g, dtype=torch.float32) * 0.02
    e[:old_k] = 0.0
    k_of_row = torch.arange(new_k * slot_len) // slot_len
    src_rows = (k_of_row % old_k) * slot_len + torch.arange(new_k * slot_len) % slot_len
    fresh = (k_of_row >= old_k)[:, None]
    for key in POSITION_KEYS:
        old = state[key]
        if old.shape[0] != old_k * slot_len:
            raise ValueError(f"{key} has {old.shape[0]} rows, expected {old_k * slot_len}")
        gathered = old.index_select(0, src_rows.to(old.device))
        shift = e.repeat_interleave(slot_len, dim=0).to(device=old.device, dtype=old.dtype)
        out[key] = torch.where(fresh.to(old.device), gathered + shift, gathered)
    return out


def _build_dataset(mode: str, bundle_path: str, canvas: CanvasConfig, seed: int, stride: int | None = None):
    if mode == "songs":
        return SongWindowDataset(Bundle(bundle_path), canvas, stride=stride)
    if mode == "pairs":
        return PairPackDataset(Bundle(bundle_path), canvas, seed=seed)
    raise ValueError(f"unknown dataset mode {mode!r}")


def _window_stride(cfg: TrainConfig) -> int | None:
    return cfg.window_stride if cfg.window_stride > 0 else None


def _build_train_dataset(cfg: TrainConfig, canvas: CanvasConfig):
    if cfg.train_mode not in ("songs", "pairs"):
        raise ValueError(f"unknown train_mode {cfg.train_mode!r}")
    primary = _build_dataset(
        cfg.train_mode, cfg.train_bundle, canvas, cfg.seed, stride=_window_stride(cfg)
    )
    if cfg.general_bundle is None:
        return primary
    if cfg.train_mode != "songs":
        raise ValueError("general_bundle is only used with train_mode 'songs'")
    secondary = _build_dataset("pairs", cfg.general_bundle, canvas, cfg.seed)
    return MixedDataset(primary, secondary, ratio=cfg.mix_general, seed=cfg.seed)


class _EpochBatchSampler:
    """Batches [first, last) of one epoch: consecutive slices of a seeded permutation of the indices."""

    def __init__(self, n: int, batch_size: int, seed: int, epoch: int, first: int, last: int):
        g = torch.Generator().manual_seed(seed * 7919 + epoch)
        self._perm = torch.randperm(n, generator=g).tolist()
        self._batch_size = batch_size
        self._first = first
        self._last = last

    def __iter__(self):
        B = self._batch_size
        for b in range(self._first, self._last):
            yield self._perm[b * B : (b + 1) * B]

    def __len__(self) -> int:
        return self._last - self._first


def _update_batches(dataset, cfg: TrainConfig, start: int, total: int, *, pin_memory: bool = False):
    """Yield (step, collated batch) for updates start .. total - 1."""
    spe = len(dataset) // cfg.batch_size
    if spe == 0:
        raise ValueError(f"dataset has {len(dataset)} items, fewer than batch_size={cfg.batch_size}")
    step = start
    while step < total:
        epoch, first = divmod(step, spe)
        last = min(spe, first + (total - step))
        if hasattr(dataset, "set_epoch"):
            dataset.set_epoch(epoch)
        sampler = _EpochBatchSampler(len(dataset), cfg.batch_size, cfg.seed, epoch, first, last)
        loader = DataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=cfg.num_workers,
            collate_fn=collate,
            pin_memory=pin_memory,
        )
        for batch in loader:
            yield step, batch
            step += 1


@torch.no_grad()
def evaluate(
    model, dataset, canvas: CanvasConfig, *, seed: int, batch_size: int, n_batches: int, device,
    max_positions: int = 4096,
) -> dict:
    """Mean validation loss, CE and accuracy over the first n_batches batches and the t grid.

    Masking is seeded per (batch index, t), so the same weights always give the same numbers.
    The vocabulary projection runs over at most max_positions masked positions at a time.
    """
    if hasattr(dataset, "set_epoch"):
        dataset.set_epoch(0)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate)
    dev = torch.device(device)
    is_cuda = dev.type == "cuda"
    was_training = model.training
    model.eval()
    if is_cuda:
        torch.cuda.empty_cache()
    sums = {"loss": 0.0, "ce": 0.0, "acc": 0.0, "ce_text": 0.0, "acc_text": 0.0}
    count = 0
    try:
        for bi, batch in enumerate(itertools.islice(loader, n_batches)):
            n_ctx = torch.zeros_like(batch["n_lines"])
            _, target_pos = line_positions(batch["n_lines"], n_ctx, canvas)
            denom = max(1, int(target_pos.sum()))
            for t_val in VAL_T_GRID:
                gen = torch.Generator().manual_seed(seed + 1000 * bi + int(t_val * 10))
                t = torch.full((batch["tgt"].shape[0],), t_val, dtype=torch.float32)
                noisy, masked = corrupt(batch["tgt"], target_pos, t, gen)
                with _autocast(dev):
                    h = model.forward_hidden(batch["src"].to(device), noisy.to(device))
                rows, cols = masked.to(device).nonzero(as_tuple=True)
                tgt_m = batch["tgt"].to(device)[rows, cols]
                t_m = t.to(device)[rows]
                acc = {"loss_num": 0.0, "ce_sum": 0.0, "correct": 0, "n": 0,
                       "ce_text_sum": 0.0, "correct_text": 0, "n_text": 0}
                for start in range(0, rows.shape[0], max_positions):
                    end = start + max_positions
                    with _autocast(dev):
                        logits = model.denoiser.project(h[rows[start:end], cols[start:end]])
                    part = masked_loss_sums(logits, tgt_m[start:end], t_m[start:end])
                    for k in acc:
                        acc[k] += part[k]
                sums["loss"] += acc["loss_num"] / denom
                sums["ce"] += acc["ce_sum"] / acc["n"] if acc["n"] else 0.0
                sums["acc"] += acc["correct"] / acc["n"] if acc["n"] else 0.0
                sums["ce_text"] += acc["ce_text_sum"] / acc["n_text"] if acc["n_text"] else 0.0
                sums["acc_text"] += acc["correct_text"] / acc["n_text"] if acc["n_text"] else 0.0
                count += 1
    finally:
        model.train(was_training)
    if is_cuda:
        torch.cuda.empty_cache()
    if count == 0:
        raise ValueError("validation dataset yields no batches")
    return {
        "val_loss": sums["loss"] / count,
        "val_ce": sums["ce"] / count,
        "val_acc": sums["acc"] / count,
        "val_ce_text": sums["ce_text"] / count,
        "val_acc_text": sums["acc_text"] / count,
    }


def _autocast(device: torch.device):
    if device.type == "cuda":
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def _save_checkpoint(ckpt_dir: Path, model, ema, optimiser, step: int, cfg: TrainConfig) -> None:
    payload = {
        "model": model.state_dict(),
        "ema": ema,
        "optimiser": optimiser.state_dict(),
        "step": step,
        "config": dataclasses.asdict(cfg),
        "model_config": {
            "preset": cfg.preset,
            "vocab": cfg.vocab,
            "k_lines": cfg.k_lines,
            "slot_len": cfg.slot_len,
        },
    }
    step_path = ckpt_dir / f"step_{step:08d}.pt"
    tmp = ckpt_dir / f".{step_path.name}.tmp"
    torch.save(payload, tmp)
    os.replace(tmp, step_path)

    latest_tmp = ckpt_dir / ".latest.pt.tmp"
    latest_tmp.unlink(missing_ok=True)
    try:
        os.link(step_path, latest_tmp)
    except OSError:
        shutil.copyfile(step_path, latest_tmp)
    os.replace(latest_tmp, ckpt_dir / "latest.pt")

    kept = sorted(ckpt_dir.glob("step_*.pt"))
    for old in kept[: -cfg.keep_ckpts]:
        old.unlink()


def _append_log(ckpt_dir: Path, record: dict) -> None:
    with open(ckpt_dir / "log.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")


def _run(cfg: TrainConfig, ckpt_dir: Path) -> dict:
    if cfg.grad_accum < 1 or cfg.batch_size % cfg.grad_accum != 0:
        raise ValueError(
            f"batch_size ({cfg.batch_size}) must be divisible by grad_accum ({cfg.grad_accum})"
        )
    if cfg.ema_every < 1:
        raise ValueError(f"ema_every ({cfg.ema_every}) must be >= 1")
    device = resolve_device(cfg.device)
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.set_float32_matmul_precision("high")
    ema_device = torch.device("cpu") if cfg.ema_cpu else device
    canvas = CanvasConfig(k_lines=cfg.k_lines, slot_len=cfg.slot_len)

    torch.manual_seed(cfg.seed)
    model = build_model(cfg).to(device)
    if cfg.grad_checkpoint:
        set_gradient_checkpointing(model, True)
    opt_kwargs = dict(lr=cfg.lr, betas=(0.9, 0.98), eps=1e-8)
    if is_cuda:
        opt_kwargs["fused"] = True
    optimiser = torch.optim.AdamW(param_groups(model, cfg.weight_decay), **opt_kwargs)
    ema = {k: v.detach().to(ema_device).clone() for k, v in model.state_dict().items()}

    start, resumed_from = 0, None
    latest = ckpt_dir / "latest.pt"
    if latest.exists():
        ck = torch.load(latest, map_location="cpu" if cfg.ema_cpu else device, weights_only=True)
        model.load_state_dict(ck["model"])
        ema = {k: v.to(ema_device) for k, v in ck["ema"].items()}
        optimiser.load_state_dict(ck["optimiser"])
        if cfg.ema_cpu:
            for st in optimiser.state.values():
                for sk, sv in st.items():
                    if torch.is_tensor(sv):
                        st[sk] = sv.to(device)
        start = int(ck["step"])
        resumed_from = start
    elif cfg.init_from:
        ck = torch.load(cfg.init_from, map_location="cpu" if cfg.ema_cpu else device, weights_only=True)
        model_sd = ck["model"] if "model" in ck else ck["ema"]
        ema_sd = ck["ema"] if "ema" in ck else ck["model"]
        mc = ck.get("model_config")
        if mc is not None:
            if int(mc["slot_len"]) != cfg.slot_len:
                raise ValueError(
                    f"init_from slot_len {mc['slot_len']} differs from slot_len {cfg.slot_len}"
                )
            old_k = int(mc["k_lines"])
            if old_k != cfg.k_lines:
                model_sd = expand_positions(model_sd, old_k, cfg.k_lines, cfg.slot_len, cfg.seed)
                ema_sd = expand_positions(ema_sd, old_k, cfg.k_lines, cfg.slot_len, cfg.seed)
        model.load_state_dict(model_sd)
        ema = {k: v.to(ema_device).clone() for k, v in ema_sd.items()}

    dataset = _build_train_dataset(cfg, canvas)
    val_ds = (
        _build_dataset(cfg.val_mode, cfg.val_bundle, canvas, cfg.seed, stride=_window_stride(cfg))
        if cfg.val_bundle else None
    )
    eval_model = build_model(cfg).to(device) if (val_ds is not None and not cfg.ema_cpu) else None
    micro_bs = cfg.batch_size // cfg.grad_accum
    if cfg.compile:
        enc_fn = torch.compile(model.encoder)
        dec_hidden_fn = torch.compile(model.denoiser.hidden)
    else:
        enc_fn = model.encoder
        dec_hidden_fn = model.denoiser.hidden

    model.train()
    sums = {"loss": 0.0, "ce": 0.0, "acc": 0.0, "ce_text": 0.0, "acc_text": 0.0}
    n_window = 0
    steps_since_ema = 0
    t_run = time.perf_counter()
    t_window = t_run

    for step, batch in _update_batches(dataset, cfg, start, cfg.total_steps, pin_memory=is_cuda):
        lr = lr_at(step, cfg)
        for group in optimiser.param_groups:
            group["lr"] = lr

        mb = training_batch(
            batch, canvas, step_generator(cfg.seed, step),
            p_no_context=cfg.p_no_context,
            ctx_fixed_prob=cfg.ctx_fixed_prob, ctx_fixed_lines=cfg.ctx_fixed_lines,
            ctx_corrupt_rate=cfg.ctx_corrupt_rate,
            line_t_prob=cfg.line_t_prob, line_t_clean_prob=cfg.line_t_clean_prob,
            line_t_full_prob=cfg.line_t_full_prob, vocab_size=cfg.vocab,
        )
        optimiser.zero_grad(set_to_none=True)
        if cfg.grad_accum == 1:
            mb = {k: v.to(device, non_blocking=is_cuda) for k, v in mb.items()}
            with _autocast(device):
                h = dec_hidden_fn(mb["noisy"], enc_fn(mb["src"]))
                logits_masked = model.denoiser.project(h[mb["masked"]])
            out = mdlm_loss_masked(
                logits_masked, mb["tgt"], mb["masked"], mb["target_pos"], mb["t"],
                pad_loss_weight=cfg.pad_loss_weight,
            )
            loss = out["loss"]
            if not math.isfinite(float(loss.detach())):
                raise FloatingPointError("non-finite loss")
            loss.backward()
            step_loss = float(loss.detach())
            step_ce = float(out["ce"])
            step_acc = float(out["acc"])
            step_ce_text = float(out["ce_text"])
            step_acc_text = float(out["acc_text"])
        else:
            denom_total = max(1, int(mb["target_pos"].sum()))
            step_loss = 0.0
            ce_num = acc_num = ce_text_num = acc_text_num = 0.0
            m_total = m_text_total = 0
            for a in range(cfg.grad_accum):
                s = a * micro_bs
                e = s + micro_bs
                sub_denom = max(1, int(mb["target_pos"][s:e].sum()))
                sub = {k: v[s:e].to(device, non_blocking=is_cuda) for k, v in mb.items()}
                with _autocast(device):
                    h = dec_hidden_fn(sub["noisy"], enc_fn(sub["src"]))
                    logits_masked = model.denoiser.project(h[sub["masked"]])
                out = mdlm_loss_masked(
                    logits_masked, sub["tgt"], sub["masked"], sub["target_pos"], sub["t"],
                    pad_loss_weight=cfg.pad_loss_weight,
                )
                scaled = out["loss"] * (sub_denom / denom_total)
                if not math.isfinite(float(scaled.detach())):
                    raise FloatingPointError("non-finite loss")
                scaled.backward()
                step_loss += float(scaled.detach())
                nm = int(out["n_masked"])
                nt = int(out["n_masked_text"])
                ce_num += float(out["ce"]) * nm
                acc_num += float(out["acc"]) * nm
                ce_text_num += float(out["ce_text"]) * nt
                acc_text_num += float(out["acc_text"]) * nt
                m_total += nm
                m_text_total += nt
            step_ce = ce_num / m_total if m_total else 0.0
            step_acc = acc_num / m_total if m_total else 0.0
            step_ce_text = ce_text_num / m_text_total if m_text_total else 0.0
            step_acc_text = acc_text_num / m_text_total if m_text_total else 0.0

        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        optimiser.step()

        done = step + 1
        steps_since_ema += 1
        need_ema = (
            steps_since_ema >= cfg.ema_every
            or done == cfg.total_steps
            or (val_ds is not None and done % cfg.val_every == 0)
            or done % cfg.ckpt_every == 0
        )
        if need_ema:
            ema_update(ema, model, cfg.ema_decay ** steps_since_ema)
            steps_since_ema = 0
        sums["loss"] += step_loss
        sums["ce"] += step_ce
        sums["acc"] += step_acc
        sums["ce_text"] += step_ce_text
        sums["acc_text"] += step_acc_text
        n_window += 1

        if done % cfg.log_every == 0 or done == cfg.total_steps:
            now = time.perf_counter()
            elapsed = max(now - t_window, 1e-9)
            _append_log(ckpt_dir, {
                "step": done,
                "loss": sums["loss"] / n_window,
                "ce": sums["ce"] / n_window,
                "acc": sums["acc"] / n_window,
                "ce_text": sums["ce_text"] / n_window,
                "acc_text": sums["acc_text"] / n_window,
                "lr": lr,
                "tokens_per_s": n_window * cfg.batch_size * canvas.length / elapsed,
                "elapsed_s": now - t_run,
            })
            sums = {"loss": 0.0, "ce": 0.0, "acc": 0.0, "ce_text": 0.0, "acc_text": 0.0}
            n_window = 0
            t_window = now

        if val_ds is not None and (done % cfg.val_every == 0 or done == cfg.total_steps):
            val_bs = micro_bs if cfg.grad_accum > 1 else cfg.batch_size
            val_nb = cfg.val_batches * cfg.grad_accum if cfg.grad_accum > 1 else cfg.val_batches
            if cfg.ema_cpu:
                saved = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                model.load_state_dict({k: v.to(device) for k, v in ema.items()})
                try:
                    stats = evaluate(
                        model, val_ds, canvas,
                        seed=cfg.seed, batch_size=val_bs, n_batches=val_nb, device=device,
                    )
                finally:
                    model.load_state_dict({k: v.to(device) for k, v in saved.items()})
            else:
                eval_model.load_state_dict(ema)
                stats = evaluate(
                    eval_model, val_ds, canvas,
                    seed=cfg.seed, batch_size=val_bs, n_batches=val_nb, device=device,
                )
            _append_log(ckpt_dir, {"step": done, **stats})

        if done % cfg.ckpt_every == 0 or done == cfg.total_steps:
            _save_checkpoint(ckpt_dir, model, ema, optimiser, done, cfg)

    if start >= cfg.total_steps:
        _save_checkpoint(ckpt_dir, model, ema, optimiser, start, cfg)
    (ckpt_dir / "DONE").write_text(str(cfg.total_steps), encoding="utf-8")
    return {"step": cfg.total_steps, "resumed_from": resumed_from}


def train(cfg: TrainConfig) -> dict:
    """Run (or resume) training. Returns {"step": final_step, "resumed_from": int | None}."""
    ckpt_dir = Path(cfg.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "FAIL").unlink(missing_ok=True)
    done = ckpt_dir / "DONE"
    if done.exists():
        return {"step": int(done.read_text(encoding="utf-8").strip()), "resumed_from": None}
    try:
        return _run(cfg, ckpt_dir)
    except Exception as exc:
        (ckpt_dir / "FAIL").write_text(type(exc).__name__, encoding="utf-8")
        raise
