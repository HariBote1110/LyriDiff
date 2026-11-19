"""Masked (absorbing-state) diffusion: corruption, loss and confidence-ordered sampler.

See markdown/model-spec.md, section 5. Pure tensor functions; no model or tokeniser imports.
"""

import math
from collections.abc import Callable

import torch
import torch.nn.functional as F

from lyridiff.config import MASK_ID, PAD_ID, VOCAB_SIZE, CanvasConfig

# Large negative logit for MASK_ID. Losses and sampling upcast to float32 first, where this fits.
_MASK_LOGIT = -1e9


def _suppress_mask(logits: torch.Tensor) -> torch.Tensor:
    """Return float32 logits with the MASK_ID column set to a large negative value (input untouched)."""
    lg = logits.float()
    is_mask = torch.arange(lg.shape[-1], device=lg.device) == MASK_ID
    return lg.masked_fill(is_mask, _MASK_LOGIT)


def line_positions(
    n_lines: torch.Tensor, n_ctx: torch.Tensor, canvas: CanvasConfig
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (context_pos, target_pos), boolean (B, K * S) masks over the canvas.

    context_pos marks lines k < n_ctx; target_pos marks lines n_ctx <= k < n_lines.
    Empty slots (k >= n_lines) are False in both.
    """
    k = torch.arange(canvas.k_lines, device=n_lines.device)[None, :]
    n = n_lines.reshape(-1, 1)
    c = n_ctx.reshape(-1, 1).to(n_lines.device)
    ctx_line = k < c
    tgt_line = (k >= c) & (k < n)
    S = canvas.slot_len
    return ctx_line.repeat_interleave(S, dim=1), tgt_line.repeat_interleave(S, dim=1)


def sample_context(
    n_lines: torch.Tensor,
    generator: torch.Generator,
    p_none: float = 0.5,
    p_fixed: float = 0.0,
    fixed_lines: int = 16,
) -> torch.Tensor:
    """Per item, the number of clean context lines.

    0 with probability p_none. Otherwise uniform in [1, n_lines - 1], except that with
    probability p_fixed the count is fixed_lines clamped to [1, n_lines - 1] — the
    operating point of sliding-window inference (model-spec 11.4). With p_fixed = 0 no
    extra numbers are drawn, so the generator stream matches the original version.
    """
    B = n_lines.shape[0]
    device = n_lines.device
    u = torch.rand(B, generator=generator).to(device)
    r = torch.rand(B, generator=generator).to(device)
    n = n_lines.to(torch.long)
    choices = (n - 1).clamp(min=0)  # number of values in [1, n - 1]
    c = 1 + torch.floor(r * choices.to(r.dtype)).long()
    c = torch.minimum(c, torch.clamp(n - 1, min=1))
    c = torch.where(choices > 0, c, torch.zeros_like(c))
    c = torch.where(u < p_none, torch.zeros_like(c), c)
    if p_fixed > 0:
        f = torch.rand(B, generator=generator).to(device)
        fixed = torch.clamp(torch.minimum(n - 1, torch.full_like(n, fixed_lines)), min=1)
        use_fixed = (u >= p_none) & (f < p_fixed) & (choices > 0)
        c = torch.where(use_fixed, fixed, c)
    return c


def sample_t(batch: int, generator: torch.Generator, t_min: float = 1e-3) -> torch.Tensor:
    """Stratified noise levels: t_i = (u + i / B) mod 1, mapped to [t_min, 1]. Not shuffled."""
    u = torch.rand(1, generator=generator, dtype=torch.float64).item()
    i = torch.arange(batch, dtype=torch.float64)
    t = torch.remainder(u + i / batch, 1.0)
    return (t_min + (1 - t_min) * t).to(torch.float32)


def corrupt(
    tgt: torch.Tensor, target_pos: torch.Tensor, t: torch.Tensor, generator: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    """Replace each target position by MASK_ID independently with probability t.

    t is either (B,) — one level per item — or (B, L) — one level per position.
    Returns (noisy, masked). Positions outside target_pos are never changed.
    """
    B, Lc = tgt.shape
    u = torch.rand(B, Lc, generator=generator).to(tgt.device)
    levels = t.to(tgt.device)
    if levels.dim() == 1:
        levels = levels[:, None]
    masked = (u < levels) & target_pos
    noisy = torch.where(masked, torch.full_like(tgt, MASK_ID), tgt)
    return noisy, masked


def mdlm_loss(
    logits: torch.Tensor,
    tgt: torch.Tensor,
    masked: torch.Tensor,
    target_pos: torch.Tensor,
    t: torch.Tensor,
) -> dict:
    """Masked-diffusion ELBO-style loss from full (B, L, V) logits. See mdlm_loss_masked."""
    return mdlm_loss_masked(logits[masked], tgt, masked, target_pos, t)


def mdlm_loss_masked(
    logits_masked: torch.Tensor,
    tgt: torch.Tensor,
    masked: torch.Tensor,
    target_pos: torch.Tensor,
    t: torch.Tensor,
) -> dict:
    """Masked-diffusion ELBO-style loss from the logits of the masked positions only.

    logits_masked is (N, V) with N = masked.sum(), rows in masked.nonzero() order (row-major).
    Cross-entropy over masked positions, weighted by 1 / t of its position (t is (B,) per item or (B, L) per position), summed and divided by the number of
    target positions in the whole batch (at least 1). Also returns unweighted CE and accuracy over
    masked positions, both detached (0 if nothing is masked), and the masked count.

    The text-only variants (ce_text, acc_text, n_masked_text) repeat the same unweighted metrics
    but keep only masked positions whose target is not PAD_ID, so padding does not dominate them.
    """
    lg = _suppress_mask(logits_masked)  # (N, V) float32
    zero = torch.zeros((), device=lg.device)
    denom = max(1, int(target_pos.sum()))
    n_masked = int(masked.sum())
    if n_masked == 0:
        # Depends on logits_masked (so backward works) but contributes nothing.
        loss = logits_masked.sum() * 0.0
        return {"loss": loss, "ce": zero, "acc": zero, "n_masked": 0,
                "ce_text": zero, "acc_text": zero, "n_masked_text": 0}

    rows = masked.nonzero(as_tuple=True)[0].to(lg.device)
    tgt_m = tgt[masked].to(lg.device)
    t_all = t.to(device=lg.device, dtype=lg.dtype)
    t_m = t_all[masked.to(lg.device)] if t_all.dim() == 2 else t_all[rows]
    ce = F.cross_entropy(lg, tgt_m, reduction="none")  # (N,)
    loss = (ce / t_m).sum() / denom

    correct = (lg.detach().argmax(dim=-1) == tgt_m).float()
    text = tgt_m != PAD_ID
    n_text = int(text.sum())
    if n_text == 0:
        ce_text, acc_text = zero, zero
    else:
        ce_text = ce.detach()[text].mean()
        acc_text = correct[text].mean()
    return {"loss": loss, "ce": ce.detach().mean(), "acc": correct.mean(), "n_masked": n_masked,
            "ce_text": ce_text, "acc_text": acc_text, "n_masked_text": n_text}


def masked_loss_sums(logits_chunk: torch.Tensor, tgt_chunk: torch.Tensor, t_chunk: torch.Tensor) -> dict:
    """Sums over one chunk of masked positions, so validation can project them in pieces.

    logits_chunk is (n, V); tgt_chunk and t_chunk are (n,) targets and noise levels of the same positions.
    Returns Python numbers with the same definitions as mdlm_loss_masked, before any division:
    loss_num (sum of ce / t), ce_sum, correct, n, and ce_text_sum, correct_text, n_text (non-PAD only).
    """
    lg = _suppress_mask(logits_chunk)  # (n, V) float32
    tgt = tgt_chunk.to(lg.device)
    t = t_chunk.to(device=lg.device, dtype=lg.dtype)
    ce = F.cross_entropy(lg, tgt, reduction="none").detach()
    correct = lg.detach().argmax(dim=-1) == tgt
    text = tgt != PAD_ID
    return {
        "loss_num": float((ce / t).double().sum()),
        "ce_sum": float(ce.double().sum()),
        "correct": int(correct.sum()),
        "n": int(lg.shape[0]),
        "ce_text_sum": float(ce[text].double().sum()),
        "correct_text": int(correct[text].sum()),
        "n_text": int(text.sum()),
    }


def remaining_masks(m_total: int, step: int, steps: int) -> int:
    """Masks left after `step` (1-based) of `steps`: ceil(m_total * cos(pi/2 * step / steps)); 0 at the end."""
    if step >= steps:
        return 0
    return math.ceil(m_total * math.cos(math.pi / 2 * step / steps))


@torch.no_grad()
def sample(
    denoise: Callable[[torch.Tensor], torch.Tensor],
    init: torch.Tensor,
    target_pos: torch.Tensor,
    steps: int = 16,
) -> torch.Tensor:
    """Confidence-ordered masked decoding (Mask-Predict style). Deterministic.

    init holds the clean context (PAD in empty slots); whatever sits at target_pos is replaced
    by MASK_ID. Each step commits the most confident predictions so that remaining_masks(M, n, steps)
    masks remain for each item, where M is that item's initial mask count.
    """
    x = torch.where(target_pos, torch.full_like(init, MASK_ID), init)
    initial = target_pos.sum(dim=1).tolist()

    for n in range(1, steps + 1):
        logits = _suppress_mask(denoise(x.clone()))
        probs = torch.softmax(logits, dim=-1)
        conf, pred = probs.max(dim=-1)
        masked_now = (x == MASK_ID) & target_pos
        for b in range(x.shape[0]):
            masked_pos = masked_now[b].nonzero(as_tuple=True)[0]
            n_commit = masked_pos.numel() - remaining_masks(initial[b], n, steps)
            if n_commit <= 0:
                continue
            order = torch.sort(conf[b, masked_pos], descending=True, stable=True).indices
            chosen = masked_pos[order[:n_commit]]
            x[b, chosen] = pred[b, chosen]
    return x


def sample_line_t(
    n_lines: torch.Tensor,
    n_ctx: torch.Tensor,
    canvas: CanvasConfig,
    t: torch.Tensor,
    generator: torch.Generator,
    prob: float,
    p_clean: float,
    p_full: float,
) -> torch.Tensor:
    """Per-position noise levels (B, K * S) with per-line draws for some items (model-spec 11.4).

    Each item uses per-line levels with probability prob. For such an item, every target
    line (n_ctx <= k < n_lines) independently gets level 0 with probability p_clean
    (a clean line: never masked, no loss), level 1 with probability p_full, and a
    uniform level in (0, 1) otherwise. Context lines, empty slots and the remaining
    items keep the item's scalar t at every position.
    """
    B = n_lines.shape[0]
    device = n_lines.device
    K, S = canvas.k_lines, canvas.slot_len
    use = (torch.rand(B, generator=generator).to(device) < prob)[:, None]  # (B, 1)
    kind = torch.rand(B, K, generator=generator).to(device)
    val = torch.rand(B, K, generator=generator).to(device)
    k = torch.arange(K, device=device)[None, :]
    n = n_lines.reshape(-1, 1).to(device)
    c = n_ctx.reshape(-1, 1).to(device)
    target_line = (k >= c) & (k < n)
    drawn = torch.where(
        kind < p_clean,
        torch.zeros_like(val),
        torch.where(kind < p_clean + p_full, torch.ones_like(val), val),
    )
    base = t.to(device).reshape(-1, 1).expand(B, K)
    line_t = torch.where(use & target_line, drawn, base)
    return line_t.repeat_interleave(S, dim=1)


def corrupt_context(
    tgt: torch.Tensor,
    context_pos: torch.Tensor,
    rate: float,
    generator: torch.Generator,
    vocab: int = VOCAB_SIZE,
) -> torch.Tensor:
    """Return a copy of tgt with context tokens replaced by random vocabulary tokens.

    Each non-PAD token at a context position is replaced with probability rate by a
    token drawn uniformly from the non-special vocabulary (ids >= 6). This stands in
    for the model's own imperfect output, which is what inference actually feeds back
    as context (model-spec 11.4). Positions outside context_pos and PAD tokens are
    never changed; the input tensor is not mutated.
    """
    u = torch.rand(tgt.shape, generator=generator).to(tgt.device)
    repl = torch.randint(6, vocab, tgt.shape, generator=generator).to(tgt.device)
    hit = context_pos & (tgt != PAD_ID) & (u < rate)
    return torch.where(hit, repl, tgt)
