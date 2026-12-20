"""Tests for lyridiff/diffusion.py (see markdown/model-spec.md, section 5)."""

import math

import pytest
import torch

from lyridiff.config import MASK_ID, PAD_ID, CanvasConfig
from lyridiff.diffusion import (
    corrupt,
    corrupt_context,
    line_positions,
    masked_loss_sums,
    mdlm_loss,
    mdlm_loss_masked,
    remaining_masks,
    sample,
    sample_context,
    sample_line_t,
    sample_t,
)

CANVAS = CanvasConfig(k_lines=4, slot_len=5)
S = CANVAS.slot_len
L = CANVAS.length  # 20
V = 20


def _gen(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _lines_to_bool(lines: list[int]) -> torch.Tensor:
    out = torch.zeros(L, dtype=torch.bool)
    for k in lines:
        out[k * S : (k + 1) * S] = True
    return out


def _random_target_pos(g: torch.Generator, batch: int) -> torch.Tensor:
    pos = torch.rand(batch, L, generator=g) < 0.6
    if batch > 2:
        pos[2] = False  # one item without target positions
    pos[0, 0] = True  # ensure items 0 and 1 are non-empty
    pos[1, 3] = True
    return pos


# ---------------------------------------------------------------- line_positions


def test_line_positions_hand_enumerated_cases():
    n_lines = torch.tensor([3, 3, 4, 1, 4, 1])
    n_ctx = torch.tensor([1, 0, 3, 0, 4, 1])
    # (context lines, target lines) for each item, enumerated by hand.
    expected = [
        ([0], [1, 2]),  # 3 lines, 1 context: line 3 is an empty slot
        ([], [0, 1, 2]),  # no context: every real line is a target
        ([0, 1, 2], [3]),  # 4 lines, 3 context
        ([], [0]),  # a single real line, no context
        ([0, 1, 2, 3], []),  # all lines are context, nothing to predict
        ([0], []),  # a single real line used as context
    ]
    ctx, tgt = line_positions(n_lines, n_ctx, CANVAS)
    assert ctx.shape == (6, L) and tgt.shape == (6, L)
    for b, (exp_ctx, exp_tgt) in enumerate(expected):
        assert torch.equal(ctx[b], _lines_to_bool(exp_ctx)), b
        assert torch.equal(tgt[b], _lines_to_bool(exp_tgt)), b


def test_line_positions_context_and_target_never_overlap_and_empty_slots_false():
    n_lines = torch.tensor([1, 2, 3, 4])
    n_ctx = torch.tensor([0, 1, 2, 0])
    ctx, tgt = line_positions(n_lines, n_ctx, CANVAS)
    assert not (ctx & tgt).any()
    for b, n in enumerate(n_lines.tolist()):
        empty = _lines_to_bool(list(range(n, CANVAS.k_lines)))
        assert not ctx[b][empty].any()
        assert not tgt[b][empty].any()


# ---------------------------------------------------------------- sample_context


def test_sample_context_single_line_is_always_zero():
    n = torch.ones(50, dtype=torch.long)
    c = sample_context(n, _gen(0))
    assert torch.equal(c, torch.zeros_like(c))


def test_sample_context_range_and_distribution():
    n = torch.full((4000,), 4, dtype=torch.long)
    c = sample_context(n, _gen(0))
    assert int(c.min()) >= 0 and int(c.max()) <= 3
    frac_zero = float((c == 0).float().mean())
    assert abs(frac_zero - 0.5) < 0.03
    nonzero = set(c[c > 0].tolist())
    assert nonzero == {1, 2, 3}


def test_sample_context_respects_per_item_limits():
    n = torch.tensor([1, 2, 5] * 1000, dtype=torch.long)
    c = sample_context(n, _gen(3))
    assert bool((c <= (n - 1).clamp(min=0)).all())
    assert bool((c >= 0).all())
    assert bool((c[n == 1] == 0).all())


# ---------------------------------------------------------------- sample_t


def test_sample_t_range():
    t = sample_t(64, _gen(0), t_min=1e-3)
    assert t.shape == (64,)
    assert float(t.min()) >= 1e-3
    assert float(t.max()) <= 1.0


def test_sample_t_is_stratified():
    batch, t_min = 8, 1e-3
    t = sample_t(batch, _gen(5), t_min=t_min).double()
    raw = (t - t_min) / (1 - t_min)  # back to the unit interval
    bins = torch.floor(raw * batch).long().clamp(max=batch - 1)
    # exactly one value in each of the B equal sub-intervals, in order i = 0..B-1
    assert sorted(bins.tolist()) == list(range(batch))
    # consecutive values are exactly 1/B apart modulo 1 (before the t_min map)
    diffs = torch.remainder(raw[1:] - raw[:-1], 1.0)
    assert torch.allclose(diffs, torch.full_like(diffs, 1.0 / batch), atol=1e-6)


def test_sample_t_same_seed_same_values():
    a = sample_t(16, _gen(9))
    b = sample_t(16, _gen(9))
    c = sample_t(16, _gen(10))
    assert torch.equal(a, b)
    assert not torch.equal(a, c)


# ---------------------------------------------------------------- corrupt


def test_corrupt_outside_target_unchanged_and_masked_subset_of_target():
    g = _gen(0)
    tgt = torch.randint(6, V, (4, L), generator=g)
    target_pos = torch.rand(4, L, generator=g) < 0.5
    t = torch.tensor([0.2, 0.5, 0.8, 0.9])
    noisy, masked = corrupt(tgt, target_pos, t, _gen(1))
    assert not (masked & ~target_pos).any()
    assert torch.equal(noisy[~target_pos], tgt[~target_pos])
    assert torch.equal(noisy[masked], torch.full_like(noisy[masked], MASK_ID))
    assert torch.equal(noisy[~masked], tgt[~masked])


def test_corrupt_with_t_one_masks_every_target_position_including_pad():
    tgt = torch.full((2, L), 7, dtype=torch.long)
    tgt[:, :5] = PAD_ID  # PAD inside a target line can also be masked
    target_pos = torch.ones(2, L, dtype=torch.bool)
    target_pos[1, 10:] = False
    t = torch.ones(2)
    noisy, masked = corrupt(tgt, target_pos, t, _gen(2))
    assert torch.equal(masked, target_pos)
    assert bool((noisy[target_pos] == MASK_ID).all())
    assert bool((noisy[1, 10:] == 7).all())


def test_corrupt_with_t_min_masks_almost_nothing():
    tgt = torch.full((2, 20), 7, dtype=torch.long)
    target_pos = torch.ones(2, 20, dtype=torch.bool)
    t = torch.full((2,), 1e-3)
    _, masked = corrupt(tgt, target_pos, t, _gen(4))
    assert int(masked.sum()) <= 2


def test_corrupt_empirical_mask_rate_matches_t():
    B, Lc, t_val = 64, 1000, 0.3
    tgt = torch.full((B, Lc), 7, dtype=torch.long)
    target_pos = torch.ones(B, Lc, dtype=torch.bool)
    t = torch.full((B,), t_val)
    _, masked = corrupt(tgt, target_pos, t, _gen(6))
    rate = float(masked.float().mean())
    assert abs(rate - t_val) < 0.01


def test_corrupt_same_seed_same_mask():
    tgt = torch.full((3, L), 7, dtype=torch.long)
    target_pos = torch.ones(3, L, dtype=torch.bool)
    t = torch.tensor([0.1, 0.5, 0.9])
    _, m1 = corrupt(tgt, target_pos, t, _gen(11))
    _, m2 = corrupt(tgt, target_pos, t, _gen(11))
    assert torch.equal(m1, m2)


# ---------------------------------------------------------------- mdlm_loss


def _ref_mdlm(logits, tgt, masked, target_pos, t):
    """Slow reference: explicit Python loops, double precision."""
    B, Lc, Vs = logits.shape
    total, ce_sum, correct, cnt = 0.0, 0.0, 0, 0
    for b in range(B):
        for p in range(Lc):
            if not masked[b, p]:
                continue
            row = [float(logits[b, p, v]) for v in range(Vs)]
            row[MASK_ID] = -1e9
            m = max(row)
            lse = m + math.log(sum(math.exp(x - m) for x in row))
            ce = lse - row[int(tgt[b, p])]
            total += ce / float(t[b])
            ce_sum += ce
            cnt += 1
            if max(range(Vs), key=lambda v: row[v]) == int(tgt[b, p]):
                correct += 1
    denom = max(1, int(target_pos.sum()))
    return {
        "loss": total / denom,
        "ce": ce_sum / cnt if cnt else 0.0,
        "acc": correct / cnt if cnt else 0.0,
        "n_masked": cnt,
    }


def _loss_inputs(seed: int):
    g = _gen(seed)
    B = 3
    logits = torch.randn(B, L, V, generator=g)
    tgt = torch.randint(6, V, (B, L), generator=g)
    target_pos = _random_target_pos(g, B)
    masked = (torch.rand(B, L, generator=g) < 0.5) & target_pos
    masked[0, 0] = True
    t = sample_t(B, g)
    return logits, tgt, masked, target_pos, t


def test_mdlm_loss_matches_slow_reference():
    logits, tgt, masked, target_pos, t = _loss_inputs(0)
    out = mdlm_loss(logits, tgt, masked, target_pos, t)
    ref = _ref_mdlm(logits, tgt, masked, target_pos, t)
    assert float(out["loss"]) == pytest.approx(ref["loss"], rel=1e-5, abs=1e-6)
    assert float(out["ce"]) == pytest.approx(ref["ce"], rel=1e-5, abs=1e-6)
    assert float(out["acc"]) == pytest.approx(ref["acc"], abs=1e-6)
    assert out["n_masked"] == ref["n_masked"]


def test_mdlm_loss_does_not_modify_input_logits():
    logits, tgt, masked, target_pos, t = _loss_inputs(1)
    before = logits.clone()
    mdlm_loss(logits, tgt, masked, target_pos, t)
    assert torch.equal(logits, before)


def test_mdlm_loss_mask_logit_never_wins():
    logits, tgt, masked, target_pos, t = _loss_inputs(2)
    logits[..., MASK_ID] = 1e4  # would dominate if not suppressed
    tgt = tgt.clamp(min=6)  # targets are never the mask token
    out = mdlm_loss(logits, tgt, masked, target_pos, t)
    ref = _ref_mdlm(logits, tgt, masked, target_pos, t)
    assert float(out["ce"]) == pytest.approx(ref["ce"], rel=1e-5, abs=1e-6)
    assert float(out["acc"]) == pytest.approx(ref["acc"], abs=1e-6)
    assert torch.isfinite(out["loss"])


def test_mdlm_loss_nothing_masked_is_zero_and_finite():
    logits, tgt, _, target_pos, t = _loss_inputs(3)
    masked = torch.zeros_like(target_pos)
    out = mdlm_loss(logits, tgt, masked, target_pos, t)
    assert float(out["loss"]) == 0.0
    assert torch.isfinite(out["loss"])
    assert float(out["ce"]) == 0.0
    assert float(out["acc"]) == 0.0
    assert out["n_masked"] == 0


def test_mdlm_loss_gradient_only_at_masked_positions():
    logits, tgt, masked, target_pos, t = _loss_inputs(4)
    logits = logits.clone().requires_grad_(True)
    out = mdlm_loss(logits, tgt, masked, target_pos, t)
    out["loss"].backward()
    grad = logits.grad
    assert grad is not None
    assert bool((grad[~masked] == 0).all())
    assert bool((grad[..., MASK_ID] == 0).all())
    assert bool((grad[masked] != 0).any())


def _ref_text(logits, tgt, masked):
    """Slow reference for the text-only metrics: masked positions whose target is not PAD_ID."""
    B, Lc, Vs = logits.shape
    ce_sum, correct, cnt = 0.0, 0, 0
    for b in range(B):
        for p in range(Lc):
            if not masked[b, p] or int(tgt[b, p]) == PAD_ID:
                continue
            row = [float(logits[b, p, v]) for v in range(Vs)]
            row[MASK_ID] = -1e9
            m = max(row)
            lse = m + math.log(sum(math.exp(x - m) for x in row))
            ce_sum += lse - row[int(tgt[b, p])]
            cnt += 1
            if max(range(Vs), key=lambda v: row[v]) == int(tgt[b, p]):
                correct += 1
    return {
        "ce_text": ce_sum / cnt if cnt else 0.0,
        "acc_text": correct / cnt if cnt else 0.0,
        "n_masked_text": cnt,
    }


def test_mdlm_loss_text_metrics_match_slow_reference_with_pad_targets():
    logits, tgt, masked, target_pos, t = _loss_inputs(6)
    tgt = tgt.clone()
    tgt[:, :4] = PAD_ID  # PAD targets at some positions, non-PAD targets at others
    masked = masked.clone()
    masked[:, :4] = True  # make sure masked PAD targets exist
    out = mdlm_loss(logits, tgt, masked, target_pos, t)
    ref = _ref_text(logits, tgt, masked)
    assert 0 < ref["n_masked_text"] < int(masked.sum())
    assert out["n_masked_text"] == ref["n_masked_text"]
    assert float(out["ce_text"]) == pytest.approx(ref["ce_text"], rel=1e-5, abs=1e-6)
    assert float(out["acc_text"]) == pytest.approx(ref["acc_text"], abs=1e-6)


def test_mdlm_loss_text_metrics_zero_when_all_masked_targets_are_pad():
    logits, tgt, masked, target_pos, t = _loss_inputs(7)
    tgt = torch.full_like(tgt, PAD_ID)
    masked = masked.clone()
    masked[0, 0] = True
    out = mdlm_loss(logits, tgt, masked, target_pos, t)
    assert int(masked.sum()) > 0
    assert out["n_masked_text"] == 0
    assert float(out["ce_text"]) == 0.0
    assert float(out["acc_text"]) == 0.0
    assert torch.isfinite(out["ce_text"]) and torch.isfinite(out["acc_text"])


def test_mdlm_loss_text_metrics_zero_when_nothing_masked():
    logits, tgt, _, target_pos, t = _loss_inputs(8)
    out = mdlm_loss(logits, tgt, torch.zeros_like(target_pos), target_pos, t)
    assert out["n_masked_text"] == 0
    assert float(out["ce_text"]) == 0.0
    assert float(out["acc_text"]) == 0.0


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_mdlm_loss_low_precision_logits_are_finite(dtype):
    logits, tgt, masked, target_pos, t = _loss_inputs(5)
    out = mdlm_loss(logits.to(dtype), tgt, masked, target_pos, t)
    assert torch.isfinite(out["loss"])
    assert torch.isfinite(out["ce"])
    assert torch.isfinite(out["acc"])


# ---------------------------------------------------------------- remaining_masks


@pytest.mark.parametrize("m_total, steps", [(1, 4), (20, 16), (37, 5), (100, 16)])
def test_remaining_masks_monotone_and_zero_at_end(m_total, steps):
    values = [remaining_masks(m_total, n, steps) for n in range(steps + 1)]
    assert all(a >= b for a, b in zip(values, values[1:]))
    assert values[-1] == 0
    assert values[0] == m_total


@pytest.mark.parametrize("m_total, step, steps", [(20, 1, 4), (37, 2, 5), (100, 8, 16), (7, 3, 16)])
def test_remaining_masks_matches_formula(m_total, step, steps):
    expected = math.ceil(m_total * math.cos(math.pi / 2 * step / steps))
    assert remaining_masks(m_total, step, steps) == expected


# ---------------------------------------------------------------- sample


def _random_init(g: torch.Generator, batch: int) -> torch.Tensor:
    return torch.randint(6, V, (batch, L), generator=g)


def _oracle(favoured_fn, snapshots: list):
    """Denoiser that puts high logit on favoured_fn(call_index, x) and records x at each call."""

    def denoise(x: torch.Tensor) -> torch.Tensor:
        snapshots.append(x.clone())
        fav = favoured_fn(len(snapshots) - 1, x)
        logits = torch.zeros(x.shape[0], x.shape[1], V)
        logits.scatter_(-1, fav.unsqueeze(-1), 10.0)
        return logits

    return denoise


def test_sample_recovers_target_and_keeps_context():
    g = _gen(20)
    B = 3
    target = torch.randint(6, V, (B, L), generator=g)
    target_pos = _random_target_pos(g, B)
    init = _random_init(g, B)
    calls: list = []
    out = sample(_oracle(lambda i, x: target, calls), init, target_pos, steps=16)
    assert len(calls) == 16
    assert torch.equal(out[target_pos], target[target_pos])
    assert torch.equal(out[~target_pos], init[~target_pos])
    assert not bool((out == MASK_ID).any())


def test_sample_mask_counts_follow_remaining_masks():
    g = _gen(21)
    B, steps = 3, 6
    target = torch.randint(6, V, (B, L), generator=g)
    target_pos = _random_target_pos(g, B)
    init = _random_init(g, B)
    calls: list = []
    sample(_oracle(lambda i, x: target, calls), init, target_pos, steps=steps)
    M = target_pos.sum(dim=1).tolist()
    assert len(calls) == steps
    for n_done, x in enumerate(calls):
        counts = ((x == MASK_ID) & target_pos).sum(dim=1).tolist()
        assert counts == [remaining_masks(m, n_done, steps) for m in M], n_done


def test_sample_committed_tokens_never_change():
    g = _gen(22)
    B, steps = 2, 8
    target = torch.randint(6, V, (B, L), generator=g)
    target_pos = _random_target_pos(g, B)
    init = _random_init(g, B)
    calls: list = []

    def changing(i, x):
        # predictions change on every call, so a committed token must be protected
        return 6 + (target - 6 + i) % (V - 6)

    out = sample(_oracle(changing, calls), init, target_pos, steps=steps)
    snapshots = calls + [out]
    for prev, nxt in zip(snapshots, snapshots[1:]):
        committed = (prev != MASK_ID) & target_pos
        assert torch.equal(nxt[committed], prev[committed])
    assert not bool((out == MASK_ID).any())


def test_sample_item_without_targets_is_unchanged():
    g = _gen(23)
    B = 2
    target = torch.randint(6, V, (B, L), generator=g)
    target_pos = torch.zeros(B, L, dtype=torch.bool)
    target_pos[1] = _random_target_pos(g, B)[0]
    init = _random_init(g, B)
    init[0, 3] = MASK_ID  # outside target positions: must be returned unchanged
    calls: list = []
    out = sample(_oracle(lambda i, x: target, calls), init, target_pos, steps=4)
    assert torch.equal(out[0], init[0])
    assert torch.equal(out[1][target_pos[1]], target[1][target_pos[1]])


def _single_item_confidence_run(a: torch.Tensor, steps: int):
    """One item, all positions targets; token 6 favoured with logit a[p] (confidence rises with a)."""
    target_pos = torch.ones(1, L, dtype=torch.bool)
    init = torch.full((1, L), 7, dtype=torch.long)
    snapshots: list = []

    def denoise(x):
        snapshots.append(x.clone())
        logits = torch.zeros(1, L, V)
        logits[0, :, 6] = a
        return logits

    out = sample(denoise, init, target_pos, steps=steps)
    return snapshots + [out]


def test_sample_commits_most_confident_positions_first():
    g = _gen(24)
    a = (torch.randperm(L, generator=g).float() * 0.1) + 1.0  # distinct confidences
    steps = 4
    snaps = _single_item_confidence_run(a, steps)
    for k in range(steps):
        before = snaps[k][0]
        after = snaps[k + 1][0]
        masked_before = (before == MASK_ID).nonzero(as_tuple=True)[0]
        committed = masked_before[(after[masked_before] != MASK_ID)]
        n_commit = committed.numel()
        top = torch.argsort(a[masked_before], descending=True)[:n_commit]
        assert set(committed.tolist()) == set(masked_before[top].tolist()), k


def test_sample_ties_commit_lower_positions_first():
    steps = 4
    a = torch.full((L,), 1.0)
    snaps = _single_item_confidence_run(a, steps)
    first_after = snaps[1][0]
    n_commit = L - remaining_masks(L, 1, steps)
    committed = (first_after != MASK_ID).nonzero(as_tuple=True)[0]
    assert committed.tolist() == list(range(n_commit))


# ---------------------------------------------------------------- mdlm_loss_masked

_METRIC_KEYS = ("loss", "ce", "acc", "ce_text", "acc_text")
_COUNT_KEYS = ("n_masked", "n_masked_text")


def _assert_same_loss_dict(a: dict, b: dict) -> None:
    for k in _METRIC_KEYS:
        assert float(a[k]) == pytest.approx(float(b[k]), rel=1e-5, abs=1e-6), k
    for k in _COUNT_KEYS:
        assert int(a[k]) == int(b[k]), k


@pytest.mark.parametrize("seed", [0, 1, 6])
@pytest.mark.parametrize("chunk", [1, 3, 7, 10**6])
def test_masked_loss_sums_over_chunks_equal_mdlm_loss_masked(seed, chunk):
    logits, tgt, masked, target_pos, t = _loss_inputs(seed)
    if seed == 6:
        tgt = tgt.clone()
        tgt[:, :4] = PAD_ID
        masked = masked.clone()
        masked[:, :4] = True
    rows, cols = masked.nonzero(as_tuple=True)
    lg, tg, tt = logits[rows, cols], tgt[rows, cols], t[rows]
    total: dict = {}
    for start in range(0, lg.shape[0], chunk):
        part = masked_loss_sums(lg[start:start + chunk], tg[start:start + chunk], tt[start:start + chunk])
        for k, v in part.items():
            total[k] = total.get(k, 0.0) + v
    ref = mdlm_loss_masked(logits[masked], tgt, masked, target_pos, t)
    denom = max(1, int(target_pos.sum()))
    assert total["n"] == int(ref["n_masked"])
    assert total["n_text"] == int(ref["n_masked_text"])
    assert total["loss_num"] / denom == pytest.approx(float(ref["loss"]), rel=1e-5, abs=1e-6)
    assert total["ce_sum"] / total["n"] == pytest.approx(float(ref["ce"]), rel=1e-5, abs=1e-6)
    assert total["correct"] / total["n"] == pytest.approx(float(ref["acc"]), rel=1e-5, abs=1e-6)
    if total["n_text"] > 0:
        assert total["ce_text_sum"] / total["n_text"] == pytest.approx(float(ref["ce_text"]), rel=1e-5, abs=1e-6)
        assert total["correct_text"] / total["n_text"] == pytest.approx(float(ref["acc_text"]), rel=1e-5, abs=1e-6)


@pytest.mark.parametrize("seed", [0, 1, 2, 3])
def test_mdlm_loss_masked_equals_full_loss_on_masked_rows(seed):
    logits, tgt, masked, target_pos, t = _loss_inputs(seed)
    full = mdlm_loss(logits, tgt, masked, target_pos, t)
    part = mdlm_loss_masked(logits[masked], tgt, masked, target_pos, t)
    _assert_same_loss_dict(part, full)


def test_mdlm_loss_masked_equals_full_loss_with_pad_targets():
    logits, tgt, masked, target_pos, t = _loss_inputs(6)
    tgt = tgt.clone()
    tgt[:, :4] = PAD_ID
    masked = masked.clone()
    masked[:, :4] = True
    full = mdlm_loss(logits, tgt, masked, target_pos, t)
    part = mdlm_loss_masked(logits[masked], tgt, masked, target_pos, t)
    assert 0 < int(part["n_masked_text"]) < int(part["n_masked"])
    _assert_same_loss_dict(part, full)


def test_mdlm_loss_masked_equals_full_loss_when_all_masked_targets_are_pad():
    logits, tgt, masked, target_pos, t = _loss_inputs(7)
    tgt = torch.full_like(tgt, PAD_ID)
    masked = masked.clone()
    masked[0, 0] = True
    full = mdlm_loss(logits, tgt, masked, target_pos, t)
    part = mdlm_loss_masked(logits[masked], tgt, masked, target_pos, t)
    assert int(part["n_masked_text"]) == 0
    assert float(part["ce_text"]) == 0.0 and float(part["acc_text"]) == 0.0
    _assert_same_loss_dict(part, full)


def test_mdlm_loss_masked_nothing_masked_is_zero_and_finite():
    logits, tgt, _, target_pos, t = _loss_inputs(3)
    masked = torch.zeros_like(target_pos)
    logits = logits.clone().requires_grad_(True)
    out = mdlm_loss_masked(logits[masked], tgt, masked, target_pos, t)
    assert float(out["loss"]) == 0.0
    assert torch.isfinite(out["loss"])
    assert out["n_masked"] == 0 and out["n_masked_text"] == 0
    for k in ("ce", "acc", "ce_text", "acc_text"):
        assert float(out[k]) == 0.0, k
    out["loss"].backward()  # depends on the (empty) logits, so backward must not fail


def test_mdlm_loss_masked_gradient_matches_full_path():
    logits, tgt, masked, target_pos, t = _loss_inputs(4)
    full_logits = logits.clone().requires_grad_(True)
    mdlm_loss(full_logits, tgt, masked, target_pos, t)["loss"].backward()

    part_logits = logits.clone().requires_grad_(True)
    out = mdlm_loss_masked(part_logits[masked], tgt, masked, target_pos, t)
    out["loss"].backward()
    assert part_logits.grad is not None
    assert torch.allclose(part_logits.grad, full_logits.grad, rtol=1e-5, atol=1e-7)
    assert bool((part_logits.grad[~masked] == 0).all())
    assert bool((part_logits.grad[..., MASK_ID] == 0).all())
    assert bool((part_logits.grad[masked] != 0).any())


# ------------------------------------------------- context recipe (model-spec 11.4)


def _reference_sample_context_v2(n_lines, generator, p_none):
    """The original two-draw implementation, kept here as the regression reference."""
    B = n_lines.shape[0]
    device = n_lines.device
    u = torch.rand(B, generator=generator).to(device)
    r = torch.rand(B, generator=generator).to(device)
    n = n_lines.to(torch.long)
    choices = (n - 1).clamp(min=0)
    c = 1 + torch.floor(r * choices.to(r.dtype)).long()
    c = torch.minimum(c, torch.clamp(n - 1, min=1))
    c = torch.where(choices > 0, c, torch.zeros_like(c))
    return torch.where(u < p_none, torch.zeros_like(c), c)


def test_sample_context_defaults_match_v2_reference():
    n = torch.tensor([1, 2, 5, 8, 64] * 40)
    for seed in range(5):
        expected = _reference_sample_context_v2(n, _gen(seed), 0.5)
        assert torch.equal(expected, sample_context(n, _gen(seed)))


def test_sample_context_fixed_lines():
    n = torch.full((2000,), 64, dtype=torch.long)
    c = sample_context(n, _gen(0), p_none=0.0, p_fixed=1.0, fixed_lines=16)
    assert bool((c == 16).all())
    n10 = torch.full((500,), 10, dtype=torch.long)
    c10 = sample_context(n10, _gen(0), p_none=0.0, p_fixed=1.0, fixed_lines=16)
    assert bool((c10 == 9).all()), "the fixed count clamps to n_lines - 1"
    n1 = torch.ones(50, dtype=torch.long)
    assert torch.equal(
        sample_context(n1, _gen(0), p_none=0.0, p_fixed=1.0), torch.zeros_like(n1)
    )


def test_sample_context_fixed_fraction():
    n = torch.full((6000,), 64, dtype=torch.long)
    c = sample_context(n, _gen(1), p_none=0.0, p_fixed=0.5, fixed_lines=16)
    frac_fixed = float((c == 16).float().mean())
    assert abs(frac_fixed - 0.5) < 0.03
    rest = c[c != 16]
    assert int(rest.min()) >= 1 and int(rest.max()) <= 63


def test_corrupt_per_position_t():
    g = _gen(5)
    tgt = torch.randint(6, V, (3, L), generator=g)
    target = torch.ones(3, L, dtype=torch.bool)
    noisy, masked = corrupt(tgt, target, torch.zeros(3, L), _gen(0))
    assert not bool(masked.any()) and torch.equal(noisy, tgt)
    noisy, masked = corrupt(tgt, target, torch.ones(3, L), _gen(0))
    assert bool(masked.all()) and bool((noisy == MASK_ID).all())
    t_pos = torch.zeros(3, L)
    t_pos[:, : L // 2] = 1.0
    noisy, masked = corrupt(tgt, target, t_pos, _gen(0))
    assert bool(masked[:, : L // 2].all()) and not bool(masked[:, L // 2 :].any())
    assert torch.equal(noisy[:, L // 2 :], tgt[:, L // 2 :])


def test_mdlm_loss_masked_per_position_t_matches_broadcast():
    g = _gen(7)
    B = 3
    logits = torch.randn(B, L, V, generator=g)
    tgt = torch.randint(0, V, (B, L), generator=g)
    target = _random_target_pos(g, B)
    masked = target & (torch.rand(B, L, generator=g) < 0.5)
    assert bool(masked.any())
    t = torch.rand(B, generator=g) + 0.05
    a = mdlm_loss_masked(logits[masked], tgt, masked, target, t)
    t_pos = t[:, None].expand(B, L).contiguous()
    b = mdlm_loss_masked(logits[masked], tgt, masked, target, t_pos)
    assert float(a["loss"]) == pytest.approx(float(b["loss"]))
    assert float(a["ce"]) == pytest.approx(float(b["ce"]))
    assert a["n_masked"] == b["n_masked"]


def test_sample_line_t_levels_and_fractions():
    n_lines = torch.full((2000,), CANVAS.k_lines, dtype=torch.long)
    n_ctx = torch.zeros(2000, dtype=torch.long)
    t = torch.full((2000,), 0.42)
    out = sample_line_t(n_lines, n_ctx, CANVAS, t, _gen(0), prob=1.0, p_clean=0.15, p_full=0.15)
    assert out.shape == (2000, L)
    again = sample_line_t(n_lines, n_ctx, CANVAS, t, _gen(0), prob=1.0, p_clean=0.15, p_full=0.15)
    assert torch.equal(out, again), "same seed must give the same levels"
    by_line = out.reshape(2000, CANVAS.k_lines, S)
    assert bool((by_line == by_line[:, :, :1]).all()), "levels are constant within a line"
    line_levels = by_line[:, :, 0].reshape(-1)
    frac_clean = float((line_levels == 0).float().mean())
    frac_full = float((line_levels == 1).float().mean())
    assert abs(frac_clean - 0.15) < 0.02
    assert abs(frac_full - 0.15) < 0.02


def test_sample_line_t_keeps_scalar_outside_target_lines():
    n_lines = torch.tensor([4, 3, 1, 2])
    n_ctx = torch.tensor([1, 0, 0, 2])
    t = torch.tensor([0.3, 0.6, 0.9, 0.45])
    out = sample_line_t(n_lines, n_ctx, CANVAS, t, _gen(0), prob=0.0, p_clean=0.15, p_full=0.15)
    assert torch.equal(out, t[:, None].expand(4, L))
    out = sample_line_t(n_lines, n_ctx, CANVAS, t, _gen(0), prob=1.0, p_clean=0.15, p_full=0.15)
    ctx_pos, _ = line_positions(n_lines, n_ctx, CANVAS)
    real = torch.zeros(4, L, dtype=torch.bool)
    for b in range(4):
        real[b, : int(n_lines[b]) * S] = True
    outside = ctx_pos | ~real
    assert torch.equal(out[outside], t[:, None].expand(4, L)[outside])


def test_corrupt_context_only_touches_context_non_pad():
    g = _gen(3)
    tgt = torch.randint(6, 32000, (64, L), generator=g)
    tgt[0, :3] = PAD_ID
    ctx = torch.zeros(64, L, dtype=torch.bool)
    ctx[:, : 2 * S] = True  # the first two lines are context
    out = corrupt_context(tgt, ctx, 1.0, _gen(0))
    assert torch.equal(out[~ctx], tgt[~ctx])
    assert torch.equal(out[tgt == PAD_ID], tgt[tgt == PAD_ID])
    region = ctx & (tgt != PAD_ID)
    changed = out[region] != tgt[region]
    assert float(changed.float().mean()) > 0.99
    assert bool((out[region] >= 6).all()), "replacements are non-special tokens"
    again = corrupt_context(tgt, ctx, 1.0, _gen(0))
    assert torch.equal(out, again)
    untouched = corrupt_context(tgt, ctx, 0.0, _gen(0))
    assert torch.equal(untouched, tgt)


def test_sample_margin_prefers_clear_gap_over_close_tie():
    init = torch.full((1, 4), PAD_ID, dtype=torch.long)
    target_pos = torch.ones(1, 4, dtype=torch.bool)
    seen_steps = []

    def denoise(x):
        seen_steps.append(x.clone())
        logits = torch.full((1, 4, V), -10.0)
        # Pos 0, 2, 3: top1=6 (logit 3.0), top2=7 (logit 2.9) -> high prob, tiny margin
        for p in (0, 2, 3):
            logits[0, p, 6] = 3.0
            logits[0, p, 7] = 2.9
        # Pos 1: top1=8 (logit 2.5), top2=9 (logit 0.0) -> lower peak logit, huge margin
        logits[0, 1, 8] = 2.5
        logits[0, 1, 9] = 0.0
        return logits

    out = sample(denoise, init, target_pos, steps=2, confidence="margin")
    assert len(seen_steps) == 2
    # After step 1 (M=4, remaining=3 -> 1 commit), pos 1 (largest margin) is committed.
    assert int(seen_steps[1][0, 1]) == 8
    assert int(seen_steps[1][0, 0]) == MASK_ID
    assert int(out[0, 0]) == 6 and int(out[0, 1]) == 8


def test_sample_pad_first_commits_high_conf_pad_on_step1():
    init = torch.full((1, 6), PAD_ID, dtype=torch.long)
    target_pos = torch.ones(1, 6, dtype=torch.bool)
    seen = []

    def denoise(x):
        seen.append(x.clone())
        logits = torch.full((1, 6, V), -10.0)
        # Positions 4, 5 are strongly PAD_ID; positions 0..3 are text tokens 6..9.
        logits[0, 0, 6] = 5.0
        logits[0, 1, 7] = 4.0
        logits[0, 2, 8] = 3.0
        logits[0, 3, 9] = 2.0
        logits[0, 4, PAD_ID] = 10.0
        logits[0, 5, PAD_ID] = 10.0
        return logits

    out = sample(denoise, init, target_pos, steps=2, pad_first=True)
    # Step 1 commits PADs (4, 5) + 1 of 4 text tokens (pos 0).
    assert int(seen[1][0, 4]) == PAD_ID
    assert int(seen[1][0, 5]) == PAD_ID
    assert int(seen[1][0, 0]) == 6
    assert int(seen[1][0, 1]) == MASK_ID
    assert out[0].tolist() == [6, 7, 8, 9, PAD_ID, PAD_ID]


def test_sample_remask_steps_refines_low_confidence_positions():
    init = torch.full((1, 2), PAD_ID, dtype=torch.long)
    target_pos = torch.tensor([[True, True]])

    def denoise(x):
        logits = torch.full((1, 2, V), -10.0)
        if int(x[0, 0]) == MASK_ID and int(x[0, 1]) == MASK_ID:
            logits[0, 0, 6] = 5.0
            logits[0, 1, 7] = 1.0
            logits[0, 1, 8] = 0.8  # low confidence on pos 1 initially
        elif int(x[0, 0]) == 6 and int(x[0, 1]) == 7:
            # Evaluation pass: pos 1 has low confidence for token 7
            logits[0, 0, 6] = 8.0
            logits[0, 1, 9] = 6.0
            logits[0, 1, 7] = -2.0
        else:
            # Refill pass when pos 1 is remasked
            logits[0, 0, 6] = 8.0
            logits[0, 1, 9] = 6.0
        return logits

    base = sample(denoise, init, target_pos, steps=1, remask_steps=0)
    refined = sample(denoise, init, target_pos, steps=1, remask_steps=1, remask_ratio=0.5)
    assert base[0].tolist() == [6, 7]
    assert refined[0].tolist() == [6, 9]


def test_sample_no_repeat_adjacent_avoids_duplicate_neighbor_token():
    init = torch.full((1, 4), PAD_ID, dtype=torch.long)
    target_pos = torch.ones(1, 4, dtype=torch.bool)

    def denoise(x):
        logits = torch.full((1, 4, V), -10.0)
        logits[0, 0, 6] = 10.0  # committed on step 1
        # Pos 1 prefers token 6 slightly over token 7, which would duplicate pos 0.
        logits[0, 1, 6] = 3.0
        logits[0, 1, 7] = 2.0
        logits[0, 2, 8] = 3.0
        logits[0, 3, 9] = 3.0
        return logits

    plain = sample(denoise, init, target_pos, steps=2, no_repeat_adjacent=False)
    dedup = sample(denoise, init, target_pos, steps=2, no_repeat_adjacent=True)
    assert plain[0].tolist() == [6, 6, 8, 9]
    assert dedup[0].tolist() == [6, 7, 8, 9]


def test_sample_return_confidence_returns_tuple():
    init = torch.full((1, 2), PAD_ID, dtype=torch.long)
    target_pos = torch.tensor([[True, False]])

    def denoise(x):
        logits = torch.full((1, 2, V), -10.0)
        logits[0, 0, 6] = 5.0
        return logits

    out, conf = sample(denoise, init, target_pos, steps=1, return_confidence=True)
    assert out[0].tolist() == [6, PAD_ID]
    assert float(conf[0, 0]) > 0.9
    assert float(conf[0, 1]) == 0.0


def test_sample_remask_protects_specified_token_ids():
    init = torch.full((1, 3), PAD_ID, dtype=torch.long)
    target_pos = torch.tensor([[True, True, True]])

    def denoise(x):
        logits = torch.full((1, 3, V), -10.0)
        if (x == MASK_ID).all():
            logits[0, 0, 10] = 5.0
            logits[0, 1, 7] = 5.0
            logits[0, 2, 11] = 5.0
        elif not (x == MASK_ID).any():
            logits[0, 0, 12] = 6.0
            logits[0, 0, 10] = -2.0
            logits[0, 1, 8] = 4.0
            logits[0, 1, 7] = 1.0
            logits[0, 2, 13] = 6.0
            logits[0, 2, 11] = -2.0
        else:
            logits[0, :, 9] = 8.0
        return logits

    unprotected = sample(denoise, init, target_pos, steps=1, remask_steps=1, remask_ratio=0.7)
    assert unprotected[0].tolist() == [9, 7, 9]

    protected = sample(
        denoise, init, target_pos, steps=1, remask_steps=1, remask_ratio=0.7, protected_ids={10, 11}
    )
    assert protected[0].tolist() == [10, 9, 11]


def test_sample_remask_threshold_skips_confident_tokens_and_stops_early():
    init = torch.full((1, 2), PAD_ID, dtype=torch.long)
    target_pos = torch.tensor([[True, True]])
    calls = 0

    def denoise(x):
        nonlocal calls
        calls += 1
        logits = torch.full((1, 2, V), -10.0)
        # Both positions have > 0.99 confidence for tokens 6 and 7
        logits[0, 0, 6] = 10.0
        logits[0, 1, 7] = 10.0
        return logits

    out = sample(
        denoise, init, target_pos, steps=1, remask_steps=3, remask_ratio=0.5, remask_threshold=0.8
    )
    assert out[0].tolist() == [6, 7]
    # 1 initial step + 1 eval pass that detects nothing below threshold and breaks early (no refill)
    assert calls == 2


def test_sample_remask_non_adjacent_never_remasks_neighbors_and_prioritizes_dups():
    init = torch.full((1, 4), PAD_ID, dtype=torch.long)
    target_pos = torch.ones(1, 4, dtype=torch.bool)
    remask_snapshots = []

    def denoise(x):
        if (x == MASK_ID).any() and not (x == MASK_ID).all():
            remask_snapshots.append(x.clone())
        logits = torch.full((1, 4, V), -10.0)
        if (x == MASK_ID).all():
            # Initial pass produces adjacent dup [6, 6, 8, 9]
            logits[0, 0, 6] = 5.0
            logits[0, 1, 6] = 5.0
            logits[0, 2, 8] = 5.0
            logits[0, 3, 9] = 5.0
        elif not (x == MASK_ID).any():
            # Eval pass: pos 0 & pos 1 both moderate prob, pos 2 slightly lower,
            # but pos 1 duplicates pos 0 so its rank score is 0.25x and gets picked first.
            logits[0, 0, 6] = 1.0
            logits[0, 0, 7] = 0.0
            logits[0, 1, 6] = 1.0
            logits[0, 1, 7] = 0.0
            logits[0, 2, 8] = 0.8
            logits[0, 2, 9] = 0.0
            logits[0, 3, 9] = 1.2
            logits[0, 3, 10] = 0.0
        else:
            # Refill pass: fix remasked pos 1 -> 7, pos 3 -> 10
            logits[0, 0, 6] = 8.0
            logits[0, 1, 7] = 8.0
            logits[0, 2, 8] = 8.0
            logits[0, 3, 10] = 8.0
        return logits

    out = sample(
        denoise,
        init,
        target_pos,
        steps=1,
        remask_steps=1,
        remask_ratio=0.75,
        remask_non_adjacent=True,
    )
    assert len(remask_snapshots) == 1
    masked_pos = (remask_snapshots[0][0] == MASK_ID).nonzero(as_tuple=True)[0].tolist()
    # Pos 1 (dup) picked first, blocking 0 and 2, so only 1 and 3 can be remasked together.
    assert masked_pos == [1, 3]
    assert out[0].tolist() == [6, 7, 8, 10]


def test_sample_remask_text_only_ignores_high_conf_pad_in_budget():
    # 2 text tokens + 8 PAD tokens = 10 target positions.
    # With remask_text_only=True and remask_ratio=0.5, k_remask = round(2 * 0.5) = 1 (not 5!).
    init = torch.full((1, 10), PAD_ID, dtype=torch.long)
    target_pos = torch.ones(1, 10, dtype=torch.bool)
    remask_counts = []

    def denoise(x):
        if (x == MASK_ID).any() and not (x == MASK_ID).all():
            remask_counts.append(int((x == MASK_ID).sum()))
        logits = torch.full((1, 10, V), -10.0)
        if (x == MASK_ID).all():
            logits[0, 0, 6] = 5.0
            logits[0, 1, 7] = 5.0
            logits[0, 2:, PAD_ID] = 10.0
        elif not (x == MASK_ID).any():
            logits[0, 0, 6] = 0.5
            logits[0, 0, 8] = 0.4
            logits[0, 1, 7] = 2.0
            logits[0, 1, 9] = 0.0
            logits[0, 2:, PAD_ID] = 10.0
        else:
            logits[0, 0, 8] = 8.0
            logits[0, 1, 7] = 8.0
            logits[0, 2:, PAD_ID] = 10.0
        return logits

    out = sample(
        denoise,
        init,
        target_pos,
        steps=1,
        remask_steps=1,
        remask_ratio=0.5,
        remask_text_only=True,
    )
    assert remask_counts == [1]
    assert out[0, :2].tolist() == [8, 7]
    assert all(t == PAD_ID for t in out[0, 2:].tolist())

