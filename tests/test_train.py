"""Tests for the training loop lyridiff.train and its CLI (model-spec section 7). CPU only, tiny preset."""

import dataclasses
import itertools
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

import lyridiff.train as train_mod
from lyridiff.diffusion import corrupt, line_positions, mdlm_loss_masked
from lyridiff.cli.train import main as cli_main
from lyridiff.config import MASK_ID, CanvasConfig
from lyridiff.data import SongWindowDataset, collate
from lyridiff.model import Denoiser, LyriDiffModel
from lyridiff.config import preset as make_preset
from lyridiff.shards import Bundle, write_bundle
from lyridiff.train import (
    TrainConfig,
    ema_update,
    evaluate,
    expand_positions,
    lr_at,
    param_groups,
    step_generator,
    train,
    training_batch,
)

CANVAS = CanvasConfig(k_lines=3, slot_len=6)
TINY = dict(
    preset="tiny",
    vocab=64,
    k_lines=3,
    slot_len=6,
    batch_size=4,
    device="cpu",
    log_every=1,
    warmup_steps=2,
)
LOG_FIELDS = {"step", "loss", "ce", "acc", "ce_text", "acc_text", "lr", "tokens_per_s", "elapsed_s"}
VAL_FIELDS = {"step", "val_loss", "val_ce", "val_acc", "val_ce_text", "val_acc_text"}


def _line(rng, max_len=6):
    return rng.integers(6, 64, size=int(rng.integers(1, max_len + 1))).tolist()


def make_bundle(path: Path, seed: int, n_songs: int = 4, min_lines: int = 4, max_lines: int = 7) -> str:
    rng = np.random.default_rng(seed)
    songs = []
    for _ in range(n_songs):
        n = int(rng.integers(min_lines, max_lines + 1))
        src = [_line(rng) for _ in range(n)]
        tgt = [_line(rng) for _ in range(n)]
        songs.append((src, tgt))
    write_bundle(path, songs)
    return str(path)


def make_single_song_bundle(path: Path, seed: int) -> str:
    """One song of 4 lines: exactly 4 song windows with K = 3, i.e. one batch of 4."""
    rng = np.random.default_rng(seed)
    src = [_line(rng) for _ in range(4)]
    tgt = [_line(rng) for _ in range(4)]
    write_bundle(path, [(src, tgt)])
    return str(path)


def make_cfg(ckpt_dir: Path, bundle: str, **kw) -> TrainConfig:
    base = dict(TINY, total_steps=6)
    base.update(kw)
    return TrainConfig(ckpt_dir=str(ckpt_dir), train_bundle=bundle, **base)


def read_log(ckpt_dir: Path) -> list[dict]:
    lines = (ckpt_dir / "log.jsonl").read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines]


def first_batch(bundle: str) -> dict:
    ds = SongWindowDataset(Bundle(bundle), CANVAS)
    return collate([ds[i] for i in range(4)])


# lr_at ---------------------------------------------------------------------------------------


def test_lr_at_warmup_peak_and_cosine_decay(tmp_path):
    cfg = make_cfg(tmp_path, "unused", lr=1.0, warmup_steps=4, total_steps=20)
    warm = [lr_at(s, cfg) for s in range(4)]
    assert warm == pytest.approx([0.25, 0.5, 0.75, 1.0])
    decay = [lr_at(s, cfg) for s in range(4, 21)]
    expected = [0.5 * (1 + math.cos(math.pi * (s - 4) / 16)) for s in range(4, 21)]
    assert decay == pytest.approx(expected)
    assert decay[0] == pytest.approx(1.0)
    assert all(a >= b for a, b in zip(decay, decay[1:])), "cosine decay must be monotone"
    assert abs(lr_at(20, cfg)) < 1e-12


# param_groups --------------------------------------------------------------------------------


def test_param_groups_partition_and_membership():
    model = LyriDiffModel(make_preset("tiny", vocab=64, canvas=CANVAS))
    groups = param_groups(model, 0.01)
    decay, no_decay = groups[0], groups[1]
    ids = [id(p) for g in groups for p in g["params"]]
    assert len(ids) == len(set(ids)), "a parameter appears twice"
    assert set(ids) == {id(p) for p in model.parameters()}, "a parameter is missing"

    decay_ids = {id(p) for p in decay["params"]}
    no_decay_ids = {id(p) for p in no_decay["params"]}
    linear_weights = {id(m.weight) for m in model.modules() if isinstance(m, nn.Linear)}
    assert decay_ids == linear_weights
    assert decay["weight_decay"] == 0.01
    assert no_decay["weight_decay"] == 0.0
    for m in model.modules():
        if isinstance(m, nn.Linear):
            assert id(m.bias) in no_decay_ids
        if isinstance(m, nn.LayerNorm):
            assert id(m.weight) in no_decay_ids and id(m.bias) in no_decay_ids
    assert id(model.tok.weight) in no_decay_ids
    assert id(model.encoder.pos) in no_decay_ids
    assert id(model.denoiser.pos) in no_decay_ids


# ema_update ----------------------------------------------------------------------------------


def test_ema_update_matches_formula():
    torch.manual_seed(0)
    model = nn.Linear(2, 2)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    before = {k: v.clone() for k, v in ema.items()}
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    ema_update(ema, model, 0.9)
    for k, v in model.state_dict().items():
        expected = 0.9 * before[k] + 0.1 * v
        assert torch.allclose(ema[k], expected, atol=1e-7)


# training_batch ------------------------------------------------------------------------------


def test_training_batch_shapes_masking_and_determinism(tmp_path):
    bundle = make_bundle(tmp_path / "b", seed=1)
    batch = first_batch(bundle)
    out = training_batch(batch, CANVAS, step_generator(0, 3))
    B, L = 4, CANVAS.length
    assert out["src"].shape == (B, L)
    assert out["tgt"].shape == (B, L)
    assert out["noisy"].shape == (B, L)
    assert out["masked"].shape == (B, L) and out["masked"].dtype == torch.bool
    assert out["target_pos"].shape == (B, L) and out["target_pos"].dtype == torch.bool
    assert out["t"].shape == (B,)

    tgt, noisy, masked = out["tgt"], out["noisy"], out["masked"]
    assert torch.equal(noisy[~masked], tgt[~masked]), "unmasked positions must equal the target"
    assert bool((noisy[masked] == MASK_ID).all())
    assert not bool((masked & ~out["target_pos"]).any()), "masked must be a subset of target_pos"

    again = training_batch(batch, CANVAS, step_generator(0, 3))
    for key in out:
        assert torch.equal(out[key], again[key]), f"{key} differs for the same (seed, step)"


def test_training_batch_p_no_context_one_never_gives_context(tmp_path):
    bundle = make_bundle(tmp_path / "b", seed=16)
    batch = first_batch(bundle)
    k = torch.arange(CANVAS.k_lines)[None, :]
    for seed in range(5):
        out = training_batch(batch, CANVAS, step_generator(seed, 0), p_no_context=1.0)
        expected = (k < batch["n_lines"][:, None]).repeat_interleave(CANVAS.slot_len, dim=1)
        assert torch.equal(out["target_pos"], expected), "every real line must be a target line"


def test_training_batch_p_no_context_zero_always_gives_context(tmp_path):
    bundle = make_bundle(tmp_path / "b", seed=17)
    batch = first_batch(bundle)
    S = CANVAS.slot_len
    multi = batch["n_lines"] >= 2
    assert bool(multi.any())
    for seed in range(5):
        out = training_batch(batch, CANVAS, step_generator(seed, 0), p_no_context=0.0)
        assert not bool(out["target_pos"][multi, :S].any()), "line 0 must be context when n >= 2"


def test_window_stride_and_p_no_context_cli_flags_and_defaults():
    from lyridiff.cli.train import _parser

    assert TrainConfig(ckpt_dir="c", train_bundle="b", total_steps=1).window_stride == 0
    assert TrainConfig(ckpt_dir="c", train_bundle="b", total_steps=1).p_no_context == 0.5
    args = _parser().parse_args([
        "--ckpt-dir", "c", "--train-bundle", "b", "--total-steps", "1",
        "--window-stride", "16", "--p-no-context", "0.8",
    ])
    assert args.window_stride == 16 and isinstance(args.window_stride, int)
    assert args.p_no_context == 0.8 and isinstance(args.p_no_context, float)


def test_window_stride_reaches_song_dataset(tmp_path):
    bundle = make_bundle(tmp_path / "b", seed=18, min_lines=6, max_lines=9)
    cfg = make_cfg(tmp_path / "ckpt", bundle, window_stride=2)
    ds = train_mod._build_train_dataset(cfg, CANVAS)
    assert len(ds) == len(SongWindowDataset(Bundle(bundle), CANVAS, stride=2))
    plain = make_cfg(tmp_path / "ckpt2", bundle)
    assert len(train_mod._build_train_dataset(plain, CANVAS)) == len(SongWindowDataset(Bundle(bundle), CANVAS))


# train ---------------------------------------------------------------------------------------


def test_train_writes_checkpoints_log_and_sentinel(tmp_path):
    bundle = make_bundle(tmp_path / "b", seed=2)
    cfg = make_cfg(tmp_path / "ckpt", bundle)
    result = train(cfg)
    assert result == {"step": 6, "resumed_from": None}

    d = Path(cfg.ckpt_dir)
    for name in ("DONE", "latest.pt", "step_00000006.pt", "log.jsonl"):
        assert (d / name).exists(), name
    assert (d / "DONE").read_text().strip() == "6"

    ckpt = torch.load(d / "latest.pt", map_location="cpu", weights_only=True)
    assert set(ckpt) == {"model", "ema", "optimiser", "step", "config", "model_config"}
    assert ckpt["step"] == 6
    assert ckpt["config"] == dataclasses.asdict(cfg)
    assert ckpt["model_config"] == {"preset": "tiny", "vocab": 64, "k_lines": 3, "slot_len": 6}
    assert set(ckpt["ema"]) == set(ckpt["model"])

    logs = read_log(d)
    assert len(logs) == 6
    for rec in logs:
        assert set(rec) == LOG_FIELDS
        assert all(math.isfinite(rec[k]) for k in LOG_FIELDS)


def test_train_done_returns_immediately(tmp_path):
    bundle = make_bundle(tmp_path / "b", seed=3)
    cfg = make_cfg(tmp_path / "ckpt", bundle)
    train(cfg)
    d = Path(cfg.ckpt_dir)
    before = (d / "latest.pt").read_bytes()
    n_log = len(read_log(d))
    result = train(cfg)
    assert result["step"] == 6
    assert (d / "latest.pt").read_bytes() == before
    assert len(read_log(d)) == n_log


def test_resume_is_bitwise_equivalent_to_straight_run(tmp_path):
    bundle = make_bundle(tmp_path / "b", seed=4)
    # warmup longer than the run keeps lr_at independent of total_steps, so both schedules agree.
    kw = dict(warmup_steps=100, lr=3e-3, ckpt_every=3)

    straight = make_cfg(tmp_path / "a", bundle, total_steps=6, **kw)
    train(straight)

    part = make_cfg(tmp_path / "b_run", bundle, total_steps=3, **kw)
    train(part)
    os.remove(Path(part.ckpt_dir) / "DONE")
    resumed = make_cfg(tmp_path / "b_run", bundle, total_steps=6, **kw)
    result = train(resumed)
    assert result == {"step": 6, "resumed_from": 3}

    a = torch.load(Path(straight.ckpt_dir) / "latest.pt", map_location="cpu", weights_only=True)
    b = torch.load(Path(resumed.ckpt_dir) / "latest.pt", map_location="cpu", weights_only=True)
    for section in ("model", "ema"):
        assert set(a[section]) == set(b[section])
        for key in a[section]:
            assert torch.equal(a[section][key], b[section][key]), f"{section}/{key} differs"


def test_keep_ckpts_retains_newest_only(tmp_path):
    bundle = make_bundle(tmp_path / "b", seed=5)
    cfg = make_cfg(tmp_path / "ckpt", bundle, total_steps=5, ckpt_every=1, keep_ckpts=2)
    train(cfg)
    names = sorted(p.name for p in Path(cfg.ckpt_dir).glob("step_*.pt"))
    assert names == ["step_00000004.pt", "step_00000005.pt"]


def test_init_from_loads_weights_and_starts_at_zero(tmp_path):
    bundle = make_bundle(tmp_path / "b", seed=6)
    src_cfg = make_cfg(tmp_path / "src", bundle, total_steps=4)
    train(src_cfg)
    src = torch.load(Path(src_cfg.ckpt_dir) / "latest.pt", map_location="cpu", weights_only=True)

    # lr 0 leaves the weights untouched, so the final model must equal the initial one.
    cfg = make_cfg(tmp_path / "dst", bundle, total_steps=2, lr=0.0, init_from=str(Path(src_cfg.ckpt_dir) / "latest.pt"))
    result = train(cfg)
    assert result == {"step": 2, "resumed_from": None}
    out = torch.load(Path(cfg.ckpt_dir) / "latest.pt", map_location="cpu", weights_only=True)
    for key in src["model"]:
        assert torch.equal(src["model"][key], out["model"][key]), key
    assert [rec["step"] for rec in read_log(Path(cfg.ckpt_dir))] == [1, 2]


def test_evaluate_is_deterministic_and_logged(tmp_path):
    bundle = make_bundle(tmp_path / "b", seed=7)
    val = make_bundle(tmp_path / "v", seed=8)
    torch.manual_seed(0)
    model = LyriDiffModel(make_preset("tiny", vocab=64, canvas=CANVAS))
    ds = SongWindowDataset(Bundle(val), CANVAS)
    first = evaluate(model, ds, CANVAS, seed=0, batch_size=4, n_batches=2, device="cpu")
    second = evaluate(model, ds, CANVAS, seed=0, batch_size=4, n_batches=2, device="cpu")
    assert first == second
    assert set(first) == {"val_loss", "val_ce", "val_acc", "val_ce_text", "val_acc_text"}
    assert all(math.isfinite(v) for v in first.values())

    cfg = make_cfg(tmp_path / "ckpt", bundle, total_steps=2, val_bundle=val, val_every=1, val_batches=2)
    train(cfg)
    val_lines = [rec for rec in read_log(Path(cfg.ckpt_dir)) if "val_loss" in rec]
    assert val_lines, "no validation line logged"
    for rec in val_lines:
        assert set(rec) == VAL_FIELDS
        assert all(math.isfinite(rec[k]) for k in VAL_FIELDS)


def _reference_evaluate(model, dataset, canvas, *, seed, batch_size, n_batches) -> dict:
    """Whole-batch reference: mdlm_loss_masked on all masked rows at once, no chunking."""
    if hasattr(dataset, "set_epoch"):
        dataset.set_epoch(0)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate)
    keys = ("loss", "ce", "acc", "ce_text", "acc_text")
    sums = {k: 0.0 for k in keys}
    count = 0
    model.eval()
    with torch.no_grad():
        for bi, batch in enumerate(itertools.islice(loader, n_batches)):
            n_ctx = torch.zeros_like(batch["n_lines"])
            _, target_pos = line_positions(batch["n_lines"], n_ctx, canvas)
            for t_val in train_mod.VAL_T_GRID:
                gen = torch.Generator().manual_seed(seed + 1000 * bi + int(t_val * 10))
                t = torch.full((batch["tgt"].shape[0],), t_val, dtype=torch.float32)
                noisy, masked = corrupt(batch["tgt"], target_pos, t, gen)
                h = model.forward_hidden(batch["src"], noisy)
                out = mdlm_loss_masked(model.denoiser.project(h[masked]), batch["tgt"], masked, target_pos, t)
                for k in keys:
                    sums[k] += float(out[k])
                count += 1
    return {f"val_{k}": v / count for k, v in sums.items()}


def test_evaluate_chunking_does_not_change_results(tmp_path):
    val = make_bundle(tmp_path / "v", seed=21)
    torch.manual_seed(0)
    model = LyriDiffModel(make_preset("tiny", vocab=64, canvas=CANVAS))
    model.eval()
    ds = SongWindowDataset(Bundle(val), CANVAS)
    kw = dict(seed=3, batch_size=4, n_batches=2, device="cpu")
    reference = _reference_evaluate(model, ds, CANVAS, seed=3, batch_size=4, n_batches=2)
    whole = evaluate(model, ds, CANVAS, max_positions=10**9, **kw)
    chunked = evaluate(model, ds, CANVAS, max_positions=7, **kw)
    assert set(chunked) == set(reference)
    for name in reference:
        assert chunked[name] == pytest.approx(reference[name], rel=1e-5, abs=1e-6), name
        assert chunked[name] == pytest.approx(whole[name], rel=1e-5, abs=1e-6), name


def test_evaluate_projects_at_most_max_positions_at_once(tmp_path, monkeypatch):
    val = make_bundle(tmp_path / "v", seed=22)
    model = LyriDiffModel(make_preset("tiny", vocab=64, canvas=CANVAS))
    ds = SongWindowDataset(Bundle(val), CANVAS)
    seen = []
    real = train_mod.masked_loss_sums

    def spy(logits, tgt, t):
        seen.append(int(logits.shape[0]))
        return real(logits, tgt, t)

    monkeypatch.setattr(train_mod, "masked_loss_sums", spy)
    evaluate(model, ds, CANVAS, seed=0, batch_size=4, n_batches=2, device="cpu", max_positions=7)
    assert seen and max(seen) <= 7
    assert sum(seen) > 7


def test_pairs_and_mixed_modes_run(tmp_path):
    bundle = make_bundle(tmp_path / "b", seed=9)
    general = make_bundle(tmp_path / "g", seed=10)

    pairs = make_cfg(tmp_path / "pairs", bundle, train_mode="pairs", total_steps=2)
    assert train(pairs) == {"step": 2, "resumed_from": None}

    mixed = make_cfg(
        tmp_path / "mixed", bundle, train_mode="songs", general_bundle=general, mix_general=0.5, total_steps=2
    )
    assert train(mixed) == {"step": 2, "resumed_from": None}


def test_non_finite_loss_writes_fail_and_reraises(tmp_path, monkeypatch):
    bundle = make_bundle(tmp_path / "b", seed=11)
    original = train_mod.mdlm_loss_masked

    def nan_loss(*args, **kwargs):
        out = original(*args, **kwargs)
        out["loss"] = out["loss"] * float("nan")
        return out

    monkeypatch.setattr(train_mod, "mdlm_loss_masked", nan_loss)
    cfg = make_cfg(tmp_path / "ckpt", bundle)
    with pytest.raises(FloatingPointError):
        train(cfg)
    d = Path(cfg.ckpt_dir)
    assert (d / "FAIL").read_text() == "FloatingPointError"
    assert not (d / "DONE").exists()


def test_loss_decreases_on_memorisable_problem(tmp_path):
    bundle = make_single_song_bundle(tmp_path / "b", seed=12)
    cfg = make_cfg(
        tmp_path / "ckpt", bundle, total_steps=60, lr=3e-3, warmup_steps=5, log_every=1
    )
    train(cfg)
    losses = [rec["loss"] for rec in read_log(Path(cfg.ckpt_dir))]
    assert len(losses) == 60
    assert np.mean(losses[-10:]) < np.mean(losses[:10])


def _pos_state(old_k: int, slot_len: int, d: int, seed: int = 0) -> dict:
    g = torch.Generator().manual_seed(seed)
    return {
        "encoder.pos": torch.randn(old_k * slot_len, d, generator=g),
        "denoiser.pos": torch.randn(old_k * slot_len, d, generator=g),
        "other.weight": torch.randn(3, 2, generator=g),
    }


def test_expand_positions_shapes_dtype_and_copied_keys():
    st = _pos_state(2, 3, 5)
    out = expand_positions(st, 2, 4, 3, seed=7)
    assert out["encoder.pos"].shape == (12, 5) and out["denoiser.pos"].shape == (12, 5)
    assert out["encoder.pos"].dtype == st["encoder.pos"].dtype
    assert out["other.weight"] is st["other.weight"]


def test_expand_positions_keeps_old_lines_bit_identical():
    st = _pos_state(2, 3, 5)
    out = expand_positions(st, 2, 4, 3, seed=7)
    for key in ("encoder.pos", "denoiser.pos"):
        assert torch.equal(out[key][:6], st[key]), key


def test_expand_positions_new_lines_wrap_and_share_one_vector_per_line():
    old_k, S, d = 2, 3, 5
    st = _pos_state(old_k, S, d)
    out = expand_positions(st, old_k, 5, S, seed=7)
    shared = {}
    for key in ("encoder.pos", "denoiser.pos"):
        old, new = st[key], out[key]
        for k in range(old_k, 5):
            src = old[(k % old_k) * S : (k % old_k + 1) * S]
            diff = new[k * S : (k + 1) * S] - src
            assert torch.allclose(diff, diff[0].expand_as(diff), atol=1e-6), (key, k)
            assert float(diff[0].abs().max()) > 0.0, (key, k)
            shared.setdefault(k, []).append(diff[0])
    for k, (enc, den) in shared.items():
        assert torch.allclose(enc, den, atol=1e-6), f"line {k}: same e_k for both keys"


def test_expand_positions_is_deterministic_and_seed_dependent():
    st = _pos_state(2, 3, 5)
    a = expand_positions(st, 2, 4, 3, seed=1)
    b = expand_positions(st, 2, 4, 3, seed=1)
    c = expand_positions(st, 2, 4, 3, seed=2)
    for key in ("encoder.pos", "denoiser.pos"):
        assert torch.equal(a[key], b[key])
        assert not torch.equal(a[key][6:], c[key][6:])


def test_expand_positions_does_not_mutate_input():
    st = _pos_state(2, 3, 5)
    before = {k: v.clone() for k, v in st.items()}
    expand_positions(st, 2, 4, 3, seed=1)
    for k in st:
        assert torch.equal(st[k], before[k]), k


def test_expand_positions_same_k_is_identity_and_shrinking_raises():
    st = _pos_state(2, 3, 5)
    same = expand_positions(st, 2, 2, 3, seed=0)
    for k in st:
        assert torch.equal(same[k], st[k]), k
    with pytest.raises(ValueError):
        expand_positions(_pos_state(3, 3, 5), 3, 2, 3, seed=0)


def test_init_from_smaller_k_expands_positions_and_trains(tmp_path):
    bundle = make_bundle(tmp_path / "b", seed=19)
    src_cfg = make_cfg(tmp_path / "src", bundle, k_lines=2, total_steps=2)
    train(src_cfg)
    src = torch.load(Path(src_cfg.ckpt_dir) / "latest.pt", map_location="cpu", weights_only=True)

    cfg = make_cfg(
        tmp_path / "dst", bundle, k_lines=4, total_steps=2,
        init_from=str(Path(src_cfg.ckpt_dir) / "latest.pt"),
    )
    assert train(cfg) == {"step": 2, "resumed_from": None}
    out = torch.load(Path(cfg.ckpt_dir) / "latest.pt", map_location="cpu", weights_only=True)
    assert out["model_config"] == {"preset": "tiny", "vocab": 64, "k_lines": 4, "slot_len": 6}
    for key in ("encoder.pos", "denoiser.pos"):
        assert tuple(out["model"][key].shape) == (4 * 6, src["model"][key].shape[1]), key


def test_init_from_mismatched_slot_len_raises(tmp_path):
    bundle = make_bundle(tmp_path / "b", seed=20)
    src_cfg = make_cfg(tmp_path / "src", bundle, k_lines=2, total_steps=2)
    train(src_cfg)
    cfg = make_cfg(
        tmp_path / "dst", bundle, slot_len=5, total_steps=2,
        init_from=str(Path(src_cfg.ckpt_dir) / "latest.pt"),
    )
    with pytest.raises(ValueError, match="slot_len"):
        train(cfg)


def test_cli_main_returns_zero(tmp_path, capsys):
    bundle = make_bundle(tmp_path / "b", seed=13)
    argv = [
        "--ckpt-dir", str(tmp_path / "ckpt"),
        "--train-bundle", bundle,
        "--total-steps", "2",
        "--preset", "tiny",
        "--vocab", "64",
        "--k-lines", "3",
        "--slot-len", "6",
        "--batch-size", "4",
        "--warmup-steps", "2",
        "--log-every", "1",
        "--device", "cpu",
    ]
    assert cli_main(argv) == 0
    out = capsys.readouterr().out.strip().splitlines()[-1]
    assert json.loads(out) == {"step": 2, "resumed_from": None}


def test_train_and_validation_never_build_full_logits(tmp_path, monkeypatch):
    bundle = make_bundle(tmp_path / "b", seed=13)
    val = make_bundle(tmp_path / "v", seed=14)

    def no_full_logits(self, *args, **kwargs):
        raise AssertionError("full (B, L, V) logits were built")

    monkeypatch.setattr(Denoiser, "forward", no_full_logits)
    cfg = make_cfg(tmp_path / "ckpt", bundle, total_steps=2, val_bundle=val, val_every=1, val_batches=2)
    assert train(cfg) == {"step": 2, "resumed_from": None}
    assert (Path(cfg.ckpt_dir) / "DONE").exists()
    assert any("val_loss" in rec for rec in read_log(Path(cfg.ckpt_dir)))


def test_step_without_masked_positions_runs(tmp_path, monkeypatch):
    bundle = make_bundle(tmp_path / "b", seed=15)
    real_corrupt = train_mod.corrupt

    def nothing_masked(tgt, target_pos, t, generator):
        real_corrupt(tgt, target_pos, t, generator)
        return tgt.clone(), torch.zeros_like(target_pos)

    monkeypatch.setattr(train_mod, "corrupt", nothing_masked)
    cfg = make_cfg(tmp_path / "ckpt", bundle, total_steps=2)
    assert train(cfg) == {"step": 2, "resumed_from": None}
    assert all(math.isfinite(rec["loss"]) for rec in read_log(Path(cfg.ckpt_dir)))


# ------------------------------------------------- context recipe (model-spec 11.4)


def test_training_batch_defaults_reproduce_v2_masks():
    """Golden values captured from the v2 implementation on 2026-11-19.

    With every context-recipe option at its default, the draws — and therefore the
    masks — must stay exactly what the v2 recipe produced.
    """
    canvas = CanvasConfig(k_lines=8, slot_len=32)
    g = torch.Generator().manual_seed(123)
    tgt = torch.randint(6, 32000, (4, canvas.length), generator=g)
    src = torch.randint(6, 32000, (4, canvas.length), generator=g)
    batch = {"src": src, "tgt": tgt, "n_lines": torch.tensor([3, 5, 2, 8])}
    cases = [
        (1, 0, [0.317882, 0.567632, 0.817382, 0.068132], 256, 113, 14369603),
        (3, 9, [0.812351, 0.063101, 0.312851, 0.562601], 384, 193, 13263830),
    ]
    for seed, step, t_expected, n_target, n_masked, noisy_sum in cases:
        out = training_batch(batch, canvas, step_generator(seed, step), p_no_context=0.5)
        assert out["t"].shape == (4,)
        assert [round(float(x), 6) for x in out["t"]] == t_expected
        assert int(out["target_pos"].sum()) == n_target
        assert int(out["masked"].sum()) == n_masked
        assert int(out["noisy"].sum()) == noisy_sum


def test_training_batch_context_recipe_determinism_and_invariants(tmp_path):
    bundle = make_bundle(tmp_path / "b", seed=21)
    batch = first_batch(bundle)
    kw = dict(
        p_no_context=0.2, ctx_fixed_prob=0.5, ctx_fixed_lines=2, line_t_prob=1.0,
    )
    out = training_batch(batch, CANVAS, step_generator(0, 3), **kw)
    again = training_batch(batch, CANVAS, step_generator(0, 3), **kw)
    for key in out:
        assert torch.equal(out[key], again[key]), f"{key} differs for the same (seed, step)"
    assert out["t"].shape == batch["tgt"].shape, "per-line noise returns per-position levels"
    assert not bool((out["masked"] & ~out["target_pos"]).any())
    assert not bool((out["masked"] & (out["t"] == 0)).any()), "clean lines are never masked"
    tgt, noisy, masked = out["tgt"], out["noisy"], out["masked"]
    assert torch.equal(noisy[~masked], tgt[~masked])
    assert bool((noisy[masked] == MASK_ID).all())


def test_training_batch_context_corruption_reaches_input_not_targets():
    canvas = CanvasConfig(k_lines=8, slot_len=32)
    g = torch.Generator().manual_seed(99)
    tgt = torch.randint(6, 32000, (4, canvas.length), generator=g)
    src = torch.randint(6, 32000, (4, canvas.length), generator=g)
    batch = {"src": src, "tgt": tgt, "n_lines": torch.tensor([8, 8, 8, 8])}
    out = training_batch(
        batch, canvas, step_generator(0, 0), p_no_context=0.0, ctx_corrupt_rate=1.0
    )
    assert torch.equal(out["tgt"], tgt), "loss targets are never corrupted"
    changed_unmasked = (out["noisy"] != tgt) & ~out["masked"]
    assert bool(changed_unmasked.any()), "corrupted context must reach the model's input"
    assert bool((out["noisy"][out["masked"]] == MASK_ID).all())


def test_context_recipe_cli_flags_and_defaults():
    from lyridiff.cli.train import _parser

    cfg = TrainConfig(ckpt_dir="c", train_bundle="b", total_steps=1)
    assert cfg.ctx_fixed_prob == 0.0 and cfg.ctx_fixed_lines == 16
    assert cfg.ctx_corrupt_rate == 0.0 and cfg.line_t_prob == 0.0
    assert cfg.line_t_clean_prob == 0.15 and cfg.line_t_full_prob == 0.15
    args = _parser().parse_args([
        "--ckpt-dir", "c", "--train-bundle", "b", "--total-steps", "1",
        "--ctx-fixed-prob", "0.5", "--ctx-corrupt-rate", "0.1", "--line-t-prob", "0.5",
    ])
    assert args.ctx_fixed_prob == 0.5 and isinstance(args.ctx_fixed_prob, float)
    assert args.ctx_corrupt_rate == 0.1 and args.line_t_prob == 0.5


def test_resume_with_context_recipe_is_bitwise_equivalent(tmp_path):
    bundle = make_bundle(tmp_path / "b", seed=22)
    kw = dict(
        warmup_steps=100, lr=3e-3, ckpt_every=3,
        p_no_context=0.2, ctx_fixed_prob=0.5, ctx_fixed_lines=2,
        ctx_corrupt_rate=0.1, line_t_prob=0.5,
    )
    straight = make_cfg(tmp_path / "a", bundle, total_steps=6, **kw)
    train(straight)

    part = make_cfg(tmp_path / "b_run", bundle, total_steps=3, **kw)
    train(part)
    os.remove(Path(part.ckpt_dir) / "DONE")
    resumed = make_cfg(tmp_path / "b_run", bundle, total_steps=6, **kw)
    result = train(resumed)
    assert result == {"step": 6, "resumed_from": 3}

    a = torch.load(Path(straight.ckpt_dir) / "latest.pt", map_location="cpu", weights_only=True)
    b = torch.load(Path(resumed.ckpt_dir) / "latest.pt", map_location="cpu", weights_only=True)
    for section in ("model", "ema"):
        for key in a[section]:
            assert torch.equal(a[section][key], b[section][key]), f"{section}/{key} differs"


def test_grad_accum_and_checkpoint_match_plain_run(tmp_path):
    bundle = make_bundle(tmp_path / "b", seed=23)
    kw = dict(total_steps=4, warmup_steps=2, lr=1e-3, batch_size=4)
    plain = make_cfg(tmp_path / "plain", bundle, **kw)
    low_vram = make_cfg(
        tmp_path / "low_vram", bundle, grad_accum=2, grad_checkpoint=True, ema_cpu=True, **kw
    )
    train(plain)
    train(low_vram)

    a = torch.load(Path(plain.ckpt_dir) / "latest.pt", map_location="cpu", weights_only=True)
    b = torch.load(Path(low_vram.ckpt_dir) / "latest.pt", map_location="cpu", weights_only=True)
    for section in ("model", "ema"):
        for key in a[section]:
            assert torch.allclose(a[section][key], b[section][key], atol=1e-5, rtol=1e-4), (
                f"{section}/{key} differs"
            )


def test_ema_cpu_validation_and_resume(tmp_path):
    bundle = make_bundle(tmp_path / "b", seed=24)
    val = make_bundle(tmp_path / "v", seed=25)
    kw = dict(
        val_bundle=val, val_every=2, val_batches=1, ckpt_every=2,
        grad_accum=2, grad_checkpoint=True, ema_cpu=True, warmup_steps=10,
    )
    part = make_cfg(tmp_path / "run", bundle, total_steps=2, **kw)
    train(part)
    os.remove(Path(part.ckpt_dir) / "DONE")
    resumed = make_cfg(tmp_path / "run", bundle, total_steps=4, **kw)
    assert train(resumed) == {"step": 4, "resumed_from": 2}
    logs = read_log(Path(resumed.ckpt_dir))
    assert any("val_loss" in rec for rec in logs)


def test_low_vram_cli_flags():
    from lyridiff.cli.train import _parser

    cfg = TrainConfig(ckpt_dir="c", train_bundle="b", total_steps=1)
    assert cfg.grad_accum == 1 and cfg.grad_checkpoint is False and cfg.ema_cpu is False
    assert cfg.ema_every == 1 and cfg.compile is False
    args = _parser().parse_args([
        "--ckpt-dir", "c", "--train-bundle", "b", "--total-steps", "1",
        "--grad-accum", "6", "--grad-checkpoint", "--ema-cpu",
        "--ema-every", "8", "--compile",
    ])
    assert args.grad_accum == 6
    assert args.grad_checkpoint is True
    assert args.ema_cpu is True
    assert args.ema_every == 8
    assert args.compile is True


def test_ema_every_updates_before_ckpt_and_keeps_model_identical(tmp_path):
    bundle = make_bundle(tmp_path / "b", seed=26)
    kw = dict(total_steps=5, warmup_steps=2, lr=1e-3, batch_size=4, ckpt_every=5)
    a_cfg = make_cfg(tmp_path / "a", bundle, ema_every=1, **kw)
    b_cfg = make_cfg(tmp_path / "b_run", bundle, ema_every=3, ema_cpu=True, **kw)
    train(a_cfg)
    train(b_cfg)

    a = torch.load(Path(a_cfg.ckpt_dir) / "latest.pt", map_location="cpu", weights_only=True)
    b = torch.load(Path(b_cfg.ckpt_dir) / "latest.pt", map_location="cpu", weights_only=True)
    for key in a["model"]:
        assert torch.equal(a["model"][key], b["model"][key]), key
        assert torch.allclose(a["ema"][key], b["ema"][key], atol=1e-3, rtol=1e-3), key
