"""Export & benchmark exact LyriDiffV5 (real checkpoint) on Apple Silicon ANE.

Measures:
  1. PyTorch vs CoreML (CPU_AND_NE) numerical parity for Encoder and Denoiser
  2. MLComputePlan op placement (NeuralEngine vs CPU vs GPU)
  3. Disk size (FP16 & optional INT8 weight quantization) vs <= 1 GB budget
  4. First model load time vs <= 60 s budget
  5. Per-call latency (Encoder, Denoiser logits & top16) & projected 1-song time vs <= 60 s budget
  6. Peak RSS memory vs MacBook Air 16 GB budget

Zero lyrics or song metadata are ever loaded or printed.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import time
from collections import Counter
from pathlib import Path

import coremltools as ct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from coremltools.models.compute_plan import MLComputePlan

from lyridiff.v5.model import LyriDiffV5, V5Config, _build_rope_cache, _build_sw_mask


def _dir_size_mb(path: str | Path) -> float:
    total = 0
    for dp, _, fns in os.walk(path):
        for f in fns:
            total += os.path.getsize(os.path.join(dp, f))
    return total / (1024 * 1024)


def _peak_rss_mb() -> float:
    # macOS ru_maxrss is in bytes
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024)


def _rotate_half(x: torch.Tensor, half: int) -> torch.Tensor:
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class ANEEncoderWrapper(nn.Module):
    """Exact static-shape ANE-friendly wrapper around LyriDiffV5.encode()."""

    def __init__(self, v5: LyriDiffV5, l_src: int = 512):
        super().__init__()
        self.cfg = v5.cfg
        self.l_src = l_src
        self.enc = v5.encoder
        self.memory_proj = v5.memory_proj
        self.line_emb = v5.line_emb
        self.n_heads = self.cfg.en_heads
        self.head_dim = self.cfg.en_d // self.cfg.en_heads
        self.half_dim = self.head_dim // 2
        self.scale = self.head_dim**-0.5

        cos_full, sin_full = _build_rope_cache(
            l_src, self.head_dim, self.cfg.global_rope_theta, torch.device("cpu"), torch.float32
        )
        cos_local, sin_local = _build_rope_cache(
            l_src, self.head_dim, self.cfg.local_rope_theta, torch.device("cpu"), torch.float32
        )
        sw_mask = _build_sw_mask(
            l_src, self.cfg.local_window // 2, torch.device("cpu"), torch.float32
        )
        self.register_buffer("cos_full", cos_full)
        self.register_buffer("sin_full", sin_full)
        self.register_buffer("cos_local", cos_local)
        self.register_buffer("sin_local", sin_local)
        self.register_buffer("sw_mask", sw_mask)

    def forward(
        self,
        src_ids: torch.Tensor,
        src_line_ids: torch.Tensor,
        src_pad_bias: torch.Tensor,
    ) -> torch.Tensor:
        # src_ids: (1, L_src) int32
        # src_line_ids: (1, L_src) int32
        # src_pad_bias: (1, 1, 1, L_src) float32 (0.0 for valid, -1e4 for PAD)
        x = self.enc.emb_norm(self.enc.tok_embeddings(src_ids))
        full_mask = src_pad_bias
        local_mask = self.sw_mask + src_pad_bias
        for layer in self.enc.layers:
            cos = self.cos_full if layer.is_global else self.cos_local
            sin = self.sin_full if layer.is_global else self.sin_local
            mask = full_mask if layer.is_global else local_mask

            h = layer.attn_norm(x)
            qkv = layer.attn.Wqkv(h).reshape(1, self.l_src, 3, self.n_heads, self.head_dim)
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
            q = q * cos + _rotate_half(q, self.half_dim) * sin
            k = k * cos + _rotate_half(k, self.half_dim) * sin
            scores = (q @ k.transpose(-1, -2)) * self.scale + mask
            probs = torch.softmax(scores, dim=-1)
            attn_out = (probs @ v).transpose(1, 2).reshape(1, self.l_src, self.cfg.en_d)
            x = x + layer.attn.Wo(attn_out)

            mh = layer.mlp_norm(x)
            inp, gate = layer.mlp.Wi(mh).chunk(2, dim=-1)
            x = x + layer.mlp.Wo(F.gelu(inp) * gate)

        h = self.enc.final_norm(x)
        return self.memory_proj(h) + self.line_emb(src_line_ids)


class ANEDenoiserWrapper(nn.Module):
    """Exact static-shape ANE-friendly wrapper around LyriDiffV5.denoise()."""

    def __init__(
        self,
        v5: LyriDiffV5,
        k_lines: int = 32,
        slot_len: int = 32,
        l_src: int = 512,
        output_mode: str = "logits",
    ):
        super().__init__()
        self.cfg = v5.cfg
        self.k_lines = k_lines
        self.slot_len = slot_len
        self.l_tgt = k_lines * slot_len
        self.l_src = l_src
        self.output_mode = output_mode
        self.den = v5.denoiser
        self.n_heads = self.cfg.ja_heads
        self.head_dim = self.cfg.ja_d // self.cfg.ja_heads
        self.half_dim = self.head_dim // 2
        self.scale = self.head_dim**-0.5

        cos_full, sin_full = _build_rope_cache(
            self.l_tgt, self.head_dim, self.cfg.global_rope_theta, torch.device("cpu"), torch.float32
        )
        cos_local, sin_local = _build_rope_cache(
            self.l_tgt, self.head_dim, self.cfg.local_rope_theta, torch.device("cpu"), torch.float32
        )
        sw_mask = _build_sw_mask(
            self.l_tgt, self.cfg.local_window // 2, torch.device("cpu"), torch.float32
        )
        self.register_buffer("cos_full", cos_full)
        self.register_buffer("sin_full", sin_full)
        self.register_buffer("cos_local", cos_local)
        self.register_buffer("sin_local", sin_local)
        self.register_buffer("sw_mask", sw_mask)

        # Precompute fixed tgt_line_emb for static (k_lines, slot_len) canvas
        tgt_line_ids = torch.repeat_interleave(
            torch.arange(k_lines, dtype=torch.long), slot_len
        ).unsqueeze(0)
        with torch.no_grad():
            tgt_le = v5.line_emb(tgt_line_ids).detach().clone()
        self.register_buffer("tgt_line_emb", tgt_le)

        # Precompute tanh(cross_gate) constants per layer
        gates = []
        for layer in self.den.layers:
            if layer.has_cross:
                gates.append(torch.tanh(layer.cross_gate.detach().clone()).view(1, 1, -1))
            else:
                gates.append(torch.zeros(1, 1, self.cfg.ja_d))
        self.register_buffer("cross_gates", torch.stack(gates, dim=0))

    def forward(
        self,
        tgt_ids: torch.Tensor,
        memory: torch.Tensor,
        mem_mask: torch.Tensor,
    ):
        # tgt_ids: (1, L_tgt) int32
        # memory: (1, L_src, 512) float32
        # mem_mask: (1, H, L_tgt, L_src) float32 (precomputed once per window from pad_mask + line_dist_bias)
        x = self.den.emb_norm(self.den.tok_embeddings(tgt_ids))
        for i, layer in enumerate(self.den.layers):
            cos = self.cos_full if layer.is_global else self.cos_local
            sin = self.sin_full if layer.is_global else self.sin_local

            h = layer.attn_norm(x)
            qkv = layer.attn.Wqkv(h).reshape(1, self.l_tgt, 3, self.n_heads, self.head_dim)
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
            q = q * cos + _rotate_half(q, self.half_dim) * sin
            k = k * cos + _rotate_half(k, self.half_dim) * sin
            scores = (q @ k.transpose(-1, -2)) * self.scale
            if not layer.is_global:
                scores = scores + self.sw_mask
            probs = torch.softmax(scores, dim=-1)
            attn_out = (probs @ v).transpose(1, 2).reshape(1, self.l_tgt, self.cfg.ja_d)
            x = x + layer.attn.Wo(attn_out)

            if layer.has_cross:
                q_in = layer.cross_norm(x) + self.tgt_line_emb
                cq = layer.cross_attn.q(q_in).reshape(1, self.l_tgt, self.n_heads, self.head_dim).transpose(1, 2)
                ck = layer.cross_attn.k(memory).reshape(1, self.l_src, self.n_heads, self.head_dim).transpose(1, 2)
                cv = layer.cross_attn.v(memory).reshape(1, self.l_src, self.n_heads, self.head_dim).transpose(1, 2)
                cscores = (cq @ ck.transpose(-1, -2)) * self.scale + mem_mask
                cprobs = torch.softmax(cscores, dim=-1)
                cout = (cprobs @ cv).transpose(1, 2).reshape(1, self.l_tgt, self.cfg.ja_d)
                x = x + self.cross_gates[i] * layer.cross_attn.o(cout)

            mh = layer.mlp_norm(x)
            inp, gate = layer.mlp.Wi(mh).chunk(2, dim=-1)
            x = x + layer.mlp.Wo(F.gelu(inp) * gate)

        h = self.den.head_norm(F.gelu(self.den.head_dense(self.den.final_norm(x))))
        logits = F.linear(h, self.den.tok_embeddings.weight, self.den.decoder_bias)
        if self.output_mode == "top16":
            vals, ids = torch.topk(logits, k=16, dim=-1)
            return ids.to(torch.int32), vals
        if self.output_mode == "top2":
            probs = torch.softmax(logits, dim=-1)
            vals, ids = torch.topk(probs, k=2, dim=-1)
            return ids.to(torch.int32), vals
        return logits


def compute_mem_mask(
    v5: LyriDiffV5,
    src_pad_mask: torch.Tensor,
    src_line_ids: torch.Tensor,
    k_lines: int,
    slot_len: int,
) -> torch.Tensor:
    tgt_line_ids = torch.repeat_interleave(
        torch.arange(k_lines, dtype=torch.long), slot_len
    ).unsqueeze(0)
    mem_mask = torch.where(
        src_pad_mask[:, None, None, :],
        torch.tensor(-1e4, dtype=torch.float32),
        torch.zeros((), dtype=torch.float32),
    )
    if v5.denoiser.line_dist_bias is not None:
        diff = (tgt_line_ids[:, :, None] - src_line_ids[:, None, :]).abs().clamp(max=4)
        is_special = src_line_ids[:, None, :] >= v5.cfg.max_lines
        bucket = torch.where(is_special, torch.full_like(diff, 5), diff)
        line_bias = v5.denoiser.line_dist_bias.detach()[:, bucket].permute(1, 0, 2, 3).float()
        mem_mask = mem_mask + line_bias
    return mem_mask


def inspect_compute_plan(mlpackage_path: str) -> dict[str, int]:
    compiled = ct.models.utils.compile_model(mlpackage_path)
    plan = MLComputePlan.load_from_path(path=compiled, compute_units=ct.ComputeUnit.CPU_AND_NE)
    counts: Counter[str] = Counter()
    for fn in plan.model_structure.program.functions.values():
        for op in fn.block.operations:
            u = plan.get_compute_device_usage_for_mlprogram_operation(op)
            k = "none" if u is None else type(u.preferred_compute_device).__name__
            counts[k] += 1
    return dict(counts)


def bench_mlmodel(mlpackage_path: str, feed: dict[str, np.ndarray], warmup: int = 2, timed: int = 7) -> dict:
    t0 = time.perf_counter()
    m = ct.models.MLModel(mlpackage_path, compute_units=ct.ComputeUnit.CPU_AND_NE)
    load_s = time.perf_counter() - t0
    out = None
    for _ in range(warmup):
        out = m.predict(feed)
    ts = []
    for _ in range(timed):
        t = time.perf_counter()
        out = m.predict(feed)
        ts.append((time.perf_counter() - t) * 1000.0)
    return {
        "load_s": round(load_s, 3),
        "median_ms": round(float(np.median(ts)), 2),
        "min_ms": round(float(np.min(ts)), 2),
        "p90_ms": round(float(np.percentile(ts, 90)), 2),
        "output": out,
    }


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    af = a.reshape(-1).astype(np.float64)
    bf = b.reshape(-1).astype(np.float64)
    denom = np.linalg.norm(af) * np.linalg.norm(bf)
    return float(np.dot(af, bf) / max(denom, 1e-12))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/merged/v5_2_soup5050_best.pt")
    ap.add_argument("--k-lines", type=int, default=32)
    ap.add_argument("--l-src", type=int, default=512)
    ap.add_argument("--out-dir", default="/tmp/lyridiff_v5_ane_bench")
    ap.add_argument("--timed", type=int, default=7)
    ap.add_argument("--quantize-int8", action="store_true")
    ap.add_argument("--json-out", default="/tmp/lyridiff_v5_ane_bench/report.json")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading checkpoint...", flush=True)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = V5Config.from_dict(ck["cfg"])
    v5 = LyriDiffV5(cfg).eval()
    v5.load_state_dict(ck["ema"])
    del ck

    l_src = args.l_src
    k_lines = args.k_lines
    slot_len = cfg.slot_len
    l_tgt = k_lines * slot_len

    # Synthetic inputs (zero lyrics)
    torch.manual_seed(2026)
    src_ids = torch.randint(10, cfg.en_vocab - 10, (1, l_src), dtype=torch.long)
    src_ids[0, 380:] = cfg.en_pad_id
    src_line_ids = torch.clamp(torch.arange(l_src, dtype=torch.long) // 12, max=k_lines - 1).unsqueeze(0)
    src_line_ids[0, 380:] = cfg.max_lines
    src_pad_mask = src_ids == cfg.en_pad_id
    src_pad_bias = torch.where(src_pad_mask[:, None, None, :], -1e4, 0.0).float()

    tgt_ids = torch.full((1, l_tgt), cfg.ja_mask_id, dtype=torch.long)
    # Partially unmasked realistic mid-diffusion state (50% unmasked)
    tgt_ids[0, : l_tgt // 2] = torch.randint(10, cfg.ja_vocab - 10, (l_tgt // 2,), dtype=torch.long)
    tgt_line_ids = torch.repeat_interleave(torch.arange(k_lines, dtype=torch.long), slot_len).unsqueeze(0)

    # Reference PyTorch outputs
    with torch.no_grad():
        ref_mem = v5.encode(src_ids, src_line_ids, src_pad_mask=src_pad_mask)
        ref_logits = v5.denoise(
            tgt_ids, ref_mem, tgt_line_ids, src_pad_mask=src_pad_mask, src_line_ids=src_line_ids
        )
        mem_mask = compute_mem_mask(v5, src_pad_mask, src_line_ids, k_lines, slot_len)

    report: dict = {
        "cfg": cfg.to_dict(),
        "shapes": {"k_lines": k_lines, "slot_len": slot_len, "l_tgt": l_tgt, "l_src": l_src},
        "params": {
            "total": sum(p.numel() for p in v5.parameters()),
            "encoder_bridge": sum(p.numel() for p in v5.encoder.parameters())
            + sum(p.numel() for p in v5.memory_proj.parameters())
            + sum(p.numel() for p in v5.line_emb.parameters()),
            "denoiser": sum(p.numel() for p in v5.denoiser.parameters()),
        },
    }

    # --- 1. Encoder FP16 ---
    print("\n[1/4] Exporting Encoder (FP16)...", flush=True)
    enc_wrap = ANEEncoderWrapper(v5, l_src=l_src).eval()
    with torch.no_grad():
        wrap_mem = enc_wrap(src_ids.int(), src_line_ids.int(), src_pad_bias)
    wrap_diff = float((wrap_mem - ref_mem).abs().max().item())
    print(f"Wrapper vs PyTorch Encoder max_diff: {wrap_diff:.6f}", flush=True)

    t0 = time.perf_counter()
    with torch.no_grad():
        traced_enc = torch.jit.trace(
            enc_wrap, (src_ids.int(), src_line_ids.int(), src_pad_bias), check_trace=False
        )
    ml_enc = ct.convert(
        traced_enc,
        inputs=[
            ct.TensorType(name="src_ids", shape=(1, l_src), dtype=np.int32),
            ct.TensorType(name="src_line_ids", shape=(1, l_src), dtype=np.int32),
            ct.TensorType(name="src_pad_bias", shape=(1, 1, 1, l_src), dtype=np.float32),
        ],
        outputs=[ct.TensorType(name="memory")],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15,
    )
    enc_path = str(out_dir / "v5_encoder_fp16.mlpackage")
    ml_enc.save(enc_path)
    enc_export_s = round(time.perf_counter() - t0, 2)
    enc_size_mb = round(_dir_size_mb(enc_path), 2)
    enc_plan = inspect_compute_plan(enc_path)
    enc_feed = {
        "src_ids": src_ids.numpy().astype(np.int32),
        "src_line_ids": src_line_ids.numpy().astype(np.int32),
        "src_pad_bias": src_pad_bias.numpy().astype(np.float32),
    }
    enc_res = bench_mlmodel(enc_path, enc_feed, timed=args.timed)
    cm_mem = enc_res.pop("output")["memory"]
    enc_cos = cosine_sim(ref_mem.numpy(), cm_mem)
    enc_max_diff = float(np.max(np.abs(ref_mem.numpy() - cm_mem)))
    enc_mean_diff = float(np.mean(np.abs(ref_mem.numpy() - cm_mem)))
    report["encoder_fp16"] = {
        "export_s": enc_export_s,
        "size_mb": enc_size_mb,
        "compute_plan": enc_plan,
        "bench": enc_res,
        "parity": {
            "wrapper_max_diff": round(wrap_diff, 6),
            "coreml_cos_sim": round(enc_cos, 6),
            "coreml_max_diff": round(enc_max_diff, 4),
            "coreml_mean_diff": round(enc_mean_diff, 5),
        },
    }
    print(f"Encoder FP16: size={enc_size_mb}MB, load={enc_res['load_s']}s, median={enc_res['median_ms']}ms, cos={enc_cos:.6f}, plan={enc_plan}", flush=True)

    # --- 2. Denoiser FP16 (full logits) ---
    print("\n[2/4] Exporting Denoiser (FP16, full logits)...", flush=True)
    den_wrap = ANEDenoiserWrapper(v5, k_lines=k_lines, slot_len=slot_len, l_src=l_src, output_mode="logits").eval()
    with torch.no_grad():
        wrap_logits = den_wrap(tgt_ids.int(), ref_mem, mem_mask)
    den_wrap_diff = float((wrap_logits - ref_logits).abs().max().item())
    print(f"Wrapper vs PyTorch Denoiser max_diff: {den_wrap_diff:.6f}", flush=True)

    t0 = time.perf_counter()
    with torch.no_grad():
        traced_den = torch.jit.trace(den_wrap, (tgt_ids.int(), ref_mem, mem_mask), check_trace=False)
    ml_den = ct.convert(
        traced_den,
        inputs=[
            ct.TensorType(name="tgt_ids", shape=(1, l_tgt), dtype=np.int32),
            ct.TensorType(name="memory", shape=(1, l_src, cfg.ja_d), dtype=np.float32),
            ct.TensorType(name="mem_mask", shape=(1, cfg.ja_heads, l_tgt, l_src), dtype=np.float32),
        ],
        outputs=[ct.TensorType(name="logits")],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15,
    )
    den_path = str(out_dir / "v5_denoiser_logits_fp16.mlpackage")
    ml_den.save(den_path)
    den_export_s = round(time.perf_counter() - t0, 2)
    den_size_mb = round(_dir_size_mb(den_path), 2)
    den_plan = inspect_compute_plan(den_path)
    den_feed = {
        "tgt_ids": tgt_ids.numpy().astype(np.int32),
        "memory": cm_mem.astype(np.float32),  # chained from CoreML encoder!
        "mem_mask": mem_mask.numpy().astype(np.float32),
    }
    den_res = bench_mlmodel(den_path, den_feed, timed=args.timed)
    cm_logits = den_res.pop("output")["logits"]
    ref_np = ref_logits.numpy()
    den_cos = cosine_sim(ref_np, cm_logits)
    top1_agree = float(np.mean(np.argmax(ref_np, axis=-1) == np.argmax(cm_logits, axis=-1)))
    den_max_diff = float(np.max(np.abs(ref_np - cm_logits)))
    den_mean_diff = float(np.mean(np.abs(ref_np - cm_logits)))
    report["denoiser_logits_fp16"] = {
        "export_s": den_export_s,
        "size_mb": den_size_mb,
        "compute_plan": den_plan,
        "bench": den_res,
        "parity_e2e_chained": {
            "wrapper_max_diff": round(den_wrap_diff, 6),
            "coreml_cos_sim": round(den_cos, 6),
            "top1_agree_rate": round(top1_agree, 5),
            "coreml_max_diff": round(den_max_diff, 4),
            "coreml_mean_diff": round(den_mean_diff, 5),
        },
    }
    print(f"Denoiser FP16 (logits): size={den_size_mb}MB, load={den_res['load_s']}s, median={den_res['median_ms']}ms, cos={den_cos:.6f}, top1={top1_agree:.4f}, plan={den_plan}", flush=True)

    # --- 3. Denoiser FP16 (top16 output) ---
    print("\n[3/4] Exporting Denoiser (FP16, top16)...", flush=True)
    den_top16 = ANEDenoiserWrapper(v5, k_lines=k_lines, slot_len=slot_len, l_src=l_src, output_mode="top16").eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        traced_top16 = torch.jit.trace(den_top16, (tgt_ids.int(), ref_mem, mem_mask), check_trace=False)
    ml_top16 = ct.convert(
        traced_top16,
        inputs=[
            ct.TensorType(name="tgt_ids", shape=(1, l_tgt), dtype=np.int32),
            ct.TensorType(name="memory", shape=(1, l_src, cfg.ja_d), dtype=np.float32),
            ct.TensorType(name="mem_mask", shape=(1, cfg.ja_heads, l_tgt, l_src), dtype=np.float32),
        ],
        outputs=[ct.TensorType(name="top_ids"), ct.TensorType(name="top_vals")],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15,
    )
    top16_path = str(out_dir / "v5_denoiser_top16_fp16.mlpackage")
    ml_top16.save(top16_path)
    top16_size_mb = round(_dir_size_mb(top16_path), 2)
    top16_plan = inspect_compute_plan(top16_path)
    top16_res = bench_mlmodel(top16_path, den_feed, timed=args.timed)
    cm_top16 = top16_res.pop("output")
    top1_agree_16 = float(np.mean(np.argmax(ref_np, axis=-1) == cm_top16["top_ids"][:, :, 0]))
    report["denoiser_top16_fp16"] = {
        "export_s": round(time.perf_counter() - t0, 2),
        "size_mb": top16_size_mb,
        "compute_plan": top16_plan,
        "bench": top16_res,
        "top1_agree_rate": round(top1_agree_16, 5),
    }
    print(f"Denoiser FP16 (top16): size={top16_size_mb}MB, load={top16_res['load_s']}s, median={top16_res['median_ms']}ms, top1={top1_agree_16:.4f}", flush=True)

    # --- 4. Optional INT8 weight quantization ---
    if args.quantize_int8:
        print("\n[4/4] Testing INT8 weight quantization (linear_quantize_weights)...", flush=True)
        import coremltools.optimize.coreml as cto

        op_cfg = cto.OpLinearQuantizerConfig(mode="linear_symmetric", dtype="int8", weight_threshold=512)
        q_cfg = cto.OptimizationConfig(global_config=op_cfg)

        q_enc = cto.linear_quantize_weights(ct.models.MLModel(enc_path), config=q_cfg)
        q_enc_path = str(out_dir / "v5_encoder_int8.mlpackage")
        q_enc.save(q_enc_path)
        q_enc_size = round(_dir_size_mb(q_enc_path), 2)
        q_enc_res = bench_mlmodel(q_enc_path, enc_feed, timed=args.timed)
        q_cm_mem = q_enc_res.pop("output")["memory"]
        q_enc_cos = cosine_sim(ref_mem.numpy(), q_cm_mem)

        q_den = cto.linear_quantize_weights(ct.models.MLModel(top16_path), config=q_cfg)
        q_den_path = str(out_dir / "v5_denoiser_top16_int8.mlpackage")
        q_den.save(q_den_path)
        q_den_size = round(_dir_size_mb(q_den_path), 2)
        q_den_feed = dict(den_feed)
        q_den_feed["memory"] = q_cm_mem.astype(np.float32)
        q_den_res = bench_mlmodel(q_den_path, q_den_feed, timed=args.timed)
        q_top16_out = q_den_res.pop("output")
        q_top1_agree = float(np.mean(np.argmax(ref_np, axis=-1) == q_top16_out["top_ids"][:, :, 0]))

        report["int8_quantized"] = {
            "encoder_size_mb": q_enc_size,
            "denoiser_size_mb": q_den_size,
            "total_size_mb": round(q_enc_size + q_den_size, 2),
            "encoder_bench": q_enc_res,
            "denoiser_bench": q_den_res,
            "encoder_cos_sim": round(q_enc_cos, 6),
            "e2e_top1_agree_rate": round(q_top1_agree, 5),
        }
        print(
            f"INT8 total={q_enc_size+q_den_size:.1f}MB (enc={q_enc_size}MB, den={q_den_size}MB) | "
            f"enc={q_enc_res['median_ms']}ms, den={q_den_res['median_ms']}ms | "
            f"enc_cos={q_enc_cos:.5f}, top1={q_top1_agree:.4f}",
            flush=True,
        )

    report["peak_rss_mb"] = round(_peak_rss_mb(), 1)
    report["fp16_total_size_mb"] = round(enc_size_mb + den_size_mb, 2)
    report["fp16_total_load_s"] = round(enc_res["load_s"] + den_res["load_s"], 3)

    # Song-level projections (40-line song: 2 windows with ctx=16; 80-line song: 4 windows)
    # In quality_v2 per window (worst case): 64 unmask + 16 remask + 24*2 polish (B=2 sequential on ANE) + ~6 repair = ~134 steps
    # Pass-2 (two_pass=True) adds ~1-3 windows * (24*2 + 4) = ~52 steps/window
    for label, d_ms in [
        ("logits_fp16", den_res["median_ms"]),
        ("top16_fp16", top16_res["median_ms"]),
    ]:
        e_ms = enc_res["median_ms"]
        # 40-line song: 2 pass-1 windows (134 denoise each) + 2 pass-2 windows (52 denoise each) = 372 denoise, 4 encode
        s40_q2 = (4 * e_ms + 372 * d_ms) / 1000.0
        # 80-line song: 4 pass-1 windows + 4 pass-2 windows = 744 denoise, 8 encode
        s80_q2 = (8 * e_ms + 744 * d_ms) / 1000.0
        # 40-line song fast-quality (64 unmask + 8 remask + 16 polish, no two_pass, B=1): 2 * 92 = 184 denoise, 2 encode
        s40_q1 = (2 * e_ms + 184 * d_ms) / 1000.0
        report[f"projection_{label}"] = {
            "song40_quality_v2_s": round(s40_q2, 2),
            "song80_quality_v2_s": round(s80_q2, 2),
            "song40_quality_v1_s": round(s40_q1, 2),
            "max_denoise_steps_in_60s": int((60000.0 - 4 * e_ms) // max(d_ms, 0.1)),
        }

    Path(args.json_out).write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== SUMMARY ===", flush=True)
    print(json.dumps({k: v for k, v in report.items() if k != "cfg"}, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
