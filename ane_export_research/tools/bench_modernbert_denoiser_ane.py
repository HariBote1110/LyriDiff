"""ModernBERT-ja-130m + Cross-Attention デノイザの Core ML / ANE 速度・配置を実測する。

構成:
  d=512, layers=19, heads=8, intermediate_size=2048 (GeGLU), cross-attn
  memory: (1, L_src, 512) (エンコーダ出力を事前に 768->512 射影済み)
  tgt_ids: (1, L_tgt)
  vocab: 32768 (剪定後) vs 102400 (フル語彙)

使い方:
  .venv/bin/python ane_export_research/tools/bench_modernbert_denoiser_ane.py --vocab 32768 --l-tgt 2048 --l-src 1024 --output-mode top1
"""

import argparse
import os
import shutil
import time
from collections import Counter

import coremltools as ct
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from coremltools.models.compute_plan import MLComputePlan


class CrossAttention(nn.Module):
    def __init__(self, d: int, n_heads: int, l_tgt: int, l_src: int):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.l_tgt = l_tgt
        self.l_src = l_src
        self.scale = self.head_dim**-0.5
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(self, x: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        q = self.q(x).reshape(1, self.l_tgt, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k(memory).reshape(1, self.l_src, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v(memory).reshape(1, self.l_src, self.n_heads, self.head_dim).transpose(1, 2)
        scores = (q @ k.transpose(-1, -2)) * self.scale
        probs = torch.softmax(scores, dim=-1)
        out = (probs @ v).transpose(1, 2).reshape(1, self.l_tgt, self.d)
        return self.o(out)


class ModernBertDenoiserLayer(nn.Module):
    def __init__(
        self,
        d: int,
        n_heads: int,
        inter: int,
        l_tgt: int,
        l_src: int,
        is_global: bool,
        has_cross: bool = True,
    ):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.half_dim = self.head_dim // 2
        self.l_tgt = l_tgt
        self.scale = self.head_dim**-0.5
        self.is_global = is_global
        self.has_cross = has_cross

        self.attn_norm = nn.LayerNorm(d, eps=1e-5, bias=False)
        self.wqkv = nn.Linear(d, 3 * d, bias=False)
        self.wo = nn.Linear(d, d, bias=False)

        if has_cross:
            self.cross_norm = nn.LayerNorm(d, eps=1e-5, bias=False)
            self.cross_attn = CrossAttention(d, n_heads, l_tgt, l_src)

        self.mlp_norm = nn.LayerNorm(d, eps=1e-5, bias=False)
        self.wi = nn.Linear(d, 2 * inter, bias=False)
        self.w_out = nn.Linear(inter, d, bias=False)

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat((-x[..., self.half_dim :], x[..., : self.half_dim]), dim=-1)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        sw_mask: torch.Tensor,
    ) -> torch.Tensor:
        h = self.attn_norm(x)
        qkv = self.wqkv(h).reshape(1, self.l_tgt, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        q = q * cos + self._rotate_half(q) * sin
        k = k * cos + self._rotate_half(k) * sin
        scores = (q @ k.transpose(-1, -2)) * self.scale
        if not self.is_global:
            scores = scores + sw_mask
        probs = torch.softmax(scores, dim=-1)
        attn_out = (probs @ v).transpose(1, 2).reshape(1, self.l_tgt, self.d)
        x = x + self.wo(attn_out)

        if self.has_cross:
            x = x + self.cross_attn(self.cross_norm(x), memory)

        mh = self.mlp_norm(x)
        inp, gate = self.wi(mh).chunk(2, dim=-1)
        x = x + self.w_out(F.gelu(inp) * gate)
        return x


class ModernBertDenoiser(nn.Module):
    def __init__(
        self,
        vocab: int = 32768,
        d: int = 512,
        n_layers: int = 19,
        n_heads: int = 8,
        inter: int = 2048,
        l_tgt: int = 1024,
        l_src: int = 1024,
        output_mode: str = "top1",
        cross_every: int = 1,
    ):
        super().__init__()
        self.l_tgt = l_tgt
        self.output_mode = output_mode
        self.tok = nn.Embedding(vocab, d)
        self.emb_norm = nn.LayerNorm(d, eps=1e-5, bias=False)
        self.layers = nn.ModuleList(
            ModernBertDenoiserLayer(
                d=d,
                n_heads=n_heads,
                inter=inter,
                l_tgt=l_tgt,
                l_src=l_src,
                is_global=(i % 3 == 0),
                has_cross=(i % cross_every == 0),
            )
            for i in range(n_layers)
        )
        self.final_norm = nn.LayerNorm(d, eps=1e-5, bias=False)

        head_dim = d // n_heads
        inv_freq_full = 1.0 / (160000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        inv_freq_local = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(l_tgt).float()
        for name, inv in [("full", inv_freq_full), ("local", inv_freq_local)]:
            freqs = torch.outer(t, inv)
            emb = torch.cat([freqs, freqs], dim=-1)
            self.register_buffer(f"cos_{name}", emb.cos().view(1, 1, l_tgt, head_dim))
            self.register_buffer(f"sin_{name}", emb.sin().view(1, 1, l_tgt, head_dim))

        idx = torch.arange(l_tgt)
        dist = (idx[:, None] - idx[None, :]).abs()
        sw_mask = torch.where(dist <= 64, 0.0, -1e4).view(1, 1, l_tgt, l_tgt)
        self.register_buffer("sw_mask", sw_mask)

    def forward(self, tgt_ids: torch.Tensor, memory: torch.Tensor):
        x = self.emb_norm(self.tok(tgt_ids))
        for layer in self.layers:
            cos = self.cos_full if layer.is_global else self.cos_local
            sin = self.sin_full if layer.is_global else self.sin_local
            x = layer(x, memory, cos, sin, self.sw_mask)
        h = self.final_norm(x)
        logits = F.linear(h, self.tok.weight)
        if self.output_mode == "top1":
            probs = torch.softmax(logits, dim=-1)
            conf, tok_id = probs.max(dim=-1)
            return tok_id.to(torch.int32), conf
        if self.output_mode == "top2":
            probs = torch.softmax(logits, dim=-1)
            vals, ids = torch.topk(probs, k=2, dim=-1)
            return ids.to(torch.int32), vals
        return logits


def bench(
    vocab: int,
    l_tgt: int,
    l_src: int,
    output_mode: str,
    cross_every: int = 1,
    timed: int = 5,
) -> None:
    tag = f"V{vocab}_Lt{l_tgt}_Ls{l_src}_ce{cross_every}_{output_mode}"
    print(f"\n=== ModernBERT-ja-130m+CrossAttn ({tag}) ===", flush=True)
    torch.manual_seed(0)
    mod = ModernBertDenoiser(
        vocab=vocab,
        l_tgt=l_tgt,
        l_src=l_src,
        output_mode=output_mode,
        cross_every=cross_every,
    ).eval()
    n_params = sum(p.numel() for p in mod.parameters())
    print(f"Params: {n_params:,} ({n_params/1e6:.1f}M)", flush=True)

    tgt = torch.randint(0, vocab, (1, l_tgt), dtype=torch.int32)
    mem = torch.randn((1, l_src, 512), dtype=torch.float32)

    out_path = f"/tmp/mbja_denoiser_{tag}.mlpackage"
    if os.path.exists(out_path):
        shutil.rmtree(out_path)

    t0 = time.perf_counter()
    with torch.no_grad():
        traced = torch.jit.trace(mod, (tgt, mem), check_trace=False)
    if output_mode in ("top1", "top2"):
        out_specs = [ct.TensorType(name="tok_id"), ct.TensorType(name="conf")]
    else:
        out_specs = [ct.TensorType(name="logits")]
    mlmodel = ct.convert(
        traced,
        inputs=[
            ct.TensorType(name="tgt_ids", shape=(1, l_tgt), dtype=np.int32),
            ct.TensorType(name="memory", shape=(1, l_src, 512), dtype=np.float32),
        ],
        outputs=out_specs,
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15,
    )
    mlmodel.save(out_path)
    sz_mb = sum(
        os.path.getsize(os.path.join(dp, f))
        for dp, _, fns in os.walk(out_path)
        for f in fns
    ) / (1024 * 1024)
    print(f"Export: {time.perf_counter()-t0:.1f}s | FP16 size: {sz_mb:.1f} MB", flush=True)

    compiled = ct.models.utils.compile_model(out_path)
    plan = MLComputePlan.load_from_path(path=compiled, compute_units=ct.ComputeUnit.CPU_AND_NE)
    counts = Counter()
    for fn in plan.model_structure.program.functions.values():
        for op in fn.block.operations:
            u = plan.get_compute_device_usage_for_mlprogram_operation(op)
            k = "none" if u is None else type(u.preferred_compute_device).__name__
            counts[k] += 1
    print("ComputePlan (CPU_AND_NE):", dict(counts), flush=True)

    feed = {"tgt_ids": tgt.numpy().astype(np.int32), "memory": mem.numpy().astype(np.float32)}
    print("Loading MLModel (CPU_AND_NE)...", flush=True)
    t0 = time.perf_counter()
    m = ct.models.MLModel(out_path, compute_units=ct.ComputeUnit.CPU_AND_NE)
    load_ms = (time.perf_counter() - t0) * 1000.0
    print(f"Loaded in {load_ms:.0f}ms. Running warmup...", flush=True)
    for _ in range(2):
        m.predict(feed)
    ts = []
    for _ in range(timed):
        t = time.perf_counter()
        m.predict(feed)
        ts.append((time.perf_counter() - t) * 1000.0)
    print(
        f"[CPU_AND_NE] load={load_ms:.0f}ms | median={np.median(ts):.1f}ms/step "
        f"(min={np.min(ts):.1f}ms) | 64 steps={np.median(ts)*64/1000:.2f}s",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timed", type=int, default=5)
    ap.add_argument("--vocab", type=int, default=32768)
    ap.add_argument("--l-tgt", type=int, default=2048)
    ap.add_argument("--l-src", type=int, default=1024)
    ap.add_argument("--cross-every", type=int, default=1)
    ap.add_argument("--output-mode", choices=["logits", "top1", "top2"], default="top1")
    args = ap.parse_args()
    bench(
        vocab=args.vocab,
        l_tgt=args.l_tgt,
        l_src=args.l_src,
        output_mode=args.output_mode,
        cross_every=args.cross_every,
        timed=args.timed,
    )


if __name__ == "__main__":
    main()
