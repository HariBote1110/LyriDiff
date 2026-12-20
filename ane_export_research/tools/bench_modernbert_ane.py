"""ModernBERT-base の Core ML / ANE 書き出し・実行配置・速度・数値一致を実測するスクリプト。

使い方:
  .venv/bin/python ane_export_research/tools/bench_modernbert_ane.py --seq-lens 512 2048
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
from transformers import ModernBertConfig, ModernBertModel


class CleanModernBertEncoder(nn.Module):
    """Static-shape ANE-friendly forward wrapping an HF ModernBertModel's exact weights."""

    def __init__(self, hf: ModernBertModel, seq_len: int):
        super().__init__()
        self.cfg = hf.config
        self.seq_len = int(seq_len)
        self.hidden_size = int(self.cfg.hidden_size)
        self.n_heads = int(self.cfg.num_attention_heads)
        self.head_dim = self.hidden_size // self.n_heads
        self.half_dim = self.head_dim // 2
        self.scale = self.head_dim**-0.5

        self.tok_embeddings = hf.embeddings.tok_embeddings
        self.emb_norm = hf.embeddings.norm
        self.layers = hf.layers
        self.final_norm = hf.final_norm

        pos_ids = torch.arange(seq_len, dtype=torch.long).unsqueeze(0)
        dummy_x = torch.zeros((1, seq_len, self.hidden_size), dtype=torch.float32)
        with torch.no_grad():
            cos_full, sin_full = hf.rotary_emb(dummy_x, pos_ids, layer_type="full_attention")
            cos_local, sin_local = hf.rotary_emb(dummy_x, pos_ids, layer_type="sliding_attention")
        self.register_buffer("cos_full", cos_full.unsqueeze(1))
        self.register_buffer("sin_full", sin_full.unsqueeze(1))
        self.register_buffer("cos_local", cos_local.unsqueeze(1))
        self.register_buffer("sin_local", sin_local.unsqueeze(1))

        half_win = self.cfg.local_attention // 2
        idx = torch.arange(seq_len)
        dist = (idx[:, None] - idx[None, :]).abs()
        sw_mask = torch.where(dist <= half_win, 0.0, -1e4).view(1, 1, seq_len, seq_len)
        self.register_buffer("sw_mask", sw_mask)

    def _rotate_half(self, x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : self.half_dim]
        x2 = x[..., self.half_dim :]
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.emb_norm(self.tok_embeddings(input_ids))
        for idx, layer in enumerate(self.layers):
            lt = self.cfg.layer_types[idx]
            h = layer.attn_norm(x)
            qkv = layer.attn.Wqkv(h).reshape(1, self.seq_len, 3, self.n_heads, self.head_dim)
            q = qkv[:, :, 0].transpose(1, 2)
            k = qkv[:, :, 1].transpose(1, 2)
            v = qkv[:, :, 2].transpose(1, 2)
            if lt == "full_attention":
                cos, sin = self.cos_full, self.sin_full
            else:
                cos, sin = self.cos_local, self.sin_local
            q = q * cos + self._rotate_half(q) * sin
            k = k * cos + self._rotate_half(k) * sin
            scores = (q @ k.transpose(-1, -2)) * self.scale
            if lt != "full_attention":
                scores = scores + self.sw_mask
            probs = torch.softmax(scores, dim=-1)
            attn_out = (probs @ v).transpose(1, 2).reshape(1, self.seq_len, self.hidden_size)
            x = x + layer.attn.Wo(attn_out)

            mh = layer.mlp_norm(x)
            wi = layer.mlp.Wi(mh)
            inp, gate = wi.chunk(2, dim=-1)
            x = x + layer.mlp.Wo(F.gelu(inp) * gate)
        return self.final_norm(x)


def bench_one(hf_model: ModernBertModel, seq_len: int, timed: int = 10) -> None:
    print(f"\n=== ModernBERT-base (L={seq_len}) ===", flush=True)
    example_ids = torch.randint(0, hf_model.config.vocab_size, (1, seq_len), dtype=torch.int32)
    attn_mask = torch.ones((1, seq_len), dtype=torch.long)

    clean = CleanModernBertEncoder(hf_model, seq_len).eval()
    with torch.no_grad():
        hf_out = hf_model(input_ids=example_ids, attention_mask=attn_mask, return_dict=False)[0]
        clean_out = clean(example_ids)
    pt_diff = (hf_out - clean_out).abs().max().item()
    print(f"PyTorch HF vs Clean max_diff: {pt_diff:.7f}", flush=True)
    assert pt_diff < 1e-4

    out_path = f"/tmp/modernbert_base_L{seq_len}.mlpackage"
    if os.path.exists(out_path):
        shutil.rmtree(out_path)

    t0 = time.perf_counter()
    with torch.no_grad():
        traced = torch.jit.trace(clean, (example_ids,), check_trace=False)
    mlmodel = ct.convert(
        traced,
        inputs=[ct.TensorType(name="input_ids", shape=(1, seq_len), dtype=np.int32)],
        outputs=[ct.TensorType(name="memory")],
        convert_to="mlprogram",
        compute_precision=ct.precision.FLOAT16,
        minimum_deployment_target=ct.target.macOS15,
    )
    mlmodel.save(out_path)
    export_s = time.perf_counter() - t0
    total_bytes = sum(
        os.path.getsize(os.path.join(dp, f))
        for dp, _, fns in os.walk(out_path)
        for f in fns
    )
    print(f"CoreML export: {export_s:.2f}s | size (FP16): {total_bytes / (1024*1024):.1f} MB", flush=True)

    compiled = ct.models.utils.compile_model(out_path)
    plan = MLComputePlan.load_from_path(path=compiled, compute_units=ct.ComputeUnit.CPU_AND_NE)
    counts = {"neural_engine": 0, "gpu": 0, "cpu": 0, "other": 0, "no_usage_info": 0}
    cpu_ops = []
    for fn in plan.model_structure.program.functions.values():
        for op in fn.block.operations:
            usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
            if usage is None:
                counts["no_usage_info"] += 1
                continue
            name = type(usage.preferred_compute_device).__name__
            if "NeuralEngine" in name:
                counts["neural_engine"] += 1
            elif "GPU" in name:
                counts["gpu"] += 1
            elif "CPU" in name:
                counts["cpu"] += 1
                cpu_ops.append(op.operator_name)
            else:
                counts["other"] += 1
    print("ComputePlan (CPU_AND_NE):", counts, flush=True)
    if cpu_ops:
        print("Top CPU ops:", Counter(cpu_ops).most_common(10), flush=True)

    pt_np = clean_out.numpy()
    feed = {"input_ids": example_ids.numpy().astype(np.int32)}
    for unit_name in ["CPU_AND_NE", "CPU_ONLY"]:
        t0 = time.perf_counter()
        m = ct.models.MLModel(out_path, compute_units=getattr(ct.ComputeUnit, unit_name))
        load_ms = (time.perf_counter() - t0) * 1000.0
        for _ in range(3):
            res = m.predict(feed)
        times = []
        for _ in range(timed):
            t = time.perf_counter()
            res = m.predict(feed)
            times.append((time.perf_counter() - t) * 1000.0)
        cm_out = res["memory"].astype(np.float32)
        diff = np.abs(pt_np - cm_out)
        cos = float(np.sum(pt_np * cm_out) / (np.linalg.norm(pt_np) * np.linalg.norm(cm_out) + 1e-12))
        print(
            f"[{unit_name:10s}] load={load_ms:6.0f}ms | median={np.median(times):6.1f}ms "
            f"(min={np.min(times):6.1f}ms) | max_diff={diff.max():.4f} cos={cos:.6f}",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq-lens", type=int, nargs="+", default=[512, 2048])
    ap.add_argument("--timed", type=int, default=10)
    args = ap.parse_args()

    cfg = ModernBertConfig(attn_implementation="eager")
    torch.manual_seed(42)
    hf_model = ModernBertModel(cfg).eval()
    n_params = sum(p.numel() for p in hf_model.parameters())
    print(f"ModernBERT-base params: {n_params:,} ({n_params/1e6:.2f}M)", flush=True)
    for L in args.seq_lens:
        bench_one(hf_model, L, timed=args.timed)


if __name__ == "__main__":
    main()
