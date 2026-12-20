"""LyriDiff v5: Dual-ModernBERT MDLM (ModernBERT-base EN Encoder + ModernBERT-ja-130m JA Denoiser).

Design:
  - Encoder: exact ModernBERT-base architecture (22L, d=768, 12 heads, inter=1152, V=50368),
    loading Apache 2.0 pretrained weights from `answerdotai/ModernBERT-base`.
  - Bridge: `memory_proj` (Linear 768->512 + LayerNorm) + `line_emb` (Embedding(max_lines+1, 512))
    giving Cross-Attention explicit 1-to-1 line alignment between packed EN source and 2D JA canvas.
  - Denoiser: exact ModernBERT-ja-130m architecture (19L, d=512, 8 heads, inter=2048, pruned V=32768),
    loading MIT pretrained weights + MLM prediction head (`head.dense`, `head.norm`, `decoder.bias`)
    from `sbintuitions/modernbert-ja-130m`.
  - Flamingo-style zero-initialized gated Cross-Attention (`x + tanh(gate) * cross_attn(...)`)
    inserted in every Denoiser layer (or every `cross_every` layers), so at step 0 the Denoiser
    preserves pretrained `modernbert-ja-130m` MLM predictions bit-for-bit.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from lyridiff.v5.vocab import (
    EN_PAD_ID,
    JA_MASK_ID,
    JA_PAD_ID,
    ORIG_EN_MODEL,
    ORIG_JA_MODEL,
)


@dataclass(frozen=True)
class V5Config:
    # Encoder (ModernBERT-base)
    en_vocab: int = 50368
    en_d: int = 768
    en_layers: int = 22
    en_heads: int = 12
    en_inter: int = 1152
    en_pad_id: int = EN_PAD_ID
    en_max_len: int = 1024

    # Denoiser (ModernBERT-ja-130m pruned to 32,768)
    ja_vocab: int = 32768
    ja_d: int = 512
    ja_layers: int = 19
    ja_heads: int = 8
    ja_inter: int = 2048
    ja_pad_id: int = JA_PAD_ID
    ja_mask_id: int = JA_MASK_ID

    # Shared ModernBERT RoPE / Sliding Window
    local_window: int = 128  # total window (dist <= 64)
    global_every: int = 3
    global_rope_theta: float = 160000.0
    local_rope_theta: float = 10000.0
    norm_eps: float = 1e-5

    # Cross-Attention & Canvas
    cross_every: int = 1
    max_lines: int = 64
    slot_len: int = 32
    use_line_bias: bool = False

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict) -> "V5Config":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _build_rope_cache(seq_len: int, head_dim: int, theta: float, device, dtype):
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    t = torch.arange(seq_len, device=device, dtype=torch.float32)
    freqs = torch.outer(t, inv_freq)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().view(1, 1, seq_len, head_dim).to(dtype), emb.sin().view(1, 1, seq_len, head_dim).to(dtype)


def _build_sw_mask(seq_len: int, half_window: int, device, dtype) -> torch.Tensor:
    idx = torch.arange(seq_len, device=device)
    dist = (idx[:, None] - idx[None, :]).abs()
    return torch.where(dist <= half_window, torch.zeros((), device=device, dtype=dtype), torch.tensor(-1e4, device=device, dtype=dtype)).view(1, 1, seq_len, seq_len)


class ModernBertSelfAttention(nn.Module):
    def __init__(self, d: int, n_heads: int, is_global: bool):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.is_global = is_global
        self.Wqkv = nn.Linear(d, 3 * d, bias=False)
        self.Wo = nn.Linear(d, d, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attn_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        b, seq, _ = x.shape
        qkv = self.Wqkv(x).view(b, seq, 3, self.n_heads, self.head_dim)
        q = qkv[:, :, 0].transpose(1, 2)
        k = qkv[:, :, 1].transpose(1, 2)
        v = qkv[:, :, 2].transpose(1, 2)
        q = q * cos + _rotate_half(q) * sin
        k = k * cos + _rotate_half(k) * sin
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).contiguous().view(b, seq, self.d)
        return self.Wo(out)


class ModernBertGeGLU(nn.Module):
    def __init__(self, d: int, inter: int):
        super().__init__()
        self.Wi = nn.Linear(d, 2 * inter, bias=False)
        self.Wo = nn.Linear(inter, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        inp, gate = self.Wi(x).chunk(2, dim=-1)
        return self.Wo(F.gelu(inp) * gate)


class ModernBertEncoderLayer(nn.Module):
    def __init__(self, d: int, n_heads: int, inter: int, is_global: bool, has_attn_norm: bool, eps: float):
        super().__init__()
        self.is_global = is_global
        self.attn_norm = nn.LayerNorm(d, eps=eps, bias=False) if has_attn_norm else nn.Identity()
        self.attn = ModernBertSelfAttention(d, n_heads, is_global)
        self.mlp_norm = nn.LayerNorm(d, eps=eps, bias=False)
        self.mlp = ModernBertGeGLU(d, inter)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin, attn_mask)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class CrossAttention(nn.Module):
    def __init__(self, d: int, n_heads: int):
        super().__init__()
        self.d = d
        self.n_heads = n_heads
        self.head_dim = d // n_heads
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, d, bias=False)
        self.v = nn.Linear(d, d, bias=False)
        self.o = nn.Linear(d, d, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        mem_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        b, l_tgt, _ = x.shape
        l_src = memory.shape[1]
        q = self.q(x).view(b, l_tgt, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k(memory).view(b, l_src, self.n_heads, self.head_dim).transpose(1, 2)
        v = self.v(memory).view(b, l_src, self.n_heads, self.head_dim).transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mem_mask)
        out = out.transpose(1, 2).contiguous().view(b, l_tgt, self.d)
        return self.o(out)


class ModernBertDenoiserLayer(nn.Module):
    def __init__(
        self,
        d: int,
        n_heads: int,
        inter: int,
        is_global: bool,
        has_attn_norm: bool,
        has_cross: bool,
        eps: float,
    ):
        super().__init__()
        self.is_global = is_global
        self.has_cross = has_cross
        self.attn_norm = nn.LayerNorm(d, eps=eps, bias=False) if has_attn_norm else nn.Identity()
        self.attn = ModernBertSelfAttention(d, n_heads, is_global)

        if has_cross:
            self.cross_norm = nn.LayerNorm(d, eps=eps, bias=False)
            self.cross_attn = CrossAttention(d, n_heads)
            # Zero-initialized Flamingo-style gate -> exact pretrained JA MLM at step 0
            self.cross_gate = nn.Parameter(torch.zeros(d))

        self.mlp_norm = nn.LayerNorm(d, eps=eps, bias=False)
        self.mlp = ModernBertGeGLU(d, inter)

    def forward(
        self,
        x: torch.Tensor,
        memory: torch.Tensor,
        tgt_line_emb: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        self_mask: torch.Tensor | None,
        mem_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        x = x + self.attn(self.attn_norm(x), cos, sin, self_mask)
        if self.has_cross:
            q_in = self.cross_norm(x) + tgt_line_emb
            x = x + torch.tanh(self.cross_gate) * self.cross_attn(q_in, memory, mem_mask)
        x = x + self.mlp(self.mlp_norm(x))
        return x


class ModernBertEncoder(nn.Module):
    def __init__(self, cfg: V5Config):
        super().__init__()
        self.cfg = cfg
        self.tok_embeddings = nn.Embedding(cfg.en_vocab, cfg.en_d, padding_idx=cfg.en_pad_id)
        self.emb_norm = nn.LayerNorm(cfg.en_d, eps=cfg.norm_eps, bias=False)
        self.layers = nn.ModuleList(
            ModernBertEncoderLayer(
                d=cfg.en_d,
                n_heads=cfg.en_heads,
                inter=cfg.en_inter,
                is_global=(i % cfg.global_every == 0),
                has_attn_norm=(i > 0),
                eps=cfg.norm_eps,
            )
            for i in range(cfg.en_layers)
        )
        self.final_norm = nn.LayerNorm(cfg.en_d, eps=cfg.norm_eps, bias=False)
        self.grad_checkpointing = False

    def forward(self, src_ids: torch.Tensor, src_pad_mask: torch.Tensor | None = None) -> torch.Tensor:
        b, seq = src_ids.shape
        x = self.emb_norm(self.tok_embeddings(src_ids))
        head_dim = self.cfg.en_d // self.cfg.en_heads
        cos_full, sin_full = _build_rope_cache(seq, head_dim, self.cfg.global_rope_theta, x.device, x.dtype)
        cos_local, sin_local = _build_rope_cache(seq, head_dim, self.cfg.local_rope_theta, x.device, x.dtype)
        sw_mask = _build_sw_mask(seq, self.cfg.local_window // 2, x.device, x.dtype)

        if src_pad_mask is not None:
            # src_pad_mask: bool (B, L_src), True where PAD
            pad_bias = torch.where(
                src_pad_mask[:, None, None, :],
                torch.tensor(-1e4, device=x.device, dtype=x.dtype),
                torch.zeros((), device=x.device, dtype=x.dtype),
            )
            full_mask = pad_bias
            local_mask = sw_mask + pad_bias
        else:
            full_mask = None
            local_mask = sw_mask

        for layer in self.layers:
            cos, sin = (cos_full, sin_full) if layer.is_global else (cos_local, sin_local)
            mask = full_mask if layer.is_global else local_mask
            if self.grad_checkpointing and self.training:
                x = checkpoint(layer, x, cos, sin, mask, use_reentrant=False)
            else:
                x = layer(x, cos, sin, mask)
        return self.final_norm(x)


class ModernBertDenoiser(nn.Module):
    def __init__(self, cfg: V5Config):
        super().__init__()
        self.cfg = cfg
        self.tok_embeddings = nn.Embedding(cfg.ja_vocab, cfg.ja_d, padding_idx=cfg.ja_pad_id)
        self.emb_norm = nn.LayerNorm(cfg.ja_d, eps=cfg.norm_eps, bias=False)
        self.layers = nn.ModuleList(
            ModernBertDenoiserLayer(
                d=cfg.ja_d,
                n_heads=cfg.ja_heads,
                inter=cfg.ja_inter,
                is_global=(i % cfg.global_every == 0),
                has_attn_norm=(i > 0),
                has_cross=(i % cfg.cross_every == 0),
                eps=cfg.norm_eps,
            )
            for i in range(cfg.ja_layers)
        )
        self.final_norm = nn.LayerNorm(cfg.ja_d, eps=cfg.norm_eps, bias=False)
        # Pretrained ModernBERT-ja MLM prediction head
        self.head_dense = nn.Linear(cfg.ja_d, cfg.ja_d, bias=False)
        self.head_norm = nn.LayerNorm(cfg.ja_d, eps=cfg.norm_eps, bias=False)
        self.decoder_bias = nn.Parameter(torch.zeros(cfg.ja_vocab))
        if cfg.use_line_bias:
            # Per-head relative line-distance bias: [same, +-1, +-2, +-3, >=4, special/sep]
            init_bias = torch.tensor([3.0, 0.5, -0.5, -1.5, -2.5, -1.0], dtype=torch.float32)
            self.line_dist_bias = nn.Parameter(init_bias.unsqueeze(0).repeat(cfg.ja_heads, 1))
        else:
            self.line_dist_bias = None
        self.grad_checkpointing = False

    def forward(
        self,
        tgt_ids: torch.Tensor,
        memory: torch.Tensor,
        tgt_line_emb: torch.Tensor,
        src_pad_mask: torch.Tensor | None = None,
        src_line_ids: torch.Tensor | None = None,
        tgt_line_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        b, seq = tgt_ids.shape
        x = self.emb_norm(self.tok_embeddings(tgt_ids))
        head_dim = self.cfg.ja_d // self.cfg.ja_heads
        cos_full, sin_full = _build_rope_cache(seq, head_dim, self.cfg.global_rope_theta, x.device, x.dtype)
        cos_local, sin_local = _build_rope_cache(seq, head_dim, self.cfg.local_rope_theta, x.device, x.dtype)
        sw_mask = _build_sw_mask(seq, self.cfg.local_window // 2, x.device, x.dtype)

        if src_pad_mask is not None:
            mem_mask = torch.where(
                src_pad_mask[:, None, None, :],
                torch.tensor(-1e4, device=x.device, dtype=x.dtype),
                torch.zeros((), device=x.device, dtype=x.dtype),
            )
        else:
            mem_mask = None

        if self.line_dist_bias is not None and src_line_ids is not None and tgt_line_ids is not None:
            diff = (tgt_line_ids[:, :, None] - src_line_ids[:, None, :]).abs().clamp(max=4)
            is_special = src_line_ids[:, None, :] >= self.cfg.max_lines
            bucket = torch.where(is_special, torch.full_like(diff, 5), diff)
            # line_dist_bias: (H, 6), bucket: (B, L_tgt, L_src) -> (B, H, L_tgt, L_src)
            line_bias = self.line_dist_bias[:, bucket].permute(1, 0, 2, 3).to(dtype=x.dtype)
            mem_mask = line_bias if mem_mask is None else (mem_mask + line_bias)

        for layer in self.layers:
            cos, sin = (cos_full, sin_full) if layer.is_global else (cos_local, sin_local)
            self_mask = None if layer.is_global else sw_mask
            if self.grad_checkpointing and self.training:
                x = checkpoint(
                    layer, x, memory, tgt_line_emb, cos, sin, self_mask, mem_mask,
                    use_reentrant=False,
                )
            else:
                x = layer(x, memory, tgt_line_emb, cos, sin, self_mask, mem_mask)

        h = self.head_norm(F.gelu(self.head_dense(self.final_norm(x))))
        return F.linear(h, self.tok_embeddings.weight, self.decoder_bias)


class LyriDiffV5(nn.Module):
    def __init__(self, cfg: V5Config):
        super().__init__()
        self.cfg = cfg
        self.encoder = ModernBertEncoder(cfg)
        self.memory_proj = nn.Sequential(
            nn.Linear(cfg.en_d, cfg.ja_d, bias=False),
            nn.LayerNorm(cfg.ja_d, eps=cfg.norm_eps, bias=False),
        )
        # Line index embeddings: 0..max_lines-1 for actual lines, max_lines for pad/special
        self.line_emb = nn.Embedding(cfg.max_lines + 1, cfg.ja_d)
        nn.init.normal_(self.line_emb.weight, mean=0.0, std=0.02)
        self.denoiser = ModernBertDenoiser(cfg)

    def set_gradient_checkpointing(self, enabled: bool = True) -> None:
        self.encoder.grad_checkpointing = enabled
        self.denoiser.grad_checkpointing = enabled

    def encode(
        self,
        src_ids: torch.Tensor,
        src_line_ids: torch.Tensor,
        src_pad_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if src_pad_mask is None:
            src_pad_mask = src_ids == self.cfg.en_pad_id
        h = self.encoder(src_ids, src_pad_mask=src_pad_mask)
        return self.memory_proj(h) + self.line_emb(src_line_ids)

    def denoise(
        self,
        tgt_ids: torch.Tensor,
        memory: torch.Tensor,
        tgt_line_ids: torch.Tensor,
        src_pad_mask: torch.Tensor | None = None,
        src_line_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        tgt_le = self.line_emb(tgt_line_ids)
        return self.denoiser(
            tgt_ids,
            memory,
            tgt_le,
            src_pad_mask=src_pad_mask,
            src_line_ids=src_line_ids,
            tgt_line_ids=tgt_line_ids,
        )

    def forward(
        self,
        src_ids: torch.Tensor,
        src_line_ids: torch.Tensor,
        tgt_ids: torch.Tensor,
        tgt_line_ids: torch.Tensor,
    ) -> torch.Tensor:
        src_pad_mask = src_ids == self.cfg.en_pad_id
        memory = self.encode(src_ids, src_line_ids, src_pad_mask=src_pad_mask)
        return self.denoise(
            tgt_ids,
            memory,
            tgt_line_ids,
            src_pad_mask=src_pad_mask,
            src_line_ids=src_line_ids,
        )

    def is_cross_param(self, name: str) -> bool:
        return (
            name.startswith("memory_proj.")
            or name.startswith("line_emb.")
            or ".cross_norm." in name
            or ".cross_attn." in name
            or ".cross_gate" in name
            or "line_dist_bias" in name
        )

    def set_stage(self, stage: int) -> None:
        """Stage 1: freeze pretrained backbones, train bridge + Cross-Attention only.
        Stage 2: unfreeze all parameters.
        """
        if stage == 1:
            for name, p in self.named_parameters():
                p.requires_grad = self.is_cross_param(name)
        elif stage == 2:
            for p in self.parameters():
                p.requires_grad = True
        else:
            raise ValueError(f"Unsupported stage: {stage}")

    def param_groups(self, backbone_lr: float, cross_lr: float, weight_decay: float = 0.01) -> list[dict]:
        cross_decay, cross_nodecay = [], []
        back_decay, back_nodecay = [], []
        for name, p in self.named_parameters():
            if not p.requires_grad:
                continue
            no_decay = (
                p.ndim < 2
                or "norm" in name
                or name.endswith(".bias")
                or "cross_gate" in name
                or "line_dist_bias" in name
            )
            if self.is_cross_param(name):
                (cross_nodecay if no_decay else cross_decay).append(p)
            else:
                (back_nodecay if no_decay else back_decay).append(p)
        groups = []
        if cross_decay:
            groups.append({"params": cross_decay, "lr": cross_lr, "weight_decay": weight_decay})
        if cross_nodecay:
            groups.append({"params": cross_nodecay, "lr": cross_lr, "weight_decay": 0.0})
        if back_decay:
            groups.append({"params": back_decay, "lr": backbone_lr, "weight_decay": weight_decay})
        if back_nodecay:
            groups.append({"params": back_nodecay, "lr": backbone_lr, "weight_decay": 0.0})
        return groups

    @classmethod
    def from_pretrained(
        cls,
        vocab_map_path: str | Path,
        en_model: str = ORIG_EN_MODEL,
        ja_model: str = ORIG_JA_MODEL,
        cfg: V5Config | None = None,
    ) -> "LyriDiffV5":
        from transformers import AutoModel, AutoModelForMaskedLM

        vmap = json.loads(Path(vocab_map_path).read_text(encoding="utf-8"))
        new_to_old = torch.tensor(vmap["new_to_old"], dtype=torch.long)
        if cfg is None:
            cfg = V5Config(ja_vocab=len(new_to_old))
        else:
            assert cfg.ja_vocab == len(new_to_old)

        model = cls(cfg)

        # 1. Load ModernBERT-base English Encoder
        hf_en = AutoModel.from_pretrained(en_model)
        sd_en = hf_en.state_dict()
        with torch.no_grad():
            model.encoder.tok_embeddings.weight.copy_(sd_en["embeddings.tok_embeddings.weight"])
            model.encoder.emb_norm.weight.copy_(sd_en["embeddings.norm.weight"])
            for i, layer in enumerate(model.encoder.layers):
                p = f"layers.{i}"
                if i > 0:
                    layer.attn_norm.weight.copy_(sd_en[f"{p}.attn_norm.weight"])
                layer.attn.Wqkv.weight.copy_(sd_en[f"{p}.attn.Wqkv.weight"])
                layer.attn.Wo.weight.copy_(sd_en[f"{p}.attn.Wo.weight"])
                layer.mlp_norm.weight.copy_(sd_en[f"{p}.mlp_norm.weight"])
                layer.mlp.Wi.weight.copy_(sd_en[f"{p}.mlp.Wi.weight"])
                layer.mlp.Wo.weight.copy_(sd_en[f"{p}.mlp.Wo.weight"])
            model.encoder.final_norm.weight.copy_(sd_en["final_norm.weight"])
        del hf_en, sd_en

        # 2. Load ModernBERT-ja-130m Japanese Denoiser (+ pruned MLM head)
        hf_ja = AutoModelForMaskedLM.from_pretrained(ja_model)
        sd_ja = hf_ja.state_dict()
        with torch.no_grad():
            model.denoiser.tok_embeddings.weight.copy_(
                sd_ja["model.embeddings.tok_embeddings.weight"][new_to_old]
            )
            model.denoiser.emb_norm.weight.copy_(sd_ja["model.embeddings.norm.weight"])
            for i, layer in enumerate(model.denoiser.layers):
                p = f"model.layers.{i}"
                if i > 0:
                    layer.attn_norm.weight.copy_(sd_ja[f"{p}.attn_norm.weight"])
                layer.attn.Wqkv.weight.copy_(sd_ja[f"{p}.attn.Wqkv.weight"])
                layer.attn.Wo.weight.copy_(sd_ja[f"{p}.attn.Wo.weight"])
                layer.mlp_norm.weight.copy_(sd_ja[f"{p}.mlp_norm.weight"])
                layer.mlp.Wi.weight.copy_(sd_ja[f"{p}.mlp.Wi.weight"])
                layer.mlp.Wo.weight.copy_(sd_ja[f"{p}.mlp.Wo.weight"])
            model.denoiser.final_norm.weight.copy_(sd_ja["model.final_norm.weight"])
            model.denoiser.head_dense.weight.copy_(sd_ja["head.dense.weight"])
            model.denoiser.head_norm.weight.copy_(sd_ja["head.norm.weight"])
            model.denoiser.decoder_bias.copy_(sd_ja["decoder.bias"][new_to_old])
        del hf_ja, sd_ja

        return model
