"""Encoder と cross-attention デノイザ（nn.Linear・レイアウト (B, L, C)・手書き attention）。

構成は ane_export_research/tools/model.py の style="plain"・output="logits" と同じ（計測済み）。
マスクは使わず、時刻の入力も無い。出力層は埋め込みと重みを共有する。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from lyridiff.config import HEAD_DIM, INIT_STD, LN_EPS, ModelConfig


class Attention(nn.Module):
    """self-attention（kv=None）と cross-attention（kv=memory）の共通実装。マスクなし。"""

    def __init__(self, d: int):
        super().__init__()
        assert d % HEAD_DIM == 0, f"d={d} は HEAD_DIM={HEAD_DIM} の倍数でなければならない"
        self.d = d
        self.n_heads = d // HEAD_DIM
        self.q = nn.Linear(d, d)
        self.k = nn.Linear(d, d)
        self.v = nn.Linear(d, d)
        self.o = nn.Linear(d, d)
        # True: F.scaled_dot_product_attention（学習と PyTorch 推論）。
        # False: 手書きの matmul + softmax（ONNX / CoreML の書き出し用）。
        self.fused = True

    def forward(self, x: torch.Tensor, kv: torch.Tensor | None = None) -> torch.Tensor:
        if kv is None:
            kv = x
        B, Lq, _ = x.shape
        Lk = kv.shape[1]
        q = self.q(x).reshape(B, Lq, self.n_heads, HEAD_DIM).transpose(1, 2)
        k = self.k(kv).reshape(B, Lk, self.n_heads, HEAD_DIM).transpose(1, 2)
        v = self.v(kv).reshape(B, Lk, self.n_heads, HEAD_DIM).transpose(1, 2)
        if self.fused:
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        else:
            scores = (q @ k.transpose(-1, -2)) * (HEAD_DIM ** -0.5)
            p = torch.softmax(scores, dim=-1)
            out = p @ v
        out = out.transpose(1, 2).reshape(B, Lq, self.d)
        return self.o(out)


from torch.utils.checkpoint import checkpoint as _ckpt


def set_fused_attention(module: nn.Module, enabled: bool) -> None:
    """module 以下の全 Attention の fused を設定する。書き出しでは False にする。"""
    for m in module.modules():
        if isinstance(m, Attention):
            m.fused = enabled


def set_gradient_checkpointing(module: nn.Module, enabled: bool) -> None:
    """Enable or disable activation checkpointing on Encoder and Denoiser blocks."""
    for m in module.modules():
        if isinstance(m, (Encoder, Denoiser)):
            m.grad_checkpoint = enabled


class FFN(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.fc1 = nn.Linear(d, 4 * d)
        self.fc2 = nn.Linear(4 * d, d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x)))


class EncoderBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d, eps=LN_EPS)
        self.attn = Attention(d)
        self.ln2 = nn.LayerNorm(d, eps=LN_EPS)
        self.ffn = FFN(d)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        return x + self.ffn(self.ln2(x))


class DecoderBlock(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d, eps=LN_EPS)
        self.self_attn = Attention(d)
        self.ln2 = nn.LayerNorm(d, eps=LN_EPS)
        self.cross_attn = Attention(d)
        self.ln3 = nn.LayerNorm(d, eps=LN_EPS)
        self.ffn = FFN(d)

    def forward(self, x: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.ln1(x))
        x = x + self.cross_attn(self.ln2(x), kv=memory)
        return x + self.ffn(self.ln3(x))


class Encoder(nn.Module):
    def __init__(self, tok: nn.Embedding, cfg: ModelConfig):
        super().__init__()
        self.tok = tok
        self.pos = nn.Parameter(torch.empty(cfg.canvas.length, cfg.d))
        self.blocks = nn.ModuleList(EncoderBlock(cfg.d) for _ in range(cfg.enc_layers))
        self.ln_f = nn.LayerNorm(cfg.d, eps=LN_EPS)
        self.grad_checkpoint = False

    def forward(self, src_ids: torch.Tensor) -> torch.Tensor:
        x = self.tok(src_ids) + self.pos  # (B, L, d)
        for blk in self.blocks:
            if self.grad_checkpoint and self.training:
                x = _ckpt(blk, x, use_reentrant=False)
            else:
                x = blk(x)
        return self.ln_f(x)


class Denoiser(nn.Module):
    def __init__(self, tok: nn.Embedding, cfg: ModelConfig):
        super().__init__()
        self.tok = tok
        self.pos = nn.Parameter(torch.empty(cfg.canvas.length, cfg.d))
        self.blocks = nn.ModuleList(DecoderBlock(cfg.d) for _ in range(cfg.dec_layers))
        self.ln_f = nn.LayerNorm(cfg.d, eps=LN_EPS)
        self.grad_checkpoint = False

    def hidden(self, tgt_ids: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        """Decoder states after the final LayerNorm: (B, L, d)."""
        x = self.tok(tgt_ids) + self.pos  # (B, L, d)
        for blk in self.blocks:
            if self.grad_checkpoint and self.training:
                x = _ckpt(blk, x, memory, use_reentrant=False)
            else:
                x = blk(x, memory)
        return self.ln_f(x)

    def project(self, h: torch.Tensor) -> torch.Tensor:
        """Tied output layer: [..., d] -> [..., V]. Works for any leading shape."""
        return F.linear(h, self.tok.weight)  # 出力層は埋め込みと共有

    def forward(self, tgt_ids: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        return self.project(self.hidden(tgt_ids, memory))  # (B, L, V)


class LyriDiffModel(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab, cfg.d)
        self.encoder = Encoder(self.tok, cfg)
        self.denoiser = Denoiser(self.tok, cfg)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=INIT_STD)
                if isinstance(m, nn.Linear):
                    nn.init.zeros_(m.bias)
        nn.init.normal_(self.encoder.pos, std=INIT_STD)
        nn.init.normal_(self.denoiser.pos, std=INIT_STD)

    def forward(self, src_ids: torch.Tensor, tgt_ids: torch.Tensor) -> torch.Tensor:
        return self.denoiser(tgt_ids, self.encoder(src_ids))

    def forward_hidden(self, src_ids: torch.Tensor, tgt_ids: torch.Tensor) -> torch.Tensor:
        """Decoder states (B, L, d), before the vocabulary projection."""
        return self.denoiser.hidden(tgt_ids, self.encoder(src_ids))


def count_unique_params(module: nn.Module) -> int:
    """共有パラメータを 1 回だけ数える。"""
    seen: set[int] = set()
    total = 0
    for p in module.parameters():
        if id(p) not in seen:
            seen.add(id(p))
            total += p.numel()
    return total
