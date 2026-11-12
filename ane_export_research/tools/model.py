"""ランダム重みのエンコーダ + cross-attention デノイザ（計測用の使い捨て実装）。

- style="ane":   全投影を Conv2d(kernel 1)、内部レイアウト (B, C, 1, L)。LayerNorm はチャネル方向のみの真の per-token 正規化。
- style="plain": nn.Linear、レイアウト (B, L, C)、nn.LayerNorm、attention は matmul + softmax で手書き。
- output="logits": デノイザは (B, T, V) のロジットを返す。
- output="argmax": デノイザはグラフ内で (token_ids int32 (B, T), confidence float (B, T)) を返す。
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

HEAD_DIM = 64
LN_EPS = 1e-5
INIT_STD = 0.02
SEED = 0

PRESETS = {
    "s130": dict(d=640, Le=6, Ld=12, vocab=32000, src_len=256, tgt_len=256),
    "s195": dict(d=768, Le=8, Ld=12, vocab=32000, src_len=256, tgt_len=256),
    "s400": dict(d=1024, Le=8, Ld=16, vocab=32000, src_len=256, tgt_len=256),
    "debug": dict(d=128, Le=1, Ld=1, vocab=1000, src_len=16, tgt_len=16),
}


class LayerNormANE(nn.Module):
    """チャネル次元 (dim=1) だけで平均・分散を取る per-position LayerNorm。"""

    def __init__(self, C, eps=LN_EPS):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(1, C, 1, 1))
        self.bias = nn.Parameter(torch.zeros(1, C, 1, 1))

    def forward(self, x):
        mean = x.mean(dim=1, keepdim=True)
        var = (x - mean).pow(2).mean(dim=1, keepdim=True)
        return (x - mean) * torch.rsqrt(var + self.eps) * self.weight + self.bias


def _make_ln(d, style):
    if style == "ane":
        return LayerNormANE(d)
    return nn.LayerNorm(d, eps=LN_EPS)


def _make_proj(d_in, d_out, style):
    if style == "ane":
        return nn.Conv2d(d_in, d_out, kernel_size=1)
    return nn.Linear(d_in, d_out)


class Attention(nn.Module):
    """self-attention（kv=None）と cross-attention（kv=memory）の共通実装。マスクなし。"""

    def __init__(self, d, style):
        super().__init__()
        assert d % HEAD_DIM == 0
        self.style = style
        self.d = d
        self.H = d // HEAD_DIM
        self.D = HEAD_DIM
        self.q = _make_proj(d, d, style)
        self.k = _make_proj(d, d, style)
        self.v = _make_proj(d, d, style)
        self.o = _make_proj(d, d, style)

    def forward(self, x, kv=None):
        if kv is None:
            kv = x
        if self.style == "ane":
            B, _, _, Lq = x.shape
            Lk = kv.shape[-1]
            q = self.q(x).reshape(B, self.H, self.D, Lq)
            k = self.k(kv).reshape(B, self.H, self.D, Lk)
            v = self.v(kv).reshape(B, self.H, self.D, Lk)
            scores = torch.einsum("bhdi,bhdj->bhij", q, k) * (self.D ** -0.5)
            p = torch.softmax(scores, dim=-1)
            out = torch.einsum("bhij,bhdj->bhdi", p, v).reshape(B, self.d, 1, Lq)
            return self.o(out)
        B, Lq, _ = x.shape
        Lk = kv.shape[1]
        q = self.q(x).reshape(B, Lq, self.H, self.D).transpose(1, 2)
        k = self.k(kv).reshape(B, Lk, self.H, self.D).transpose(1, 2)
        v = self.v(kv).reshape(B, Lk, self.H, self.D).transpose(1, 2)
        scores = (q @ k.transpose(-1, -2)) * (self.D ** -0.5)
        p = torch.softmax(scores, dim=-1)
        out = (p @ v).transpose(1, 2).reshape(B, Lq, self.d)
        return self.o(out)


class FFN(nn.Module):
    def __init__(self, d, style):
        super().__init__()
        self.fc1 = _make_proj(d, 4 * d, style)
        self.fc2 = _make_proj(4 * d, d, style)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class EncoderBlock(nn.Module):
    def __init__(self, d, style):
        super().__init__()
        self.ln1 = _make_ln(d, style)
        self.attn = Attention(d, style)
        self.ln2 = _make_ln(d, style)
        self.ffn = FFN(d, style)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        return x + self.ffn(self.ln2(x))


class DecoderBlock(nn.Module):
    def __init__(self, d, style):
        super().__init__()
        self.ln1 = _make_ln(d, style)
        self.self_attn = Attention(d, style)
        self.ln2 = _make_ln(d, style)
        self.cross_attn = Attention(d, style)
        self.ln3 = _make_ln(d, style)
        self.ffn = FFN(d, style)

    def forward(self, x, memory):
        x = x + self.self_attn(self.ln1(x))
        x = x + self.cross_attn(self.ln2(x), kv=memory)
        return x + self.ffn(self.ln3(x))


class Encoder(nn.Module):
    def __init__(self, tok, d, n_layers, src_len, style):
        super().__init__()
        self.style = style
        self.tok = tok
        self.pos = nn.Parameter(torch.randn(src_len, d) * INIT_STD)
        self.blocks = nn.ModuleList(EncoderBlock(d, style) for _ in range(n_layers))
        self.ln_f = _make_ln(d, style)

    def forward(self, src_ids):
        x = self.tok(src_ids) + self.pos  # (B, S, d)
        if self.style == "ane":
            x = x.transpose(1, 2).unsqueeze(2)  # (B, d, 1, S)
        for blk in self.blocks:
            x = blk(x)
        return self.ln_f(x)


class Denoiser(nn.Module):
    def __init__(self, tok, d, n_layers, tgt_len, style, output):
        super().__init__()
        assert output in ("logits", "argmax")
        self.style = style
        self.output = output
        self.tok = tok
        self.pos = nn.Parameter(torch.randn(tgt_len, d) * INIT_STD)
        self.blocks = nn.ModuleList(DecoderBlock(d, style) for _ in range(n_layers))
        self.ln_f = _make_ln(d, style)

    def forward(self, tgt_ids, memory):
        x = self.tok(tgt_ids) + self.pos  # (B, T, d)
        if self.style == "ane":
            x = x.transpose(1, 2).unsqueeze(2)  # (B, d, 1, T)
        for blk in self.blocks:
            x = blk(x, memory)
        x = self.ln_f(x)
        if self.style == "ane":
            logits = F.conv2d(x, self.tok.weight[:, :, None, None])  # tied, (B, V, 1, T)
            logits = logits.squeeze(2).transpose(1, 2)  # (B, T, V)
        else:
            logits = F.linear(x, self.tok.weight)  # tied, (B, T, V)
        if self.output == "logits":
            return logits
        conf = torch.softmax(logits, dim=-1).max(dim=-1).values  # (B, T) float32
        ids = logits.argmax(dim=-1).to(torch.int32)  # (B, T) int32
        return ids, conf


def build_pair(preset, style, output):
    """(encoder, denoiser) を返す。トークン埋め込みは両者で共有する。seed は SEED 固定。"""
    if style not in ("ane", "plain"):
        raise ValueError(f"unknown style {style!r}")
    cfg = PRESETS[preset]
    torch.manual_seed(SEED)
    tok = nn.Embedding(cfg["vocab"], cfg["d"])
    nn.init.normal_(tok.weight, std=INIT_STD)
    enc = Encoder(tok, cfg["d"], cfg["Le"], cfg["src_len"], style)
    dec = Denoiser(tok, cfg["d"], cfg["Ld"], cfg["tgt_len"], style, output)
    for root in (enc, dec):
        for m in root.modules():
            if isinstance(m, (nn.Linear, nn.Conv2d)):
                nn.init.normal_(m.weight, std=INIT_STD)
                nn.init.zeros_(m.bias)
    enc.eval()
    dec.eval()
    return enc, dec


def count_unique_params(*modules):
    """共有パラメータを 1 回だけ数える。"""
    seen = set()
    total = 0
    for mod in modules:
        for p in mod.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
    return total


def count_module_params(module):
    return sum(p.numel() for p in module.parameters())
