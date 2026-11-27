"""Export-friendly PyTorch re-implementation of one forward step of the Gemma 4 E2B text decoder.

The step takes already-embedded inputs and writes K/V into a fixed-length cache held in registered
buffers. The token embedding table and the PLE lookup table stay on the host (see host.py).

Shapes (T = query tokens in this step, L = max_len cache slots, KV heads = 1):
  inputs_embeds  [1, T, hidden]        scaled token embedding (HF embed_tokens(input_ids))
  ple_token      [1, T, layers, ple]   HF embed_tokens_per_layer(input_ids) reshaped (token part only)
  cos_s, sin_s   [1, T, 256]           sliding RoPE tables (default rope, theta 1e4), unsqueezed at the head axis
  cos_f, sin_f   [1, T, 512]           full RoPE tables (proportional, partial 0.25), same layout
  mask_s, mask_f [1, 1, T, L]          additive masks: 0 visible, MASK_VALUE hidden
  write_pos      int32 [1]             cache index where this step's T keys/values are written
Returns logits [1, T, vocab] after the final norm, tied lm_head and softcap.

Cache layout: k_sliding / v_sliding [n_sliding_producers, 1, L, 256], k_full / v_full
[n_full_producers, 1, L, 512]. The head axis has size 1 (one KV head) and is kept so that broadcasting
against the 8 query heads works without repeat_kv. Slot order is the layer order of the producers.
Layers 15..34 (KV-shared) read the slot of the last producer of their type (13 for sliding, 14 for full).

Cache write: `cache.index_put_((slot, 0, write_pos + arange(T)), kv[0, 0])` on the root buffer. The
root-buffer form converts to a state update; `index_copy_` and a write through a slice view do not
(coremltools 9, see `_cache_write`).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.activations import ACT2FN

FULL = "full_attention"
SLIDING = "sliding_attention"


def _rotate_half(x):
    # chunk instead of a shape-derived slice: x.shape[-1] // 2 traces to a tensor floor_divide that
    # coremltools cannot convert. The result is identical.
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


class SafeRMSNorm(nn.Module):
    """Gemma4RMSNorm rewritten so that fp16 cannot overflow.

    The HF norm computes x * (mean(x^2) + eps)^-1/2 * weight. Squaring a BOS-token residual of a few hundred
    overflows fp16 (65504), and the converted Core ML graph then yields NaN. Dividing by the per-token max
    first keeps every square at most 1. The result is the same value: with s = max|x| and xs = x / s,
    x * (mean(x^2) + eps)^-1/2 = xs * (mean(xs^2) + eps / s^2)^-1/2.
    """

    def __init__(self, norm):
        super().__init__()
        self.eps = float(norm.eps)
        self.with_scale = bool(norm.with_scale)
        if self.with_scale:
            self.weight = norm.weight  # shared Parameter, not a copy

    def forward(self, x):
        s = x.abs().amax(dim=-1, keepdim=True).clamp(min=1e-4)
        xs = x / s
        mean_sq = xs.pow(2).mean(-1, keepdim=True) + self.eps / (s * s)
        out = xs * torch.pow(mean_sq, -0.5)
        if self.with_scale:
            out = out * self.weight
        return out


def _rope(x, cos, sin):
    # x [1, T, heads, D]; cos/sin [1, T, D]. Same arithmetic as transformers' apply_rotary_pos_emb(unsqueeze_dim=2).
    return x * cos.unsqueeze(2) + _rotate_half(x) * sin.unsqueeze(2)


def _cache_write(cache, slot, write_index, kv):
    """Write kv [1, 1, T, D] into cache [n, 1, L, D] at slot, positions write_index [T], in place.

    The write indexes the root buffer. A write through a slice view (`cache[slot:slot+1, ...] = kv`) is
    traced but lost in the converted Core ML state (checked on coremltools 9: state unchanged after predict).
    """
    zeros = torch.zeros_like(write_index)
    cache.index_put_((zeros + slot, zeros, write_index), kv[0, 0])


class _Layer(nn.Module):
    """References one HF decoder layer's modules. K/V modules exist only on KV-producing layers."""

    def __init__(self, hf_layer, *, layer_type, producer, slot, read_slot):
        super().__init__()
        attn = hf_layer.self_attn
        self.is_full = layer_type == FULL
        self.producer = producer
        self.slot = slot  # cache slot written by this layer (-1 if it does not write)
        self.read_slot = read_slot  # cache slot attended over
        self.head_dim = attn.head_dim
        self.input_layernorm = SafeRMSNorm(hf_layer.input_layernorm)
        self.post_attention_layernorm = SafeRMSNorm(hf_layer.post_attention_layernorm)
        self.pre_feedforward_layernorm = SafeRMSNorm(hf_layer.pre_feedforward_layernorm)
        self.post_feedforward_layernorm = SafeRMSNorm(hf_layer.post_feedforward_layernorm)
        self.mlp = hf_layer.mlp
        self.q_proj = attn.q_proj
        self.q_norm = SafeRMSNorm(attn.q_norm)
        self.o_proj = attn.o_proj
        if producer:
            self.k_proj = attn.k_proj
            self.v_proj = attn.v_proj
            self.k_norm = SafeRMSNorm(attn.k_norm)
            self.v_norm = SafeRMSNorm(attn.v_norm)
        self.per_layer_input_gate = hf_layer.per_layer_input_gate
        self.per_layer_projection = hf_layer.per_layer_projection
        self.post_per_layer_input_norm = SafeRMSNorm(hf_layer.post_per_layer_input_norm)
        self.register_buffer("layer_scalar", hf_layer.layer_scalar)


class E2BStep(nn.Module):
    def __init__(
        self,
        *,
        layers,
        norm,
        per_layer_model_projection,
        per_layer_projection_norm,
        lm_head_weight,
        act_fn,
        num_layers,
        ple_dim,
        ple_proj_scale,
        ple_input_scale,
        softcap,
        n_sliding,
        n_full,
        head_dim_sliding,
        head_dim_full,
        max_len,
    ):
        super().__init__()
        dtype = lm_head_weight.dtype
        self.layers = nn.ModuleList(layers)
        self.norm = SafeRMSNorm(norm)
        self.per_layer_model_projection = per_layer_model_projection
        self.per_layer_projection_norm = SafeRMSNorm(per_layer_projection_norm)
        self.act_fn = act_fn
        self.lm_head_weight = lm_head_weight  # tied output projection (same tensor as the host token table)
        self.num_layers = num_layers
        self.ple_dim = ple_dim
        self.ple_proj_scale = ple_proj_scale
        self.ple_input_scale = ple_input_scale
        self.softcap = softcap
        self.max_len = max_len
        # Set only while tracing for Core ML (see export_coreml.convert_step). A Python int keeps T out of
        # the graph; shape-derived T traces to aten::size -> aten::Int, which coremltools cannot convert.
        self.trace_T = None
        self.register_buffer("k_sliding", torch.zeros(n_sliding, 1, max_len, head_dim_sliding, dtype=dtype))
        self.register_buffer("v_sliding", torch.zeros(n_sliding, 1, max_len, head_dim_sliding, dtype=dtype))
        self.register_buffer("k_full", torch.zeros(n_full, 1, max_len, head_dim_full, dtype=dtype))
        self.register_buffer("v_full", torch.zeros(n_full, 1, max_len, head_dim_full, dtype=dtype))

    @classmethod
    def from_hf(cls, text_model, lm_head_weight, max_len):
        """Build from a transformers Gemma4TextModel. Modules and parameters are referenced, not copied."""
        config = text_model.config
        if config.attention_k_eq_v:
            raise NotImplementedError("attention_k_eq_v is not supported")
        if config.num_key_value_heads != 1:
            raise NotImplementedError("only one KV head is supported")
        if not config.hidden_size_per_layer_input:
            raise NotImplementedError("PLE is required")

        layer_types = list(config.layer_types)
        modes = config.kv_sharing_modes  # None / "store" (producer) / "reuse" (consumer)
        slot_of = {}
        n_slots = {SLIDING: 0, FULL: 0}
        for i, mode in enumerate(modes):
            if mode != "reuse":
                slot_of[i] = n_slots[layer_types[i]]
                n_slots[layer_types[i]] += 1
        # The last producer of each type is the one consumers read from.
        last_producer = {layer_types[i]: i for i, mode in enumerate(modes) if mode == "store"}

        layers = []
        for i, hf_layer in enumerate(text_model.layers):
            producer = modes[i] != "reuse"
            read_slot = slot_of[i] if producer else slot_of[last_producer[layer_types[i]]]
            layers.append(
                _Layer(
                    hf_layer,
                    layer_type=layer_types[i],
                    producer=producer,
                    slot=slot_of.get(i, -1),
                    read_slot=read_slot,
                )
            )

        head_dim = {}
        for hf_layer, layer_type in zip(text_model.layers, layer_types):
            head_dim.setdefault(layer_type, hf_layer.self_attn.head_dim)

        return cls(
            layers=layers,
            norm=text_model.norm,
            per_layer_model_projection=text_model.per_layer_model_projection,
            per_layer_projection_norm=text_model.per_layer_projection_norm,
            lm_head_weight=lm_head_weight,
            act_fn=ACT2FN[config.hidden_activation],
            num_layers=config.num_hidden_layers,
            ple_dim=config.hidden_size_per_layer_input,
            ple_proj_scale=text_model.per_layer_model_projection_scale,
            ple_input_scale=text_model.per_layer_input_scale,
            softcap=float(config.final_logit_softcapping),
            n_sliding=n_slots[SLIDING],
            n_full=n_slots[FULL],
            head_dim_sliding=head_dim[SLIDING],
            head_dim_full=head_dim[FULL],
            max_len=max_len,
        )

    def reset_cache(self):
        with torch.no_grad():
            for buf in (self.k_sliding, self.v_sliding, self.k_full, self.v_full):
                buf.zero_()

    def forward(self, inputs_embeds, ple_token, cos_s, sin_s, cos_f, sin_f, mask_s, mask_f, write_pos):
        T = self.trace_T if self.trace_T is not None else inputs_embeds.shape[1]

        # Per-Layer Embeddings: context part from the hidden input, combined with the token part.
        ctx = self.per_layer_model_projection(inputs_embeds) * self.ple_proj_scale
        ctx = self.per_layer_projection_norm(ctx.reshape(1, T, self.num_layers, self.ple_dim))
        ple = (ctx + ple_token) * self.ple_input_scale

        write_index = write_pos.to(torch.long) + torch.arange(T, dtype=torch.long, device=inputs_embeds.device)

        h = inputs_embeds
        for i, layer in enumerate(self.layers):
            if layer.is_full:
                cos, sin, mask = cos_f, sin_f, mask_f
                k_cache, v_cache = self.k_full, self.v_full
            else:
                cos, sin, mask = cos_s, sin_s, mask_s
                k_cache, v_cache = self.k_sliding, self.v_sliding

            x = layer.input_layernorm(h)
            q = layer.q_norm(layer.q_proj(x).view(1, T, -1, layer.head_dim))
            q = _rope(q, cos, sin).transpose(1, 2)  # [1, H, T, D]

            if layer.producer:
                k = layer.k_norm(layer.k_proj(x).view(1, T, 1, layer.head_dim))
                k = _rope(k, cos, sin).transpose(1, 2)  # [1, 1, T, D]
                v = layer.v_norm(layer.v_proj(x).view(1, T, 1, layer.head_dim)).transpose(1, 2)
                _cache_write(k_cache, layer.slot, write_index, k)
                _cache_write(v_cache, layer.slot, write_index, v)

            k_all = k_cache[layer.read_slot : layer.read_slot + 1]  # [1, 1, L, D]
            v_all = v_cache[layer.read_slot : layer.read_slot + 1]
            scores = torch.matmul(q, k_all.transpose(-1, -2)) + mask  # scaling is 1.0 in Gemma 4
            probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
            attn = torch.matmul(probs, v_all).transpose(1, 2).reshape(1, T, -1)
            h = h + layer.post_attention_layernorm(layer.o_proj(attn))

            residual = h
            h = residual + layer.post_feedforward_layernorm(
                layer.mlp(layer.pre_feedforward_layernorm(residual))
            )

            residual = h
            g = self.act_fn(layer.per_layer_input_gate(h)) * ple[:, :, i, :]
            g = layer.post_per_layer_input_norm(layer.per_layer_projection(g))
            h = residual + g
            h = h * layer.layer_scalar

        h = self.norm(h)
        logits = F.linear(h, self.lm_head_weight)
        return torch.tanh(logits / self.softcap) * self.softcap
