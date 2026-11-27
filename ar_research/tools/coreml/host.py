"""Host-side helpers for E2BStep: embeddings, RoPE tables, masks and a greedy driver.

Everything here runs outside the exported graph. The token embedding table and the PLE table are read
here, and only their outputs are passed into E2BStep.forward.
"""

import torch
from transformers.models.gemma4.modeling_gemma4 import Gemma4TextRotaryEmbedding

PAD_ID = 0
# Finite on purpose: -inf can turn into NaN in some converted graphs. -1e4 is representable in fp16.
MASK_VALUE = -1e4


def embed(text_model, input_ids):
    """input_ids [1, T] long -> (inputs_embeds [1, T, hidden], ple_token [1, T, layers, ple])."""
    with torch.no_grad():
        inputs_embeds = text_model.embed_tokens(input_ids)
        ple_token = text_model.get_per_layer_inputs(input_ids)
    return inputs_embeds, ple_token


def rope_tables(positions, config, dtype=torch.float32):
    """Return (cos_s, sin_s, cos_f, sin_f) for the given positions, shaped [1, T, head_dim] per layer type.

    Uses transformers' own rotary module, so the default (sliding) and proportional (full) inverse
    frequencies match HF exactly by construction.
    """
    rope = Gemma4TextRotaryEmbedding(config)
    positions = positions.reshape(1, -1).long()
    x = torch.zeros(1, positions.shape[1], dtype=dtype)
    cos_s, sin_s = rope(x, positions, "sliding_attention")
    cos_f, sin_f = rope(x, positions, "full_attention")
    return cos_s, sin_s, cos_f, sin_f


def build_masks(q_positions, L, valid_len, sliding_window, dtype):
    """Additive masks [1, 1, T, L] over the L cache slots, for queries at absolute positions q_positions.

    Visible slot kv for query q: kv <= q (causal); for sliding layers also kv > q - sliding_window, which is
    transformers' rule (masking_utils.sliding_window_overlay). That keeps sliding_window keys, the query included.
    Slots kv >= valid_len are always hidden; they hold padding or stale data.
    """
    q = q_positions.reshape(-1, 1).long()
    kv = torch.arange(L, dtype=torch.long).reshape(1, -1)
    full_ok = (kv <= q) & (kv < valid_len)
    sliding_ok = full_ok & (kv > q - sliding_window)

    def to_bias(ok):
        return torch.where(ok, 0.0, MASK_VALUE).to(dtype)[None, None]

    return to_bias(sliding_ok), to_bias(full_ok)


@torch.no_grad()
def make_step_inputs(step, text_model, token_ids, start, T, sliding_window=None):
    """Build the 9 positional inputs of E2BStep.forward for tokens token_ids written at cache index start.

    token_ids has n <= T real tokens; it is padded to T with PAD_ID. Padded slots are written to the cache
    but stay hidden from every real query (see greedy_generate).
    """
    n = len(token_ids)
    if not 1 <= n <= T:
        raise ValueError(f"need 1 <= len(token_ids) <= T, got {n} and {T}")
    if start + T > step.max_len:
        raise ValueError(f"start + T = {start + T} exceeds max_len {step.max_len}")
    config = text_model.config
    ids = torch.tensor([list(token_ids) + [PAD_ID] * (T - n)], dtype=torch.long)
    inputs_embeds, ple_token = embed(text_model, ids)
    dtype = inputs_embeds.dtype
    positions = torch.arange(start, start + T, dtype=torch.long)
    cos_s, sin_s, cos_f, sin_f = rope_tables(positions, config, dtype)
    window = config.sliding_window if sliding_window is None else sliding_window
    mask_s, mask_f = build_masks(positions, step.max_len, start + n, window, dtype)
    write_pos = torch.tensor([start], dtype=torch.int32)
    return inputs_embeds, ple_token, cos_s, sin_s, cos_f, sin_f, mask_s, mask_f, write_pos


@torch.no_grad()
def run_chunk(step, text_model, token_ids, start, T, sliding_window=None):
    """Run one step on token_ids (padded to T). Returns logits [T, vocab]; rows past len(token_ids) are padding."""
    args = make_step_inputs(step, text_model, token_ids, start, T, sliding_window)
    return step(*args)[0]


@torch.no_grad()
def prefill(step, text_model, prompt_ids, prefill_T):
    """Feed the prompt in chunks of prefill_T (the last chunk is padded). Returns the last real logits [vocab].

    The caller resets the cache first. Padded positions are written to cache slots >= len(prompt_ids).
    They are never visible to a real query, because a query at position q only sees slots <= q, and
    the decode steps overwrite each such slot before it is used.
    """
    last = None
    for start in range(0, len(prompt_ids), prefill_T):
        chunk = prompt_ids[start : start + prefill_T]
        logits = run_chunk(step, text_model, chunk, start, prefill_T)
        last = logits[len(chunk) - 1]
    return last


@torch.no_grad()
def greedy_generate(step, text_model, prompt_ids, n_new, prefill_T):
    """Reset the cache, prefill the prompt, then decode n_new tokens greedily (argmax, T=1 per step)."""
    step.reset_cache()
    logits = prefill(step, text_model, list(prompt_ids), prefill_T)
    pos = len(prompt_ids)
    tokens = []
    for k in range(n_new):
        token = int(logits.argmax())
        tokens.append(token)
        if k + 1 < n_new:
            logits = run_chunk(step, text_model, [token], pos, 1)[0]
            pos += 1
    return tokens
