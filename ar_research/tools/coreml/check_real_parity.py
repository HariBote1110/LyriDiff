"""Real-weight parity check: E2BStep (host greedy driver) vs transformers on google/gemma-4-E2B.

Run from the repo root:
    .venv/bin/python ar_research/tools/coreml/check_real_parity.py

Loads the text decoder from the local Hugging Face cache (local_files_only, no download) in bf16 on CPU.
It builds the text model once and copies the `model.language_model.*` tensors in one at a time, so only
one copy of the weights exists. E2BStep references the same tensors. Prints numbers and token ids only.
"""

import glob
import json
import os
import resource
import sys
import time

import torch
from safetensors import safe_open
from transformers import AutoTokenizer, Gemma4ForCausalLM, Gemma4TextConfig
from transformers.initialization import no_init_weights

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import host  # noqa: E402
from e2b_step import E2BStep  # noqa: E402

MODEL_ID = "google/gemma-4-E2B"
MAX_LEN = 512
PREFILL_T = 64
N_NEW = 32
# Invented neutral English text (not song lyrics).
PROMPT = (
    "The weather report said rain would reach the western hills by noon, so the commuters "
    "at the old station pulled up their collars and checked the departure board again. "
    "A regional train was running twelve minutes late because of a signal fault near the river bridge, "
    "and a woman with two suitcases asked the ticket clerk whether the next service would still "
    "reach the coast before dark."
)


def peak_rss_gb():
    # ru_maxrss is in bytes on macOS.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9


def load_text_model(snapshot):
    with open(os.path.join(snapshot, "config.json")) as f:
        text_cfg = json.load(f)["text_config"]
    text_cfg = {k: v for k, v in text_cfg.items() if k not in ("model_type", "dtype")}
    config = Gemma4TextConfig(**text_cfg)
    config._attn_implementation = "eager"

    # Build in bf16 without random init. Buffers that are computed explicitly in fp32 (RoPE inv_freq) keep fp32.
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with no_init_weights():
            model = Gemma4ForCausalLM(config)
    finally:
        torch.set_default_dtype(previous)

    params = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    loaded = set()
    with safe_open(os.path.join(snapshot, "model.safetensors"), framework="pt") as f:
        for key in f.keys():
            if not key.startswith("model.language_model."):
                continue
            name = "model." + key[len("model.language_model.") :]
            target = params.get(name, buffers.get(name))
            if target is None:
                continue
            with torch.no_grad():
                target.copy_(f.get_tensor(key))
            loaded.add(name)
    model.lm_head.weight = model.model.embed_tokens.weight  # tied in the E2B config
    missing = [n for n in list(params) + list(buffers) if n not in loaded and "lm_head" not in n]
    print(f"loaded tensors: {len(loaded)}; not in checkpoint (buffers etc.): {missing[:8]}")
    return model.eval()


def main():
    snapshots = glob.glob(os.path.expanduser(f"~/.cache/huggingface/hub/models--google--gemma-4-E2B/snapshots/*/"))
    if not snapshots:
        raise SystemExit("google/gemma-4-E2B is not in the local Hugging Face cache")
    snapshot = snapshots[0]

    t0 = time.time()
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = load_text_model(snapshot)
    print(f"load time {time.time() - t0:.1f}s; peak RSS after load {peak_rss_gb():.2f} GB", flush=True)

    prompt_ids = tokenizer(PROMPT, add_special_tokens=True)["input_ids"]
    print(f"prompt tokens: {len(prompt_ids)} (incl. BOS); ids: {prompt_ids}")
    print(f"prompt text: {PROMPT}")

    input_ids = torch.tensor([prompt_ids])
    with torch.no_grad():
        hf_last_logits = model(input_ids=input_ids, use_cache=False).logits[0, -1].float()
        hf_out = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=N_NEW,
            min_new_tokens=N_NEW,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
        )
    hf_tokens = hf_out[0, len(prompt_ids) :].tolist()
    print(f"HF greedy ids: {hf_tokens}")
    print(f"HF greedy text: {tokenizer.decode(hf_tokens)!r}")

    text_model = model.model
    step = E2BStep.from_hf(text_model, model.lm_head.weight, max_len=MAX_LEN)

    with torch.no_grad():
        step.reset_cache()
        my_last_logits = host.prefill(step, text_model, prompt_ids, PREFILL_T).float()
    logit_diff = (my_last_logits - hf_last_logits).abs().max().item()

    my_tokens = host.greedy_generate(step, text_model, prompt_ids, N_NEW, prefill_T=PREFILL_T)
    print(f"E2BStep greedy ids: {my_tokens}")
    print(f"E2BStep greedy text: {tokenizer.decode(my_tokens)!r}")

    matches = sum(a == b for a, b in zip(hf_tokens, my_tokens))
    first_div = next((i for i, (a, b) in enumerate(zip(hf_tokens, my_tokens)) if a != b), None)
    print(f"greedy token matches: {matches} / {N_NEW}")
    print(f"first divergence index: {first_div}")
    print(f"max abs logit diff at last prompt position: {logit_diff:.4e}")

    # Informational: one T=1 decode step on CPU (median of 5), after the prompt.
    step.reset_cache()
    host.prefill(step, text_model, prompt_ids, PREFILL_T)
    times = []
    pos = len(prompt_ids)
    for _ in range(5):
        t1 = time.perf_counter()
        host.run_chunk(step, text_model, [my_tokens[0]], pos, 1)
        times.append(time.perf_counter() - t1)
    times.sort()
    print(f"T=1 step time (CPU, bf16, median of 5): {times[2] * 1000:.1f} ms")
    print(f"peak RSS at end: {peak_rss_gb():.2f} GB")


if __name__ == "__main__":
    main()
