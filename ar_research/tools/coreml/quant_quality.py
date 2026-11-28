"""Quantisation quality on CPU: block-wise symmetric quantisation of the host PLE and embedding tables, and the
palettised 4-bit Core ML variant (pal4g16).

Pure helpers (tested in test_quant_quality.py): block quantiser (codes + fp16 scales), dequantiser, chunked fake
quantisation, storage size of a block-quantised table, int4 packing, and a size report.

Run modes (from the repo root with .venv/bin/python; one process per PyTorch variant, since each loads the model):

  --ple-eval VARIANT     VARIANT in baseline, ple_int8, ple_int4, embed_int8, embed_int4. Loads the bf16 text model
                         (check_real_parity.load_text_model), runs the E2BStep path with host.greedy_generate on the
                         invented prompt from bench reference.json, and writes WORK/quant/VARIANT.json.
  --palettize SRC DST    Palettise a saved Core ML package: kmeans, 4 bits, per_grouped_channel, group size 16.
  --merge                Combine the PyTorch results and the Core ML cells into notes/raw/e2b_quant_quality.json.

Artefacts stay on the SSD, outside the repo: /Volumes/ExtendSSD-W/LyriDiff/coreml_e2b/.
"""

import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

ART = "/Volumes/ExtendSSD-W/LyriDiff/coreml_e2b"
WORK = os.path.join(ART, "bench")
MERGED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "notes", "raw", "e2b_quant_quality.json")
BLOCK = 32
MAX_LEN = 512
PREFILL_T = 64
N_NEW = 32
PLE_SHAPE = (262144, 8960)
VOCAB, HIDDEN = 262144, 1536
SCALE_BYTES = 2  # fp16 scale per block
PYTORCH_VARIANTS = ("baseline", "ple_int8", "ple_int4", "embed_int8", "embed_int4")


# ---- pure helpers (tested in test_quant_quality.py) -----------------------------------------------------

def _blocks(w, block):
    *lead, n = w.shape
    if n % block:
        raise ValueError(f"last axis {n} is not a multiple of block {block}")
    return w.reshape(*lead, n // block, block), lead, n


def block_quantise(w, block, bits):
    """Symmetric block quantisation along the last axis. Returns (codes int8 [..., n], scales fp16 [..., n/block]).

    Codes lie in [-qmax, qmax] with qmax = 2^(bits-1) - 1 (127 or 7). The division uses the fp16-rounded scale that
    is stored, so dequantisation reproduces the codes exactly.
    """
    qmax = 2 ** (bits - 1) - 1
    x, lead, n = _blocks(w.float(), block)
    scale = (x.abs().amax(dim=-1, keepdim=True) / qmax).clamp(min=1e-6).half()
    codes = torch.round(x / scale.float()).clamp(-qmax, qmax).to(torch.int8)
    return codes.reshape(*lead, n), scale.squeeze(-1)


def block_dequantise(codes, scales, block):
    x, lead, n = _blocks(codes.float(), block)
    out = x * scales.float().unsqueeze(-1)
    return out.reshape(*lead, n)


def fake_quantise(w, block, bits, chunk_rows=None):
    """Quantise then dequantise, in the dtype of w. Rows are processed in chunks (blocks never cross rows)."""
    rows = w.shape[0] if chunk_rows is None else chunk_rows
    parts = []
    for chunk in w.split(rows, dim=0):
        codes, scales = block_quantise(chunk, block, bits)
        parts.append(block_dequantise(codes, scales, block).to(w.dtype))
    return torch.cat(parts, dim=0)


def fake_quantise_into(weight, block, bits, chunk_rows=4096):
    """In-place fake quantisation of a parameter, chunk by chunk, so no second full copy is made."""
    with torch.no_grad():
        for start in range(0, weight.shape[0], chunk_rows):
            part = weight[start:start + chunk_rows]
            part.copy_(fake_quantise(part, block, bits))


def storage_bytes(n_elements, block, bits, scale_bytes=SCALE_BYTES):
    """Bytes of a block-quantised table: packed codes (rounded up to whole bytes) plus one scale per block."""
    if n_elements % block:
        raise ValueError("n_elements must be a multiple of block")
    return math.ceil(n_elements * bits / 8) + (n_elements // block) * scale_bytes


def pack_int4(codes):
    """Pack int codes in [-8, 7] two per byte (low nibble first). Returns a numpy uint8 array of ceil(n/2) bytes."""
    flat = codes.reshape(-1).to(torch.int64) & 0xF
    if flat.numel() % 2:
        flat = torch.cat([flat, torch.zeros(1, dtype=torch.int64)])
    packed = (flat[0::2] | (flat[1::2] << 4)).to(torch.uint8).numpy()
    return packed


def unpack_int4(packed, shape):
    p = torch.from_numpy(np.asarray(packed, dtype=np.uint8).copy()).to(torch.int64)
    nib = torch.stack([p & 0xF, p >> 4], dim=1).reshape(-1)[: math.prod(shape)]
    signed = torch.where(nib >= 8, nib - 16, nib)
    return signed.reshape(shape).to(torch.int8)


def table_report(rows, cols, block=BLOCK):
    """On-disk bytes of one table at bf16, and block-quantised at int8 and int4 (codes plus fp16 scales)."""
    n = rows * cols
    return {
        "elements": n,
        "bf16_bytes": n * 2,
        "int8_bytes": storage_bytes(n, block, 8),
        "int4_bytes": storage_bytes(n, block, 4),
        "block": block,
        "scale_bytes": SCALE_BYTES,
    }


# ---- PyTorch greedy evaluation (CLI) ---------------------------------------------------------------------

def _snapshot():
    snaps = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--google--gemma-4-E2B/snapshots/*/"))
    if not snaps:
        raise SystemExit("google/gemma-4-E2B is not in the local Hugging Face cache")
    return snaps[0]


def _peak_rss_gb():
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9


def ple_eval(variant, work=WORK):
    from check_real_parity import load_text_model
    from e2b_step import E2BStep
    import host

    ref_path = os.path.join(work, "reference.json")
    with open(ref_path, encoding="utf-8") as f:
        ref = json.load(f)
    prompt_ids = ref["prompt_ids"]
    hf_ids = ref["hf_bf16_ids"]

    model = load_text_model(_snapshot())
    text = model.model
    step = E2BStep.from_hf(text, text.embed_tokens.weight, max_len=MAX_LEN).eval()

    # Unquantised reference in this same process: last-prompt-position logits and greedy ids.
    base_logits = _last_prompt_logits(step, text, prompt_ids)
    base_greedy = host.greedy_generate(step, text, prompt_ids, N_NEW, prefill_T=PREFILL_T)

    t0 = time.time()
    if variant == "ple_int8":
        fake_quantise_into(text.embed_tokens_per_layer.weight, BLOCK, 8)
    elif variant == "ple_int4":
        fake_quantise_into(text.embed_tokens_per_layer.weight, BLOCK, 4)
    elif variant in ("embed_int8", "embed_int4"):
        bits = 8 if variant == "embed_int8" else 4
        # Replace the input table only. The step's lm_head keeps the original tensor (tied in the checkpoint).
        quantised = fake_quantise(text.embed_tokens.weight.data, BLOCK, bits, chunk_rows=4096)
        text.embed_tokens.weight = nn.Parameter(quantised, requires_grad=False)
    elif variant != "baseline":
        raise ValueError(f"unknown variant {variant!r}")
    quant_s = time.time() - t0

    logits = _last_prompt_logits(step, text, prompt_ids)
    greedy = host.greedy_generate(step, text, prompt_ids, N_NEW, prefill_T=PREFILL_T)
    result = {
        "variant": variant,
        "prompt_tokens": len(prompt_ids),
        "n_new": N_NEW,
        "max_len": MAX_LEN,
        "quantise_s": round(quant_s, 2),
        "greedy_vs_hf_bf16": _agreement(greedy, hf_ids),
        "greedy_vs_unquantised_same_run": _agreement(greedy, base_greedy),
        "unquantised_same_run_vs_hf_bf16": _agreement(base_greedy, hf_ids),
        "max_abs_logit_diff_last_prompt_pos": float((logits - base_logits).abs().max()),
        "greedy_ids": greedy,
        "peak_rss_gb": round(_peak_rss_gb(), 2),
    }
    os.makedirs(os.path.join(work, "quant"), exist_ok=True)
    with open(os.path.join(work, "quant", f"{variant}.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(json.dumps({k: v for k, v in result.items() if k != "greedy_ids"}, indent=2), flush=True)


@torch.no_grad()
def _last_prompt_logits(step, text, prompt_ids):
    import host

    step.reset_cache()
    return host.prefill(step, text, list(prompt_ids), PREFILL_T).float()


def _agreement(got, ref):
    matches = sum(1 for a, b in zip(got, ref) if a == b)
    first = next((i for i, (a, b) in enumerate(zip(got, ref)) if a != b), None)
    return {"matches": matches, "n": len(ref), "first_divergence": first}


# ---- palettisation (CLI) --------------------------------------------------------------------------------

def palettize(src, dst, nbits=4, group=16, mode="uniform"):
    """Palettise with per_grouped_channel LUTs. mode "kmeans" needs scikit-learn, which is not installed (and no new
    dependencies are allowed), so the default is "uniform" (equal-spaced LUT, no fitting)."""
    import coremltools as ct

    model = ct.models.MLModel(src, compute_units=ct.ComputeUnit.CPU_ONLY)
    config = ct.optimize.coreml.OptimizationConfig(
        global_config=ct.optimize.coreml.OpPalettizerConfig(
            mode=mode, nbits=nbits, granularity="per_grouped_channel", group_size=group
        )
    )
    t0 = time.time()
    out = ct.optimize.coreml.palettize_weights(model, config)
    out.save(dst)
    print(f"palettised {src} -> {dst} in {time.time() - t0:.1f}s", flush=True)


# ---- merge ----------------------------------------------------------------------------------------------

def merge(work, out_path):
    import platform

    import coremltools as ct

    quant_dir = os.path.join(work, "quant")
    pytorch = {}
    for variant in PYTORCH_VARIANTS:
        path = os.path.join(quant_dir, f"{variant}.json")
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                pytorch[variant] = json.load(f)
    cells = {}
    cells_dir = os.path.join(work, "cells")
    for name in sorted(os.listdir(cells_dir)):
        if name.startswith("._") or not name.endswith(".json"):
            continue
        with open(os.path.join(cells_dir, name), encoding="utf-8") as f:
            cell = json.load(f)
        if cell.get("variant") in ("int8", "int4b32", "pal4g16"):
            cells[name[:-5]] = cell
    sizes = {
        "ple_table": table_report(*PLE_SHAPE, block=BLOCK),
        "embed_table": table_report(VOCAB, HIDDEN, block=BLOCK),
    }
    doc = {
        "environment": {
            "host": "Mac mini (Apple M4)",
            "macos": platform.mac_ver()[0],
            "torch": torch.__version__,
            "coremltools": ct.__version__,
        },
        "settings": {"block": BLOCK, "max_len": MAX_LEN, "prefill_T": PREFILL_T, "n_new": N_NEW,
                     "scale_bytes": SCALE_BYTES, "pytorch_dtype": "bfloat16"},
        "b2_table_sizes": sizes,
        "b2_pytorch": pytorch,
        "b1_coreml_cpu_only_and_gpu": cells,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
    print(f"merged into {out_path}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--work", default=WORK)
    p.add_argument("--ple-eval", metavar="VARIANT")
    p.add_argument("--palettize", nargs=2, metavar=("SRC", "DST"))
    p.add_argument("--merge", action="store_true")
    p.add_argument("--out", default=os.path.abspath(MERGED))
    args = p.parse_args(argv)
    if args.ple_eval:
        ple_eval(args.ple_eval, args.work)
    if args.palettize:
        palettize(*args.palettize)
    if args.merge:
        merge(args.work, args.out)


if __name__ == "__main__":
    main()
