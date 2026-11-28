"""Measure the converted E2B Core ML models on this Mac: sizes, load time, latency, compute plan, greedy check.

Modes (run from the repo root with .venv/bin/python):
  --prepare                   save the embedding and PLE tables (fp16 .npy) and the text config to WORK
  --reference                 greedy ids on the invented prompt: HF bf16 (check_real_parity path) and eager fp16 E2BStep
  --cell VARIANT CU           measure one (variant, compute unit) cell into WORK/cells/
  --cell VARIANT CU --greedy-only   only sizes, load and the greedy check (used for CPU_ONLY)
  --merge                     combine reference and cells into ar_research/notes/raw/e2b_coreml_matrix.json

WORK defaults to /Volumes/ExtendSSD-W/LyriDiff/coreml_e2b/bench. One process per cell keeps memory and ANE
state separate between cells. run_matrix.sh drives all of it.
"""

import argparse
import glob
import json
import os
import resource
import sys
import time
from collections import Counter

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import host  # noqa: E402
import export_coreml as ex  # noqa: E402

ART = "/Volumes/ExtendSSD-W/LyriDiff/coreml_e2b"
WORK = os.path.join(ART, "bench")
MERGED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "notes", "raw", "e2b_coreml_matrix.json")
N_NEW = 32
DECODE_WARMUP, DECODE_CALLS = 5, 50
PREFILL_WARMUP, PREFILL_CALLS = 2, 10
SONG_PROMPT_TOKENS = 640
SONG_DECODE_TOKENS = 500
DEVICE_LABELS = {
    "MLNeuralEngineComputeDevice": "NE",
    "MLGPUComputeDevice": "GPU",
    "MLCPUComputeDevice": "CPU",
}


# ---- pure helpers (tested in test_export_coreml.py) -------------------------------------------------------

def latency_summary(times_ms):
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "median_ms": float(np.median(arr)),
        "p90_ms": float(np.percentile(arr, 90)),
        "n": int(arr.size),
    }


def song_estimate_s(prefill_ms, decode_ms):
    """Estimate only: 10 prefill calls of 64 tokens (about 640 prompt tokens) plus 500 decode steps."""
    return (10 * prefill_ms + 500 * decode_ms) / 1000.0


def device_label(class_name):
    return DEVICE_LABELS.get(class_name, "unknown")


def greedy_agreement(got, ref):
    n = len(ref)
    matches = sum(1 for a, b in zip(got, ref) if a == b)
    first = next((i for i, (a, b) in enumerate(zip(got, ref)) if a != b), None)
    return {"matches": matches, "n": n, "first_divergence": first}


# ---- environment helpers ----------------------------------------------------------------------------------

def peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9


def dir_size_gb(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    return total / 1e9


def snapshot_dir():
    snaps = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--google--gemma-4-E2B/snapshots/*/"))
    if not snaps:
        raise SystemExit("google/gemma-4-E2B is not in the local Hugging Face cache")
    return snaps[0]


def load_text_config(snapshot):
    from transformers import Gemma4TextConfig

    with open(os.path.join(snapshot, "config.json")) as f:
        text_cfg = json.load(f)["text_config"]
    text_cfg = {k: v for k, v in text_cfg.items() if k not in ("model_type", "dtype")}
    config = Gemma4TextConfig(**text_cfg)
    config._attn_implementation = "eager"
    return config


def load_tables(work):
    embed = np.load(os.path.join(work, "embed_fp16.npy"), mmap_mode="r")
    ple = np.load(os.path.join(work, "ple_fp16.npy"), mmap_mode="r")
    with open(os.path.join(work, "tables.json")) as f:
        scales = json.load(f)
    return dict(embed=embed, ple=ple, embed_scale=scales["embed_scale"], ple_scale=scales["ple_scale"])


def load_reference(work):
    with open(os.path.join(work, "reference.json")) as f:
        return json.load(f)


# ---- modes -------------------------------------------------------------------------------------------------

def prepare(work):
    os.makedirs(work, exist_ok=True)
    config = load_text_config(snapshot_dir())
    model, _ = ex.build_real_step()
    tables = ex.numpy_tables(model.model)
    np.save(os.path.join(work, "embed_fp16.npy"), np.ascontiguousarray(tables["embed"]))
    np.save(os.path.join(work, "ple_fp16.npy"), np.ascontiguousarray(tables["ple"]))
    with open(os.path.join(work, "tables.json"), "w") as f:
        json.dump({"embed_scale": tables["embed_scale"], "ple_scale": tables["ple_scale"],
                   "num_hidden_layers": config.num_hidden_layers,
                   "hidden_size_per_layer_input": config.hidden_size_per_layer_input}, f)
    print(f"tables saved; peak RSS {peak_rss_gb():.2f} GB", flush=True)


def compute_reference(work):
    from transformers import AutoTokenizer

    from check_real_parity import N_NEW as CHECK_N_NEW, PROMPT, load_text_model
    from e2b_step import E2BStep

    assert CHECK_N_NEW == N_NEW
    snapshot = snapshot_dir()
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    model = load_text_model(snapshot)
    prompt_ids = tokenizer(PROMPT, add_special_tokens=True)["input_ids"]
    input_ids = torch.tensor([prompt_ids])
    with torch.no_grad():
        hf_out = model.generate(
            input_ids=input_ids,
            attention_mask=torch.ones_like(input_ids),
            max_new_tokens=N_NEW,
            min_new_tokens=N_NEW,
            do_sample=False,
            use_cache=True,
            pad_token_id=tokenizer.pad_token_id,
        )
    hf_tokens = hf_out[0, len(prompt_ids):].tolist()
    print(f"HF bf16 greedy ids: {hf_tokens}", flush=True)

    model.half()
    text = model.model
    step = E2BStep.from_hf(text, text.embed_tokens.weight, max_len=ex.MAX_LEN).eval()
    eager_tokens = host.greedy_generate(step, text, prompt_ids, N_NEW, prefill_T=ex.PREFILL_T)
    print(f"eager fp16 greedy ids: {eager_tokens}", flush=True)
    os.makedirs(work, exist_ok=True)
    with open(os.path.join(work, "reference.json"), "w") as f:
        json.dump({
            "prompt_text": PROMPT,
            "prompt_ids": prompt_ids,
            "n_new": N_NEW,
            "hf_bf16_ids": hf_tokens,
            "eager_fp16_ids": eager_tokens,
            "eager_vs_hf_bf16": greedy_agreement(eager_tokens, hf_tokens),
        }, f, indent=2)


def plan_summary(path, cu):
    import coremltools as ct
    from coremltools.models.compute_plan import MLComputePlan

    plan = MLComputePlan.load_from_path(path, compute_units=getattr(ct.ComputeUnit, cu))
    fn = plan.model_structure.program.functions["main"]
    counts, cost, counts_non_const = Counter(), Counter(), Counter()
    total_cost = 0.0
    for op in fn.block.operations:
        usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
        label = device_label(type(usage.preferred_compute_device).__name__ if usage else None)
        counts[label] += 1
        if op.operator_name != "const":
            counts_non_const[label] += 1
        est = plan.get_estimated_cost_for_mlprogram_operation(op)
        w = float(est.weight) if est is not None else 0.0
        cost[label] += w
        total_cost += w
    shares = {k: (cost[k] / total_cost if total_cost else None) for k in ("NE", "GPU", "CPU", "unknown")}
    return {
        "ops_all": dict(counts),
        "ops_non_const": dict(counts_non_const),
        "cost_share": shares,
        "total_ops": sum(counts.values()),
    }


def load_model(path, cu):
    import coremltools as ct

    t0 = time.perf_counter()
    m = ct.models.MLModel(path, compute_units=getattr(ct.ComputeUnit, cu))
    return m, time.perf_counter() - t0


def predict_timed(model, inputs, state):
    t0 = time.perf_counter()
    model.predict(inputs, state=state)
    return (time.perf_counter() - t0) * 1000.0


def greedy_coreml(dec, pre, prompt_ids, tables, config):
    st_p = pre.make_state()
    st_d = dec.make_state()
    last = None
    for start in range(0, len(prompt_ids), ex.PREFILL_T):
        chunk = prompt_ids[start:start + ex.PREFILL_T]
        inp = ex.numpy_step_inputs(chunk, start, ex.PREFILL_T, ex.MAX_LEN, tables, config)
        out = np.asarray(pre.predict(inp, state=st_p)["logits"], dtype=np.float32)
        last = out[0, len(chunk) - 1]
    for name in ex.STATE_NAMES:
        st_d.write_state(name, np.asarray(st_p.read_state(name)))
    tokens = []
    pos = len(prompt_ids)
    token = int(np.argmax(last))
    for k in range(N_NEW):
        tokens.append(token)
        if k + 1 < N_NEW:
            inp = ex.numpy_step_inputs([token], pos, 1, ex.MAX_LEN, tables, config)
            out = np.asarray(dec.predict(inp, state=st_d)["logits"], dtype=np.float32)
            token = int(np.argmax(out[0, 0]))
            pos += 1
    return tokens


def measure_cell(variant, cu, work, greedy_only=False):
    art = ART
    dec_path = os.path.join(art, f"e2b_decode_{variant}.mlpackage")
    pre_path = os.path.join(art, f"e2b_prefill_{variant}.mlpackage")
    cell = {"variant": variant, "compute_units": cu, "greedy_only": greedy_only, "errors": []}
    cell["sizes_gb"] = {
        "decode_mlpackage": dir_size_gb(dec_path),
        "prefill_mlpackage": dir_size_gb(pre_path),
    }

    def err(stage, exc):
        cell["errors"].append({"stage": stage, "error_class": type(exc).__name__, "message": str(exc)[:2000]})
        print(f"ERROR at {stage}: {type(exc).__name__}: {exc}", flush=True)

    try:
        dec, t1 = load_model(dec_path, cu)
        _, t2 = load_model(dec_path, cu)
        cell["load_s"] = {"decode_first": t1, "decode_second": t2}
        try:
            cell["sizes_gb"]["decode_mlmodelc"] = dir_size_gb(dec.get_compiled_model_path())
        except Exception as e:  # noqa: BLE001
            err("compiled_size_decode", e)
    except Exception as e:  # noqa: BLE001
        err("load_decode", e)
        return cell

    try:
        pre, p1 = load_model(pre_path, cu)
        _, p2 = load_model(pre_path, cu)
        cell["load_s"]["prefill_first"] = p1
        cell["load_s"]["prefill_second"] = p2
        try:
            cell["sizes_gb"]["prefill_mlmodelc"] = dir_size_gb(pre.get_compiled_model_path())
        except Exception as e:  # noqa: BLE001
            err("compiled_size_prefill", e)
    except Exception as e:  # noqa: BLE001
        err("load_prefill", e)
        pre = None

    if not greedy_only:
        try:
            # MLComputePlan reads a compiled .mlmodelc; given the .mlpackage it aborts the process natively.
            cell["compute_plan_decode"] = plan_summary(dec.get_compiled_model_path(), cu)
        except Exception as e:  # noqa: BLE001
            err("compute_plan_decode", e)

    ref = load_reference(work)
    config = load_text_config(snapshot_dir())
    tables = load_tables(work)
    prompt_ids = ref["prompt_ids"]

    if not greedy_only:
        try:
            st = dec.make_state()
            steps = []
            for i in range(DECODE_WARMUP + DECODE_CALLS):
                pos = len(prompt_ids) + i
                steps.append(ex.numpy_step_inputs([prompt_ids[i % len(prompt_ids)]], pos, 1, ex.MAX_LEN, tables, config))
            times = [predict_timed(dec, inp, st) for inp in steps]
            summary = latency_summary(times[DECODE_WARMUP:])
            summary["tokens_per_s"] = 1000.0 / summary["median_ms"]
            cell["decode"] = summary
        except Exception as e:  # noqa: BLE001
            err("decode_timing", e)
        if pre is not None:
            try:
                st = pre.make_state()
                inp = ex.numpy_step_inputs(prompt_ids[:ex.PREFILL_T], 0, ex.PREFILL_T, ex.MAX_LEN, tables, config)
                times = [predict_timed(pre, inp, st) for _ in range(PREFILL_WARMUP + PREFILL_CALLS)]
                cell["prefill"] = latency_summary(times[PREFILL_WARMUP:])
            except Exception as e:  # noqa: BLE001
                err("prefill_timing", e)
        if "decode" in cell and "prefill" in cell:
            cell["estimated_song_s"] = song_estimate_s(cell["prefill"]["median_ms"], cell["decode"]["median_ms"])
            cell["estimate_note"] = "estimate from medians: 10 x prefill + 500 x decode, not a measured song"

    if pre is not None:
        try:
            tokens = greedy_coreml(dec, pre, prompt_ids, tables, config)
            cell["greedy"] = {
                "tokens": tokens,
                "vs_hf_bf16": greedy_agreement(tokens, ref["hf_bf16_ids"]),
                "vs_eager_fp16": greedy_agreement(tokens, ref["eager_fp16_ids"]),
            }
        except Exception as e:  # noqa: BLE001
            err("greedy", e)
    cell["peak_rss_gb"] = peak_rss_gb()
    return cell


def write_cell(work, cell):
    cells = os.path.join(work, "cells")
    os.makedirs(cells, exist_ok=True)
    path = os.path.join(cells, f"{cell['variant']}_{cell['compute_units']}.json")
    with open(path, "w") as f:
        json.dump(cell, f, indent=2)
    print(f"wrote {path}", flush=True)


def merge(work, out_path):
    with open(os.path.join(work, "reference.json"), encoding="utf-8") as f:
        ref = json.load(f)
    cells_dir = os.path.join(work, "cells")
    cells = []
    for name in sorted(os.listdir(cells_dir)):
        # Skip macOS AppleDouble files (._*) that exFAT volumes create next to the real files.
        if name.startswith("._") or not name.endswith(".json"):
            continue
        with open(os.path.join(cells_dir, name), encoding="utf-8") as f:
            cells.append(json.load(f))
    doc = {
        "reference": ref,
        "settings": {"cache_len": ex.MAX_LEN, "prefill_T": ex.PREFILL_T, "n_new": N_NEW,
                     "decode_calls": DECODE_CALLS, "prefill_calls": PREFILL_CALLS,
                     "song_prompt_tokens": SONG_PROMPT_TOKENS, "song_decode_tokens": SONG_DECODE_TOKENS},
        "cells": cells,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
    print(f"merged {len(cells)} cells into {out_path}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--work", default=WORK)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--reference", action="store_true")
    p.add_argument("--cell", nargs=2, metavar=("VARIANT", "CU"))
    p.add_argument("--greedy-only", action="store_true")
    p.add_argument("--merge", action="store_true")
    p.add_argument("--out", default=os.path.abspath(MERGED))
    args = p.parse_args(argv)
    if args.prepare:
        prepare(args.work)
    if args.reference:
        compute_reference(args.work)
    if args.cell:
        variant, cu = args.cell
        write_cell(args.work, measure_cell(variant, cu, args.work, args.greedy_only))
    if args.merge:
        merge(args.work, args.out)


if __name__ == "__main__":
    main()
