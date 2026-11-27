"""Convert E2BStep to stateful Core ML models (decode T=1 and prefill T=64), with optional weight quantisation.

Pure helpers (input and state specs, numpy host inputs, quantisation variants) are importable and tested
on the tiny config in test_export_coreml.py. The real export runs as a script:

    .venv/bin/python ar_research/tools/coreml/export_coreml.py --out /Volumes/ExtendSSD-W/LyriDiff/coreml_e2b

Artefacts are written outside the repo. The script skips any artefact that already exists, so an
interrupted run resumes at the next missing one.

Conversion path: torch.jit.trace(E2BStep) -> coremltools 9 mlprogram, minimum target macOS 15, the four
cache buffers as ct.StateType states, compute_precision FP16. Quantisation runs on the converted FP16
model in memory and writes a separate package per variant.
"""

import argparse
import os
import resource
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import host  # noqa: E402

MODEL_ID = "google/gemma-4-E2B"
MAX_LEN = 2048
DECODE_T = 1
PREFILL_T = 64
VARIANTS = ("fp16", "int8", "int4b32")
COMPUTE_UNITS = ("CPU_ONLY", "CPU_AND_NE", "CPU_AND_GPU")
STATE_NAMES = ("k_sliding", "v_sliding", "k_full", "v_full")
LOGITS_NAME = "logits"

_NP_OF_TORCH = {torch.float16: np.float16, torch.float32: np.float32, torch.bfloat16: np.float32}


def step_dims(step, T, float_dtype=None):
    """Shapes of one converted step. float_dtype defaults to the step's own parameter dtype."""
    if float_dtype is None:
        float_dtype = _NP_OF_TORCH[step.k_sliding.dtype]
    vocab, hidden = step.lm_head_weight.shape
    return dict(
        T=T,
        L=step.max_len,
        hidden=int(hidden),
        vocab=int(vocab),
        layers=int(step.num_layers),
        ple_dim=int(step.ple_dim),
        n_sliding=int(step.k_sliding.shape[0]),
        n_full=int(step.k_full.shape[0]),
        head_dim_sliding=int(step.k_sliding.shape[-1]),
        head_dim_full=int(step.k_full.shape[-1]),
        float_dtype=float_dtype,
    )


def input_specs(dims):
    """(name, shape, numpy dtype) for the nine inputs of E2BStep.forward, in forward order."""
    T, L, f = dims["T"], dims["L"], dims["float_dtype"]
    return [
        ("inputs_embeds", (1, T, dims["hidden"]), f),
        ("ple_token", (1, T, dims["layers"], dims["ple_dim"]), f),
        ("cos_s", (1, T, dims["head_dim_sliding"]), f),
        ("sin_s", (1, T, dims["head_dim_sliding"]), f),
        ("cos_f", (1, T, dims["head_dim_full"]), f),
        ("sin_f", (1, T, dims["head_dim_full"]), f),
        ("mask_s", (1, 1, T, L), f),
        ("mask_f", (1, 1, T, L), f),
        ("write_pos", (1,), np.int32),
    ]


def state_specs(dims):
    """(buffer name, shape) of the four KV cache states. Names match the registered buffers of E2BStep."""
    L = dims["L"]
    return [
        ("k_sliding", (dims["n_sliding"], 1, L, dims["head_dim_sliding"])),
        ("v_sliding", (dims["n_sliding"], 1, L, dims["head_dim_sliding"])),
        ("k_full", (dims["n_full"], 1, L, dims["head_dim_full"])),
        ("v_full", (dims["n_full"], 1, L, dims["head_dim_full"])),
    ]


def example_inputs(dims, torch_dtype):
    """Zero tensors with the traced shapes. Values do not affect the traced graph."""
    out = []
    for _, shape, dt in input_specs(dims):
        if dt == np.int32:
            out.append(torch.zeros(shape, dtype=torch.int32))
        else:
            out.append(torch.zeros(shape, dtype=torch_dtype))
    return tuple(out)


def numpy_tables(text_model):
    """Host-side lookup tables and their embedding scales, copied as numpy arrays (no conversion)."""
    return dict(
        embed=text_model.embed_tokens.weight.detach().cpu().numpy(),
        ple=text_model.embed_tokens_per_layer.weight.detach().cpu().numpy(),
        embed_scale=float(text_model.embed_tokens.embed_scale),
        ple_scale=float(text_model.embed_tokens_per_layer.embed_scale),
    )


def numpy_step_inputs(token_ids, start, T, max_len, tables, config, float_dtype=np.float16):
    """Numpy version of host.make_step_inputs for the Core ML graph.

    Gathers the scaled embedding and PLE token rows from the host tables (the embedding scale is rounded to
    the table dtype, as HF does), and computes RoPE tables and masks with host.py. Returns a dict keyed by
    input name, in the order of input_specs. Padded positions are PAD_ID, as in host.py.
    """
    n = len(token_ids)
    if not 1 <= n <= T:
        raise ValueError(f"need 1 <= len(token_ids) <= T, got {n} and {T}")
    if start + T > max_len:
        raise ValueError(f"start + T = {start + T} exceeds max_len {max_len}")
    ids = np.array(list(token_ids) + [host.PAD_ID] * (T - n), dtype=np.int64)

    embed = tables["embed"]
    ple = tables["ple"]
    emb = embed[ids] * np.array(tables["embed_scale"], dtype=embed.dtype)
    ple_tok = ple[ids] * np.array(tables["ple_scale"], dtype=ple.dtype)
    ple_tok = ple_tok.reshape(1, T, config.num_hidden_layers, config.hidden_size_per_layer_input)

    positions = torch.arange(start, start + T, dtype=torch.long)
    cos_s, sin_s, cos_f, sin_f = host.rope_tables(positions, config, torch.float32)
    mask_s, mask_f = host.build_masks(positions, max_len, start + n, config.sliding_window, torch.float32)

    def f(x):
        return x.detach().cpu().numpy().astype(float_dtype)

    values = [
        emb.reshape(1, T, -1).astype(float_dtype),
        ple_tok.astype(float_dtype),
        f(cos_s),
        f(sin_s),
        f(cos_f),
        f(sin_f),
        f(mask_s),
        f(mask_f),
        np.array([start], dtype=np.int32),
    ]
    names = [name for name, _, _ in input_specs(
        dict(T=T, L=max_len, hidden=emb.shape[-1], layers=config.num_hidden_layers,
             ple_dim=config.hidden_size_per_layer_input, head_dim_sliding=cos_s.shape[-1],
             head_dim_full=cos_f.shape[-1], float_dtype=float_dtype)
    )]
    return dict(zip(names, values))


def quantisation_config(variant):
    """Config for one weight variant. fp16 means no quantisation (returns None)."""
    import coremltools as ct

    if variant == "fp16":
        return None
    if variant == "int8":
        return ct.optimize.coreml.OpLinearQuantizerConfig(
            mode="linear_symmetric", dtype="int8", granularity="per_channel"
        )
    if variant == "int4b32":
        return ct.optimize.coreml.OpLinearQuantizerConfig(
            mode="linear_symmetric", dtype="int4", granularity="per_block", block_size=32
        )
    raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")


def quantise(mlmodel, variant):
    import coremltools as ct

    op_config = quantisation_config(variant)
    if op_config is None:
        return mlmodel
    config = ct.optimize.coreml.OptimizationConfig(global_config=op_config)
    return ct.optimize.coreml.linear_quantize_weights(mlmodel, config=config)


def convert_step(step, T, compute_units="CPU_AND_NE"):
    """Trace E2BStep at T query tokens and convert to a stateful mlprogram. The cache is reset afterwards."""
    import coremltools as ct

    dims = step_dims(step, T)
    torch_dtype = step.k_sliding.dtype
    args = example_inputs(dims, torch_dtype)
    step.eval()
    step.trace_T = T
    try:
        with torch.no_grad():
            traced = torch.jit.trace(step, args, check_trace=False)
    finally:
        step.trace_T = None
        step.reset_cache()

    inputs = [ct.TensorType(name=n, shape=s, dtype=dt) for n, s, dt in input_specs(dims)]
    states = [
        ct.StateType(wrapped_type=ct.TensorType(shape=s, dtype=dims["float_dtype"]), name=n)
        for n, s in state_specs(dims)
    ]
    return ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=inputs,
        outputs=[ct.TensorType(name=LOGITS_NAME, dtype=dims["float_dtype"])],
        states=states,
        minimum_deployment_target=ct.target.macOS15,
        compute_precision=ct.precision.FLOAT16,
        compute_units=getattr(ct.ComputeUnit, compute_units),
    )


def peak_rss_gb():
    # ru_maxrss is in bytes on macOS.
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e9


def build_real_step(max_len=MAX_LEN):
    """Load the bf16 text model from the local cache, cast it to fp16, and wrap it in E2BStep."""
    import glob

    from check_real_parity import load_text_model
    from e2b_step import E2BStep

    snapshots = glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--google--gemma-4-E2B/snapshots/*/"))
    if not snapshots:
        raise SystemExit("google/gemma-4-E2B is not in the local Hugging Face cache")
    snapshot = snapshots[0]
    model = load_text_model(snapshot)
    model = model.half()
    text = model.model
    step = E2BStep.from_hf(text, text.embed_tokens.weight, max_len=max_len).eval()
    return model, step


def export_all(out_dir, compute_units="CPU_AND_NE"):
    """Convert decode and prefill FP16 models, then write each quantised variant. Skips existing artefacts."""
    os.makedirs(out_dir, exist_ok=True)
    pending = []
    for T, tag in ((DECODE_T, "decode"), (PREFILL_T, "prefill")):
        for variant in VARIANTS:
            path = os.path.join(out_dir, f"e2b_{tag}_{variant}.mlpackage")
            if not os.path.exists(path):
                pending.append((T, tag, variant, path))
    if not pending:
        print("all artefacts exist; nothing to do", flush=True)
        return

    model, step = build_real_step()
    print(f"built fp16 step; peak RSS {peak_rss_gb():.2f} GB", flush=True)
    for T, tag in ((DECODE_T, "decode"), (PREFILL_T, "prefill")):
        fp16_path = os.path.join(out_dir, f"e2b_{tag}_fp16.mlpackage")
        todo = [v for v in VARIANTS if not os.path.exists(os.path.join(out_dir, f"e2b_{tag}_{v}.mlpackage"))]
        if not todo:
            continue
        t0 = time.time()
        mlmodel = convert_step(step, T, compute_units)
        print(f"{tag} T={T}: converted in {time.time() - t0:.1f}s; peak RSS {peak_rss_gb():.2f} GB", flush=True)
        for variant in todo:
            path = os.path.join(out_dir, f"e2b_{tag}_{variant}.mlpackage")
            if variant == "fp16":
                mlmodel.save(path)
                print(f"saved {path}", flush=True)
                continue
            t1 = time.time()
            quant = quantise(mlmodel, variant)
            quant.save(path)
            print(f"{tag} {variant}: quantised and saved in {time.time() - t1:.1f}s; "
                  f"peak RSS {peak_rss_gb():.2f} GB", flush=True)
        del mlmodel
    del step, model


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="artefact directory (outside the repo)")
    args = parser.parse_args(argv)
    export_all(args.out)


if __name__ == "__main__":
    main()
