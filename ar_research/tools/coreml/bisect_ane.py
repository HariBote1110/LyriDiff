"""Find which part of the E2B decode step keeps Core ML from placing it on the Apple Neural Engine.

Each component is exported as its own Core ML model built from the real E2B weights (or the tiny random config
in tests), then checked for:
  - conversion and compilation (compilation happens when the model is loaded with CPU_AND_NE),
  - the MLComputePlan device of every non-const operation,
  - the ANE compiler error text (captured from stderr of the export process),
  - median latency of 30 predictions after 5 warm-up calls, on CPU_AND_NE and on CPU_ONLY.

Components (layer indices refer to the real E2B checkpoint):
  C1 layer 0 (sliding, KV producer), C2 layer 4 (full, KV producer, head_dim 512),
  C3 layer 15 (sliding, KV-shared, FFN 12288), C4 layer 19 (full, KV-shared),
  C5 final norm + tied lm_head (vocab 262144) + softcap, stateless,
  C6 PLE context part (projection, scale, norm, combine with the token part), stateless,
  C7 layers 0..7 with their KV states.

Ladder (only for a component that does not land on NE in its base form; one variant at a time, stop at the first
that lands): stateless (KV as input and output), split_head (full layers: 512 split into two 256 halves),
vocab_slices_4 / vocab_slices_8 (C5 only), max_len_512 (L = 512 instead of 2048).

Run from the repo root with .venv/bin/python. Results are written as one JSON file per (component, variant) in
the WORK directory (outside the repo), so an interrupted run resumes at the next missing one:

    .venv/bin/python ar_research/tools/coreml/bisect_ane.py --run C1:base
    .venv/bin/python ar_research/tools/coreml/bisect_ane.py --merge
"""

import argparse
import contextlib
import glob
import json
import os
import platform
import re
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from e2b_step import FULL, SLIDING, E2BStep, SafeRMSNorm, _rope, _cache_write  # noqa: E402

ART = "/Volumes/ExtendSSD-W/LyriDiff/coreml_e2b"
WORK = os.path.join(ART, "bisect")
MERGED = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "notes", "raw", "e2b_ane_bisect.json")
MAX_LEN = 2048
SHORT_LEN = 512
DECODE_T = 1
WARMUP, CALLS = 5, 30
NE_LABEL = "NE"

_TORCH_OF_NP = {np.float16: torch.float16, np.float32: torch.float32, np.int32: torch.int32}

# Layer indices of the components that are built from E2B layers (None: no decoder layer).
COMPONENT_LAYERS = {
    "C1": [0],
    "C2": [4],
    "C3": [15],
    "C4": [19],
    "C5": None,
    "C6": None,
    "C7": list(range(8)),
}
COMPONENT_NOTES = {
    "C1": "sliding KV producer (layer 0)",
    "C2": "full KV producer, head_dim 512 (layer 4)",
    "C3": "sliding KV-shared, FFN 12288 (layer 15)",
    "C4": "full KV-shared (layer 19)",
    "C5": "final norm + tied lm_head + softcap (stateless)",
    "C6": "PLE context part (stateless)",
    "C7": "layers 0..7 with KV states",
}


# ---- pure helpers (tested in test_bisect_ane.py) ---------------------------------------------------------

def component_layers(name):
    layers = COMPONENT_LAYERS[name]
    return None if layers is None else list(layers)


def lands_on_ne(counts):
    """True when every non-const operation is placed on the Neural Engine (counts keyed NE / GPU / CPU)."""
    return counts.get("NE", 0) > 0 and counts.get("GPU", 0) == 0 and counts.get("CPU", 0) == 0


def variant_ladder(name):
    """Ordered variants tried after the base form fails to land on NE. Each is applied alone (not combined)."""
    if name in ("C1", "C3"):
        return ["stateless", "max_len_512"]
    if name in ("C2", "C4"):
        return ["stateless", "split_head", "max_len_512"]
    if name == "C5":
        return ["vocab_slices_4", "vocab_slices_8"]
    if name == "C7":
        return ["stateless", "max_len_512"]
    return []


def _remap_slots(is_full, producer):
    """Cache slots inside one component: writes (-1 for shared layers) and reads (the last producer of the same kind)."""
    counts = {False: 0, True: 0}
    last = {}
    writes, reads = [], []
    for full, prod in zip(is_full, producer):
        if prod:
            slot = counts[full]
            counts[full] += 1
            last[full] = slot
            writes.append(slot)
            reads.append(slot)
        else:
            writes.append(-1)
            reads.append(last.get(full, 0))
    return writes, reads, counts


# ---- modules ---------------------------------------------------------------------------------------------

class LayerStack(nn.Module):
    """A subset of E2B decoder layers, run exactly as E2BStep runs them, with cache slots remapped to the subset.

    Stateful (default): the KV caches are registered buffers, converted to Core ML states (read-only for shared
    layers). Stateless: the caches are inputs and the updated caches are outputs. Only cache kinds that the
    subset uses (sliding, full) are present.
    """

    def __init__(self, text_model, layer_indices, max_len, *, stateless=False, split_head=False, no_scatter=False):
        super().__init__()
        if no_scatter and (not stateless or len(layer_indices) != 1):
            raise ValueError("no_scatter needs stateless=True and exactly one layer")
        config = text_model.config
        full = E2BStep.from_hf(text_model, text_model.embed_tokens.weight, max_len=max_len)
        self.layers = nn.ModuleList([full.layers[i] for i in layer_indices])
        self.act_fn = full.act_fn
        self.max_len = max_len
        self.trace_T = None  # set by convert_component: a Python int keeps T out of the traced graph
        self.stateless = stateless
        self.split_head = split_head
        self.no_scatter = no_scatter
        self.num_layers = len(self.layers)
        self.ple_dim = int(config.hidden_size_per_layer_input)
        self.hidden = int(config.hidden_size)
        self.head_sliding = _head_dim_of(text_model, SLIDING)
        self.head_full = _head_dim_of(text_model, FULL)
        self.is_full = [bool(layer.is_full) for layer in self.layers]
        self.producer = [bool(layer.producer) for layer in self.layers]
        self.write_slots, self.read_slots, counts = _remap_slots(self.is_full, self.producer)

        kinds = []
        for kind_full in (False, True):
            if any(f == kind_full for f in self.is_full):
                kinds.append(kind_full)
        self._kinds = kinds
        self._head_dims = {}
        self._slots_of = {}
        for kind_full in kinds:
            layer = next(l for l in self.layers if bool(l.is_full) == kind_full)
            self._head_dims[kind_full] = int(layer.head_dim)
            self._slots_of[kind_full] = max(1, counts[kind_full])
        self._cache_names = []
        for kind_full in kinds:
            t = "full" if kind_full else "sliding"
            self._cache_names += [f"k_{t}", f"v_{t}"]
        self._written = []
        for kind_full in kinds:
            if any(p and f == kind_full for p, f in zip(self.producer, self.is_full)):
                t = "full" if kind_full else "sliding"
                self._written += [f"k_{t}", f"v_{t}"]

        if not stateless:
            for kind_full in kinds:
                t = "full" if kind_full else "sliding"
                dtype = self.layers[0].q_proj.weight.dtype
                shape = (self._slots_of[kind_full], 1, max_len, self._head_dims[kind_full])
                for name in (f"k_{t}", f"v_{t}"):
                    self.register_buffer(name, torch.zeros(shape, dtype=dtype))

    # specs ---------------------------------------------------------------------------------------------
    def cache_specs(self):
        out = []
        for kind_full in self._kinds:
            t = "full" if kind_full else "sliding"
            shape = (self._slots_of[kind_full], 1, self.max_len, self._head_dims[kind_full])
            out += [(f"k_{t}", shape), (f"v_{t}", shape)]
        return out

    def state_names(self):
        return list(self._cache_names)

    def state_specs(self):
        return [] if self.stateless else self.cache_specs()

    def input_specs(self, T):
        f = np.float16
        head_s, head_f = self.head_sliding, self.head_full
        specs = [
            ("h", (1, T, self.hidden), f),
            ("ple", (1, T, self.num_layers, self.ple_dim), f),
            ("cos_s", (1, T, head_s), f),
            ("sin_s", (1, T, head_s), f),
            ("cos_f", (1, T, head_f), f),
            ("sin_f", (1, T, head_f), f),
            ("mask_s", (1, 1, T, self.mask_len), f),
            ("mask_f", (1, 1, T, self.mask_len), f),
            ("write_pos", (1,), np.int32),
        ]
        if self.stateless:
            specs += [(n, s, f) for n, s in self.cache_specs()]
        return specs

    @property
    def mask_len(self):
        # no_scatter attends over the cache plus the new token, so its masks have one extra slot.
        return self.max_len + 1 if self.no_scatter else self.max_len

    def output_names(self):
        if self.no_scatter:
            return ["h_out", "k_sliding_new", "v_sliding_new"]
        return ["h_out"] + [f"{n}_out" for n in self._written] if self.stateless else ["h_out"]

    def reset_state(self):
        if not self.stateless:
            with torch.no_grad():
                for name in self._cache_names:
                    getattr(self, name).zero_()

    # forward -------------------------------------------------------------------------------------------
    def forward(self, h, ple, cos_s, sin_s, cos_f, sin_f, mask_s, mask_f, write_pos, *caches):
        T = self.trace_T if self.trace_T is not None else h.shape[1]
        write_index = write_pos.to(torch.long) + torch.arange(T, dtype=torch.long, device=h.device)
        if self.stateless:
            store = dict(zip(self._cache_names, caches))
        else:
            store = {name: getattr(self, name) for name in self._cache_names}
        for j, layer in enumerate(self.layers):
            if layer.is_full:
                cos, sin, mask, t = cos_f, sin_f, mask_f, "full"
            else:
                cos, sin, mask, t = cos_s, sin_s, mask_s, "sliding"
            k_name, v_name = f"k_{t}", f"v_{t}"
            if self.no_scatter:
                h, k_new, v_new = self._layer_no_scatter(j, layer, h, ple[:, :, j, :], cos, sin, mask,
                                                         store[k_name], store[v_name], T)
                continue
            h, k_cache, v_cache = self._layer(j, layer, h, ple[:, :, j, :], cos, sin, mask, write_index,
                                              store[k_name], store[v_name], T)
            store[k_name], store[v_name] = k_cache, v_cache
        if self.no_scatter:
            return h, k_new, v_new  # the host writes k_new and v_new into its cache at write_pos
        if self.stateless:
            return (h, *[store[n] for n in self._written])
        return h

    def _layer_no_scatter(self, j, layer, h, ple_j, cos, sin, mask, k_cache, v_cache, T):
        """One KV-producing layer with no cache update: attend over concat(cache_in, new kv), return the new kv."""
        x = layer.input_layernorm(h)
        q = layer.q_norm(layer.q_proj(x).view(1, T, -1, layer.head_dim))
        q = _rope(q, cos, sin).transpose(1, 2)
        k = layer.k_norm(layer.k_proj(x).view(1, T, 1, layer.head_dim))
        k = _rope(k, cos, sin).transpose(1, 2)
        v = layer.v_norm(layer.v_proj(x).view(1, T, 1, layer.head_dim)).transpose(1, 2)
        k_all = torch.cat([k_cache[0:1], k], dim=2)  # [1, 1, L + T, D]
        v_all = torch.cat([v_cache[0:1], v], dim=2)
        scores = torch.matmul(q, k_all.transpose(-1, -2)) + mask
        probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        attn = torch.matmul(probs, v_all).transpose(1, 2).reshape(1, T, -1)
        h = h + layer.post_attention_layernorm(layer.o_proj(attn))
        residual = h
        h = residual + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(residual)))
        residual = h
        g = self.act_fn(layer.per_layer_input_gate(h)) * ple_j
        g = layer.post_per_layer_input_norm(layer.per_layer_projection(g))
        h = residual + g
        h = h * layer.layer_scalar
        return h, k, v

    def _layer(self, j, layer, h, ple_j, cos, sin, mask, write_index, k_cache, v_cache, T):
        x = layer.input_layernorm(h)
        q = layer.q_norm(layer.q_proj(x).view(1, T, -1, layer.head_dim))
        q = _rope(q, cos, sin).transpose(1, 2)
        if layer.producer:
            k = layer.k_norm(layer.k_proj(x).view(1, T, 1, layer.head_dim))
            k = _rope(k, cos, sin).transpose(1, 2)
            v = layer.v_norm(layer.v_proj(x).view(1, T, 1, layer.head_dim)).transpose(1, 2)
            if self.stateless:
                k_cache = _functional_write(k_cache, write_index, k)
                v_cache = _functional_write(v_cache, write_index, v)
            else:
                _cache_write(k_cache, self.write_slots[j], write_index, k)
                _cache_write(v_cache, self.write_slots[j], write_index, v)
        read = self.read_slots[j]
        k_all = k_cache[read: read + 1]
        v_all = v_cache[read: read + 1]
        if self.split_head and layer.is_full:
            d = layer.head_dim // 2
            scores = (torch.matmul(q[..., :d], k_all[..., :d].transpose(-1, -2))
                      + torch.matmul(q[..., d:], k_all[..., d:].transpose(-1, -2)) + mask)
            probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
            attn = torch.cat([torch.matmul(probs, v_all[..., :d]), torch.matmul(probs, v_all[..., d:])], dim=-1)
        else:
            scores = torch.matmul(q, k_all.transpose(-1, -2)) + mask
            probs = torch.softmax(scores.float(), dim=-1).to(q.dtype)
            attn = torch.matmul(probs, v_all)
        attn = attn.transpose(1, 2).reshape(1, T, -1)
        h = h + layer.post_attention_layernorm(layer.o_proj(attn))
        residual = h
        h = residual + layer.post_feedforward_layernorm(layer.mlp(layer.pre_feedforward_layernorm(residual)))
        residual = h
        g = self.act_fn(layer.per_layer_input_gate(h)) * ple_j
        g = layer.post_per_layer_input_norm(layer.per_layer_projection(g))
        h = residual + g
        h = h * layer.layer_scalar
        return h, k_cache, v_cache


def _head_dim_of(text_model, layer_type):
    """head_dim of the first decoder layer of the given type (the config attribute is per-layer ambiguous)."""
    for layer, t in zip(text_model.layers, text_model.config.layer_types):
        if t == layer_type:
            return int(layer.self_attn.head_dim)
    raise ValueError(f"no layer of type {layer_type}")


def _functional_write(cache, write_index, kv):
    """Stateless cache update: cache [1, 1, L, D] with kv [1, 1, T, D] at positions write_index [T]."""
    zeros = torch.zeros_like(write_index)
    return cache.index_put((zeros, zeros, write_index), kv[0, 0])


class FinalHead(nn.Module):
    """Final RMSNorm, tied vocabulary projection (optionally in vocabulary slices) and softcap. Stateless."""

    def __init__(self, text_model, lm_head_weight, n_slices=1):
        super().__init__()
        config = text_model.config
        self.norm = SafeRMSNorm(text_model.norm)
        self.weight = lm_head_weight
        self.n_slices = int(n_slices)
        self.softcap = float(config.final_logit_softcapping)
        self.hidden = int(config.hidden_size)

    def input_specs(self, T):
        return [("h", (1, T, self.hidden), np.float16)]

    def output_names(self):
        return ["logits"]

    def state_specs(self):
        return []

    def forward(self, h):
        x = self.norm(h)
        if self.n_slices == 1:
            logits = F.linear(x, self.weight)
        else:
            parts = [F.linear(x, w) for w in self.weight.chunk(self.n_slices, dim=0)]
            logits = torch.cat(parts, dim=-1)
        return torch.tanh(logits / self.softcap) * self.softcap


class PleContext(nn.Module):
    """Context part of the Per-Layer Embeddings, combined with the host token part. Stateless."""

    def __init__(self, text_model):
        super().__init__()
        config = text_model.config
        self.proj = text_model.per_layer_model_projection
        self.proj_scale = float(text_model.per_layer_model_projection_scale)
        self.norm = SafeRMSNorm(text_model.per_layer_projection_norm)
        self.input_scale = float(text_model.per_layer_input_scale)
        self.num_layers = int(config.num_hidden_layers)
        self.ple_dim = int(config.hidden_size_per_layer_input)
        self.hidden = int(config.hidden_size)
        self.trace_T = None

    def input_specs(self, T):
        return [
            ("inputs_embeds", (1, T, self.hidden), np.float16),
            ("ple_token", (1, T, self.num_layers, self.ple_dim), np.float16),
        ]

    def output_names(self):
        return ["ple_out"]

    def state_specs(self):
        return []

    def forward(self, inputs_embeds, ple_token):
        T = self.trace_T if self.trace_T is not None else inputs_embeds.shape[1]
        ctx = self.proj(inputs_embeds) * self.proj_scale
        ctx = self.norm(ctx.reshape(1, T, self.num_layers, self.ple_dim))
        return (ctx + ple_token) * self.input_scale


# ---- conversion ------------------------------------------------------------------------------------------

def convert_component(module, input_specs, state_specs, compute_units="CPU_AND_NE"):
    """Trace the module and convert to an mlprogram (macOS 15 target, FP16 compute), with states if given."""
    import coremltools as ct

    module.eval()
    args = tuple(torch.zeros(shape, dtype=_TORCH_OF_NP[dt]) for _, shape, dt in input_specs)
    module.trace_T = input_specs[0][1][1]
    try:
        with torch.no_grad():
            traced = torch.jit.trace(module, args, check_trace=False)
    finally:
        module.trace_T = None
        if hasattr(module, "reset_state"):
            module.reset_state()  # tracing runs forward once and writes the cache buffers

    inputs = [ct.TensorType(name=n, shape=s, dtype=dt) for n, s, dt in input_specs]
    states = [ct.StateType(wrapped_type=ct.TensorType(shape=s, dtype=np.float16), name=n) for n, s in state_specs]
    outputs = [ct.TensorType(name=o, dtype=np.float16) for o in module.output_names()]
    return ct.convert(
        traced,
        convert_to="mlprogram",
        inputs=inputs,
        outputs=outputs,
        states=states or None,
        minimum_deployment_target=ct.target.macOS15,
        compute_precision=ct.precision.FLOAT16,
        compute_units=getattr(ct.ComputeUnit, compute_units),
    )


# ---- measurement helpers ---------------------------------------------------------------------------------

@contextlib.contextmanager
def capture_stderr(lines_out, log_path=None):
    """Capture file descriptor 2 (the Core ML / ANE compiler writes there) and keep lines that look like errors."""
    sys.stderr.flush()
    tmp = tempfile.TemporaryFile(mode="w+b")
    saved = os.dup(2)
    os.dup2(tmp.fileno(), 2)
    try:
        yield
    finally:
        sys.stderr.flush()
        os.dup2(saved, 2)
        os.close(saved)
        tmp.seek(0)
        text = tmp.read().decode("utf-8", "replace")
        tmp.close()
        if log_path:
            os.makedirs(os.path.dirname(log_path), exist_ok=True)
            with open(log_path, "w", encoding="utf-8") as f:
                f.write(text)
        for line in text.splitlines():
            if re.search(r"ANE|FAILED|rror", line) and line not in lines_out:
                lines_out.append(line[:500])


def random_inputs(specs, seed=0):
    rng = np.random.default_rng(seed)
    out = {}
    for name, shape, dt in specs:
        if dt == np.int32:
            out[name] = np.zeros(shape, dtype=np.int32)
        elif name.startswith("mask"):
            out[name] = np.zeros(shape, dtype=np.float16)
        else:
            out[name] = (rng.standard_normal(shape) * 0.5).astype(np.float16)
    return out


def predict_latency(path, cu, specs, stateful):
    import coremltools as ct

    from bench_coreml import latency_summary

    model = ct.models.MLModel(path, compute_units=getattr(ct.ComputeUnit, cu))
    inputs = random_inputs(specs)
    state = model.make_state() if stateful else None
    times = []
    for i in range(WARMUP + CALLS):
        t0 = time.perf_counter()
        if state is not None:
            model.predict(inputs, state=state)
        else:
            model.predict(inputs)
        times.append((time.perf_counter() - t0) * 1000.0)
    summary = latency_summary(times[WARMUP:])
    return summary


def plan_counts(path, cu):
    from bench_coreml import plan_summary

    summary = plan_summary(path, cu)
    return summary


# ---- one (component, variant) run --------------------------------------------------------------------------

def build_component(text_model, name, variant):
    """Return (module, input_specs, state_specs, stateful) for one component and variant."""
    max_len = SHORT_LEN if variant == "max_len_512" else MAX_LEN
    stateless = variant == "stateless"
    split = variant == "split_head"
    if name == "C5":
        slices = 4 if variant == "vocab_slices_4" else 8 if variant == "vocab_slices_8" else 1
        module = FinalHead(text_model, text_model.embed_tokens.weight, n_slices=slices).half().eval()
        return module, module.input_specs(DECODE_T), [], False
    if name == "C6":
        module = PleContext(text_model).half().eval()
        return module, module.input_specs(DECODE_T), [], False
    layers = COMPONENT_LAYERS[name]
    no_scatter = variant == "no_scatter"
    module = LayerStack(text_model, layers, max_len, stateless=stateless or no_scatter, split_head=split,
                        no_scatter=no_scatter).half().eval()
    return module, module.input_specs(DECODE_T), module.state_specs(), not (stateless or no_scatter)


def run_one(text_model, name, variant, work=WORK):
    """Convert, compile and measure one component variant. Returns the result dict (also written to work)."""
    import coremltools as ct  # noqa: F401

    os.makedirs(work, exist_ok=True)
    label = f"{name}_{variant}" if variant != "base" else f"{name}_base"
    saved = os.path.join(work, "results", f"{label}.json")
    if os.path.exists(saved):  # resumable: a finished (component, variant) is not measured again
        with open(saved, encoding="utf-8") as f:
            return json.load(f)
    path = os.path.join(work, f"{label}.mlpackage")
    log_path = os.path.join(work, "logs", f"{label}.log")
    result = {
        "component": name,
        "note": COMPONENT_NOTES[name],
        "variant": variant,
        "layers": component_layers(name),
        "errors": [],
        "ane_compiler_lines": [],
    }
    lines = result["ane_compiler_lines"]
    module = None
    try:
        module, input_specs, state_specs, stateful = build_component(text_model, name, variant)
        result["max_len"] = SHORT_LEN if variant == "max_len_512" else MAX_LEN
        result["stateful"] = stateful
        result["state_names"] = [n for n, _ in state_specs]
        result["inputs"] = [n for n, _, _ in input_specs]
        result["n_layers_in_component"] = getattr(module, "num_layers", None)
    except Exception as e:  # noqa: BLE001
        result["errors"].append({"stage": "build", "error_class": type(e).__name__, "message": str(e)[:1000]})
        result["converts"] = False
        return _save(result, work, label)

    if not os.path.exists(path):
        t0 = time.time()
        try:
            with capture_stderr(lines, log_path):
                # Converted for CPU_ONLY: building the CPU_AND_NE plan at save time fails with error code -14
                # for some components, which would stop the conversion. The CPU_AND_NE compile is tested on load.
                mlmodel = convert_component(module, input_specs, state_specs, "CPU_ONLY")
                mlmodel.save(path)
            result["convert_s"] = round(time.time() - t0, 2)
        except Exception as e:  # noqa: BLE001
            result["errors"].append({"stage": "convert", "error_class": type(e).__name__, "message": str(e)[:1000]})
            result["converts"] = False
            return _save(result, work, label)
        del mlmodel
    result["converts"] = True
    result["size_mb"] = round(_dir_mb(path), 2)
    del module

    # Compile on CPU_AND_NE: loading the model is where the ANE compiler runs. A failed compile can show up at load
    # or only when the compiled path is requested, so both are inside the capture and the check.
    import coremltools as ct

    result["lands_on_ne"] = False
    try:
        with capture_stderr(lines):
            model = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_NE)
            compiled = model.get_compiled_model_path()
        result["compiles_cpu_and_ne"] = True
    except Exception as e:  # noqa: BLE001
        model, compiled = None, None
        result["compiles_cpu_and_ne"] = False
        result["errors"].append({"stage": "compile_cpu_and_ne", "error_class": type(e).__name__,
                                 "message": str(e)[:1000]})
    if compiled is not None:
        try:
            plan = plan_counts(compiled, "CPU_AND_NE")
            result["plan"] = plan
            result["lands_on_ne"] = lands_on_ne(plan["ops_non_const"])
        except Exception as e:  # noqa: BLE001
            result["errors"].append({"stage": "compute_plan", "error_class": type(e).__name__,
                                     "message": str(e)[:1000]})
    del model

    result["latency_ms"] = {}
    for cu in ("CPU_AND_NE", "CPU_ONLY"):
        try:
            result["latency_ms"][cu] = predict_latency(path, cu, input_specs, stateful)
        except Exception as e:  # noqa: BLE001
            result["errors"].append({"stage": f"latency_{cu}", "error_class": type(e).__name__,
                                     "message": str(e)[:1000]})
    return _save(result, work, label)


def _dir_mb(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    return total / 1e6


def _save(result, work, label):
    out = os.path.join(work, "results", f"{label}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print(f"wrote {out}: converts={result.get('converts')} lands_on_ne={result.get('lands_on_ne')}", flush=True)
    return result


def load_text_model():
    from export_coreml import build_real_step

    model, _ = build_real_step(max_len=SHORT_LEN)
    return model.model


def run_pairs(pairs, work=WORK):
    """Run (component, variant) pairs in this process. The runner starts one process per pair (ANE state is kept
    separate); a saved result is reused, so a rerun skips finished pairs."""
    text = load_text_model()
    for name, variant in pairs:
        run_one(text, name, variant, work)


def merge(work, out_path):
    results_dir = os.path.join(work, "results")
    results = []
    for path in sorted(glob.glob(os.path.join(results_dir, "*.json"))):
        if os.path.basename(path).startswith("._"):
            continue
        with open(path, encoding="utf-8") as f:
            results.append(json.load(f))
    import coremltools as ct

    doc = {
        "environment": {
            "host": "Mac mini (Apple M4)",
            "macos": platform.mac_ver()[0],
            "torch": torch.__version__,
            "coremltools": ct.__version__,
        },
        "settings": {"decode_T": DECODE_T, "max_len": MAX_LEN, "short_len": SHORT_LEN, "warmup": WARMUP,
                     "calls": CALLS, "compute_precision": "FP16", "compute_units": ["CPU_AND_NE", "CPU_ONLY"]},
        "ladder": {c: variant_ladder(c) for c in COMPONENT_LAYERS},
        "results": results,
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)
    print(f"merged {len(results)} results into {out_path}", flush=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--work", default=WORK)
    p.add_argument("--run", nargs="+", metavar="NAME:VARIANT",
                   help="one or more pairs, e.g. C1:base C2:stateless (run each pair in its own process)")
    p.add_argument("--merge", action="store_true")
    p.add_argument("--out", default=os.path.abspath(MERGED))
    args = p.parse_args(argv)
    if args.run:
        run_pairs([tuple(tok.split(":", 1)) for tok in args.run], args.work)
    if args.merge:
        merge(args.work, args.out)


if __name__ == "__main__":
    main()
