"""成果物ごとの推論遅延を計測する。

構成:
- sweep: 1 成果物ディレクトリについて、encoder / denoiser × 4 compute units × 2 pass を
  それぞれ独立サブプロセス（timeout 900 s）で実行し、bench.json に書く。
  加えて onnxruntime CPUExecutionProvider の denoiser を 2 pass 計測する。
- cell:  1 サブプロセス分の計測（内部用）。load → warm-up 5 → 計測 30（perf_counter）。
- ort:   onnxruntime の 1 サブプロセス分（内部用）。

pass 1 と pass 2 はそれぞれ新規プロセスで、初回ロードと 2 回目のロードに対応する。
統計: median, p10, p90, min（numpy の線形補間パーセンタイル）。
compute plan は CPU_AND_NE のみ、計測後に取得する（計測値には影響しない）。

使い方:
  .venv/bin/python ane_export_research/tools/bench.py sweep --path <artefact dir>
"""

import argparse
import json
import os
import subprocess
import sys
import time
import traceback

import numpy as np

from common import (
    CONFIGS, DENOISER_INPUT_ID, DENOISER_INPUT_MEM, ENCODER_INPUT_ID,
    artefact_dir, lib_versions, make_ids, memory_shape, path_bytes,
)

WARMUP = 5
TIMED = 30
TIMEOUT_S = 900
PASSES = (1, 2)
UNITS = ["CPU_ONLY", "CPU_AND_NE", "CPU_AND_GPU", "ALL"]
RESULT_PREFIX = "RESULT_JSON:"
PROTOCOL = {
    "warmup": WARMUP,
    "timed": TIMED,
    "timeout_s": TIMEOUT_S,
    "passes": list(PASSES),
    "pass_meaning": "pass 1 = 1 回目の新規プロセス（初回ロード）、pass 2 = 2 回目の新規プロセス",
    "timer": "time.perf_counter, predict() 呼び出し 1 回ずつ",
    "percentiles": "numpy.percentile 線形補間",
    "inputs": "tgt_ids / src_ids は make_ids(seed=1234) の random int32、memory は numpy default_rng(1234) の標準正規 float32",
}


def parse_name(path):
    size, style, output = os.path.basename(os.path.abspath(path).rstrip("/")).split("_")
    return size, style, output


def make_inputs(path, module):
    size, style, output = parse_name(path)
    src, tgt = make_ids(size)
    if module == "encoder":
        return {ENCODER_INPUT_ID: src.numpy().astype(np.int32)}
    rng = np.random.default_rng(1234)
    mem = rng.standard_normal(memory_shape(size, style)).astype(np.float32)
    return {DENOISER_INPUT_ID: tgt.numpy().astype(np.int32), DENOISER_INPUT_MEM: mem}


def stats(samples_ms):
    arr = np.asarray(samples_ms, dtype=np.float64)
    p10, p50, p90 = np.percentile(arr, [10, 50, 90])
    return {"median": float(p50), "p10": float(p10), "p90": float(p90),
            "min": float(arr.min()), "n": int(arr.size)}


def system_snapshot():
    up = subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip()
    ps = subprocess.run(["ps", "-Ar", "-o", "%cpu=,comm="], capture_output=True, text=True).stdout.splitlines()
    return {"uptime": up, "top5_cpu": [line.strip() for line in ps[:5]]}


def compute_plan(path):
    """CPU_AND_NE での演算ごとの優先デバイスを数える。失敗時は 'not determined'。"""
    try:
        import coremltools as ct
        from coremltools.models.compute_plan import MLComputePlan
        compiled = ct.models.utils.compile_model(path)
        plan = MLComputePlan.load_from_path(path=compiled, compute_units=ct.ComputeUnit.CPU_AND_NE)
        counts = {"neural_engine": 0, "gpu": 0, "cpu": 0, "other": 0, "no_usage_info": 0}
        other_names = []
        total = 0
        for fn in plan.model_structure.program.functions.values():
            for op in fn.block.operations:
                total += 1
                usage = plan.get_compute_device_usage_for_mlprogram_operation(op)
                if usage is None:
                    counts["no_usage_info"] += 1
                    continue
                name = type(usage.preferred_compute_device).__name__
                if "NeuralEngine" in name:
                    counts["neural_engine"] += 1
                elif "GPU" in name:
                    counts["gpu"] += 1
                elif "CPU" in name:
                    counts["cpu"] += 1
                else:
                    counts["other"] += 1
                    other_names.append(name)
        return {"status": "ok", "operations_total": total, "scope": "main 関数のトップレベルブロックのみ",
                "preferred_device_counts": counts, "other_device_names": sorted(set(other_names))}
    except Exception as e:  # noqa: BLE001
        return {"status": "not determined", "error_type": type(e).__name__, "error": str(e),
                "traceback_tail": "".join(traceback.format_exc().splitlines(True)[-4:])}


def cell_main(path, module, unit, pass_idx):
    import coremltools as ct
    mlpath = os.path.join(path, f"{module}.mlpackage")
    t0 = time.perf_counter()
    model = ct.models.MLModel(mlpath, compute_units=getattr(ct.ComputeUnit, unit))
    load_ms = (time.perf_counter() - t0) * 1000.0
    inputs = make_inputs(path, module)
    for _ in range(WARMUP):
        model.predict(inputs)
    samples = []
    for _ in range(TIMED):
        t = time.perf_counter()
        model.predict(inputs)
        samples.append((time.perf_counter() - t) * 1000.0)
    res = {"ok": True, "module": module, "compute_units": unit, "pass": pass_idx,
           "load_ms": round(load_ms, 2), "latency_ms": stats(samples),
           "samples_ms": [round(s, 3) for s in samples]}
    if unit == "CPU_AND_NE":
        res["compute_plan"] = compute_plan(mlpath)
    return res


def ort_main(path, pass_idx):
    import onnxruntime as ort
    onnx_path = os.path.join(path, "denoiser.onnx")
    t0 = time.perf_counter()
    sess = ort.InferenceSession(onnx_path, providers=["CPUExecutionProvider"])
    load_ms = (time.perf_counter() - t0) * 1000.0
    inputs = make_inputs(path, "denoiser")
    feed = {i.name: inputs[i.name] for i in sess.get_inputs()}
    for _ in range(WARMUP):
        sess.run(None, feed)
    samples = []
    for _ in range(TIMED):
        t = time.perf_counter()
        sess.run(None, feed)
        samples.append((time.perf_counter() - t) * 1000.0)
    return {"ok": True, "module": "denoiser", "runtime": "onnxruntime_cpu_execution_provider",
            "pass": pass_idx, "load_ms": round(load_ms, 2), "latency_ms": stats(samples),
            "samples_ms": [round(s, 3) for s in samples]}


def _child(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["cell", "ort"])
    ap.add_argument("--path", required=True)
    ap.add_argument("--module", default="denoiser")
    ap.add_argument("--unit", default="CPU_ONLY")
    ap.add_argument("--pass", dest="pass_idx", type=int, required=True)
    a = ap.parse_args(argv)
    try:
        if a.kind == "cell":
            res = cell_main(a.path, a.module, a.unit, a.pass_idx)
        else:
            res = ort_main(a.path, a.pass_idx)
    except Exception as e:  # noqa: BLE001 - 子プロセス内の失敗も結果として返す
        res = {"ok": False, "error_type": type(e).__name__, "error": str(e),
               "traceback_tail": "".join(traceback.format_exc().splitlines(True)[-6:])}
    print(RESULT_PREFIX + json.dumps(res), flush=True)


def run_child(path, kind, module, unit, pass_idx):
    cmd = [sys.executable, os.path.abspath(__file__), kind, "--path", path,
           "--module", module, "--unit", unit, "--pass", str(pass_idx)]
    base = {"module": module, "compute_units": unit if kind == "cell" else None,
            "runtime": None if kind == "cell" else "onnxruntime_cpu_execution_provider",
            "pass": pass_idx}
    t0 = time.perf_counter()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        base.update({"ok": False, "error": f"timeout after {TIMEOUT_S} s",
                     "wall_s": round(time.perf_counter() - t0, 1)})
        return base
    base["wall_s"] = round(time.perf_counter() - t0, 1)
    lines = [l for l in proc.stdout.splitlines() if l.startswith(RESULT_PREFIX)]
    if proc.returncode != 0 or not lines:
        base.update({"ok": False, "error": f"exit code {proc.returncode}, result line present: {bool(lines)}",
                     "stderr_tail": proc.stderr[-2000:]})
        return base
    res = json.loads(lines[-1][len(RESULT_PREFIX):])
    res.update({"wall_s": base["wall_s"]})
    return res


def sweep_one(path):
    path = os.path.abspath(path.rstrip("/"))
    name = os.path.basename(path)
    out = {"artefact": name, "protocol": PROTOCOL, "libs": lib_versions(),
           "system_snapshot_before": system_snapshot(), "cells": [], "ort_cpu_denoiser": []}
    for module in ("encoder", "denoiser"):
        if not os.path.exists(os.path.join(path, f"{module}.mlpackage")):
            for unit in UNITS:
                for p in PASSES:
                    out["cells"].append({"module": module, "compute_units": unit, "pass": p, "ok": False,
                                         "error": f"artefact missing: {module}.mlpackage (see meta.json)"})
            continue
        for unit in UNITS:
            for p in PASSES:
                rec = run_child(path, "cell", module, unit, p)
                out["cells"].append(rec)
                print(name, module, unit, "pass", p, "->",
                      rec.get("latency_ms", rec.get("error")), flush=True)
                _write(path, out)
    if os.path.exists(os.path.join(path, "denoiser.onnx")):
        for p in PASSES:
            rec = run_child(path, "ort", "denoiser", "", p)
            out["ort_cpu_denoiser"].append(rec)
            print(name, "ort denoiser pass", p, "->", rec.get("latency_ms", rec.get("error")), flush=True)
            _write(path, out)
    else:
        out["ort_cpu_denoiser"].append({"ok": False, "error": "artefact missing: denoiser.onnx (see meta.json)"})
    out["system_snapshot_after"] = system_snapshot()
    out["sizes_bytes"] = {m: path_bytes(os.path.join(path, f)) for m, f in
                          (("encoder_mlpackage", "encoder.mlpackage"), ("denoiser_mlpackage", "denoiser.mlpackage"),
                           ("encoder_onnx", "encoder.onnx"), ("denoiser_onnx", "denoiser.onnx"))}
    _write(path, out)
    return out


def _write(path, out):
    with open(os.path.join(path, "bench.json"), "w") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)


def main():
    if len(sys.argv) > 1 and sys.argv[1] in ("cell", "ort"):
        _child(sys.argv[1:])
        return
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sweep"])
    ap.add_argument("--path", action="append", default=None)
    args = ap.parse_args()
    paths = args.path or [artefact_dir(*c) for c in CONFIGS]
    for p in paths:
        sweep_one(p)


if __name__ == "__main__":
    main()
