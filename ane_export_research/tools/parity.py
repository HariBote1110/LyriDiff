"""書き出し済み成果物を PyTorch と比較する（CoreML CPU_ONLY / onnxruntime CPU）。

使い方:
  .venv/bin/python ane_export_research/tools/parity.py --dir <artefact dir> [--dir ...]
  引数を省略すると CONFIGS の全構成を対象にする。

比較の定義:
- encoder: PyTorch の memory と各ランタイムの memory の最大絶対誤差。
- denoiser: 入力 memory は PyTorch の出力を全ランタイムに渡す（デノイザ単体の比較）。
  - logits: 最大絶対誤差と、T 位置の argmax 一致率。
  - argmax: token id の一致率と confidence の最大絶対誤差。
"""

import argparse
import json
import os
import time
import traceback

import coremltools as ct
import numpy as np
import onnxruntime as ort
import torch

from model import build_pair
from common import (
    CONFIGS, DENOISER_INPUT_ID, DENOISER_INPUT_MEM, ENCODER_INPUT_ID,
    artefact_dir, lib_versions, make_ids,
)


def _ok_or_missing(path):
    return os.path.exists(path)


def coreml_run(path, inputs):
    m = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_ONLY)
    return m.predict(inputs)


def ort_run(path, inputs):
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    names = [o.name for o in sess.get_outputs()]
    outs = sess.run(None, inputs)
    return dict(zip(names, outs))


def _safe(fn):
    try:
        return fn()
    except Exception as e:  # noqa: BLE001 - 失敗は結果として記録
        return {"ok": False, "error_type": type(e).__name__, "error": str(e),
                "traceback_tail": "".join(traceback.format_exc().splitlines(True)[-6:])}


def compare_encoder(ref_mem, got):
    d = np.abs(ref_mem - np.asarray(got["memory"]))
    return {"ok": True, "max_abs_diff": float(d.max()), "mean_abs_diff": float(d.mean())}


def compare_denoiser(output, ref_out, got):
    if output == "logits":
        ref = ref_out.numpy()
        g = np.asarray(got["logits"])
        d = np.abs(ref - g)
        agree = (ref.argmax(-1) == g.argmax(-1)).mean()
        return {"ok": True, "max_abs_diff": float(d.max()),
                "mean_abs_diff": float(d.mean()),
                "argmax_agreement": float(agree),
                "positions": int(ref.shape[1])}
    ref_ids, ref_conf = (t.numpy() for t in ref_out)
    ids = np.asarray(got["token_ids"]).reshape(ref_ids.shape)
    conf = np.asarray(got["confidence"]).reshape(ref_conf.shape)
    return {"ok": True,
            "token_agreement": float((ids == ref_ids).mean()),
            "confidence_max_abs_diff": float(np.abs(conf - ref_conf).max()),
            "positions": int(ref_ids.shape[1])}


def check_config(d, size, style, output):
    enc, dec = build_pair(size, style, output)
    src, tgt = make_ids(size)
    with torch.no_grad():
        ref_mem = enc(src)
        ref_out = dec(tgt, ref_mem)
    ref_mem_np = ref_mem.numpy()
    mem_in = np.ascontiguousarray(ref_mem_np.astype(np.float32))
    src_np = src.numpy().astype(np.int32)
    tgt_np = tgt.numpy().astype(np.int32)

    result = {
        "config": os.path.basename(d),
        "size": size, "style": style, "output": output,
        "ids_seed": 1234,
        "libs": lib_versions(),
        "encoder": {}, "denoiser": {},
    }

    enc_inputs = {ENCODER_INPUT_ID: src_np}
    dec_inputs = {DENOISER_INPUT_ID: tgt_np, DENOISER_INPUT_MEM: mem_in}

    for runtime, fn, suffix in (("coreml_cpu_only", coreml_run, "mlpackage"),
                                ("onnxruntime_cpu", ort_run, "onnx")):
        for mod, inputs, cmp in (
            ("encoder", enc_inputs, lambda g: compare_encoder(ref_mem_np, g)),
            ("denoiser", dec_inputs, lambda g: compare_denoiser(output, ref_out, g)),
        ):
            path = os.path.join(d, f"{mod}.{suffix}")
            if not _ok_or_missing(path):
                result[mod][runtime] = {"ok": False, "error": f"artefact missing: {os.path.basename(path)}"}
                continue
            t0 = time.perf_counter()
            res = _safe(lambda: cmp(fn(path, inputs)))
            if res.get("ok"):
                res["wall_s"] = round(time.perf_counter() - t0, 2)
            result[mod][runtime] = res
            print(runtime, mod, {k: v for k, v in res.items() if k != "traceback_tail"}, flush=True)

    with open(os.path.join(d, "parity.json"), "w") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--path", action="append", default=None,
                    help="成果物ディレクトリの絶対パス（名前は <size>_<style>_<output>）。省略時は全 CONFIGS")
    args = ap.parse_args()
    if args.path:
        targets = []
        for p in args.path:
            p = os.path.abspath(p.rstrip("/"))
            size, style, output = os.path.basename(p).split("_")
            targets.append((p, size, style, output))
    else:
        targets = [(artefact_dir(*c), *c) for c in CONFIGS]
    for d, size, style, output in targets:
        check_config(d, size, style, output)


if __name__ == "__main__":
    main()
