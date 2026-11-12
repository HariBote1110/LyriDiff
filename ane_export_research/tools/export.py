"""1 構成（size × style × output）を CoreML (.mlpackage, FP16) と ONNX (opset 18) に書き出す。

使い方:
  .venv/bin/python ane_export_research/tools/export.py --size s195 --style ane --output logits
"""

import argparse
import json
import os
import shutil
import time

import torch
import coremltools as ct
import numpy as np
import onnx

from model import PRESETS, build_pair, count_module_params, count_unique_params
from common import (
    ARTEFACT_ROOT, DENOISER_INPUT_ID, DENOISER_INPUT_MEM, ENCODER_INPUT_ID,
    ENCODER_OUTPUT, artefact_dir, denoiser_output_names, error_record,
    lib_versions, make_ids, memory_shape, path_bytes,
)


def convert_coreml(module, example_inputs, input_specs, output_names, out_path):
    """戻り値は記録用 dict。失敗は例外を握り、型とメッセージを残す。"""
    t0 = time.perf_counter()
    try:
        with torch.no_grad():
            traced = torch.jit.trace(module, example_inputs, check_trace=False)
        mlmodel = ct.convert(
            traced,
            inputs=input_specs,
            outputs=[ct.TensorType(name=n) for n in output_names],
            convert_to="mlprogram",
            compute_precision=ct.precision.FLOAT16,
            minimum_deployment_target=ct.target.macOS15,
        )
        if os.path.exists(out_path):
            shutil.rmtree(out_path)
        mlmodel.save(out_path)
        return {"ok": True, "wall_s": round(time.perf_counter() - t0, 2),
                "bytes": path_bytes(out_path)}
    except Exception as e:  # noqa: BLE001 - 失敗も結果として記録する
        rec = error_record(e)
        rec.update({"ok": False, "wall_s": round(time.perf_counter() - t0, 2),
                    "bytes": None})
        return rec


def export_onnx(module, example_args, input_names, output_names, out_path):
    """dynamo 版を試し、失敗したら legacy (dynamo=False) を使う。使った方式を記録する。"""
    t0 = time.perf_counter()
    rec = {"ok": False, "method": None, "dynamo_error": None}
    with torch.no_grad():
        try:
            torch.onnx.export(
                module, example_args, out_path,
                input_names=input_names, output_names=output_names,
                opset_version=18, dynamo=True, external_data=True,
                fallback=False,
            )
            rec["method"] = "dynamo"
        except Exception as e:  # noqa: BLE001
            rec["dynamo_error"] = error_record(e)
            try:
                torch.onnx.export(
                    module, example_args, out_path,
                    input_names=input_names, output_names=output_names,
                    opset_version=18, dynamo=False,
                )
                rec["method"] = "legacy"
            except Exception as e2:  # noqa: BLE001
                rec.update(error_record(e2))
                rec["wall_s"] = round(time.perf_counter() - t0, 2)
                rec["bytes"] = None
                return rec
    # 外部データ (.onnx.data) を含めた合計
    data_path = out_path + ".data"
    extra = os.path.getsize(data_path) if os.path.exists(data_path) else 0
    rec.update({
        "ok": True,
        "wall_s": round(time.perf_counter() - t0, 2),
        "bytes": os.path.getsize(out_path) + extra,
        "external_data_file": os.path.basename(data_path) if extra else None,
        "onnx_graph_bytes": os.path.getsize(out_path),
    })
    # 2 GB 超の protobuf は読めないため、読み込み検証を兼ねる
    onnx.load(out_path, load_external_data=True)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", required=True, choices=list(PRESETS))
    ap.add_argument("--style", required=True, choices=["ane", "plain"])
    ap.add_argument("--output", required=True, choices=["logits", "argmax"])
    ap.add_argument("--out-dir", default=None,
                    help="成果物の親ディレクトリ（既定: ane_export_research/artefacts）")
    args = ap.parse_args()

    root = args.out_dir or ARTEFACT_ROOT
    out = artefact_dir(args.size, args.style, args.output, root)
    os.makedirs(out, exist_ok=True)
    cfg = PRESETS[args.size]

    enc, dec = build_pair(args.size, args.style, args.output)
    src, tgt = make_ids(args.size)
    with torch.no_grad():
        mem = enc(src)
    mem_t = tuple(mem.shape)
    assert mem_t == memory_shape(args.size, args.style), mem_t

    meta = {
        "size": args.size,
        "style": args.style,
        "output": args.output,
        "config": dict(cfg),
        "params": {
            "encoder_module": count_module_params(enc),
            "denoiser_module": count_module_params(dec),
            "unique_total": count_unique_params(enc, dec),
            "note": "tok は encoder と denoiser で共有。module 値は共有分を各々含む。",
        },
        "libs": lib_versions(),
        "coreml": {"compute_precision": "FLOAT16",
                   "minimum_deployment_target": "macOS15",
                   "check_trace": False},
        "onnx": {"opset": 18},
    }

    # --- CoreML ---
    enc_specs = [ct.TensorType(name=ENCODER_INPUT_ID, shape=(1, cfg["src_len"]), dtype=np.int32)]
    meta["coreml"]["encoder"] = convert_coreml(
        enc, (src,), enc_specs, [ENCODER_OUTPUT],
        os.path.join(out, "encoder.mlpackage"))
    print("coreml encoder:", {k: v for k, v in meta["coreml"]["encoder"].items() if k != "traceback_tail"}, flush=True)

    dec_specs = [
        ct.TensorType(name=DENOISER_INPUT_ID, shape=(1, cfg["tgt_len"]), dtype=np.int32),
        ct.TensorType(name=DENOISER_INPUT_MEM, shape=mem_t, dtype=np.float32),
    ]
    meta["coreml"]["denoiser"] = convert_coreml(
        dec, (tgt, mem), dec_specs, denoiser_output_names(args.output),
        os.path.join(out, "denoiser.mlpackage"))
    print("coreml denoiser:", {k: v for k, v in meta["coreml"]["denoiser"].items() if k != "traceback_tail"}, flush=True)

    # --- ONNX ---
    meta["onnx"]["encoder"] = export_onnx(
        enc, (src,), [ENCODER_INPUT_ID], [ENCODER_OUTPUT], os.path.join(out, "encoder.onnx"))
    print("onnx encoder:", {k: v for k, v in meta["onnx"]["encoder"].items() if k != "traceback_tail"}, flush=True)
    meta["onnx"]["denoiser"] = export_onnx(
        dec, (tgt, mem), [DENOISER_INPUT_ID, DENOISER_INPUT_MEM],
        denoiser_output_names(args.output), os.path.join(out, "denoiser.onnx"))
    print("onnx denoiser:", {k: v for k, v in meta["onnx"]["denoiser"].items() if k != "traceback_tail"}, flush=True)

    with open(os.path.join(out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print("wrote", os.path.join(out, "meta.json"))


if __name__ == "__main__":
    main()
