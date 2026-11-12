"""export / parity / bench で共有する補助関数。"""

import os
import platform
import subprocess

import numpy as np
import onnx
import onnxruntime
import torch
import coremltools as ct

from model import PRESETS

TOOLS_DIR = os.path.dirname(os.path.abspath(__file__))
RESEARCH_DIR = os.path.dirname(TOOLS_DIR)
ARTEFACT_ROOT = os.path.join(RESEARCH_DIR, "artefacts")
RAW_DIR = os.path.join(RESEARCH_DIR, "notes", "raw")

ENCODER_INPUT_ID = "src_ids"
DENOISER_INPUT_ID = "tgt_ids"
DENOISER_INPUT_MEM = "memory"
ENCODER_OUTPUT = "memory"
DENOISER_OUTPUTS_LOGITS = ["logits"]
DENOISER_OUTPUTS_ARGMAX = ["token_ids", "confidence"]

PARITY_SEED = 1234
CONFIGS = [
    ("s130", "ane", "logits"),
    ("s195", "ane", "logits"),
    ("s400", "ane", "logits"),
    ("s195", "ane", "argmax"),
    ("s195", "plain", "logits"),
]


def config_name(size, style, output):
    return f"{size}_{style}_{output}"


def artefact_dir(size, style, output, root=ARTEFACT_ROOT):
    return os.path.join(root, config_name(size, style, output))


def memory_shape(preset, style):
    cfg = PRESETS[preset]
    if style == "ane":
        return (1, cfg["d"], 1, cfg["src_len"])
    return (1, cfg["src_len"], cfg["d"])


def denoiser_output_names(output):
    return DENOISER_OUTPUTS_LOGITS if output == "logits" else DENOISER_OUTPUTS_ARGMAX


def make_ids(preset, seed=PARITY_SEED):
    """ランダム整数 id (int32)。戻り値は (src_ids (1,S), tgt_ids (1,T))。"""
    cfg = PRESETS[preset]
    g = torch.Generator().manual_seed(seed)
    src = torch.randint(0, cfg["vocab"], (1, cfg["src_len"]), generator=g, dtype=torch.int64).to(torch.int32)
    tgt = torch.randint(0, cfg["vocab"], (1, cfg["tgt_len"]), generator=g, dtype=torch.int64).to(torch.int32)
    return src, tgt


def path_bytes(path):
    """ファイルまたはディレクトリ（.mlpackage）の合計バイト数。存在しなければ None。"""
    if not os.path.exists(path):
        return None
    if os.path.isfile(path):
        return os.path.getsize(path)
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    return total


def cpu_brand():
    try:
        return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"],
                              capture_output=True, text=True, check=True).stdout.strip()
    except Exception as e:  # noqa: BLE001 - 記録用
        return f"unknown ({e})"


def lib_versions():
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "coremltools": ct.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": onnxruntime.__version__,
        "numpy": np.__version__,
        "macos": platform.mac_ver()[0],
        "machine": platform.machine(),
        "cpu": cpu_brand(),
    }


def error_record(exc):
    import traceback
    tb = traceback.format_exception(type(exc), exc, exc.__traceback__)
    return {
        "error_type": type(exc).__name__,
        "error": str(exc),
        "traceback_tail": "".join(tb[-6:]),
    }
