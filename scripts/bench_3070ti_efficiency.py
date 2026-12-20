#!/usr/bin/env python3
"""RTX 3070 Ti real training efficiency (tokens/J) benchmarker for LyriDiff s195."""

from __future__ import annotations

import atexit
import ctypes
import subprocess
import sys
import time

import torch

from lyridiff.config import CanvasConfig, preset
from lyridiff.model import LyriDiffModel


def _set_nvml_offsets(core_off: int, mem_off: int) -> tuple[int, str]:
    code = (
        "import ctypes, sys; "
        "l = ctypes.CDLL('libnvidia-ml.so.1'); "
        "assert l.nvmlInit_v2() == 0; "
        "h = ctypes.c_void_p(); "
        "assert l.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h)) == 0; "
        f"rc1 = l.nvmlDeviceSetGpcClkVfOffset(h, ctypes.c_int({core_off})) if hasattr(l, 'nvmlDeviceSetGpcClkVfOffset') else -1; "
        f"rc2 = l.nvmlDeviceSetMemClkVfOffset(h, ctypes.c_int({mem_off})) if hasattr(l, 'nvmlDeviceSetMemClkVfOffset') else -1; "
        "l.nvmlShutdown(); "
        "print(f'rc1={rc1} rc2={rc2}'); "
        "sys.exit(0 if (rc1 == 0 and rc2 == 0) else 2)"
    )
    res = subprocess.run(
        ["sudo", "-n", "python3", "-c", code],
        check=False,
        capture_output=True,
        text=True,
    )
    return res.returncode, (res.stdout + " " + res.stderr).strip()


def reset_gpu() -> None:
    subprocess.run(["sudo", "-n", "nvidia-smi", "-rgc"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(["sudo", "-n", "nvidia-smi", "-pl", "200"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    _set_nvml_offsets(0, 0)


def apply_gpu(pl: int, core_off: int, mem_off: int, core_cap: int) -> None:
    subprocess.run(["sudo", "-n", "nvidia-smi", "-pl", str(pl)], check=True, stdout=subprocess.DEVNULL)
    if core_cap > 0:
        subprocess.run(["sudo", "-n", "nvidia-smi", "-lgc", f"210,{core_cap}"], check=True, stdout=subprocess.DEVNULL)
    else:
        subprocess.run(["sudo", "-n", "nvidia-smi", "-rgc"], check=True, stdout=subprocess.DEVNULL)
    rc, msg = _set_nvml_offsets(core_off, mem_off)
    if rc != 0 and (core_off != 0 or mem_off != 0):
        print(f"  [warn] NVML VF offset ({core_off:+d}/{mem_off:+d}) rc={rc}: {msg[:100]}", flush=True)
    time.sleep(0.5)


def main() -> None:
    atexit.register(reset_gpu)
    subprocess.run(["sudo", "-n", "nvidia-smi", "-pm", "1"], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    info = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,driver_version,power.min_limit,power.default_limit,power.max_limit", "--format=csv"],
        text=True,
    ).strip()
    print(info, flush=True)

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    canvas = CanvasConfig(k_lines=64, slot_len=32)
    model = LyriDiffModel(preset("s195", vocab=32000, canvas=canvas)).to(device)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-5, fused=True)

    src = torch.randint(4, 32000, (1, canvas.length), device=device)
    noisy = torch.randint(4, 32000, (1, canvas.length), device=device)
    tgt = torch.randint(4, 32000, (1, canvas.length), device=device)

    def run_steps(n_warmup: int = 6, n_measure: int = 24) -> tuple[float, float, float, float, float, float]:
        for _ in range(n_warmup):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model.forward_hidden(src, noisy)
                logits = model.denoiser.project(h[:, :512])
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 32000), tgt[:, :512].reshape(-1))
            loss.backward()
            opt.step()
        torch.cuda.synchronize()
        powers, grs, mems, temps = [], [], [], []
        t0 = time.perf_counter()
        for i in range(n_measure):
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                h = model.forward_hidden(src, noisy)
                logits = model.denoiser.project(h[:, :512])
                loss = torch.nn.functional.cross_entropy(logits.reshape(-1, 32000), tgt[:, :512].reshape(-1))
            loss.backward()
            opt.step()
            if i % 4 == 3:
                torch.cuda.synchronize()
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=power.draw,clocks.gr,clocks.mem,temperature.gpu", "--format=csv,noheader,nounits"],
                    text=True,
                ).strip()
                p, g, m, tp = [float(x.strip()) for x in out.split(",")]
                powers.append(p)
                grs.append(g)
                mems.append(m)
                temps.append(tp)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
        tok_s = (n_measure * canvas.length) / dt
        avg_w = sum(powers) / len(powers)
        return tok_s, avg_w, tok_s / avg_w, sum(grs) / len(grs), sum(mems) / len(mems), max(temps)

    configs = [
        ("stock_200W",         200,   0,    0,    0),
        ("oc_200W_c190_m1750", 200, 190, 1750,    0),
        ("oc_185W_c190_m1750", 185, 190, 1750,    0),
        ("oc_170W_c190_m1750", 170, 190, 1750,    0),
        ("oc_155W_c190_m1750", 155, 190, 1750,    0),
        ("oc_170W_c190_m1000", 170, 190, 1000,    0),
        ("oc_170W_cap1800",    170, 190, 1750, 1800),
        ("oc_160W_cap1710",    160, 190, 1750, 1710),
        ("oc_150W_cap1620",    150, 190, 1750, 1620),
    ]

    print(f"{'config':22s} | {'tok/s':>8s} | {'W':>6s} | {'tok/J':>7s} | {'grMHz':>6s} | {'memMHz':>6s} | {'temp':>4s}", flush=True)
    print("-" * 74, flush=True)
    for name, pl, coff, moff, ccap in configs:
        apply_gpu(pl, coff, moff, ccap)
        tok_s, w, eff, gr, mem, temp = run_steps()
        print(f"{name:22s} | {tok_s:8.1f} | {w:6.1f} | {eff:7.2f} | {gr:6.0f} | {mem:6.0f} | {temp:4.0f}C", flush=True)
    print("SWEEP_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
