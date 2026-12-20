#!/usr/bin/env bash
# RTX 3070 Ti power-efficiency sweet-spot benchmarker & tuner on astraea-gpu.
#
# Measures real LyriDiff s195 (K=64, S=32, BF16) forward+backward throughput
# (tokens/s), live GPU power draw (W), temperature (C), and efficiency (tokens/J)
# across power limits, core/memory VF offsets, and core clock caps.
#
# Note on Linux NVML memory offset units:
#   nvmlDeviceSetMemClkVfOffset uses effective transfer-rate MHz (2x base clock).
#   For GDDR6X (3070 Ti), Windows Afterburner "+1750 MHz" corresponds to +1750
#   in NVML (or +3500 if Afterburner reported half-rate). Because GDDR6X silently
#   retries on memory errors (lowering real throughput before crashing), this
#   script benchmarks actual training tokens/J to pick the true sweet spot.
#
# Usage (from Mac):
#   ./scripts/tune_3070ti_efficiency.sh              # run sweet-spot sweep (~2 min)
#   ./scripts/tune_3070ti_efficiency.sh --apply 180 190 1750 1830
#       (apply PL=180W, core=+190MHz, mem=+1750MHz, core_cap=1830MHz)
#   ./scripts/tune_3070ti_efficiency.sh --reset      # reset clocks & PL=200W

set -euo pipefail

REMOTE="${REMOTE:-vm100ud@192.168.0.30}"
REMOTE_DIR="${REMOTE_DIR:-LyriDiff}"
MODE="${1:-sweep}"

if [ "${MODE}" = "--reset" ]; then
  ssh -o BatchMode=yes "${REMOTE}" bash -s <<'EOF_RESET'
set -euo pipefail
sudo -n nvidia-smi -pm 1 || true
sudo -n nvidia-smi -rgc || true
sudo -n nvidia-smi -pl 200 || true
sudo -n python3 - <<'PY' || true
import ctypes
lib = ctypes.CDLL("libnvidia-ml.so.1")
lib.nvmlInit_v2()
h = ctypes.c_void_p()
lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h))
if hasattr(lib, "nvmlDeviceSetGpcClkVfOffset"):
    lib.nvmlDeviceSetGpcClkVfOffset(h, ctypes.c_int(0))
if hasattr(lib, "nvmlDeviceSetMemClkVfOffset"):
    lib.nvmlDeviceSetMemClkVfOffset(h, ctypes.c_int(0))
lib.nvmlShutdown()
PY
nvidia-smi --query-gpu=name,power.limit,clocks.gr,clocks.mem,temperature.gpu --format=csv
EOF_RESET
  exit 0
fi

if [ "${MODE}" = "--apply" ]; then
  PL="${2:?usage: --apply POWER_LIMIT CORE_OFFSET MEM_OFFSET [CORE_LOCK_MAX]}"
  CORE_OFF="${3:?usage: --apply POWER_LIMIT CORE_OFFSET MEM_OFFSET [CORE_LOCK_MAX]}"
  MEM_OFF="${4:?usage: --apply POWER_LIMIT CORE_OFFSET MEM_OFFSET [CORE_LOCK_MAX]}"
  CORE_CAP="${5:-0}"
  ssh -o BatchMode=yes "${REMOTE}" bash -s -- "${PL}" "${CORE_OFF}" "${MEM_OFF}" "${CORE_CAP}" <<'EOF_APPLY'
set -euo pipefail
PL="$1"; CORE_OFF="$2"; MEM_OFF="$3"; CORE_CAP="$4"
sudo -n nvidia-smi -pm 1
sudo -n nvidia-smi -pl "${PL}"
if [ "${CORE_CAP}" -gt 0 ]; then
  sudo -n nvidia-smi -lgc "210,${CORE_CAP}"
else
  sudo -n nvidia-smi -rgc
fi
sudo -n python3 - "${CORE_OFF}" "${MEM_OFF}" <<'PY'
import ctypes, sys
core_off, mem_off = int(sys.argv[1]), int(sys.argv[2])
lib = ctypes.CDLL("libnvidia-ml.so.1")
assert lib.nvmlInit_v2() == 0
h = ctypes.c_void_p()
assert lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h)) == 0
if hasattr(lib, "nvmlDeviceSetGpcClkVfOffset"):
    rc = lib.nvmlDeviceSetGpcClkVfOffset(h, ctypes.c_int(core_off))
    print(f"GpcClkVfOffset({core_off:+d} MHz) -> rc={rc}")
if hasattr(lib, "nvmlDeviceSetMemClkVfOffset"):
    rc = lib.nvmlDeviceSetMemClkVfOffset(h, ctypes.c_int(mem_off))
    print(f"MemClkVfOffset({mem_off:+d} MHz) -> rc={rc}")
lib.nvmlShutdown()
PY
nvidia-smi --query-gpu=name,power.limit,power.draw,clocks.gr,clocks.mem,temperature.gpu --format=csv
EOF_APPLY
  exit 0
fi

echo "==> Running RTX 3070 Ti real training efficiency sweep on ${REMOTE}..."
ssh -o BatchMode=yes "${REMOTE}" bash -s -- "${REMOTE_DIR}" <<'EOF_SWEEP'
set -euo pipefail
cd "$HOME/$1"

cleanup() {
  sudo -n nvidia-smi -rgc >/dev/null 2>&1 || true
  sudo -n nvidia-smi -pl 200 >/dev/null 2>&1 || true
  sudo -n python3 - <<'PY' >/dev/null 2>&1 || true
import ctypes
lib = ctypes.CDLL("libnvidia-ml.so.1")
lib.nvmlInit_v2()
h = ctypes.c_void_p()
lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h))
if hasattr(lib, "nvmlDeviceSetGpcClkVfOffset"):
    lib.nvmlDeviceSetGpcClkVfOffset(h, ctypes.c_int(0))
if hasattr(lib, "nvmlDeviceSetMemClkVfOffset"):
    lib.nvmlDeviceSetMemClkVfOffset(h, ctypes.c_int(0))
lib.nvmlShutdown()
PY
}
trap cleanup EXIT

sudo -n nvidia-smi -pm 1 >/dev/null 2>&1 || true
nvidia-smi --query-gpu=name,driver_version,power.min_limit,power.default_limit,power.max_limit --format=csv

.venv/bin/python - <<'PY'
import ctypes, subprocess, time
import torch
from lyridiff.config import CanvasConfig, preset
from lyridiff.model import LyriDiffModel

torch.set_float32_matmul_precision("high")
device = torch.device("cuda")
canvas = CanvasConfig(k_lines=64, slot_len=32)
model = LyriDiffModel(preset("s195", vocab=32000, canvas=canvas)).to(device)
model.train()
opt = torch.optim.AdamW(model.parameters(), lr=3e-5, fused=True)

# Fixed synthetic batch (micro_bs=1, matching batch_size=8 / grad_accum=8)
src = torch.randint(4, 32000, (1, canvas.length), device=device)
noisy = torch.randint(4, 32000, (1, canvas.length), device=device)
tgt = torch.randint(4, 32000, (1, canvas.length), device=device)

def run_steps(n_warmup: int = 6, n_measure: int = 24):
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
            powers.append(p); grs.append(g); mems.append(m); temps.append(tp)
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    tok_s = (n_measure * canvas.length) / dt
    avg_w = sum(powers) / len(powers)
    return tok_s, avg_w, tok_s / avg_w, sum(grs) / len(grs), sum(mems) / len(mems), max(temps)

def apply_gpu(pl: int, core_off: int, mem_off: int, core_cap: int):
    subprocess.run(["sudo", "-n", "nvidia-smi", "-pl", str(pl)], check=True, stdout=subprocess.DEVNULL)
    if core_cap > 0:
        subprocess.run(["sudo", "-n", "nvidia-smi", "-lgc", f"210,{core_cap}"], check=True, stdout=subprocess.DEVNULL)
    else:
        subprocess.run(["sudo", "-n", "nvidia-smi", "-rgc"], check=True, stdout=subprocess.DEVNULL)
    res = subprocess.run(
        ["sudo", "-n", "python3", "-c",
         f"import ctypes, sys; l=ctypes.CDLL('libnvidia-ml.so.1'); assert l.nvmlInit_v2()==0; "
         f"h=ctypes.c_void_p(); assert l.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h))==0; "
         f"rc1=l.nvmlDeviceSetGpcClkVfOffset(h, ctypes.c_int({core_off})) if hasattr(l,'nvmlDeviceSetGpcClkVfOffset') else -1; "
         f"rc2=l.nvmlDeviceSetMemClkVfOffset(h, ctypes.c_int({mem_off})) if hasattr(l,'nvmlDeviceSetMemClkVfOffset') else -1; "
         f"l.nvmlShutdown(); "
         f"sys.exit(0 if (rc1==0 and rc2==0) else 2)"],
        check=False, capture_output=True, text=True,
    )
    if res.returncode != 0 and (core_off != 0 or mem_off != 0):
        print(f"  [warn] NVML VF offset ({core_off:+d}/{mem_off:+d}) skipped (rc={res.returncode}: {(res.stderr or '').strip()[:80]})")
    time.sleep(0.5)

configs = [
    ("stock_200W",         200,   0,    0,    0),
    ("oc_200W_c190_m1750", 200, 190, 1750,    0),
    ("oc_185W_c190_m1750", 185, 190, 1750,    0),
    ("oc_170W_c190_m1750", 170, 190, 1750,    0),
    ("oc_155W_c190_m1750", 155, 190, 1750,    0),
    ("oc_170W_c190_m1000", 170, 190, 1000,    0),
    ("oc_170W_cap1800",    170, 190, 1750, 1800),
    ("oc_160W_cap1710",    160, 190, 1750, 1710),
]

print(f"{'config':22s} | {'tok/s':>8s} | {'W':>6s} | {'tok/J':>7s} | {'grMHz':>6s} | {'memMHz':>6s} | {'temp':>4s}")
print("-" * 74)
for name, pl, coff, moff, ccap in configs:
    apply_gpu(pl, coff, moff, ccap)
    tok_s, w, eff, gr, mem, temp = run_steps()
    print(f"{name:22s} | {tok_s:8.1f} | {w:6.1f} | {eff:7.2f} | {gr:6.0f} | {mem:6.0f} | {temp:4.0f}C")
PY
EOF_SWEEP
