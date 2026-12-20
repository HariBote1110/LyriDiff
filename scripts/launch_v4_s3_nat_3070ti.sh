#!/usr/bin/env bash
# Targeted naturalness fine-tuning (v4_s3_nat) on astraea-gpu (RTX 3070 Ti)
# starting from ckpt/merged/v4_slerp_ext2_70_ext1_30.pt.
#
# Directly trains the two decoding mechanisms that ext1/ext2 left disabled:
#   1. Per-line noise levels (--line-t-prob 0.35) -> native bidirectional line polishing & remasking
#   2. Fixed-16 context + 5% context corruption -> exposure-bias robustness at --ctx 16
#
# Also applies RTX 3070 Ti power/clock sweet-spot settings (reset cleanly on exit).
#
# Usage:
#   ./scripts/launch_v4_s3_nat_3070ti.sh
#   POWER_LIMIT=170 CORE_OFFSET=190 MEM_OFFSET=1750 CORE_LOCK_MAX=1800 ./scripts/launch_v4_s3_nat_3070ti.sh

set -euo pipefail

REMOTE="${REMOTE:-vm100ud@192.168.0.30}"
REMOTE_DIR="${REMOTE_DIR:-LyriDiff}"
SESSION="${SESSION:-lyridiff_v4_nat}"
INIT_CKPT="${INIT_CKPT:-ckpt/merged/v4_slerp_ext2_70_ext1_30.pt}"
STEPS="${STEPS:-20000}"
LR="${LR:-3e-5}"
WARMUP="${WARMUP:-500}"
SEED="${SEED:-3}"
PAD_WEIGHT="${PAD_WEIGHT:-0.5}"
MIX_GENERAL="${MIX_GENERAL:-0.10}"
LINE_T_PROB="${LINE_T_PROB:-0.35}"
LINE_T_CLEAN="${LINE_T_CLEAN:-0.25}"
LINE_T_FULL="${LINE_T_FULL:-0.15}"
CTX_FIXED_PROB="${CTX_FIXED_PROB:-0.30}"
CTX_CORRUPT="${CTX_CORRUPT:-0.05}"
KEEP_CKPTS="${KEEP_CKPTS:-4}"

# RTX 3070 Ti efficiency sweet-spot knobs (measured peak: 89.83 tok/J @ 141.4W, 62C)
POWER_LIMIT="${POWER_LIMIT:-160}"
CORE_OFFSET="${CORE_OFFSET:-190}"
MEM_OFFSET="${MEM_OFFSET:-1750}"
CORE_LOCK_MAX="${CORE_LOCK_MAX:-1710}"

ssh -o BatchMode=yes "${REMOTE}" bash -s -- \
  "${REMOTE_DIR}" "${SESSION}" "${INIT_CKPT}" "${STEPS}" "${LR}" "${WARMUP}" \
  "${SEED}" "${PAD_WEIGHT}" "${MIX_GENERAL}" "${LINE_T_PROB}" "${LINE_T_CLEAN}" \
  "${LINE_T_FULL}" "${CTX_FIXED_PROB}" "${CTX_CORRUPT}" "${KEEP_CKPTS}" \
  "${POWER_LIMIT}" "${CORE_OFFSET}" "${MEM_OFFSET}" "${CORE_LOCK_MAX}" <<'EOF_REMOTE'
set -euo pipefail
cd "$HOME/$1"
SESSION="$2"
INIT_CKPT="$3"
STEPS="$4"
LR="$5"
WARMUP="$6"
SEED="$7"
PAD_WEIGHT="$8"
MIX_GENERAL="$9"
LINE_T_PROB="${10}"
LINE_T_CLEAN="${11}"
LINE_T_FULL="${12}"
CTX_FIXED_PROB="${13}"
CTX_CORRUPT="${14}"
KEEP_CKPTS="${15}"
POWER_LIMIT="${16}"
CORE_OFFSET="${17}"
MEM_OFFSET="${18}"
CORE_LOCK_MAX="${19}"

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "ERROR: tmux session '${SESSION}' already exists." >&2
  exit 1
fi

if [ ! -f "${INIT_CKPT}" ]; then
  echo "ERROR: ${INIT_CKPT} not found." >&2
  exit 1
fi

mkdir -p ckpt/v4_s3_nat

cat > ckpt/v4_s3_nat/run_nat.sh <<EOF_RUN
#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/$1"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

reset_gpu() {
  echo "=== [GPU Cleanup] Resetting clocks and restoring 200W limit ==="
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
}
trap reset_gpu EXIT

echo "=== [GPU Sweet Spot] PL=${POWER_LIMIT}W, core=+${CORE_OFFSET}MHz, mem=+${MEM_OFFSET}MHz, cap=${CORE_LOCK_MAX}MHz ==="
sudo -n nvidia-smi -pm 1 || true
sudo -n nvidia-smi -pl ${POWER_LIMIT}
if [ "${CORE_LOCK_MAX}" -gt 0 ]; then
  sudo -n nvidia-smi -lgc "210,${CORE_LOCK_MAX}" || true
fi
sudo -n python3 - <<'PY' || true
import ctypes
lib = ctypes.CDLL("libnvidia-ml.so.1")
if lib.nvmlInit_v2() == 0:
    h = ctypes.c_void_p()
    if lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h)) == 0:
        if hasattr(lib, "nvmlDeviceSetGpcClkVfOffset"):
            lib.nvmlDeviceSetGpcClkVfOffset(h, ctypes.c_int(${CORE_OFFSET}))
        if hasattr(lib, "nvmlDeviceSetMemClkVfOffset"):
            lib.nvmlDeviceSetMemClkVfOffset(h, ctypes.c_int(${MEM_OFFSET}))
    lib.nvmlShutdown()
PY
nvidia-smi --query-gpu=power.limit,power.draw,clocks.gr,clocks.mem,temperature.gpu --format=csv

echo "=== [v4_s3_nat] Targeted naturalness FT (${STEPS} steps, lr=${LR}, line_t=${LINE_T_PROB}, ctx_fix=${CTX_FIXED_PROB}, ctx_corrupt=${CTX_CORRUPT}) ==="
.venv/bin/python -m lyridiff.cli.train \
  --ckpt-dir ckpt/v4_s3_nat \
  --train-bundle data/bundles_v4/lyrics_train_d4 \
  --train-mode songs \
  --general-bundle data/bundles_v4/general_train \
  --mix-general "${MIX_GENERAL}" \
  --val-bundle data/bundles_v4/lyrics_val \
  --val-mode songs \
  --init-from "${INIT_CKPT}" \
  --preset s195 \
  --k-lines 64 \
  --window-stride 16 \
  --p-no-context 0.5 \
  --ctx-fixed-prob "${CTX_FIXED_PROB}" \
  --ctx-fixed-lines 16 \
  --ctx-corrupt-rate "${CTX_CORRUPT}" \
  --line-t-prob "${LINE_T_PROB}" \
  --line-t-clean-prob "${LINE_T_CLEAN}" \
  --line-t-full-prob "${LINE_T_FULL}" \
  --pad-loss-weight "${PAD_WEIGHT}" \
  --batch-size 8 \
  --grad-accum 8 \
  --ema-cpu \
  --ema-every 16 \
  --compile \
  --lr "${LR}" \
  --warmup-steps "${WARMUP}" \
  --total-steps "${STEPS}" \
  --seed "${SEED}" \
  --log-every 100 \
  --val-every 5000 \
  --val-batches 25 \
  --ckpt-every 5000 \
  --keep-ckpts "${KEEP_CKPTS}" \
  --num-workers 2 2>&1 | tee -a ckpt/v4_s3_nat/stdout.log

echo "=== V4_S3_NAT_DONE ==="
EOF_RUN
chmod +x ckpt/v4_s3_nat/run_nat.sh

tmux new-session -d -s "${SESSION}" ckpt/v4_s3_nat/run_nat.sh
sleep 8
tmux ls
nvidia-smi --query-gpu=name,power.draw,power.limit,clocks.gr,clocks.mem,temperature.gpu,utilization.gpu,memory.used --format=csv
EOF_REMOTE
