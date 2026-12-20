#!/usr/bin/env bash
# Launch LyriDiff v5 (Dual-ModernBERT: ModernBERT-base EN + ModernBERT-ja-130m JA)
# on astraea-gpu (RTX 3070 Ti 8GB).
#
# Usage:
#   # Stage 1: Cross-Attention & bridge alignment (backbones frozen, 20.4M trainable)
#   STAGE=1 STEPS=10000 ./scripts/launch_v5_3070ti.sh
#
#   # Stage 2: Full joint fine-tuning (266.2M trainable, differential LR)
#   STAGE=2 INIT_FROM=ckpt/v5_s1/best.pt STEPS=20000 ./scripts/launch_v5_3070ti.sh

set -euo pipefail

REMOTE="${REMOTE:-vm100ud@192.168.0.30}"
REMOTE_DIR="${REMOTE_DIR:-LyriDiff}"
STAGE="${STAGE:-1}"
SESSION="${SESSION:-lyridiff_v5_s${STAGE}}"
OUT_DIR="${OUT_DIR:-ckpt/v5_s${STAGE}}"
INIT_FROM="${INIT_FROM:-}"
INIT_USE_EMA="${INIT_USE_EMA:-1}"
USE_LINE_BIAS="${USE_LINE_BIAS:-0}"

# Stage-specific sensible defaults for RTX 3070 Ti 8GB
if [ "${STAGE}" = "1" ]; then
  K_LINES="${K_LINES:-16}"
  L_SRC="${L_SRC:-384}"
  STRIDE="${STRIDE:-8}"
  BATCH_SIZE="${BATCH_SIZE:-4}"
  GRAD_ACCUM="${GRAD_ACCUM:-8}"
  STEPS="${STEPS:-10000}"
  WARMUP="${WARMUP:-500}"
  CROSS_LR="${CROSS_LR:-3e-4}"
  BACKBONE_LR="${BACKBONE_LR:-0}"
else
  K_LINES="${K_LINES:-32}"
  L_SRC="${L_SRC:-512}"
  STRIDE="${STRIDE:-16}"
  BATCH_SIZE="${BATCH_SIZE:-2}"
  GRAD_ACCUM="${GRAD_ACCUM:-16}"
  STEPS="${STEPS:-20000}"
  WARMUP="${WARMUP:-500}"
  CROSS_LR="${CROSS_LR:-1e-4}"
  BACKBONE_LR="${BACKBONE_LR:-2e-5}"
fi

PAD_WEIGHT="${PAD_WEIGHT:-0.25}"
KEEP_CKPTS="${KEEP_CKPTS:-3}"
EMA_EVERY="${EMA_EVERY:-16}"
SEED="${SEED:-42}"
AMP="${AMP:-bf16}"

# RTX 3070 Ti efficiency sweet-spot knobs (<= 200W UPS cap)
POWER_LIMIT="${POWER_LIMIT:-160}"
CORE_OFFSET="${CORE_OFFSET:-190}"
MEM_OFFSET="${MEM_OFFSET:-1750}"
CORE_LOCK_MAX="${CORE_LOCK_MAX:-1710}"

echo "=== Syncing lyridiff/v5 and data/v5 to ${REMOTE}:${REMOTE_DIR} ==="
rsync -az --progress lyridiff/v5/ "${REMOTE}:${REMOTE_DIR}/lyridiff/v5/"
rsync -az --progress data/v5/ "${REMOTE}:${REMOTE_DIR}/data/v5/"

INIT_ARG="${INIT_FROM:-NONE}"

ssh -o BatchMode=yes "${REMOTE}" bash -s -- \
  "${REMOTE_DIR}" "${SESSION}" "${STAGE}" "${OUT_DIR}" "${INIT_ARG}" "${INIT_USE_EMA}" \
  "${K_LINES}" "${L_SRC}" "${STRIDE}" "${BATCH_SIZE}" "${GRAD_ACCUM}" \
  "${STEPS}" "${WARMUP}" "${CROSS_LR}" "${BACKBONE_LR}" "${PAD_WEIGHT}" \
  "${KEEP_CKPTS}" "${EMA_EVERY}" "${SEED}" "${AMP}" \
  "${POWER_LIMIT}" "${CORE_OFFSET}" "${MEM_OFFSET}" "${CORE_LOCK_MAX}" "${USE_LINE_BIAS}" <<'EOF_REMOTE'
set -euo pipefail
cd "$HOME/$1"
SESSION="$2"
STAGE="$3"
OUT_DIR="$4"
INIT_FROM="$5"
INIT_USE_EMA="$6"
K_LINES="$7"
L_SRC="$8"
STRIDE="$9"
BATCH_SIZE="${10}"
GRAD_ACCUM="${11}"
STEPS="${12}"
WARMUP="${13}"
CROSS_LR="${14}"
BACKBONE_LR="${15}"
PAD_WEIGHT="${16}"
KEEP_CKPTS="${17}"
EMA_EVERY="${18}"
SEED="${19}"
AMP="${20}"
POWER_LIMIT="${21}"
CORE_OFFSET="${22}"
MEM_OFFSET="${23}"
CORE_LOCK_MAX="${24}"
USE_LINE_BIAS="${25:-0}"

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "ERROR: tmux session '${SESSION}' already exists." >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"

INIT_FLAG=""
if [ "${INIT_FROM}" != "NONE" ]; then
  if [ ! -f "${INIT_FROM}" ]; then
    echo "ERROR: INIT_FROM=${INIT_FROM} not found." >&2
    exit 1
  fi
  INIT_FLAG="--init-from ${INIT_FROM}"
  if [ "${INIT_USE_EMA}" = "1" ]; then
    INIT_FLAG="${INIT_FLAG} --init-use-ema"
  fi
fi
if [ "${USE_LINE_BIAS}" = "1" ]; then
  INIT_FLAG="${INIT_FLAG} --use-line-bias"
fi

cat > "${OUT_DIR}/run_v5.sh" <<EOF_RUN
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

echo "=== [LyriDiff v5 Stage ${STAGE}] steps=${STEPS} K=${K_LINES} L_src=${L_SRC} bs=${BATCH_SIZE}x${GRAD_ACCUM} ==="
.venv/bin/python -u -m lyridiff.v5.train \
  --vocab-map data/v5/ja_tok_32k/vocab_map.json \
  --train-bundle data/v5/bundles/lyrics_train_d4 \
  --val-bundle data/v5/bundles/lyrics_val \
  --out-dir "${OUT_DIR}" \
  ${INIT_FLAG} \
  --stage "${STAGE}" \
  --k-lines "${K_LINES}" \
  --slot-len 32 \
  --l-src "${L_SRC}" \
  --stride "${STRIDE}" \
  --batch-size "${BATCH_SIZE}" \
  --grad-accum "${GRAD_ACCUM}" \
  --steps "${STEPS}" \
  --warmup-steps "${WARMUP}" \
  --cross-lr "${CROSS_LR}" \
  --backbone-lr "${BACKBONE_LR}" \
  --pad-weight "${PAD_WEIGHT}" \
  --grad-ckpt \
  --ema-cpu \
  --ema-every "${EMA_EVERY}" \
  --keep-ckpts "${KEEP_CKPTS}" \
  --amp "${AMP}" \
  --eval-every 500 \
  --save-every 2000 \
  --log-every 50 \
  --seed "${SEED}" 2>&1 | tee -a "${OUT_DIR}/stdout.log"

echo "=== V5_STAGE_${STAGE}_DONE ==="
EOF_RUN
chmod +x "${OUT_DIR}/run_v5.sh"

tmux new-session -d -s "${SESSION}" "${OUT_DIR}/run_v5.sh"
sleep 5
tmux ls
EOF_REMOTE
