#!/usr/bin/env bash
# Launch LyriDiff v5.2 targeted fine-tuning from locked v5.1 best checkpoint
# on astraea-gpu (RTX 3070 Ti 8GB, <= 200W UPS cap).
#
# Key v5.2 upgrades:
#   - Online EN case augmentation (--en-case-aug-prob 0.30)
#   - Targeted contrastive hardfix bundle (--aux-bundle data/v5/bundles/v5_2_hardfix --aux-prob 0.08)
#   - Adjacent-repeat unlikelihood loss (--unlikelihood-weight 0.20)
#   - Context & per-line noise schedule (p_no_context=0.5, ctx_fixed=16, ctx_corrupt=0.05, line_t=0.30)

set -euo pipefail

REMOTE="${REMOTE:-vm100ud@192.168.0.30}"
REMOTE_DIR="${REMOTE_DIR:-LyriDiff}"
SESSION="${SESSION:-lyridiff_v5_2_ft}"
OUT_DIR="${OUT_DIR:-ckpt/v5_2_ft}"
INIT_FROM="${INIT_FROM:-ckpt/v5_1_best_locked.pt}"

K_LINES="${K_LINES:-32}"
L_SRC="${L_SRC:-512}"
STRIDE="${STRIDE:-16}"
BATCH_SIZE="${BATCH_SIZE:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-16}"
STEPS="${STEPS:-1000}"
WARMUP="${WARMUP:-100}"
CROSS_LR="${CROSS_LR:-5e-5}"
BACKBONE_LR="${BACKBONE_LR:-1e-5}"
PAD_WEIGHT="${PAD_WEIGHT:-0.25}"
KEEP_CKPTS="${KEEP_CKPTS:-2}"
EMA_EVERY="${EMA_EVERY:-8}"
SEED="${SEED:-52}"
AMP="${AMP:-bf16}"

EN_CASE_AUG_PROB="${EN_CASE_AUG_PROB:-0.30}"
AUX_BUNDLE="${AUX_BUNDLE:-data/v5/bundles/v5_2_hardfix}"
AUX_PROB="${AUX_PROB:-0.08}"
UL_WEIGHT="${UL_WEIGHT:-0.20}"

# RTX 3070 Ti efficiency sweet-spot knobs (<= 200W UPS cap)
POWER_LIMIT="${POWER_LIMIT:-160}"
CORE_OFFSET="${CORE_OFFSET:-190}"
MEM_OFFSET="${MEM_OFFSET:-1750}"
CORE_LOCK_MAX="${CORE_LOCK_MAX:-1710}"

echo "=== Syncing lyridiff/v5 and v5_2_hardfix bundle to ${REMOTE}:${REMOTE_DIR} ==="
rsync -az lyridiff/v5/ "${REMOTE}:${REMOTE_DIR}/lyridiff/v5/"
rsync -az data/v5/bundles/v5_2_hardfix/ "${REMOTE}:${REMOTE_DIR}/data/v5/bundles/v5_2_hardfix/"

ssh -o BatchMode=yes "${REMOTE}" bash -s -- \
  "${REMOTE_DIR}" "${SESSION}" "${OUT_DIR}" "${INIT_FROM}" \
  "${K_LINES}" "${L_SRC}" "${STRIDE}" "${BATCH_SIZE}" "${GRAD_ACCUM}" \
  "${STEPS}" "${WARMUP}" "${CROSS_LR}" "${BACKBONE_LR}" "${PAD_WEIGHT}" \
  "${KEEP_CKPTS}" "${EMA_EVERY}" "${SEED}" "${AMP}" \
  "${EN_CASE_AUG_PROB}" "${AUX_BUNDLE}" "${AUX_PROB}" "${UL_WEIGHT}" \
  "${POWER_LIMIT}" "${CORE_OFFSET}" "${MEM_OFFSET}" "${CORE_LOCK_MAX}" <<'EOF_REMOTE'
set -euo pipefail
cd "$HOME/$1"
SESSION="$2"
OUT_DIR="$3"
INIT_FROM="$4"
K_LINES="$5"
L_SRC="$6"
STRIDE="$7"
BATCH_SIZE="$8"
GRAD_ACCUM="$9"
STEPS="${10}"
WARMUP="${11}"
CROSS_LR="${12}"
BACKBONE_LR="${13}"
PAD_WEIGHT="${14}"
KEEP_CKPTS="${15}"
EMA_EVERY="${16}"
SEED="${17}"
AMP="${18}"
EN_CASE_AUG_PROB="${19}"
AUX_BUNDLE="${20}"
AUX_PROB="${21}"
UL_WEIGHT="${22}"
POWER_LIMIT="${23}"
CORE_OFFSET="${24}"
MEM_OFFSET="${25}"
CORE_LOCK_MAX="${26}"

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "ERROR: tmux session '${SESSION}' already exists." >&2
  exit 1
fi

if [ ! -f "${INIT_FROM}" ]; then
  echo "ERROR: INIT_FROM=${INIT_FROM} not found." >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"

cat > "${OUT_DIR}/run_v5_2.sh" <<EOF_RUN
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

echo "=== [LyriDiff v5.2 FT] steps=${STEPS} K=${K_LINES} L_src=${L_SRC} bs=${BATCH_SIZE}x${GRAD_ACCUM} case_aug=${EN_CASE_AUG_PROB} aux_prob=${AUX_PROB} ul_w=${UL_WEIGHT} ==="
.venv/bin/python -u -m lyridiff.v5.train \
  --vocab-map data/v5/ja_tok_32k/vocab_map.json \
  --train-bundle data/v5/bundles/lyrics_train_d4 \
  --val-bundle data/v5/bundles/lyrics_val \
  --out-dir "${OUT_DIR}" \
  --init-from "${INIT_FROM}" \
  --init-use-ema \
  --stage 2 \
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
  --p-no-context 0.5 \
  --ctx-fixed-prob 0.5 \
  --ctx-fixed-lines 16 \
  --ctx-corrupt-rate 0.05 \
  --line-t-prob 0.30 \
  --en-tok data/v5/en_tok/tokenizer.json \
  --en-case-aug-prob "${EN_CASE_AUG_PROB}" \
  --aux-bundle "${AUX_BUNDLE}" \
  --aux-prob "${AUX_PROB}" \
  --unlikelihood-weight "${UL_WEIGHT}" \
  --grad-ckpt \
  --ema-cpu \
  --ema-every "${EMA_EVERY}" \
  --keep-ckpts "${KEEP_CKPTS}" \
  --amp "${AMP}" \
  --eval-every 250 \
  --save-every 500 \
  --log-every 50 \
  --seed "${SEED}" 2>&1 | tee -a "${OUT_DIR}/stdout.log"

echo "=== V5_2_FT_DONE ==="
EOF_RUN
chmod +x "${OUT_DIR}/run_v5_2.sh"

tmux new-session -d -s "${SESSION}" "${OUT_DIR}/run_v5_2.sh"
sleep 5
tmux ls
EOF_REMOTE
