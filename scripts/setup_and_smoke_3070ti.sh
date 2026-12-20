#!/usr/bin/env bash
# Setup LyriDiff on astraea-gpu (RTX 3070 Ti, 8GB VRAM) and run a 20-step smoke test.
# Run from the Mac mini terminal:
#   ./scripts/setup_and_smoke_3070ti.sh
#
# Optional overrides:
#   REMOTE=vm100ud@192.168.0.30
#   SSD_DIR=/Volumes/ExtendSSD-W/LyriDiff
#   STEPS=20 BATCH_SIZE=8 GRAD_ACCUM=8 SKIP_DATA_SYNC=0

set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
REMOTE="${REMOTE:-vm100ud@192.168.0.30}"
REMOTE_DIR="${REMOTE_DIR:-LyriDiff}"
SSD_DIR="${SSD_DIR:-/Volumes/ExtendSSD-W/LyriDiff}"
STEPS="${STEPS:-25}"
BATCH_SIZE="${BATCH_SIZE:-8}"
GRAD_ACCUM="${GRAD_ACCUM:-8}"
GRAD_CHECKPOINT="${GRAD_CHECKPOINT:-0}"
USE_COMPILE="${USE_COMPILE:-1}"
EMA_EVERY="${EMA_EVERY:-16}"
SKIP_DATA_SYNC="${SKIP_DATA_SYNC:-0}"

echo "==> [1/4] Syncing LyriDiff code to ${REMOTE}:~/${REMOTE_DIR}"
ssh -o BatchMode=yes -o ConnectTimeout=10 "${REMOTE}" \
  "mkdir -p ~/${REMOTE_DIR}/data ~/${REMOTE_DIR}/ckpt/v2"

rsync -az --delete \
  --exclude='.git' \
  --exclude='.venv' \
  --exclude='__pycache__' \
  --exclude='.pytest_cache' \
  --exclude='*.egg-info' \
  --exclude='data' \
  --exclude='ckpt' \
  "${REPO_DIR}/" "${REMOTE}:~/${REMOTE_DIR}/"

if [ "${SKIP_DATA_SYNC}" != "1" ]; then
  echo "==> [2/4] Syncing v2 checkpoint + tok_v1 + bundles_v1 from ${SSD_DIR}"
  for req in "${SSD_DIR}/ckpt/v2/latest.pt" "${SSD_DIR}/data/tok_v1" "${SSD_DIR}/data/bundles_v1"; do
    if [ ! -e "${req}" ]; then
      echo "ERROR: missing required path: ${req}" >&2
      exit 1
    fi
  done

  rsync -ah --progress "${SSD_DIR}/ckpt/v2/latest.pt" "${REMOTE}:~/${REMOTE_DIR}/ckpt/v2/latest.pt"
  rsync -ah --progress "${SSD_DIR}/data/tok_v1/" "${REMOTE}:~/${REMOTE_DIR}/data/tok_v1/"
  rsync -ah --progress "${SSD_DIR}/data/bundles_v1/" "${REMOTE}:~/${REMOTE_DIR}/data/bundles_v1/"
else
  echo "==> [2/4] Skipping data sync (SKIP_DATA_SYNC=1)"
fi

echo "==> [3/4] Setting up Python 3.12 + CUDA PyTorch venv via uv on ${REMOTE}"
ssh -o BatchMode=yes "${REMOTE}" bash -s -- "${REMOTE_DIR}" <<'EOF_SETUP'
set -euo pipefail
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
cd "$HOME/$1"

if [ ! -x ".venv/bin/python" ]; then
  uv venv --python 3.12 .venv
fi

if ! .venv/bin/python -c "import torch; assert torch.cuda.is_available()" >/dev/null 2>&1; then
  # Driver 580.x (CUDA 13.0) works with PyTorch cu128 / cu126 wheels.
  uv pip install --python .venv/bin/python \
    --index-url https://download.pytorch.org/whl/cu128 \
    torch==2.10.0 || \
  uv pip install --python .venv/bin/python \
    --index-url https://download.pytorch.org/whl/cu126 \
    torch==2.10.0
fi

uv pip install --python .venv/bin/python \
  numpy==2.5.4 sentencepiece==0.2.3 "sacrebleu[ja]==2.6.0" pytest==9.2.0

.venv/bin/python -c '
import torch
print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda, "Device:", torch.cuda.get_device_name(0))
'
.venv/bin/pytest tests/test_train.py tests/test_model.py -q
EOF_SETUP

echo "==> [4/4] Running ${STEPS}-step RTX 3070 Ti smoke test (batch=${BATCH_SIZE}, grad_accum=${GRAD_ACCUM}, micro_bs=$((BATCH_SIZE / GRAD_ACCUM)), ckpt=${GRAD_CHECKPOINT}, compile=${USE_COMPILE}, ema_every=${EMA_EVERY})"
ssh -o BatchMode=yes "${REMOTE}" bash -s -- "${REMOTE_DIR}" "${STEPS}" "${BATCH_SIZE}" "${GRAD_ACCUM}" "${GRAD_CHECKPOINT}" "${USE_COMPILE}" "${EMA_EVERY}" <<'EOF_SMOKE'
set -euo pipefail
cd "$HOME/$1"
STEPS="$2"
BATCH_SIZE="$3"
GRAD_ACCUM="$4"
GRAD_CHECKPOINT="$5"
USE_COMPILE="$6"
EMA_EVERY="$7"

# Auto-detect train bundle under data/bundles_v1
TRAIN_BUNDLE=""
for cand in \
  data/bundles_v1/lyrics_train \
  data/bundles_v1/train \
  data/bundles_v1/*train* \
  data/bundles_v1; do
  if [ -f "${cand}/meta.json" ]; then
    TRAIN_BUNDLE="${cand}"
    break
  fi
done

if [ -z "${TRAIN_BUNDLE}" ]; then
  echo "ERROR: could not find a bundle with meta.json under data/bundles_v1" >&2
  ls -la data/bundles_v1 >&2
  exit 1
fi
echo "Using train bundle: ${TRAIN_BUNDLE}"

CKPT_DIR="ckpt/smoke_3070ti"
rm -rf "${CKPT_DIR}"
mkdir -p "${CKPT_DIR}"

VRAM_LOG="${CKPT_DIR}/vram_mib.log"
(
  while true; do
    nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits >> "${VRAM_LOG}" 2>/dev/null || true
    sleep 1
  done
) &
MON_PID=$!
trap 'kill "${MON_PID}" 2>/dev/null || true' EXIT

EXTRA_FLAGS=()
if [ "${GRAD_CHECKPOINT}" = "1" ]; then
  EXTRA_FLAGS+=(--grad-checkpoint)
fi
if [ "${USE_COMPILE}" = "1" ]; then
  EXTRA_FLAGS+=(--compile)
fi

PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  .venv/bin/python -m lyridiff.cli.train \
    --ckpt-dir "${CKPT_DIR}" \
    --train-bundle "${TRAIN_BUNDLE}" \
    --train-mode songs \
    --init-from ckpt/v2/latest.pt \
    --preset s195 \
    --k-lines 64 \
    --window-stride 16 \
    --p-no-context 0.8 \
    --batch-size "${BATCH_SIZE}" \
    --grad-accum "${GRAD_ACCUM}" \
    --ema-cpu \
    --ema-every "${EMA_EVERY}" \
    "${EXTRA_FLAGS[@]}" \
    --lr 1e-4 \
    --warmup-steps 100 \
    --total-steps "${STEPS}" \
    --log-every 5 \
    --val-every 999999 \
    --ckpt-every "${STEPS}" \
    --num-workers 2

kill "${MON_PID}" 2>/dev/null || true
wait "${MON_PID}" 2>/dev/null || true

echo "=== smoke test log.jsonl ==="
cat "${CKPT_DIR}/log.jsonl"
echo "=== Peak VRAM / GPU util (nvidia-smi 1s polling) ==="
awk -F',' '
  NF>=2 {
    v=$1+0; u=$2+0;
    if (v>maxv) maxv=v;
    if (u>maxu) maxu=u;
    n++;
  }
  END {
    printf "samples=%d  peak_vram=%d MiB  peak_gpu_util=%d%%\n", n, maxv, maxu;
  }
' "${VRAM_LOG}"
EOF_SMOKE

echo "==> Done."
