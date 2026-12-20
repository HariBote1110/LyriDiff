#!/usr/bin/env bash
# Sync tok_v4 + bundles_v4 + v4_s1 checkpoint to astraea-gpu (RTX 3070 Ti) and launch
# the proper 2-stage v4 curriculum inside tmux:
#   Stage 2 (8-line, 30k steps, mix_general=0.25, pad_loss_weight=0.25) -> ~6-7h
#   Stage 3 (64-line, 25k steps, mix_general=0.20, pad_loss_weight=0.25) -> ~7h
#
# Usage (from Mac mini terminal):
#   ./scripts/launch_v4_full_3070ti.sh

set -euo pipefail

REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
SSD_DIR="${SSD_DIR:-/Volumes/ExtendSSD-W/LyriDiff}"
REMOTE="${REMOTE:-vm100ud@192.168.0.30}"
REMOTE_DIR="${REMOTE_DIR:-LyriDiff}"
SESSION="${SESSION:-lyridiff_v4_full}"
S2_STEPS="${S2_STEPS:-30000}"
S3_STEPS="${S3_STEPS:-25000}"
PAD_WEIGHT="${PAD_WEIGHT:-0.25}"

echo "==> [1/3] Syncing code to ${REMOTE}:~/${REMOTE_DIR}"
ssh -o BatchMode=yes "${REMOTE}" "mkdir -p ~/${REMOTE_DIR}/data/tok_v4 ~/${REMOTE_DIR}/data/bundles_v4 ~/${REMOTE_DIR}/ckpt/v4_s1"
rsync -az --delete \
  --exclude='.git' \
  --exclude='.venv' \
  --exclude='__pycache__' \
  --exclude='.pytest_cache' \
  --exclude='*.egg-info' \
  --exclude='data' \
  --exclude='ckpt' \
  "${REPO_DIR}/" "${REMOTE}:~/${REMOTE_DIR}/"

echo "==> [2/3] Syncing v4_s1/latest.pt + tok_v4 + bundles_v4 from ${SSD_DIR}"
for req in "${SSD_DIR}/ckpt/v4_s1/latest.pt" "${SSD_DIR}/data/tok_v4" "${SSD_DIR}/data/bundles_v4"; do
  if [ ! -e "${req}" ]; then
    echo "ERROR: missing required path: ${req}" >&2
    exit 1
  fi
done
rsync -ah --progress "${SSD_DIR}/ckpt/v4_s1/latest.pt" "${REMOTE}:~/${REMOTE_DIR}/ckpt/v4_s1/latest.pt"
rsync -ah --progress "${SSD_DIR}/data/tok_v4/" "${REMOTE}:~/${REMOTE_DIR}/data/tok_v4/"
rsync -ah --progress "${SSD_DIR}/data/bundles_v4/" "${REMOTE}:~/${REMOTE_DIR}/data/bundles_v4/"

echo "==> [3/3] Verifying tests and launching tmux session '${SESSION}' on ${REMOTE}"
ssh -o BatchMode=yes "${REMOTE}" bash -s -- "${REMOTE_DIR}" "${SESSION}" "${S2_STEPS}" "${S3_STEPS}" "${PAD_WEIGHT}" <<'EOF_REMOTE'
set -euo pipefail
cd "$HOME/$1"
SESSION="$2"
S2_STEPS="$3"
S3_STEPS="$4"
PAD_WEIGHT="$5"

.venv/bin/pytest tests/test_train.py tests/test_diffusion.py -q

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "ERROR: tmux session '${SESSION}' already exists." >&2
  exit 1
fi

# Auto-detect D4 lyrics train, lyrics val, and general train bundles under data/bundles_v4
find_bundle() {
  for cand in "$@"; do
    if [ -f "${cand}/meta.json" ]; then
      echo "${cand}"
      return 0
    fi
  done
  return 1
}

D4_TRAIN="$(find_bundle \
  data/bundles_v4/lyrics_d4_train \
  data/bundles_v4/lyrics_train_d4 \
  data/bundles_v4/d4_train \
  data/bundles_v4/*d4* \
  data/bundles_v4/lyrics_train)" || {
  echo "ERROR: could not locate D4 train bundle under data/bundles_v4" >&2
  ls -la data/bundles_v4 >&2
  exit 1
}

LYRICS_VAL="$(find_bundle \
  data/bundles_v4/lyrics_val \
  data/bundles_v4/*lyrics*val* \
  data/bundles_v4/*val*)" || {
  echo "ERROR: could not locate lyrics val bundle under data/bundles_v4" >&2
  ls -la data/bundles_v4 >&2
  exit 1
}

GENERAL_TRAIN="$(find_bundle \
  data/bundles_v4/general_train \
  data/bundles_v4/*general*train*)" || {
  echo "ERROR: could not locate general train bundle under data/bundles_v4" >&2
  ls -la data/bundles_v4 >&2
  exit 1
}

echo "Detected bundles:"
echo "  D4_TRAIN      = ${D4_TRAIN}"
echo "  LYRICS_VAL    = ${LYRICS_VAL}"
echo "  GENERAL_TRAIN = ${GENERAL_TRAIN}"

mkdir -p ckpt/v4_s2_8line ckpt/v4_s3_64line

cat > ckpt/v4_s2_8line/run_full.sh <<EOF_RUN
#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/$1"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== [Power Limit] Setting persistence mode + 220W cap ==="
sudo -n nvidia-smi -pm 1 || true
sudo -n nvidia-smi -pl 220

echo "=== [Stage 2] 8-line foundation (${S2_STEPS} steps, mix_general=0.25, pad_loss_weight=${PAD_WEIGHT}) ==="
.venv/bin/python -m lyridiff.cli.train \
  --ckpt-dir ckpt/v4_s2_8line \
  --train-bundle "${D4_TRAIN}" \
  --train-mode songs \
  --general-bundle "${GENERAL_TRAIN}" \
  --mix-general 0.25 \
  --val-bundle "${LYRICS_VAL}" \
  --val-mode songs \
  --init-from ckpt/v4_s1/latest.pt \
  --preset s195 \
  --k-lines 8 \
  --p-no-context 0.5 \
  --pad-loss-weight "${PAD_WEIGHT}" \
  --batch-size 64 \
  --grad-accum 8 \
  --ema-cpu \
  --ema-every 16 \
  --compile \
  --lr 2e-4 \
  --warmup-steps 1000 \
  --total-steps "${S2_STEPS}" \
  --log-every 100 \
  --val-every 3000 \
  --val-batches 25 \
  --ckpt-every 3000 \
  --keep-ckpts 3 \
  --num-workers 2 2>&1 | tee -a ckpt/v4_s2_8line/stdout.log

sudo -n nvidia-smi -pl 220 || true
echo "=== [Stage 3] 64-line full-song (${S3_STEPS} steps, mix_general=0.20, pad_loss_weight=${PAD_WEIGHT}) ==="
.venv/bin/python -m lyridiff.cli.train \
  --ckpt-dir ckpt/v4_s3_64line \
  --train-bundle "${D4_TRAIN}" \
  --train-mode songs \
  --general-bundle "${GENERAL_TRAIN}" \
  --mix-general 0.20 \
  --val-bundle "${LYRICS_VAL}" \
  --val-mode songs \
  --init-from ckpt/v4_s2_8line/latest.pt \
  --preset s195 \
  --k-lines 64 \
  --window-stride 16 \
  --p-no-context 0.8 \
  --pad-loss-weight "${PAD_WEIGHT}" \
  --batch-size 8 \
  --grad-accum 8 \
  --ema-cpu \
  --ema-every 16 \
  --compile \
  --lr 1e-4 \
  --warmup-steps 1000 \
  --total-steps "${S3_STEPS}" \
  --log-every 100 \
  --val-every 2500 \
  --val-batches 25 \
  --ckpt-every 2500 \
  --keep-ckpts 3 \
  --num-workers 2 2>&1 | tee -a ckpt/v4_s3_64line/stdout.log

echo "=== V4_FULL_ALL_DONE ==="
EOF_RUN
chmod +x ckpt/v4_s2_8line/run_full.sh

tmux new-session -d -s "${SESSION}" ckpt/v4_s2_8line/run_full.sh
sleep 6
tmux ls
nvidia-smi --query-gpu=name,memory.used,utilization.gpu,temperature.gpu,power.draw --format=csv
EOF_REMOTE
