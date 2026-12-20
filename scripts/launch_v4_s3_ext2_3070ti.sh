#!/usr/bin/env bash
# Extend v4 Stage 3 (ext2) on astraea-gpu (RTX 3070 Ti) from ckpt/v4_s3_ext1/latest.pt
# at a 200W power cap for UPS safety, tightening pad_loss_weight=0.5 and mix_general=0.15.
#
# Usage:
#   ./scripts/launch_v4_s3_ext2_3070ti.sh

set -euo pipefail

REMOTE="${REMOTE:-vm100ud@192.168.0.30}"
REMOTE_DIR="${REMOTE_DIR:-LyriDiff}"
SESSION="${SESSION:-lyridiff_v4_ext2}"
STEPS="${STEPS:-50000}"
LR="${LR:-5e-5}"
WARMUP="${WARMUP:-500}"
POWER_LIMIT="${POWER_LIMIT:-200}"
SEED="${SEED:-2}"
PAD_WEIGHT="${PAD_WEIGHT:-0.5}"
MIX_GENERAL="${MIX_GENERAL:-0.15}"
KEEP_CKPTS="${KEEP_CKPTS:-2}"

ssh -o BatchMode=yes "${REMOTE}" bash -s -- \
  "${REMOTE_DIR}" "${SESSION}" "${STEPS}" "${LR}" "${WARMUP}" "${POWER_LIMIT}" "${SEED}" "${PAD_WEIGHT}" "${MIX_GENERAL}" "${KEEP_CKPTS}" <<'EOF_REMOTE'
set -euo pipefail
cd "$HOME/$1"
SESSION="$2"
STEPS="$3"
LR="$4"
WARMUP="$5"
POWER_LIMIT="$6"
SEED="$7"
PAD_WEIGHT="$8"
MIX_GENERAL="$9"
KEEP_CKPTS="${10}"

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "ERROR: tmux session '${SESSION}' already exists." >&2
  exit 1
fi

if [ ! -f ckpt/v4_s3_ext1/latest.pt ]; then
  echo "ERROR: ckpt/v4_s3_ext1/latest.pt not found." >&2
  exit 1
fi

mkdir -p ckpt/v4_s3_ext2

cat > ckpt/v4_s3_ext2/run_ext2.sh <<EOF_RUN
#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/$1"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "=== [Power Limit] Setting persistence mode + ${POWER_LIMIT}W cap ==="
sudo -n nvidia-smi -pm 1 || true
sudo -n nvidia-smi -pl ${POWER_LIMIT}
nvidia-smi --query-gpu=power.limit,power.draw,temperature.gpu --format=csv

echo "=== [Stage 3 Ext2] 64-line extension (${STEPS} steps, lr=${LR}, warmup=${WARMUP}, pad_w=${PAD_WEIGHT}, mix_gen=${MIX_GENERAL}, seed=${SEED}, pl=${POWER_LIMIT}W) ==="
.venv/bin/python -m lyridiff.cli.train \
  --ckpt-dir ckpt/v4_s3_ext2 \
  --train-bundle data/bundles_v4/lyrics_train_d4 \
  --train-mode songs \
  --general-bundle data/bundles_v4/general_train \
  --mix-general "${MIX_GENERAL}" \
  --val-bundle data/bundles_v4/lyrics_val \
  --val-mode songs \
  --init-from ckpt/v4_s3_ext1/latest.pt \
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
  --lr "${LR}" \
  --warmup-steps "${WARMUP}" \
  --total-steps "${STEPS}" \
  --seed "${SEED}" \
  --log-every 100 \
  --val-every 5000 \
  --val-batches 25 \
  --ckpt-every 5000 \
  --keep-ckpts "${KEEP_CKPTS}" \
  --num-workers 2 2>&1 | tee -a ckpt/v4_s3_ext2/stdout.log

echo "=== V4_S3_EXT2_DONE ==="
EOF_RUN
chmod +x ckpt/v4_s3_ext2/run_ext2.sh

tmux new-session -d -s "${SESSION}" ckpt/v4_s3_ext2/run_ext2.sh
sleep 8
tmux ls
nvidia-smi --query-gpu=name,power.draw,power.limit,temperature.gpu,utilization.gpu,memory.used --format=csv
EOF_REMOTE
