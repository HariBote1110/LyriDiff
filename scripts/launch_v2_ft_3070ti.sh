#!/usr/bin/env bash
# Launch v2 continued fine-tuning on astraea-gpu (RTX 3070 Ti) inside tmux.
# Clean v2 recipe + slightly higher general translation mix (0.15) + cosine cooldown (lr=3e-5, 10k steps).
# Expected wall time: ~2.8 hours at ~16.5k tok/s (0 CU).

set -euo pipefail

REMOTE="${REMOTE:-vm100ud@192.168.0.30}"
REMOTE_DIR="${REMOTE_DIR:-LyriDiff}"
SESSION="${SESSION:-lyridiff_v2_ft}"
CKPT_DIR="${CKPT_DIR:-ckpt/v2_ft_3070ti}"
TOTAL_STEPS="${TOTAL_STEPS:-10000}"

ssh -o BatchMode=yes "${REMOTE}" bash -s -- "${REMOTE_DIR}" "${SESSION}" "${CKPT_DIR}" "${TOTAL_STEPS}" <<'EOF_REMOTE'
set -euo pipefail
cd "$HOME/$1"
SESSION="$2"
CKPT_DIR="$3"
TOTAL_STEPS="$4"

# Clean up old smoke test artifacts
rm -rf ckpt/smoke_3070ti ckpt/smoke_fast /tmp/bench_3070ti.py /tmp/bench_3070ti.log /tmp/smoke_fast.log

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "ERROR: tmux session '${SESSION}' already exists." >&2
  exit 1
fi

mkdir -p "${CKPT_DIR}"

cat > "${CKPT_DIR}/run.sh" <<EOF_RUN
#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/$1"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m lyridiff.cli.train \
  --ckpt-dir "${CKPT_DIR}" \
  --train-bundle data/bundles_v1/lyrics_train \
  --train-mode songs \
  --general-bundle data/bundles_v1/general_train \
  --mix-general 0.15 \
  --val-bundle data/bundles_v1/lyrics_val \
  --val-mode songs \
  --init-from ckpt/v2/latest.pt \
  --preset s195 \
  --k-lines 64 \
  --window-stride 16 \
  --p-no-context 0.8 \
  --batch-size 8 \
  --grad-accum 8 \
  --ema-cpu \
  --ema-every 16 \
  --ema-decay 0.9995 \
  --compile \
  --lr 3e-5 \
  --warmup-steps 300 \
  --total-steps "${TOTAL_STEPS}" \
  --log-every 100 \
  --val-every 2000 \
  --val-batches 25 \
  --ckpt-every 2000 \
  --keep-ckpts 3 \
  --num-workers 2 2>&1 | tee -a "${CKPT_DIR}/stdout.log"
EOF_RUN
chmod +x "${CKPT_DIR}/run.sh"

tmux new-session -d -s "${SESSION}" "${CKPT_DIR}/run.sh"
sleep 5
tmux ls
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
EOF_REMOTE
