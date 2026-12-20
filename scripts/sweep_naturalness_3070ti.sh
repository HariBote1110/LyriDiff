#!/usr/bin/env bash
# Naturalness-focused zero-training decoding sweep on astraea-gpu (~6-8 min total).
#
# Tests 4 targeted upgrades over slerp70_r8 and lin70_r6:
#   1. slerp70_gibbs_th70     : text-only + non-adjacent Gibbs remask (8 rounds, ratio=0.15, th=0.70)
#   2. slerp70_gibbs_pol6     : + bidirectional line polishing (up to 6 worst lines/window, 16 steps)
#   3. slerp70_gibbs_pol6_nra : + no_repeat_adjacent
#   4. lin70_gibbs_pol6       : same best recipe on lin70 (lowest worst-case baseline)
#
# Usage (from Mac):
#   ./scripts/sweep_naturalness_3070ti.sh

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SSD="${LYRIDIFF_SSD:-/Volumes/ExtendSSD-W/LyriDiff}"
REMOTE="${REMOTE:-vm100ud@192.168.0.30}"
REMOTE_DIR="${REMOTE_DIR:-LyriDiff}"

cd "$ROOT"

echo "==> [1/3] Syncing updated decoding code to ${REMOTE}..."
rsync -az lyridiff/ "${REMOTE}:~/${REMOTE_DIR}/lyridiff/"

echo "==> [2/3] Running naturalness decoding sweep on ${REMOTE}..."
ssh -o BatchMode=yes "${REMOTE}" bash -s -- "${REMOTE_DIR}" <<'EOF_REMOTE'
set -euo pipefail
cd "$HOME/$1"
mkdir -p data/eval/sweep_nat

TOK="data/tok_v4/spm32k.model"
SLERP="ckpt/merged/v4_slerp_ext2_70_ext1_30.pt"
LIN="ckpt/merged/v4_ext2_70_ext1_30.pt"

run_eval() {
  local label="$1"
  local ckpt="$2"
  shift 2
  local out="data/eval/sweep_nat/user40.${label}.jsonl"
  echo "--- Evaluating ${label} ---"
  .venv/bin/python -m lyridiff.cli.evaluate \
    --checkpoint "${ckpt}" \
    --tokeniser "${TOK}" \
    --songs data/eval/user40_in.jsonl \
    --refs data/eval/user40.teacher.jsonl \
    --out "${out}" \
    --ctx 16 --device cuda \
    --confidence margin \
    --protect-brackets --clean-punct \
    "$@"
}

# 1) Non-adjacent Gibbs remask (text-only budget + threshold=0.70) on slerp70
run_eval "slerp70_gibbs_th70" "${SLERP}" \
  --steps 64 --remask-steps 8 --remask-ratio 0.15 \
  --remask-threshold 0.70 --remask-non-adjacent --remask-text-only

# 2) + Bidirectional line polishing (exploits v4 sample_line_t training!)
run_eval "slerp70_gibbs_pol6" "${SLERP}" \
  --steps 64 --remask-steps 8 --remask-ratio 0.15 \
  --remask-threshold 0.70 --remask-non-adjacent --remask-text-only \
  --polish-lines 6 --polish-steps 16 --polish-threshold 0.75

# 3) + Adjacent repeat suppression
run_eval "slerp70_gibbs_pol6_nra" "${SLERP}" \
  --steps 64 --remask-steps 8 --remask-ratio 0.15 \
  --remask-threshold 0.70 --remask-non-adjacent --remask-text-only \
  --polish-lines 6 --polish-steps 16 --polish-threshold 0.75 \
  --no-repeat-adjacent

# 4) Same recipe on lin70 (lowest severe-error baseline)
run_eval "lin70_gibbs_pol6" "${LIN}" \
  --steps 64 --remask-steps 8 --remask-ratio 0.15 \
  --remask-threshold 0.70 --remask-non-adjacent --remask-text-only \
  --polish-lines 6 --polish-steps 16 --polish-threshold 0.75
EOF_REMOTE

echo "==> [3/3] Pulling outputs to ${SSD}/eval_v4/sweep_nat/ and comparing..."
mkdir -p "${SSD}/eval_v4/sweep_nat"
rsync -az "${REMOTE}:~/${REMOTE_DIR}/data/eval/sweep_nat/" "${SSD}/eval_v4/sweep_nat/"

PRED_ARGS=()
for f in "${SSD}/eval_v4/sweep_nat"/user40.*.jsonl; do
  base="$(basename "$f" .jsonl)"
  label="${base#user40.}"
  PRED_ARGS+=(--pred "${label}=${f}")
done
.venv/bin/python train_research/tools/compare_stats.py \
  --source data/eval/user40_in.jsonl \
  --teacher data/eval/user40.teacher.jsonl \
  "${PRED_ARGS[@]}"
