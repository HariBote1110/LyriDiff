#!/usr/bin/env bash
# Evaluate ckpt/v2_ft_3070ti/latest.pt on astraea-gpu (RTX 3070 Ti CUDA) against user40,
# pull the JSONL to the local SSD, and run compare_stats.py + review_page.py vs v2 baseline.
#
# Usage:
#   ./scripts/eval_remote_3070ti.sh
#
# Optional overrides:
#   CKPT_REMOTE=ckpt/v2_ft_3070ti/latest.pt
#   TAG=v2_ft_3070ti_s128
#   STEPS=128 CTX=16 EXTRA_EVAL_FLAGS=""

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SSD="${LYRIDIFF_SSD:-/Volumes/ExtendSSD-W/LyriDiff}"
REMOTE="${REMOTE:-vm100ud@192.168.0.30}"
REMOTE_DIR="${REMOTE_DIR:-LyriDiff}"

CKPT_REMOTE="${CKPT_REMOTE:-ckpt/v2_ft_3070ti/latest.pt}"
TOK_REMOTE="${TOK_REMOTE:-data/tok_v1/spm32k.model}"
STEPS="${STEPS:-128}"
CTX="${CTX:-16}"
TAG="${TAG:-v2_ft_3070ti_s${STEPS}}"
EXTRA_EVAL_FLAGS="${EXTRA_EVAL_FLAGS:-}"

BASELINE="${BASELINE:-$SSD/eval_v2/user40.steps128.jsonl}"
OUT_JSONL="$SSD/eval_v2/user40.${TAG}.jsonl"
OUT_HTML="$ROOT/data/eval/review_${TAG}_user40.html"
REMOTE_OUT="data/eval/user40.${TAG}.jsonl"

cd "$ROOT"

echo "==> [1/4] Syncing user40 eval inputs to ${REMOTE}:~/${REMOTE_DIR}/data/eval/"
ssh -o BatchMode=yes "${REMOTE}" "mkdir -p ~/${REMOTE_DIR}/data/eval"
rsync -az \
  data/eval/user40_in.jsonl \
  data/eval/user40.teacher.jsonl \
  "${REMOTE}:~/${REMOTE_DIR}/data/eval/"

echo "==> [2/4] Running evaluation on ${REMOTE} (CUDA, steps=${STEPS}, ctx=${CTX})..."
ssh -o BatchMode=yes "${REMOTE}" bash -s -- "${REMOTE_DIR}" "${CKPT_REMOTE}" "${TOK_REMOTE}" "${REMOTE_OUT}" "${STEPS}" "${CTX}" "${EXTRA_EVAL_FLAGS}" <<'EOF_EVAL'
set -euo pipefail
cd "$HOME/$1"
CKPT="$2"
TOK="$3"
OUT="$4"
STEPS="$5"
CTX="$6"
EXTRA="$7"

# shellcheck disable=SC2086
.venv/bin/python -m lyridiff.cli.evaluate \
  --checkpoint "${CKPT}" \
  --tokeniser "${TOK}" \
  --songs data/eval/user40_in.jsonl \
  --refs data/eval/user40.teacher.jsonl \
  --out "${OUT}" \
  --steps "${STEPS}" \
  --ctx "${CTX}" \
  --device cuda \
  ${EXTRA}
EOF_EVAL

echo "==> [3/4] Pulling output JSONL to ${OUT_JSONL}..."
mkdir -p "$(dirname "$OUT_JSONL")"
rsync -az "${REMOTE}:~/${REMOTE_DIR}/${REMOTE_OUT}" "${OUT_JSONL}"

echo "==> [4/4] Comparing stats & generating HTML review sheet..."
.venv/bin/python train_research/tools/compare_stats.py \
  --source data/eval/user40_in.jsonl \
  --teacher data/eval/user40.teacher.jsonl \
  --pred "v2_128=$BASELINE" \
  --pred "$TAG=$OUT_JSONL"

.venv/bin/python ar_research/tools/review_page.py \
  --source data/eval/user40_in.jsonl \
  --teacher data/eval/user40.teacher.jsonl \
  --col "v2 (128step)=$BASELINE" \
  --col "$TAG=$OUT_JSONL" \
  --out "$OUT_HTML"

echo "Done! Review sheet: $OUT_HTML"
