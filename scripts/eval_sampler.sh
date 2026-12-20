#!/usr/bin/env bash
set -euo pipefail

# v2 チェックポイントに対して、改善サンプラ・前処理で user40 を評価し、
# 自動統計の比較と目視比較シート（HTML）まで一括生成するスクリプト。
#
# 使い方:
#   ./scripts/eval_sampler.sh              # 全40曲（デフォルト: 64 step + remask 8）
#   LIMIT=5 ./scripts/eval_sampler.sh      # 先頭5曲だけクイック検証
#   STEPS=48 REMASK_STEPS=8 ./scripts/eval_sampler.sh

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SSD="${LYRIDIFF_SSD:-/Volumes/ExtendSSD-W/LyriDiff}"

CKPT="${CKPT:-$SSD/ckpt/v2/latest.pt}"
TOK="${TOK:-$SSD/data/tok_v1/spm32k.model}"
BASELINE="${BASELINE:-$SSD/eval_v2/user40.steps128.jsonl}"

STEPS="${STEPS:-64}"
CTX="${CTX:-16}"
DEVICE="${DEVICE:-mps}"
CONFIDENCE="${CONFIDENCE:-margin}"
REMASK_STEPS="${REMASK_STEPS:-8}"
REMASK_RATIO="${REMASK_RATIO:-0.25}"
LIMIT="${LIMIT:-}"

TAG="sampler_s${STEPS}_r${REMASK_STEPS}_${CONFIDENCE}"
if [[ -n "$LIMIT" ]]; then
  TAG="${TAG}_top${LIMIT}"
fi

OUT_JSONL="$SSD/eval_v2/user40.${TAG}.jsonl"
OUT_HTML="$ROOT/data/eval/review_${TAG}_user40.html"

if [[ ! -f "$CKPT" ]]; then
  echo "ERROR: checkpoint not found: $CKPT" >&2
  exit 1
fi
if [[ ! -f "$TOK" ]]; then
  echo "ERROR: tokeniser not found: $TOK" >&2
  exit 1
fi

cd "$ROOT"

EVAL_ARGS=(
  --checkpoint "$CKPT"
  --tokeniser "$TOK"
  --songs data/eval/user40_in.jsonl
  --refs data/eval/user40.teacher.jsonl
  --out "$OUT_JSONL"
  --steps "$STEPS"
  --ctx "$CTX"
  --device "$DEVICE"
  --confidence "$CONFIDENCE"
  --pad-first
  --remask-steps "$REMASK_STEPS"
  --remask-ratio "$REMASK_RATIO"
  --no-repeat-adjacent
  --strip-timestamps
  --dedupe-lines
)
if [[ -n "$LIMIT" ]]; then
  EVAL_ARGS+=(--limit "$LIMIT")
fi

echo "==> [1/3] Running evaluation ($TAG)..."
.venv/bin/python -m lyridiff.cli.evaluate "${EVAL_ARGS[@]}"

echo "==> [2/3] Comparing aggregate stats..."
.venv/bin/python train_research/tools/compare_stats.py \
  --source data/eval/user40_in.jsonl \
  --teacher data/eval/user40.teacher.jsonl \
  --pred "v2_128=$BASELINE" \
  --pred "$TAG=$OUT_JSONL"

echo "==> [3/3] Building HTML review sheet: $OUT_HTML"
.venv/bin/python ar_research/tools/review_page.py \
  --source data/eval/user40_in.jsonl \
  --teacher data/eval/user40.teacher.jsonl \
  --col "v2 (128step)=$BASELINE" \
  --col "$TAG=$OUT_JSONL" \
  --out "$OUT_HTML"

echo "Done! Review sheet: $OUT_HTML"
