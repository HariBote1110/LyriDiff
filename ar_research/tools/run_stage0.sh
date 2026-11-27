#!/usr/bin/env bash
# Stage 0: zero-shot translation of user40 and test100 for each pretrained AR model served by LM Studio.
# Usage: run_stage0.sh [MODEL_ID]   (no argument runs every model in order)
set -euo pipefail

REPO="/Users/yuki/GitHub/LyriDiff"
PY="$REPO/.venv/bin/python"
ZS="$REPO/ar_research/tools/zeroshot.py"
LMS="$HOME/.lmstudio/bin/lms"
OUT="/Volumes/ExtendSSD-W/LyriDiff/eval_stage0"
USER40="$REPO/data/eval/user40.jsonl"
LRC="$REPO/data/eval/lrclib_test.jsonl"
CTX=16384
MODELS=(
  gemma-4-e2b-it-mlx
  lfm2.5-1.2b-jp-mlx
  qwen3-1.7b-mlx
  qwen3.5-2b-mlx
  google/gemma-3-1b
  qwen3.5-0.8b-mlx
)

ONLY="${1:-}"
if [[ -n "$ONLY" ]]; then
  found=0
  for m in "${MODELS[@]}"; do [[ "$m" == "$ONLY" ]] && found=1; done
  if [[ "$found" -eq 0 ]]; then
    echo "unknown model id: $ONLY" >&2
    exit 1
  fi
fi

mkdir -p "$OUT"
trap '"$LMS" unload --all >/dev/null 2>&1 || true' EXIT

for MODEL in "${MODELS[@]}"; do
  if [[ -n "$ONLY" && "$MODEL" != "$ONLY" ]]; then
    continue
  fi
  SAFE="${MODEL//\//_}"
  EXTRA=()
  if [[ "$MODEL" == "qwen3-1.7b-mlx" ]]; then
    EXTRA=(--no-think-suffix)
  fi
  "$LMS" unload --all
  "$LMS" load "$MODEL" --context-length "$CTX" -y
  "$PY" "$ZS" --songs "$USER40" --model "$MODEL" ${EXTRA[@]+"${EXTRA[@]}"} \
    --out "$OUT/${SAFE}_user40.jsonl" \
    > "$OUT/${SAFE}_user40.summary.json" 2> "$OUT/${SAFE}_user40.log"
  "$PY" "$ZS" --songs "$LRC" --limit 100 --model "$MODEL" ${EXTRA[@]+"${EXTRA[@]}"} \
    --out "$OUT/${SAFE}_test100.jsonl" \
    > "$OUT/${SAFE}_test100.summary.json" 2> "$OUT/${SAFE}_test100.log"
done

"$LMS" unload --all
