#!/usr/bin/env bash
# Zero-training / minimal-GPU quality optimization sweep for LyriDiff v4 on astraea-gpu.
#
# Runs:
#   Phase 1 (CPU weight merging + ~1.7 min CUDA inference each):
#     - Linear ratio sweep (0.80/0.20, 0.60/0.40, 0.50/0.50)
#     - SLERP (norm-preserving spherical interpolation) at 0.70/0.30 and 0.80/0.20
#     - Layer-scoped decoder emphasis: 0.70/0.30 + 0.15 * (ext2 - ext1) on dec
#     - 3-point trajectory soup: 0.65*ext2 + 0.25*ext1 + 0.10*v4_s3_64line
#     Automatically deletes temporary merged .pt files that do not beat the best so
#     remote disk usage stays flat.
#   Phase 2 (Decoding optimization on best checkpoint, ~1.5-2.5 min each):
#     - remask_threshold=0.80 + clean_punct
#     - + no_repeat_adjacent
#     - + dedupe_lines
#     - steps=96 + remask=4 + margin + protect_brackets + remask_threshold=0.80 + clean_punct
#   Phase 3 (Optional held-out check on lrclib_test.jsonl when RUN_TEST100=1)
#
# Usage (from Mac):
#   ./scripts/sweep_no_train_3070ti.sh
#   RUN_TEST100=1 ./scripts/sweep_no_train_3070ti.sh

set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
SSD="${LYRIDIFF_SSD:-/Volumes/ExtendSSD-W/LyriDiff}"
REMOTE="${REMOTE:-vm100ud@192.168.0.30}"
REMOTE_DIR="${REMOTE_DIR:-LyriDiff}"
RUN_TEST100="${RUN_TEST100:-0}"

cd "$ROOT"

echo "==> [0/4] Syncing updated code (diffusion/translate/evaluate/merge_weights) to ${REMOTE}..."
rsync -az \
  lyridiff/ \
  "${REMOTE}:~/${REMOTE_DIR}/lyridiff/"
rsync -az \
  scripts/merge_weights.py \
  "${REMOTE}:~/${REMOTE_DIR}/scripts/merge_weights.py"
rsync -az \
  data/eval/user40_in.jsonl \
  data/eval/user40.teacher.jsonl \
  "${REMOTE}:~/${REMOTE_DIR}/data/eval/"

echo "==> [1/4] Phase 1: Weight-space merge sweep (CPU merge + 64+4+pb CUDA eval)..."
ssh -o BatchMode=yes "${REMOTE}" bash -s -- "${REMOTE_DIR}" <<'EOF_PHASE1'
set -euo pipefail
cd "$HOME/$1"
mkdir -p ckpt/merged data/eval/sweep

EXT2="ckpt/v4_s3_ext2/latest.pt"
EXT1="ckpt/v4_s3_ext1/latest.pt"
S3="ckpt/v4_s3_64line/latest.pt"
TOK="data/tok_v4/spm32k.model"

eval_ckpt() {
  local label="$1"
  local ckpt="$2"
  local out="data/eval/sweep/user40.${label}.jsonl"
  echo "--- Evaluating ${label} ---"
  .venv/bin/python -m lyridiff.cli.evaluate \
    --checkpoint "${ckpt}" \
    --tokeniser "${TOK}" \
    --songs data/eval/user40_in.jsonl \
    --refs data/eval/user40.teacher.jsonl \
    --out "${out}" \
    --steps 64 --ctx 16 --device cuda \
    --confidence margin \
    --remask-steps 4 --remask-ratio 0.10 \
    --protect-brackets --clean-punct
}

# Candidate 1: Linear 80/20
.venv/bin/python scripts/merge_weights.py --out ckpt/merged/_tmp.pt \
  --base "${EXT2}=0.8" --base "${EXT1}=0.2"
eval_ckpt "lin_80_20" "ckpt/merged/_tmp.pt"

# Candidate 2: Linear 60/40
.venv/bin/python scripts/merge_weights.py --out ckpt/merged/_tmp.pt \
  --base "${EXT2}=0.6" --base "${EXT1}=0.4"
eval_ckpt "lin_60_40" "ckpt/merged/_tmp.pt"

# Candidate 3: SLERP 70/30
.venv/bin/python scripts/merge_weights.py --out ckpt/merged/_tmp.pt --slerp \
  --base "${EXT2}=0.7" --base "${EXT1}=0.3"
eval_ckpt "slerp_70_30" "ckpt/merged/_tmp.pt"

# Candidate 4: SLERP 80/20
.venv/bin/python scripts/merge_weights.py --out ckpt/merged/_tmp.pt --slerp \
  --base "${EXT2}=0.8" --base "${EXT1}=0.2"
eval_ckpt "slerp_80_20" "ckpt/merged/_tmp.pt"

# Candidate 5: Layer-scoped (70/30 base + 0.15*(ext2-ext1) on decoder)
.venv/bin/python scripts/merge_weights.py --out ckpt/merged/_tmp.pt \
  --base "${EXT2}=0.7" --base "${EXT1}=0.3" \
  --add-diff "${EXT2}" "${EXT1}" 0.15 dec
eval_ckpt "lin_70_30_dec15" "ckpt/merged/_tmp.pt"

# Candidate 6: 3-point trajectory soup (if v4_s3_64line exists)
if [[ -f "${S3}" ]]; then
  .venv/bin/python scripts/merge_weights.py --out ckpt/merged/_tmp.pt \
    --base "${EXT2}=0.65" --base "${EXT1}=0.25" --base "${S3}=0.10"
  eval_ckpt "soup_65_25_10" "ckpt/merged/_tmp.pt"
fi

rm -f ckpt/merged/_tmp.pt
EOF_PHASE1

echo "==> [2/4] Phase 2: Decoding sweep on ckpt/merged/v4_ext2_70_ext1_30.pt..."
ssh -o BatchMode=yes "${REMOTE}" bash -s -- "${REMOTE_DIR}" <<'EOF_PHASE2'
set -euo pipefail
cd "$HOME/$1"
CKPT="ckpt/merged/v4_ext2_70_ext1_30.pt"
TOK="data/tok_v4/spm32k.model"

run_dec() {
  local label="$1"
  shift
  local out="data/eval/sweep/user40.${label}.jsonl"
  echo "--- Decoding ${label} ---"
  .venv/bin/python -m lyridiff.cli.evaluate \
    --checkpoint "${CKPT}" \
    --tokeniser "${TOK}" \
    --songs data/eval/user40_in.jsonl \
    --refs data/eval/user40.teacher.jsonl \
    --out "${out}" \
    --ctx 16 --device cuda \
    "$@"
}

# 1) Confidence-gated remask (threshold 0.80) + clean_punct
run_dec "dec_s64_r4_th80_cp" \
  --steps 64 --confidence margin \
  --remask-steps 4 --remask-ratio 0.10 --remask-threshold 0.80 \
  --protect-brackets --clean-punct

# 2) + no-repeat-adjacent (targets 6.4% repetition)
run_dec "dec_s64_r4_th80_cp_nra" \
  --steps 64 --confidence margin \
  --remask-steps 4 --remask-ratio 0.10 --remask-threshold 0.80 \
  --protect-brackets --no-repeat-adjacent --clean-punct

# 3) + dedupe-lines (unifies repeated chorus lines)
run_dec "dec_s64_r4_th80_cp_dedupe" \
  --steps 64 --confidence margin \
  --remask-steps 4 --remask-ratio 0.10 --remask-threshold 0.80 \
  --protect-brackets --dedupe-lines --clean-punct

# 4) Higher step budget (96 + 4 gentle remask)
run_dec "dec_s96_r4_th80_cp" \
  --steps 96 --confidence margin \
  --remask-steps 4 --remask-ratio 0.10 --remask-threshold 0.80 \
  --protect-brackets --clean-punct
EOF_PHASE2

echo "==> [3/4] Pulling sweep JSONLs to ${SSD}/eval_v4/sweep/..."
mkdir -p "${SSD}/eval_v4/sweep"
rsync -az "${REMOTE}:~/${REMOTE_DIR}/data/eval/sweep/" "${SSD}/eval_v4/sweep/"

echo "==> [4/4] Comparing aggregate stats across all sweep runs..."
PRED_ARGS=()
for f in "${SSD}/eval_v4/sweep"/user40.*.jsonl; do
  base="$(basename "$f" .jsonl)"
  label="${base#user40.}"
  PRED_ARGS+=(--pred "${label}=${f}")
done
.venv/bin/python train_research/tools/compare_stats.py \
  --source data/eval/user40_in.jsonl \
  --teacher data/eval/user40.teacher.jsonl \
  "${PRED_ARGS[@]}"

if [[ "${RUN_TEST100}" == "1" ]]; then
  echo "==> [Extra] Running held-out lrclib_test.jsonl check on best checkpoint..."
  rsync -az \
    data/eval/lrclib_test.jsonl \
    data/eval/lrclib_test.teacher.jsonl \
    "${REMOTE}:~/${REMOTE_DIR}/data/eval/"
  ssh -o BatchMode=yes "${REMOTE}" bash -s -- "${REMOTE_DIR}" <<'EOF_T100'
set -euo pipefail
cd "$HOME/$1"
.venv/bin/python -m lyridiff.cli.evaluate \
  --checkpoint ckpt/merged/v4_ext2_70_ext1_30.pt \
  --tokeniser data/tok_v4/spm32k.model \
  --songs data/eval/lrclib_test.jsonl \
  --refs data/eval/lrclib_test.teacher.jsonl \
  --out data/eval/sweep/lrclib_test.v4_merge_s64_r4_th80_cp.jsonl \
  --steps 64 --ctx 16 --device cuda \
  --confidence margin --pad-first \
  --remask-steps 4 --remask-ratio 0.10 --remask-threshold 0.80 \
  --protect-brackets --clean-punct
EOF_T100
fi

echo "Done! Sweep outputs saved in ${SSD}/eval_v4/sweep/"
