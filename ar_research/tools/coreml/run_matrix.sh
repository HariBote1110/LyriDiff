#!/bin/bash
# Runs the E2B Core ML matrix end to end: export, tables, reference ids, one process per cell, merge.
# Resumable: each step is skipped when its artefact already exists. A cell whose process crashes is reported
# and the matrix continues. Artefacts stay on the SSD, outside the repo.
#
#   bash ar_research/tools/coreml/run_matrix.sh
set -uo pipefail

REPO=/Users/yuki/GitHub/LyriDiff
PY="$REPO/.venv/bin/python"
CORE="$REPO/ar_research/tools/coreml"
ART=/Volumes/ExtendSSD-W/LyriDiff/coreml_e2b
WORK="$ART/bench"

cd "$REPO" || exit 1

"$PY" "$CORE/export_coreml.py" --out "$ART" || { echo "export failed" >&2; exit 1; }

if [ ! -f "$WORK/embed_fp16.npy" ]; then
  "$PY" "$CORE/bench_coreml.py" --work "$WORK" --prepare || echo "prepare failed" >&2
fi
if [ ! -f "$WORK/reference.json" ]; then
  "$PY" "$CORE/bench_coreml.py" --work "$WORK" --reference || echo "reference failed" >&2
fi

for variant in fp16 int8 int4b32; do
  for cu in CPU_AND_NE CPU_AND_GPU; do
    if [ ! -f "$WORK/cells/${variant}_${cu}.json" ]; then
      "$PY" "$CORE/bench_coreml.py" --work "$WORK" --cell "$variant" "$cu" || echo "cell process failed: $variant $cu" >&2
    fi
  done
done

if [ ! -f "$WORK/cells/fp16_CPU_ONLY.json" ]; then
  "$PY" "$CORE/bench_coreml.py" --work "$WORK" --cell fp16 CPU_ONLY --greedy-only || echo "cell process failed: fp16 CPU_ONLY" >&2
fi

"$PY" "$CORE/bench_coreml.py" --work "$WORK" --merge || echo "merge failed" >&2
