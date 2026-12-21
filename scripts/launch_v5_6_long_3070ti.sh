#!/usr/bin/env bash
# Launch LyriDiff v5.6 Long-Run Full-Corpus MDLM Continuation Training
# from locked baseline ckpt/merged/v5_2_soup5050_best.pt on RTX 3070 Ti (<= 160W).
#
# Guardrail #5 Stage 4 Pivot:
#   - Pure full-corpus lyrics_train_d4 (211,762 songs / 417,941 windows), ZERO synthetic aux_bundle.
#   - 30,000 steps (bs=2 x accum=16 = 32 windows/step -> 960,000 windows = +2.30 epochs).
#   - Inference-aligned masking: 16-line context (p_no_context=0.5), line_t=0.30, en_case_aug=0.30,
#     mild span masking (0.15, max_len=4), mild low-t focus (0.15, max=0.30), gentle UL (0.10).
#   - Auto-evaluates best.pt, step_030000.pt, and 50/50 soup with D1 on user39 (quality_v2) on exit.

set -euo pipefail

REMOTE="${REMOTE:-vm100ud@192.168.0.30}"
REMOTE_DIR="${REMOTE_DIR:-LyriDiff}"
SESSION="${SESSION:-lyridiff_v5_6_long}"
OUT_DIR="${OUT_DIR:-ckpt/v5_6_long}"
INIT_FROM="${INIT_FROM:-ckpt/merged/v5_2_soup5050_best.pt}"

K_LINES="${K_LINES:-32}"
L_SRC="${L_SRC:-512}"
STRIDE="${STRIDE:-16}"
BATCH_SIZE="${BATCH_SIZE:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-16}"
STEPS="${STEPS:-30000}"
WARMUP="${WARMUP:-500}"
CROSS_LR="${CROSS_LR:-1e-4}"
BACKBONE_LR="${BACKBONE_LR:-2.5e-5}"
PAD_WEIGHT="${PAD_WEIGHT:-0.25}"
KEEP_CKPTS="${KEEP_CKPTS:-2}"
EMA_DECAY="${EMA_DECAY:-0.999}"
EMA_EVERY="${EMA_EVERY:-4}"
SEED="${SEED:-56}"
AMP="${AMP:-bf16}"

EN_CASE_AUG_PROB="${EN_CASE_AUG_PROB:-0.30}"
UL_WEIGHT="${UL_WEIGHT:-0.10}"
LOW_T_PROB="${LOW_T_PROB:-0.15}"
LOW_T_MAX="${LOW_T_MAX:-0.30}"
SPAN_MASK_PROB="${SPAN_MASK_PROB:-0.15}"
SPAN_MAX_LEN="${SPAN_MAX_LEN:-4}"

POWER_LIMIT="${POWER_LIMIT:-160}"
CORE_OFFSET="${CORE_OFFSET:-190}"
MEM_OFFSET="${MEM_OFFSET:-1750}"
CORE_LOCK_MAX="${CORE_LOCK_MAX:-1710}"

echo "=== Syncing lyridiff/v5 to ${REMOTE}:${REMOTE_DIR} ==="
rsync -az lyridiff/v5/ "${REMOTE}:${REMOTE_DIR}/lyridiff/v5/"

ssh -o BatchMode=yes "${REMOTE}" bash -s -- \
  "${REMOTE_DIR}" "${SESSION}" "${OUT_DIR}" "${INIT_FROM}" \
  "${K_LINES}" "${L_SRC}" "${STRIDE}" "${BATCH_SIZE}" "${GRAD_ACCUM}" \
  "${STEPS}" "${WARMUP}" "${CROSS_LR}" "${BACKBONE_LR}" "${PAD_WEIGHT}" \
  "${KEEP_CKPTS}" "${EMA_DECAY}" "${EMA_EVERY}" "${SEED}" "${AMP}" \
  "${EN_CASE_AUG_PROB}" "${UL_WEIGHT}" "${LOW_T_PROB}" "${LOW_T_MAX}" \
  "${SPAN_MASK_PROB}" "${SPAN_MAX_LEN}" \
  "${POWER_LIMIT}" "${CORE_OFFSET}" "${MEM_OFFSET}" "${CORE_LOCK_MAX}" <<'EOF_REMOTE'
set -euo pipefail
cd "$HOME/$1"
SESSION="$2"
OUT_DIR="$3"
INIT_FROM="$4"
K_LINES="$5"
L_SRC="$6"
STRIDE="$7"
BATCH_SIZE="$8"
GRAD_ACCUM="$9"
STEPS="${10}"
WARMUP="${11}"
CROSS_LR="${12}"
BACKBONE_LR="${13}"
PAD_WEIGHT="${14}"
KEEP_CKPTS="${15}"
EMA_DECAY="${16}"
EMA_EVERY="${17}"
SEED="${18}"
AMP="${19}"
EN_CASE_AUG_PROB="${20}"
UL_WEIGHT="${21}"
LOW_T_PROB="${22}"
LOW_T_MAX="${23}"
SPAN_MASK_PROB="${24}"
SPAN_MAX_LEN="${25}"
POWER_LIMIT="${26}"
CORE_OFFSET="${27}"
MEM_OFFSET="${28}"
CORE_LOCK_MAX="${29}"

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "ERROR: tmux session '${SESSION}' already exists." >&2
  exit 1
fi

if [ ! -f "${INIT_FROM}" ]; then
  echo "ERROR: INIT_FROM=${INIT_FROM} not found." >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"

cat > "${OUT_DIR}/make_v5_6_soups.py" <<'EOF_SOUP'
import json
from pathlib import Path
import torch

def merge_v5(path_a: str, w_a: float, path_b: str, w_b: float, out_path: str):
    ca = torch.load(path_a, map_location="cpu", weights_only=False)
    cb = torch.load(path_b, map_location="cpu", weights_only=False)
    assert ca["cfg"] == cb["cfg"], "cfg mismatch"
    ea = ca["ema"] if "ema" in ca else ca["model"]
    eb = cb["ema"] if "ema" in cb else cb["model"]
    merged = {}
    for k, va in ea.items():
        if va.is_floating_point():
            merged[k] = va.float().mul(w_a).add(eb[k].float(), alpha=w_b).to(va.dtype)
        else:
            merged[k] = va.clone()
    payload = {
        "cfg": ca["cfg"],
        "step": 0,
        "merge_info": {"a": {"path": path_a, "weight": w_a}, "b": {"path": path_b, "weight": w_b}},
        "ema": merged,
        "model": merged,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    sz = round(Path(out_path).stat().st_size / (1024 * 1024), 1)
    print(json.dumps({"out": out_path, "size_mb": sz, "w_a": w_a, "w_b": w_b}))

base = "ckpt/merged/v5_2_soup5050_best.pt"
best_ckpt = "ckpt/v5_6_long/best.pt"
if Path(best_ckpt).exists():
    merge_v5(base, 0.3, best_ckpt, 0.7, "ckpt/merged/v5_6_long_soup7030_best.pt")
EOF_SOUP

cat > "${OUT_DIR}/run_v5_6_long.sh" <<EOF_RUN
#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/$1"
export PYTHONPATH=.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

reset_gpu() {
  echo "=== [GPU Cleanup] Resetting clocks and restoring 200W limit ==="
  sudo -n nvidia-smi -rgc || true
  sudo -n nvidia-smi -pl 200 || true
  sudo -n python3 - <<'PY' || true
import ctypes
lib = ctypes.CDLL("libnvidia-ml.so.1")
lib.nvmlInit_v2()
h = ctypes.c_void_p()
lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h))
if hasattr(lib, "nvmlDeviceSetGpcClkVfOffset"):
    lib.nvmlDeviceSetGpcClkVfOffset(h, ctypes.c_int(0))
if hasattr(lib, "nvmlDeviceSetMemClkVfOffset"):
    lib.nvmlDeviceSetMemClkVfOffset(h, ctypes.c_int(0))
lib.nvmlShutdown()
PY
}
trap reset_gpu EXIT

sudo -n nvidia-smi -pm 1 || true
sudo -n nvidia-smi -pl ${POWER_LIMIT}
if [ "${CORE_LOCK_MAX}" -gt 0 ]; then
  sudo -n nvidia-smi -lgc "210,${CORE_LOCK_MAX}" || true
fi
sudo -n python3 - <<'PY' || true
import ctypes
lib = ctypes.CDLL("libnvidia-ml.so.1")
if lib.nvmlInit_v2() == 0:
    h = ctypes.c_void_p()
    if lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(h)) == 0:
        if hasattr(lib, "nvmlDeviceSetGpcClkVfOffset"):
            lib.nvmlDeviceSetGpcClkVfOffset(h, ctypes.c_int(${CORE_OFFSET}))
        if hasattr(lib, "nvmlDeviceSetMemClkVfOffset"):
            lib.nvmlDeviceSetMemClkVfOffset(h, ctypes.c_int(${MEM_OFFSET}))
    lib.nvmlShutdown()
PY

echo "=== [Step 1/3] Training LyriDiff v5.6 Long-Run (${STEPS} steps, full corpus) ==="
.venv/bin/python -u -m lyridiff.v5.train \
  --vocab-map data/v5/ja_tok_32k/vocab_map.json \
  --train-bundle data/v5/bundles/lyrics_train_d4 \
  --val-bundle data/v5/bundles/lyrics_val \
  --out-dir "${OUT_DIR}" \
  --init-from "${INIT_FROM}" \
  --init-use-ema \
  --stage 2 \
  --k-lines "${K_LINES}" \
  --slot-len 32 \
  --l-src "${L_SRC}" \
  --stride "${STRIDE}" \
  --batch-size "${BATCH_SIZE}" \
  --grad-accum "${GRAD_ACCUM}" \
  --steps "${STEPS}" \
  --warmup-steps "${WARMUP}" \
  --cross-lr "${CROSS_LR}" \
  --backbone-lr "${BACKBONE_LR}" \
  --pad-weight "${PAD_WEIGHT}" \
  --p-no-context 0.5 \
  --ctx-fixed-prob 0.5 \
  --ctx-fixed-lines 16 \
  --ctx-corrupt-rate 0.05 \
  --line-t-prob 0.30 \
  --en-tok data/v5/en_tok/tokenizer.json \
  --en-case-aug-prob "${EN_CASE_AUG_PROB}" \
  --unlikelihood-weight "${UL_WEIGHT}" \
  --low-t-prob "${LOW_T_PROB}" \
  --low-t-max "${LOW_T_MAX}" \
  --span-mask-prob "${SPAN_MASK_PROB}" \
  --span-max-len "${SPAN_MAX_LEN}" \
  --grad-ckpt \
  --ema-cpu \
  --ema-decay "${EMA_DECAY}" \
  --ema-every "${EMA_EVERY}" \
  --keep-ckpts "${KEEP_CKPTS}" \
  --amp "${AMP}" \
  --eval-every 500 \
  --save-every 2000 \
  --log-every 50 \
  --seed "${SEED}" 2>&1 | tee -a "${OUT_DIR}/stdout.log"
date -Iseconds > "${OUT_DIR}/FT_DONE"

echo "=== [Step 2/3] Building v5.6 70/30 soup ==="
.venv/bin/python -u "${OUT_DIR}/make_v5_6_soups.py" 2>&1 | tee -a "${OUT_DIR}/stdout.log"

echo "=== [Step 3/3] Evaluating v5.6 candidates on user39 (quality_v2) ==="
eval_one() {
  local ckpt="\$1"
  local name="\$2"
  if [ ! -f "\${ckpt}" ]; then
    echo "Skipping missing \${ckpt}"
    return
  fi
  .venv/bin/python -u -m lyridiff.v5.translate \
    --ckpt "\${ckpt}" \
    --ja-tok data/v5/ja_tok_32k/tokenizer.json \
    --en-tok data/v5/en_tok/tokenizer.json \
    --in-jsonl data/eval/user39_in.jsonl \
    --out-jsonl "data/eval/\${name}_user39.jsonl" \
    --use-ema --preset quality_v2 --k-lines 32 --l-src 512 \
    2>&1 | tee -a "${OUT_DIR}/eval_\${name}.log"
}

eval_one "ckpt/v5_6_long/best.pt" "v5_6_long_best"
eval_one "ckpt/v5_6_long/step_030000.pt" "v5_6_long_s30000"
eval_one "ckpt/merged/v5_6_long_soup7030_best.pt" "v5_6_long_soup7030_best"

date -Iseconds > "${OUT_DIR}/EVAL_DONE"
echo "=== V5_6_LONG_PIPELINE_DONE ==="
EOF_RUN
chmod +x "${OUT_DIR}/run_v5_6_long.sh"

tmux new-session -d -s "${SESSION}" "${OUT_DIR}/run_v5_6_long.sh"
sleep 3
tmux ls
EOF_REMOTE
