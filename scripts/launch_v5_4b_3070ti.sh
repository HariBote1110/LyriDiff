#!/usr/bin/env bash
# Launch LyriDiff v5.4-B (Balanced Low-t + Self-Repair + Unified Clean Real &
# Polarity/OOV Contrastive Aux Bundle + Gentle LR) from v5_2_soup5050_best.pt
# on astraea-gpu (RTX 3070 Ti 8GB, <= 200W UPS cap).
#
# Automatically builds weight-space soups (70/30 and 50/50) and evaluates on
# user39 with --preset quality_v2.

set -euo pipefail

REMOTE="${REMOTE:-vm100ud@192.168.0.30}"
REMOTE_DIR="${REMOTE_DIR:-LyriDiff}"
SESSION="${SESSION:-lyridiff_v5_4b_ft}"
OUT_DIR="${OUT_DIR:-ckpt/v5_4b_ft}"
INIT_FROM="${INIT_FROM:-ckpt/merged/v5_2_soup5050_best.pt}"

K_LINES="${K_LINES:-32}"
L_SRC="${L_SRC:-512}"
STRIDE="${STRIDE:-16}"
BATCH_SIZE="${BATCH_SIZE:-2}"
GRAD_ACCUM="${GRAD_ACCUM:-16}"
STEPS="${STEPS:-1200}"
WARMUP="${WARMUP:-120}"
CROSS_LR="${CROSS_LR:-1.5e-5}"
BACKBONE_LR="${BACKBONE_LR:-3e-6}"
PAD_WEIGHT="${PAD_WEIGHT:-0.25}"
KEEP_CKPTS="${KEEP_CKPTS:-1}"
EMA_EVERY="${EMA_EVERY:-8}"
SEED="${SEED:-5402}"
AMP="${AMP:-bf16}"

EN_CASE_AUG_PROB="${EN_CASE_AUG_PROB:-0.30}"
AUX_BUNDLE="${AUX_BUNDLE:-data/v5/bundles/v5_4b_aux}"
AUX_PROB="${AUX_PROB:-0.22}"
UL_WEIGHT="${UL_WEIGHT:-0.15}"
LOW_T_PROB="${LOW_T_PROB:-0.20}"
LOW_T_MAX="${LOW_T_MAX:-0.35}"
SPAN_MASK_PROB="${SPAN_MASK_PROB:-0.20}"
SPAN_MAX_LEN="${SPAN_MAX_LEN:-4}"
TGT_CORRUPT_RATE="${TGT_CORRUPT_RATE:-0.04}"
REPAIR_CE_WEIGHT="${REPAIR_CE_WEIGHT:-0.18}"

# RTX 3070 Ti efficiency sweet-spot knobs (<= 200W UPS cap)
POWER_LIMIT="${POWER_LIMIT:-160}"
CORE_OFFSET="${CORE_OFFSET:-190}"
MEM_OFFSET="${MEM_OFFSET:-1750}"
CORE_LOCK_MAX="${CORE_LOCK_MAX:-1710}"

echo "=== Syncing lyridiff/v5 and ${AUX_BUNDLE} to ${REMOTE}:${REMOTE_DIR} ==="
rsync -az lyridiff/v5/ "${REMOTE}:${REMOTE_DIR}/lyridiff/v5/"
rsync -az "${AUX_BUNDLE}/" "${REMOTE}:${REMOTE_DIR}/${AUX_BUNDLE}/"

ssh -o BatchMode=yes "${REMOTE}" bash -s -- \
  "${REMOTE_DIR}" "${SESSION}" "${OUT_DIR}" "${INIT_FROM}" \
  "${K_LINES}" "${L_SRC}" "${STRIDE}" "${BATCH_SIZE}" "${GRAD_ACCUM}" \
  "${STEPS}" "${WARMUP}" "${CROSS_LR}" "${BACKBONE_LR}" "${PAD_WEIGHT}" \
  "${KEEP_CKPTS}" "${EMA_EVERY}" "${SEED}" "${AMP}" \
  "${EN_CASE_AUG_PROB}" "${AUX_BUNDLE}" "${AUX_PROB}" "${UL_WEIGHT}" \
  "${LOW_T_PROB}" "${LOW_T_MAX}" "${SPAN_MASK_PROB}" "${SPAN_MAX_LEN}" \
  "${TGT_CORRUPT_RATE}" "${REPAIR_CE_WEIGHT}" \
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
EMA_EVERY="${16}"
SEED="${17}"
AMP="${18}"
EN_CASE_AUG_PROB="${19}"
AUX_BUNDLE="${20}"
AUX_PROB="${21}"
UL_WEIGHT="${22}"
LOW_T_PROB="${23}"
LOW_T_MAX="${24}"
SPAN_MASK_PROB="${25}"
SPAN_MAX_LEN="${26}"
TGT_CORRUPT_RATE="${27}"
REPAIR_CE_WEIGHT="${28}"
POWER_LIMIT="${29}"
CORE_OFFSET="${30}"
MEM_OFFSET="${31}"
CORE_LOCK_MAX="${32}"

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "ERROR: tmux session '${SESSION}' already exists." >&2
  exit 1
fi

if [ ! -f "${INIT_FROM}" ]; then
  echo "ERROR: INIT_FROM=${INIT_FROM} not found." >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"

cat > "${OUT_DIR}/make_v5_4b_soups.py" <<'EOF_SOUP'
import json
from pathlib import Path
import torch

def merge_v5(path_a: str, w_a: float, path_b: str, w_b: float, out_path: str):
    ca = torch.load(path_a, map_location="cpu", weights_only=False)
    cb = torch.load(path_b, map_location="cpu", weights_only=False)
    assert ca["cfg"] == cb["cfg"], "cfg mismatch"
    ea, eb = ca["ema"], cb["ema"]
    merged = {}
    for k, va in ea.items():
        if va.is_floating_point():
            merged[k] = va.float().mul(w_a).add(eb[k].float(), alpha=w_b).to(va.dtype)
        else:
            merged[k] = va.clone()
    payload = {
        "cfg": ca["cfg"],
        "step": 0,
        "merge_info": {
            "a": {"path": path_a, "weight": w_a},
            "b": {"path": path_b, "weight": w_b},
        },
        "ema": merged,
        "model": merged,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    sz = round(Path(out_path).stat().st_size / (1024 * 1024), 1)
    print(json.dumps({"out": out_path, "size_mb": sz, "w_a": w_a, "w_b": w_b}))

base = "ckpt/merged/v5_2_soup5050_best.pt"
merge_v5(base, 0.7, "ckpt/v5_4b_ft/best.pt", 0.3, "ckpt/merged/v5_4b_soup7030_best.pt")
merge_v5(base, 0.5, "ckpt/v5_4b_ft/best.pt", 0.5, "ckpt/merged/v5_4b_soup5050_best.pt")
merge_v5(base, 0.7, "ckpt/v5_4b_ft/step_001200.pt", 0.3, "ckpt/merged/v5_4b_soup7030_s1200.pt")
EOF_SOUP

cat > "${OUT_DIR}/run_v5_4b.sh" <<EOF_RUN
#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/$1"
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

echo "=== [Step 1/3] LyriDiff v5.4-B FT: steps=${STEPS} cross_lr=${CROSS_LR} bb_lr=${BACKBONE_LR} low_t=${LOW_T_PROB} span=${SPAN_MASK_PROB} corrupt=${TGT_CORRUPT_RATE} repair_w=${REPAIR_CE_WEIGHT} aux_prob=${AUX_PROB} ==="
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
  --aux-bundle "${AUX_BUNDLE}" \
  --aux-prob "${AUX_PROB}" \
  --unlikelihood-weight "${UL_WEIGHT}" \
  --low-t-prob "${LOW_T_PROB}" \
  --low-t-max "${LOW_T_MAX}" \
  --span-mask-prob "${SPAN_MASK_PROB}" \
  --span-max-len "${SPAN_MAX_LEN}" \
  --tgt-corrupt-rate "${TGT_CORRUPT_RATE}" \
  --repair-ce-weight "${REPAIR_CE_WEIGHT}" \
  --grad-ckpt \
  --ema-cpu \
  --ema-every "${EMA_EVERY}" \
  --keep-ckpts "${KEEP_CKPTS}" \
  --amp "${AMP}" \
  --eval-every 200 \
  --save-every 400 \
  --log-every 50 \
  --seed "${SEED}" 2>&1 | tee -a "${OUT_DIR}/stdout.log"

date -Iseconds > "${OUT_DIR}/FT_DONE"

echo "=== [Step 2/3] Building v5.4-B weight-space soups (CPU) ==="
.venv/bin/python -u "${OUT_DIR}/make_v5_4b_soups.py" 2>&1 | tee -a "${OUT_DIR}/stdout.log"

echo "=== [Step 3/3] Evaluating 4 v5.4-B candidates on user39 with quality_v2 ==="
eval_one() {
  local ckpt="\$1"
  local name="\$2"
  echo "--- Translating user39 with \${ckpt} (preset=quality_v2) ---"
  .venv/bin/python -u -m lyridiff.v5.translate \
    --ckpt "\${ckpt}" \
    --ja-tok data/v5/ja_tok_32k/tokenizer.json \
    --en-tok data/v5/en_tok/tokenizer.json \
    --in-jsonl data/eval/user39_in.jsonl \
    --out-jsonl "data/eval/\${name}_user39.jsonl" \
    --use-ema --preset quality_v2 --k-lines 32 --l-src 512 \
    2>&1 | tee -a "${OUT_DIR}/eval_\${name}.log"
}

eval_one "ckpt/v5_4b_ft/best.pt" "v5_4b_ft_best"
eval_one "ckpt/v5_4b_ft/step_001200.pt" "v5_4b_ft_s1200"
eval_one "ckpt/merged/v5_4b_soup7030_best.pt" "v5_4b_soup7030_best"
eval_one "ckpt/merged/v5_4b_soup5050_best.pt" "v5_4b_soup5050_best"

date -Iseconds > "${OUT_DIR}/EVAL_DONE"
echo "=== V5_4B_PIPELINE_DONE ==="
EOF_RUN
chmod +x "${OUT_DIR}/run_v5_4b.sh"

tmux new-session -d -s "${SESSION}" "${OUT_DIR}/run_v5_4b.sh"
sleep 5
tmux ls
EOF_REMOTE
