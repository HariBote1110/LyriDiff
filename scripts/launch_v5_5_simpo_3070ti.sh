#!/usr/bin/env bash
# Launch LyriDiff v5.5 (On-Policy MDLM-SimPO + Full-Corpus MDLM-CE Anchor)
# from locked baseline ckpt/merged/v5_2_soup5050_best.pt on RTX 3070 Ti (<= 160W).
#
# Pipeline:
#   Step 1: Mine ~2,000 uncontaminated on-policy preference windows (x, y_w, y_l)
#   Step 2: Train MDLM-SimPO + CE Anchor (1,200 steps, ref-free, BF16, grad_ckpt)
#   Step 3: Build weight-space soups (70/30, 50/50) & evaluate on user39 (quality_v2)

set -euo pipefail

REMOTE="${REMOTE:-vm100ud@192.168.0.30}"
REMOTE_DIR="${REMOTE_DIR:-LyriDiff}"
SESSION="${SESSION:-lyridiff_v5_5_simpo}"
OUT_DIR="${OUT_DIR:-ckpt/v5_5_simpo}"
INIT_FROM="${INIT_FROM:-ckpt/merged/v5_2_soup5050_best.pt}"
PAIRS_PT="${PAIRS_PT:-data/v5/simpo_pairs_v1.pt}"

MINE_WINDOWS="${MINE_WINDOWS:-2000}"
MINE_STEPS="${MINE_STEPS:-24}"
MINE_BATCH="${MINE_BATCH:-4}"

STEPS="${STEPS:-1200}"
WARMUP="${WARMUP:-100}"
SIMPO_ACCUM="${SIMPO_ACCUM:-8}"
CE_ACCUM="${CE_ACCUM:-8}"
BETA="${BETA:-2.0}"
GAMMA="${GAMMA:-0.5}"
NLL_WEIGHT="${NLL_WEIGHT:-0.25}"
CROSS_LR="${CROSS_LR:-2e-5}"
BACKBONE_LR="${BACKBONE_LR:-5e-6}"
POWER_LIMIT="${POWER_LIMIT:-160}"
CORE_LOCK_MAX="${CORE_LOCK_MAX:-1710}"

echo "=== Syncing lyridiff/v5 and scripts/mine_simpo_pairs.py to ${REMOTE}:${REMOTE_DIR} ==="
rsync -az lyridiff/v5/ "${REMOTE}:${REMOTE_DIR}/lyridiff/v5/"
rsync -az scripts/mine_simpo_pairs.py "${REMOTE}:${REMOTE_DIR}/scripts/mine_simpo_pairs.py"

ssh -o BatchMode=yes "${REMOTE}" bash -s -- \
  "${REMOTE_DIR}" "${SESSION}" "${OUT_DIR}" "${INIT_FROM}" "${PAIRS_PT}" \
  "${MINE_WINDOWS}" "${MINE_STEPS}" "${MINE_BATCH}" \
  "${STEPS}" "${WARMUP}" "${SIMPO_ACCUM}" "${CE_ACCUM}" \
  "${BETA}" "${GAMMA}" "${NLL_WEIGHT}" "${CROSS_LR}" "${BACKBONE_LR}" \
  "${POWER_LIMIT}" "${CORE_LOCK_MAX}" <<'EOF_REMOTE'
set -euo pipefail
cd "$HOME/$1"
SESSION="$2"
OUT_DIR="$3"
INIT_FROM="$4"
PAIRS_PT="$5"
MINE_WINDOWS="$6"
MINE_STEPS="$7"
MINE_BATCH="$8"
STEPS="$9"
WARMUP="${10}"
SIMPO_ACCUM="${11}"
CE_ACCUM="${12}"
BETA="${13}"
GAMMA="${14}"
NLL_WEIGHT="${15}"
CROSS_LR="${16}"
BACKBONE_LR="${17}"
POWER_LIMIT="${18}"
CORE_LOCK_MAX="${19}"

if tmux has-session -t "${SESSION}" 2>/dev/null; then
  echo "ERROR: tmux session '${SESSION}' already exists." >&2
  exit 1
fi

mkdir -p "${OUT_DIR}"

cat > "${OUT_DIR}/make_v5_5_soups.py" <<'EOF_SOUP'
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
        "merge_info": {"a": {"path": path_a, "weight": w_a}, "b": {"path": path_b, "weight": w_b}},
        "ema": merged,
        "model": merged,
    }
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    sz = round(Path(out_path).stat().st_size / (1024 * 1024), 1)
    print(json.dumps({"out": out_path, "size_mb": sz, "w_a": w_a, "w_b": w_b}))

base = "ckpt/merged/v5_2_soup5050_best.pt"
final_ckpt = "ckpt/v5_5_simpo/step_001200.pt"
best_ckpt = "ckpt/v5_5_simpo/best.pt" if Path("ckpt/v5_5_simpo/best.pt").exists() else final_ckpt
merge_v5(base, 0.5, best_ckpt, 0.5, "ckpt/merged/v5_5_simpo_soup5050_best.pt")
merge_v5(base, 0.5, final_ckpt, 0.5, "ckpt/merged/v5_5_simpo_soup5050_s1200.pt")
EOF_SOUP

cat > "${OUT_DIR}/run_v5_5_simpo.sh" <<EOF_RUN
#!/usr/bin/env bash
set -euo pipefail
cd "$HOME/$1"
export PYTHONPATH=.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

reset_gpu() {
  echo "=== [GPU Cleanup] Restoring 200W limit ==="
  sudo -n nvidia-smi -rgc || true
  sudo -n nvidia-smi -pl 200 || true
}
trap reset_gpu EXIT

# Wait if holdout60 eval is still finishing
while tmux has-session -t lyridiff_d1_holdout60 2>/dev/null; do
  echo "Waiting for lyridiff_d1_holdout60 to finish..."
  sleep 10
done

sudo -n nvidia-smi -pm 1 || true
sudo -n nvidia-smi -pl ${POWER_LIMIT}
if [ "${CORE_LOCK_MAX}" -gt 0 ]; then
  sudo -n nvidia-smi -lgc "210,${CORE_LOCK_MAX}" || true
fi

echo "=== [Step 1/4] Mining on-policy MDLM-SimPO pairs (${MINE_WINDOWS} windows) ==="
if [ ! -f "${PAIRS_PT}" ]; then
  .venv/bin/python -u scripts/mine_simpo_pairs.py \
    --ckpt "${INIT_FROM}" \
    --train-bundle data/v5/bundles/lyrics_train_d4 \
    --ja-tok data/v5/ja_tok_32k/tokenizer.json \
    --en-tok data/v5/en_tok/tokenizer.json \
    --out-pt "${PAIRS_PT}" \
    --num-windows "${MINE_WINDOWS}" \
    --batch-size "${MINE_BATCH}" \
    --steps "${MINE_STEPS}" \
    --k-lines 32 --slot-len 32 --l-src 512 \
    2>&1 | tee -a "${OUT_DIR}/mine.log"
fi
date -Iseconds > "${OUT_DIR}/MINE_DONE"

echo "=== [Step 2/4] Training LyriDiff v5.5 MDLM-SimPO + CE Anchor ==="
.venv/bin/python -u -m lyridiff.v5.train_simpo \
  --init-from "${INIT_FROM}" \
  --init-use-ema \
  --pairs-pt "${PAIRS_PT}" \
  --train-bundle data/v5/bundles/lyrics_train_d4 \
  --val-bundle data/v5/bundles/lyrics_val \
  --en-tok data/v5/en_tok/tokenizer.json \
  --out-dir "${OUT_DIR}" \
  --steps "${STEPS}" \
  --warmup-steps "${WARMUP}" \
  --simpo-accum "${SIMPO_ACCUM}" \
  --ce-accum "${CE_ACCUM}" \
  --ce-batch-size 2 \
  --beta "${BETA}" \
  --gamma "${GAMMA}" \
  --nll-weight "${NLL_WEIGHT}" \
  --cross-lr "${CROSS_LR}" \
  --backbone-lr "${BACKBONE_LR}" \
  --ema-decay 0.995 \
  --ema-every 4 \
  --eval-every 200 \
  --save-every 400 \
  --keep-ckpts 2 \
  --log-every 25 \
  --amp bf16 \
  --grad-ckpt \
  --ema-cpu \
  2>&1 | tee -a "${OUT_DIR}/stdout.log"
date -Iseconds > "${OUT_DIR}/FT_DONE"

echo "=== [Step 3/4] Building v5.5 soups ==="
.venv/bin/python -u "${OUT_DIR}/make_v5_5_soups.py" 2>&1 | tee -a "${OUT_DIR}/stdout.log"

echo "=== [Step 4/4] Evaluating v5.5 candidates on user39 (quality_v2) ==="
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

eval_one "ckpt/v5_5_simpo/best.pt" "v5_5_simpo_best"
eval_one "ckpt/v5_5_simpo/step_001200.pt" "v5_5_simpo_s1200"
eval_one "ckpt/merged/v5_5_simpo_soup5050_best.pt" "v5_5_simpo_soup5050_best"
eval_one "ckpt/merged/v5_5_simpo_soup5050_s1200.pt" "v5_5_simpo_soup5050_s1200"

date -Iseconds > "${OUT_DIR}/EVAL_DONE"
echo "=== V5_5_SIMPO_PIPELINE_DONE ==="
EOF_RUN
chmod +x "${OUT_DIR}/run_v5_5_simpo.sh"

tmux new-session -d -s "${SESSION}" "${OUT_DIR}/run_v5_5_simpo.sh"
sleep 3
tmux ls
EOF_REMOTE
