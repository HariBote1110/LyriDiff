#!/bin/bash
# Usage: run_llamacpp.sh LABEL NP INPUT_JSONL [LIMIT]
set -euo pipefail
LABEL="$1"; NP="$2"; INPUT="$3"; LIMIT="${4:-}"
cd /content
CTX=$((8192 * NP))
/content/llama.cpp/build/bin/llama-server -m /content/models/gemma-4-26B_q4_0-it.gguf \
  --host 127.0.0.1 --port 18080 -ngl 999 -c "$CTX" -np "$NP" --jinja --reasoning off \
  > "/content/${LABEL}_server.log" 2>&1 &
SPID=$!
T0=$(date +%s)
for i in $(seq 1 180); do
  if curl -sf http://127.0.0.1:18080/health >/dev/null 2>&1; then break; fi
  if ! kill -0 "$SPID" 2>/dev/null; then echo "server died"; tail -30 "/content/${LABEL}_server.log"; exit 1; fi
  sleep 2
done
curl -sf http://127.0.0.1:18080/health >/dev/null
echo "load_seconds $(( $(date +%s) - T0 ))"
nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader > "/content/${LABEL}_vram_start.txt"
( while kill -0 "$SPID" 2>/dev/null; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits; sleep 15; done ) > "/content/${LABEL}_gpu.csv" 2>/dev/null &
ARGS=(--base-url http://127.0.0.1:18080 --model gemma --input "$INPUT" --output "/content/out/${LABEL}.jsonl" --concurrency "$NP")
if [ -n "$LIMIT" ]; then ARGS+=(--limit "$LIMIT"); fi
mkdir -p /content/out
python3 /content/repo/corpus_research/tools/translate_client.py "${ARGS[@]}" > "/content/${LABEL}_client.log" 2>&1 || true
tail -1 "/content/${LABEL}_client.log"
kill "$SPID" 2>/dev/null || true
wait "$SPID" 2>/dev/null || true
