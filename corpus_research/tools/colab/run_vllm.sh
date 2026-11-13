#!/bin/bash
# Usage: run_vllm.sh LABEL CONCURRENCY INPUT_JSONL [LIMIT] [EXTRA_BODY_JSON]
set -euo pipefail
LABEL="$1"; CONC="$2"; INPUT="$3"; LIMIT="${4:-}"; EXTRA="${5:-}"
cd /content
python3 -m vllm.entrypoints.openai.api_server --model /content/models/gemma-fp8 --served-model-name gemma \
  --host 127.0.0.1 --port 18080 --max-model-len 8192 --gpu-memory-utilization 0.95 \
  > "/content/${LABEL}_server.log" 2>&1 &
SPID=$!
T0=$(date +%s)
for i in $(seq 1 450); do
  if curl -sf http://127.0.0.1:18080/health >/dev/null 2>&1; then break; fi
  if ! kill -0 "$SPID" 2>/dev/null; then echo "server died"; tail -40 "/content/${LABEL}_server.log"; exit 1; fi
  sleep 2
done
curl -sf http://127.0.0.1:18080/health >/dev/null
echo "load_seconds $(( $(date +%s) - T0 ))"
( while kill -0 "$SPID" 2>/dev/null; do nvidia-smi --query-gpu=memory.used,utilization.gpu --format=csv,noheader,nounits; sleep 15; done ) > "/content/${LABEL}_gpu.csv" 2>/dev/null &
ARGS=(--base-url http://127.0.0.1:18080 --model gemma --input "$INPUT" --output "/content/out/${LABEL}.jsonl" --concurrency "$CONC")
if [ -n "$LIMIT" ]; then ARGS+=(--limit "$LIMIT"); fi
if [ -n "$EXTRA" ]; then ARGS+=(--extra-body "$EXTRA"); fi
mkdir -p /content/out
python3 /content/repo/corpus_research/tools/translate_client.py "${ARGS[@]}" > "/content/${LABEL}_client.log" 2>&1 || true
tail -1 "/content/${LABEL}_client.log"
kill "$SPID" 2>/dev/null || true
wait "$SPID" 2>/dev/null || true
