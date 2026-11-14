#!/bin/bash
# usage: run_v1_api.sh K KEYFILE [DAILY_CAP]
# Translate shard K of the v1 songs with gemma-4-26b-a4b-it on the Gemini API, across several days.
# - Counts every HTTP attempt per Pacific day (the quota day) in data/v1/results/k$K.usage and never
#   sends more than DAILY_CAP (default 13000, the limit is 14400) per day.
# - A 429 stops the key until the next quota day (no retry through).
# - Songs that ended in an error are sent again in the next pass; at most 6 complete passes.
# Lyric text stays under data/ (gitignored). The key is only passed as a file path.
cd "$(dirname "$0")/../.." || exit 9
K="$1"; KEY="$2"; CAP="${3:-13000}"
IN=data/v1/shards/k$K.jsonl
OUT=data/v1/results/k$K.jsonl
LOG=data/v1/results/k$K.log
USAGE=data/v1/results/k$K.usage
mkdir -p data/v1/results
[ -f "$IN" ] || { echo "missing $IN"; exit 9; }

pacific_day() { TZ=America/Los_Angeles date +%Y-%m-%d; }
used_today() { [ -f "$USAGE" ] && awk -v d="$(pacific_day)" '$1==d {s+=$2} END {print s+0}' "$USAGE" || echo 0; }
sleep_until_reset() {
  local s
  s=$(TZ=America/Los_Angeles .venv/bin/python -c "import datetime as d; n=d.datetime.now(); print(int((d.datetime.combine(n.date()+d.timedelta(days=1), d.time(0,10))-n).total_seconds()))")
  echo "$(date '+%F %T') sleeping ${s}s until the next quota day" >> "$LOG"
  /bin/sleep "$s"
}
field() { printf '%s' "$1" | sed -n "s/.*\"$2\": \([0-9]*\).*/\1/p"; }

PASSES=0
while true; do
  LEFT=$((CAP - $(used_today)))
  if [ "$LEFT" -lt 50 ]; then sleep_until_reset; continue; fi
  DAY=$(pacific_day)
  .venv/bin/python corpus_research/tools/translate_client.py \
    --base-url https://generativelanguage.googleapis.com/v1beta/openai --endpoint-path /chat/completions \
    --api-key-file "$KEY" --model gemma-4-26b-a4b-it --extra-body '{"reasoning_effort":"minimal"}' \
    --input "$IN" --output "$OUT" \
    --concurrency 4 --timeout 300 --max-retries-429 0 --max-retries-5xx 3 \
    --max-rpm 15 --max-input-tpm 8000 --max-requests "$LEFT" --stop-on-429 >> "$LOG" 2>&1
  RC=$?
  SUMMARY=$(tail -1 "$LOG")
  ATT=$(field "$SUMMARY" http_attempts); ERR=$(field "$SUMMARY" errors); NS=$(field "$SUMMARY" not_sent); TRIED=$(field "$SUMMARY" attempted)
  if [ -z "$ATT" ]; then echo "$(date '+%F %T') unexpected output, rc=$RC" >> "$LOG"; echo "shard $K: unexpected output"; exit 4; fi
  echo "$DAY $ATT" >> "$USAGE"
  echo "$(date '+%F %T') pass done rc=$RC attempted=$TRIED errors=$ERR not_sent=$NS http_attempts=$ATT" >> "$LOG"
  if [ "$RC" -eq 3 ]; then sleep_until_reset; continue; fi
  if [ "$RC" -ne 0 ]; then echo "shard $K: client failed rc=$RC"; exit 5; fi
  if [ "${NS:-0}" -gt 0 ]; then continue; fi          # daily cap reached: the loop top sleeps
  PASSES=$((PASSES + 1))
  if [ "${ERR:-0}" -eq 0 ] || [ "$PASSES" -ge 6 ]; then
    echo "shard $K finished: passes=$PASSES remaining_errors=${ERR:-0}"; exit 0
  fi
done
