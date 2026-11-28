#!/bin/bash
# usage: run_api.sh DATA_DIR K KEYFILE [DAILY_CAP]
# Translate shard K of DATA_DIR/shards with gemma-4-26b-a4b-it on the Gemini API, across several days.
# Same behaviour as run_v1_api.sh, with every path under DATA_DIR (give an absolute path).
# - Usage is charged to the Pacific quota day in which each attempt is sent. One clock reading gives
#   the day and its deadline (next Pacific midnight minus 60 s, see translate_client.quota_window);
#   the client admits no attempt at or after the deadline, so a pass never crosses a quota day.
# - Never sends more than DAILY_CAP (default 13000, the limit is 14400) per day.
# - A 429 stops the key until the next quota day (no retry through).
# - Songs that ended in an error are sent again in the next pass; at most 6 complete passes.
# Lyric text stays under the data directory (gitignored). The key is only passed as a file path.
cd "$(dirname "$0")/../.." || exit 9
DATA="$1"; K="$2"; KEY="$3"; CAP="${4:-13000}"
IN=$DATA/shards/k$K.jsonl
OUT=$DATA/results/k$K.jsonl
LOG=$DATA/results/k$K.log
USAGE=$DATA/results/k$K.usage
mkdir -p "$DATA/results"
[ -f "$IN" ] || { echo "missing $IN"; exit 9; }

# prints: quota day, deadline epoch, now epoch (all from one clock reading)
window() {
  .venv/bin/python -c "import sys, time; sys.path.insert(0, 'corpus_research/tools'); import translate_client as tc; now = time.time(); d, t = tc.quota_window(now); print(d, t, now)"
}
used_on() { [ -f "$USAGE" ] && awk -v d="$1" '$1==d {s+=$2} END {print s+0}' "$USAGE" || echo 0; }
sleep_until_reset() {
  local s
  s=$(TZ=America/Los_Angeles .venv/bin/python -c "import datetime as d; n=d.datetime.now(); print(int((d.datetime.combine(n.date()+d.timedelta(days=1), d.time(0,10))-n).total_seconds()))")
  echo "$(date '+%F %T') sleeping ${s}s until the next quota day" >> "$LOG"
  /bin/sleep "$s"
}
field() { printf '%s' "$1" | sed -n "s/.*\"$2\": \([0-9]*\).*/\1/p"; }

PASSES=0
while true; do
  read -r DAY DEADLINE NOW < <(window)
  LEFT=$((CAP - $(used_on "$DAY")))
  if [ "$LEFT" -lt 50 ] || awk -v n="$NOW" -v d="$DEADLINE" 'BEGIN {exit !(n >= d)}'; then
    sleep_until_reset; continue
  fi
  .venv/bin/python corpus_research/tools/translate_client.py \
    --base-url https://generativelanguage.googleapis.com/v1beta/openai --endpoint-path /chat/completions \
    --api-key-file "$KEY" --model gemma-4-26b-a4b-it --extra-body '{"reasoning_effort":"minimal"}' \
    --input "$IN" --output "$OUT" \
    --concurrency 4 --timeout 300 --max-retries-429 0 --max-retries-5xx 3 \
    --max-rpm 15 --max-input-tpm 8000 --max-requests "$LEFT" --deadline-epoch "$DEADLINE" --stop-on-429 >> "$LOG" 2>&1
  RC=$?
  SUMMARY=$(tail -1 "$LOG")
  ATT=$(field "$SUMMARY" http_attempts); ERR=$(field "$SUMMARY" errors); NS=$(field "$SUMMARY" not_sent); TRIED=$(field "$SUMMARY" attempted)
  if [ -z "$ATT" ]; then echo "$(date '+%F %T') unexpected output, rc=$RC" >> "$LOG"; echo "shard $K: unexpected output"; exit 4; fi
  echo "$DAY $ATT" >> "$USAGE"
  echo "$(date '+%F %T') pass done day=$DAY rc=$RC attempted=$TRIED errors=$ERR not_sent=$NS http_attempts=$ATT" >> "$LOG"
  if [ "$RC" -eq 3 ]; then sleep_until_reset; continue; fi
  if [ "$RC" -ne 0 ]; then echo "shard $K: client failed rc=$RC"; exit 5; fi
  if [ "${NS:-0}" -gt 0 ]; then continue; fi          # cap or deadline reached: the loop top sleeps
  PASSES=$((PASSES + 1))
  if [ "${ERR:-0}" -eq 0 ] || [ "$PASSES" -ge 6 ]; then
    echo "shard $K finished: passes=$PASSES remaining_errors=${ERR:-0}"; exit 0
  fi
done
