#!/bin/bash
# Check that the stored key works by listing the available models.
# The key is sent only in a request header to the Gemini API and is never printed.
set -euo pipefail
FILE="$HOME/.config/lyridiff/gemini_api_key"
if [ ! -s "$FILE" ]; then
  echo "キーがありません。先に scripts/set_gemini_key.sh を実行してください。" >&2
  exit 1
fi
curl -sS -H "x-goog-api-key: $(cat "$FILE")" \
  "https://generativelanguage.googleapis.com/v1beta/models?pageSize=1000" \
  | python3 -c '
import json, sys
d = json.load(sys.stdin)
if "error" in d:
    print("エラー:", d["error"].get("code"), d["error"].get("status"), d["error"].get("message", "")[:200])
    sys.exit(1)
models = d.get("models", [])
print("利用できるモデル:", len(models))
for m in models:
    name = m.get("name", "")
    if "gemma" in name.lower():
        print(" ", name, "| 入力上限", m.get("inputTokenLimit"), "| 出力上限", m.get("outputTokenLimit"), "|", ",".join(m.get("supportedGenerationMethods", [])))
'
