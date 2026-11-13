#!/bin/bash
# Store the Gemini API key outside the repository.
# The key is read without echo and is never printed or placed in shell history.
set -euo pipefail
DIR="$HOME/.config/lyridiff"
FILE="$DIR/gemini_api_key"
mkdir -p "$DIR"
chmod 700 "$DIR"
printf 'Gemini API キーを貼り付けて Enter を押してください（画面には表示されません）: '
IFS= read -rs KEY
printf '\n'
KEY="$(printf '%s' "$KEY" | tr -d '[:space:]')"
if [ -z "$KEY" ]; then
  echo "キーが空です。何も保存していません。" >&2
  exit 1
fi
umask 077
printf '%s' "$KEY" > "$FILE"
chmod 600 "$FILE"
echo "保存しました: $FILE（${#KEY} 文字、所有者のみ読み取り可）"
