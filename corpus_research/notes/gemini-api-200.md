# Gemini API の Gemma 4 26B で試行 200 曲を訳す

## 目的 / 仮説

v1 コーパス（5 万曲）の生成に、Colab L4 と Mac mini に加えて Gemini API を実行経路として使えるかを確かめる。
入力は試行と同じ 200 曲（`data/pilot/songs_200.jsonl`）、プロンプトも同じ（`teacher_research/tools/prompt.py`）。
比較相手は L4 + llama.cpp（Q4 量子化、16 並列）の結果 `data/pilot/results/a_l4_np16.jsonl`。

実行前に書いた仮説と、棄却の条件:

| 番号 | 仮説 | 棄却の条件 |
| :--- | :--- | :--- |
| G1 | 拒否・安全フィルターによる遮断は 0 件 | 1 件でも拒否、または `finish_reason` が遮断を示す応答がある |
| G2 | 使える曲（行数一致、または項目数一致で位置対応が取れる曲）の割合は L4 の同じ 200 曲と同等以上 | L4 より 2 ポイント以上低い |
| G3 | 並列数を上げれば L4 の 1,174 曲/時を超えられる | 429（レート制限）で頭打ちになり 1,174 曲/時に届かない |
| G4 | L4（Q4）の訳との行単位の一致率は、L4 同士の並列数違いの一致率（71〜74%）と同程度 | 50% を下回る（量子化なしの重みで訳が大きく変わる） |

料金は不明のため仮説を置かず、トークン数だけを記録する。

## 事前に確かめたこと（2026-11-13）

- `scripts/check_gemini_key.sh` で `models/gemma-4-26b-a4b-it` と `models/gemma-4-31b-it` の提供を確認した（入力 262,144 トークン、出力 32,768 トークン）。
- OpenAI 互換の口（`https://generativelanguage.googleapis.com/v1beta/openai/chat/completions`）は system ロールを受け付ける。
- 何も指定しないと思考文（`<thought>` で始まる）が本文に出て、`max_tokens` を使い切る（自作の 3 行で 512 トークンを消費し、訳は 0 行）。
- 思考を止める指定の結果（自作の 3 行、1 回ずつ）:

| 指定 | 結果 |
| :--- | :--- |
| `reasoning_effort: "none"` | HTTP 400「Thinking budget is not supported for this model.」 |
| `extra_body.google.thinking_config.thinking_budget: 0` | 同じ HTTP 400 |
| ネイティブの口で `thinkingConfig.thinkingBudget: 0` | 同じ HTTP 400 |
| `reasoning_effort: "minimal"` | HTTP 200、2.6 秒、思考文なし、出力 36 トークン、番号付き 3 行 |

  本番は `reasoning_effort: "minimal"` を使う。長い曲でも思考文が出ないかは 200 曲で確かめる。

## 環境

（実行後に記入）

## 手順

（実行後に記入）

## 結果

（実行後に記入）

## 結論

（実行後に記入）
