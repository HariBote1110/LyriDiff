# ar_research/tools/coreml

Gemma 4 E2B のテキストデコーダ 1 ステップを、Core ML 書き出しに向けて PyTorch で再実装したもの（Core ML 変換は含まない）。

- `e2b_step.py`: `E2BStep`。固定長 KV キャッシュ（登録バッファ）を持つ 1 ステップの forward。HF のモジュールを参照し、コピーはしない。
- `host.py`: 埋め込み・RoPE 表・マスク・貪欲生成など、グラフの外に置くホスト側ヘルパー。
- `test_e2b_step.py`: 小さな乱数構成で HF `Gemma4ForCausalLM` と一致を確かめる単体テスト。実行: `.venv/bin/python -m pytest ar_research/tools/coreml -q`
- `check_real_parity.py`: 実重み（`google/gemma-4-E2B`、BF16、ローカルキャッシュのみ）で貪欲 32 トークンを HF と比べる。pytest ではない。実行: `.venv/bin/python ar_research/tools/coreml/check_real_parity.py`（重みに約 10 GB 使う）
