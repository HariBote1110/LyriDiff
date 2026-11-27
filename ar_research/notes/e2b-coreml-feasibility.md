# Gemma 4 E2B を Core ML / ANE で動かせるか（2026-11-28 着手）

`markdown/plan.md` 8.10 の決定（配布サイズ目標 約 2.5GB、Gemma 4 E2B を本命）を受けた実現性の確認。0 CU、Mac mini（M4）上。

## 目的 / 仮説

事前に置く仮説と、棄却の条件（計測前に記録）。

| ID | 仮説 | 棄却の条件 |
|---|---|---|
| H1 | E2B のテキストデコーダを、固定 shape・stateful KV キャッシュ（`ct.StateType`、macOS 15）の Core ML に書き出せ、FP16 で PyTorch と一致する | 書き出しが通らない、または固定のプロンプト（歌詞ではない文）で貪欲 64 トークンの一致が 60 トークン未満 |
| H2 | 重みを 4bit（block-wise linear か palettize）にして、M4 の ANE（`CPU_AND_NE`）でデコード 8.3 トークン/秒以上、1 曲（prefill 約 600 + 出力約 500 トークン）が 60 秒以内 | デコードが 8.3 トークン/秒未満、または演算の大半が ANE 以外に落ちる |
| H3 | 層を分割（チャンク化）しなくても ANE に載る | 単一モデルでは ANE で実行されない、またはコンパイルに失敗する（棄却されても H2 はチャンク化で検証を続ける） |
| H4 | 配布物（Core ML の重み + 外に出す埋め込み表）が約 2.5GB 以内に収まる | 品質を保てる量子化の組み合わせで 2.5GB を超える |

H4 の事前の見積もり: Transformer 層 18.5 億を 4bit で約 0.93GB、通常の埋め込み兼 lm_head 4.0 億を 4bit で約 0.2GB、PLE 表 23.5 億は 8bit なら 2.35GB・4bit なら約 1.18GB。PLE を 8bit にすると合計 3.5GB 前後で目標を超える。PLE の 4bit 化の品質が鍵 [未検証]。参考: Google の LiteRT-LM 版 E2B は 2.58GB と公称。

## 前提として分かっていること（読み取り調査、2026-11-28）

構造（`transformers` 5.23.0 の `models/gemma4/modeling_gemma4.py` と E2B の config から）:

- 35 層、hidden 1536、注意ヘッド 8、KV ヘッド 1。sliding 層は head_dim 256、full 層（4, 9, 14, 19, 24, 29, 34）は head_dim 512。sliding_window 512。
- KV 共有: 層 15〜34 は自前の KV を持たず、sliding は層 13、full は層 14 の KV を読む。毎ステップ KV を書くのは層 0〜14 の 15 層だけ（sliding 12、full 3）。層 15〜34 の k_proj / v_proj は checkpoint にあるが使われない。
- FFN 幅は層 0〜14 が 6144、15〜34 が 12288。MoE・AltUp・LAuReL・MatFormer は無い。
- PLE はトークン ID と埋め込み表だけで決まり、隠れ状態に依存しない。モデルの外で `[T, 35, 256]` を作って渡せる。
- RoPE: sliding は theta 1e4 の全次元。full は theta 1e6・proportional・partial 0.25 で、回転するのは次元 0〜63 と 256〜319。
- 最終ロジットは softcap 30。注意のスケールは 1.0（q_norm / k_norm で正規化）。語彙 262,144、lm_head は embed_tokens と共有。

既存の事例（Web 調査。いずれも提供元の自己申告で、こちらでは未計測）:

- Hugging Face のコミュニティ製 Core ML 版（mlboydaisuke/gemma-4-E2B-coreml）は、層を 3 つに分けて ANE に載せ、PLE は INT8 の表として Swift 側で mmap。iPhone 17 Pro の ANE で 34.2 トークン/秒と報告。Mac の ANE の数値は無い。
- 第三者のモデルやコードは取得・実行しない。手順だけを参考にし、書き出しは自前で行う（微調整後のモデルも自前で変換する必要があるため）。
- ANE 以外の比較対象: Google の LiteRT-LM は macOS で GPU のみ（M4 で E2B のデコード 160 トークン/秒と公称）。こちらの実測は LM Studio（MLX 8bit、GPU）で user40 の 1 曲平均 12.8 秒（`stage0-zeroshot-run.md`）。

## 手順（予定）

1. 書き出し向けの PyTorch 実装を自前で作る（`ar_research/tools/coreml/`）。KV 共有、PLE、proportional RoPE を含める。入力は埋め込みと PLE のトークン成分（ホスト側で表を引く）、RoPE の cos / sin、加算マスク、書き込み位置。KV は固定長の state。HF 実装との一致を、縮小した乱数の構成（単体テスト）と実重み（BF16）で確かめる。
2. Core ML に書き出す（prefill 用と 1 トークンのデコード用）。FP16 → 4bit の順。
3. M4 で計測する: 読み込み時間、prefill 時間、デコードのトークン/秒、演算の実行先（`MLComputePlan`）、`CPU_AND_NE` / `CPU_AND_GPU` / `ALL` の比較、貪欲生成の一致。

## 結果

（未計測）
