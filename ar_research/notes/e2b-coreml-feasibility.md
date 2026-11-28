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

## 環境

- Mac mini（Apple M4、RAM 34GB）、macOS（2026-11-28 時点のもの）。Python 3.12.13、torch 2.10.0、transformers 5.23.0、coremltools 9.0。
- 重み: `google/gemma-4-E2B`（base、HF キャッシュの BF16）。テキスト部分のみ。BF16 → FP16 にキャストして変換。
- 道具: `ar_research/tools/coreml/`（`e2b_step.py`・`host.py`・`check_real_parity.py`・`export_coreml.py`・`bench_coreml.py`・`run_matrix.sh`）。成果物は `/Volumes/ExtendSSD-W/LyriDiff/coreml_e2b/`。生データは `raw/e2b_coreml_matrix.json`。

## 結果

### 1. 書き出し向け PyTorch 実装（2026-11-28）

- 縮小した乱数の構成（7 層、KV 共有・proportional RoPE・PLE・FFN 幅 2 倍の層あり、窓 4）で、HF 実装との最大絶対誤差は fp32 で 1.9e-6〜2.8e-6。1 トークンずつ、64 トークンまとめて、末尾を詰めた場合、窓の境界を越えた位置のいずれも同じ（窓を無効にした対照では 1.40 の差が出る）。
- 実重み（BF16、CPU）: 固定の英文プロンプト 72 トークンに続く貪欲 32 トークンが、HF の `generate` と 32/32 一致。ピーク RSS 9.78GB。
- 窓の規則（HF）: 位置 q から見えるキーは q−511〜q の 512 個（`masking_utils.py:88-95, 130-134`）。

### 2. Core ML 変換と M4 での計測（2026-11-28）

条件: キャッシュ長 L = 2048、decode（T=1）と prefill（T=64）を別モデル、compute_precision FP16。decode は 50 回の中央値（5 回の慣らし後）、prefill は 10 回の中央値。「1 曲の推定」は 10 × prefill + 500 × decode の推定値で、実測ではない。

| 重み | 実行先の指定 | decode パッケージ | decode 中央値 / p90（ms） | トークン/秒 | prefill T=64（ms） | 実際の実行先（非 const の 4,611 演算） | 1 曲の推定（s） | 貪欲一致 /32 |
|---|---|---|---|---|---|---|---|---|
| fp16 | CPU_AND_NE | 4.56GB | 81.3 / 87.6 | 12.3 | 182 | **全て CPU** | 42.5 | 32 |
| fp16 | CPU_AND_GPU | 4.56GB | 113.5 / 126.8 | 8.8 | 165 | 全て GPU | 58.4 | 32 |
| fp16 | CPU_ONLY | 4.56GB | — | — | — | — | — | 32 |
| int8 | CPU_AND_NE | 2.28GB | 82.3 / 84.6 | 12.2 | 186 | **全て CPU** | 43.0 | 32 |
| int8 | CPU_AND_GPU | 2.28GB | 90.4 / 94.3 | 11.1 | 156 | 全て GPU | 46.8 | **0** |
| int4b32 | CPU_AND_NE | 1.28GB | 失敗 | — | 失敗 | — | — | 失敗 |
| int4b32 | CPU_AND_GPU | 1.28GB | 78.7 / 94.4 | 12.7 | 133 | 全て GPU | 40.7 | **1** |

- 変換時のピーク RSS 16.9GB。読み込み（初回、コンパイル込み）は 7.6〜51.3 秒。
- **ANE に載った演算は 0。** `CPU_AND_NE` を指定しても全演算が CPU に配置された。書き出しの終了時に一度 `MILCompilerForANE error: failed to compile ANE model using ANEF. Error=_ANECompiler : ANECCompile() FAILED.` が出ており、ANE 向けのコンパイルが失敗して CPU に黙って落ちたと見られる（どの部分が原因かは未特定）。
- int4b32 の `CPU_AND_NE` は読み込み後に `This model was not loaded or compiled with the Core ML Framework.`（`Cannot get state`）で全段失敗。
- 変換上の発見: `index_copy_` は変換できない。スライスのビューへの書き込みは変換されても state が更新されない。ルートバッファへの `index_put_((slot, 0, pos), kv)` で state が更新される。fp16 では BOS 位置の残差の二乗が 65,504 を超えて RMSNorm が NaN になるため、最大値で割ってから二乗する RMSNorm（数学的に同値）に置き換えた。

### 仮説の判定

| ID | 判定 | 根拠 |
|---|---|---|
| H1 | **採択**（32 トークンで確認。事前に置いた 64 トークンでは未確認） | fp16 の Core ML が CPU・GPU とも HF と 32/32 一致 |
| H2 | **未検証** | ANE で一度も実行できていない。`CPU_AND_NE` の数値は CPU の数値 |
| H3 | **単一モデルでは不成立**（棄却ではなく、原因未特定のまま保留） | 単一モデルは ANE 向けにコンパイルできず CPU に落ちた。容量・演算・形のどれが原因かは切り分けていない |
| H4 | **未検証** | 4bit の品質が GPU で崩れた（1/32）。CPU での 4bit の品質は失敗で測れていない |

### 読み取れること [未検証を含む]

- ANE が使えなくても、CPU（fp16 / int8）の推定は 1 曲 43 秒前後で、1 分の予算に収まる見込み。ただし CPU を使い切る（電力・発熱・他の処理への影響は未計測）。
- int8 は CPU では 32/32 なのに GPU では 0/32。量子化そのものの品質ではなく、GPU 側の数値（fp16 の溢れなど）の問題の可能性が高い [未検証]。int4b32 の GPU 1/32 も同じ原因かどうかは切り分けていない。

### 3. 部品ごとの ANE 配置の切り分けと CPU での量子化品質（2026-11-28）

条件: 実重み、L = 2048、T = 1、fp16、`CPU_AND_NE` で読み込んで `MLComputePlan` を確認。遅延は 30 回の中央値。生データは `raw/e2b_ane_bisect.json`・`raw/e2b_quant_quality.json`、道具は `bisect_ane.py`・`quant_quality.py`。

| 部品 | 変種 | ANE 向けコンパイル | NE / GPU / CPU（非 const の演算数） | 遅延 NE 指定 / CPU のみ（ms） |
|---|---|---|---|---|
| C1 層 0（sliding、KV を書く） | 基本（state あり） | 失敗（-14） | — | — / 1.37 |
| C1 | state なし（KV を入出力、中で index_put） | 失敗 | — | — |
| C1 | キャッシュ長 512 | 失敗 | — | — |
| C1 | **書き込みなし**（新しい k/v を出力するだけ、書き込みはホスト側） | **成功** | **149 / 0 / 0** | 1.71 / 1.93 |
| C2 層 4（full、KV を書く） | 基本・state なし・注意を 256×2 に分割・長さ 512 | 全て失敗 | — | — / 1.77 |
| C3 層 15（sliding、共有、読むだけ） | 基本 | 成功 | 112 / 0 / 0 | 2.17 / 2.03 |
| C4 層 19（full、共有、読むだけ） | 基本 | 成功 | 112 / 0 / 0 | 2.41 / 2.31 |
| C5 最終 norm + lm_head + softcap | 基本・語彙を 4 / 8 分割 | 成功（ただし全て CPU） | 0 / 0 / 17 | 8.79 / 8.97 |
| C6 PLE の文脈部分 | 基本 | 成功（全て CPU） | 0 / 0 / 18 | 0.38 / 0.37 |
| C7 層 0〜7 | 基本・state なし・長さ 512 | 全て失敗 | — | — / 17.1 |

- **事実**: ANE を拒んでいたのは KV キャッシュへの書き込みの演算（state 更新、index_put / scatter）。書き込みをホスト側に出した C1 は、全演算が ANE に載った。読むだけの共有層も載る。
- **未確認**: 書き込みなしの変種を C2（full 層）と C7（層のまとまり）には当てていない（2026-11-28 の範囲縮小で中止）。層全体を ANE に載せたときの速さは測っていない。C1 の 1 層では ANE 1.71 ms 対 CPU 1.93 ms で、ほぼ差がない。
- lm_head（語彙 262,144）と PLE の文脈部分は、分割しても CPU に落ちた。

CPU での量子化品質（貪欲 32 トークン、HF bf16 が基準）: int8 は 32/32、int4b32（linear、ブロック 32）は 1/32（index 1 から不一致。エラーではなく品質の崩れ）。前回 GPU で int8 が 0/32 だったのは GPU 側の数値の問題で、int4b32 の崩れは量子化方式そのものの問題。4bit パレット化と、PLE・埋め込み表の量子化品質は範囲縮小で測っていない。表のサイズ（ブロック 32、fp16 スケール込みの計算値）: PLE は int8 2.50GB・int4 1.32GB、埋め込みは int8 0.43GB・int4 0.23GB。

既知の不具合（未修正）: `e2b_step.SafeRMSNorm` は fp16 で max|x| が約 2e-4 未満だと二乗が 0 に丸められ、出力が 0 になる。実重みでの影響は未確認。

### 方針の決定（2026-11-28）

ユーザーの判断で、ANE は必須、公開 API で AR を ANE に載せる道は実用にならないとして、E2B の端末実行は止めた（`markdown/plan.md` 8.10）。上の「書き込みをホスト側に出すと 1 層は ANE に載る」は、その判断の後に出た結果。層全体での速さは測っていない。

## 次の一手 / 未検証事項

1. ANE に載らない原因の切り分け: sliding 層 1 つ、full 層 1 つ（head_dim 512）、共有層 1 つ、lm_head（語彙 262,144）を別々に書き出し、それぞれが ANE に配置されるかを `MLComputePlan` で見る。
2. 載る部品が分かったら、層をまとまりに分ける（コミュニティ版の 3 分割を参考）。
3. 4bit の品質を CPU で測り、GPU の数値問題と切り分ける。PLE 表の 4bit 化の品質も別に測る（H4）。
4. 実際の曲で時間を測る（推定ではなく）。
