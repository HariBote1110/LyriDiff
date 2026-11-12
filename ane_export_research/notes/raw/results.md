# 計測結果（自動生成: tools/collect.py）

単位: 時間は ms、サイズは bytes（mlpackage はディレクトリ合計）。遅延は `median / p10 / p90 / min`、30 回計測の pass 1（初回プロセス）。

## 1. パラメータ数・成果物サイズ・変換時間

| 構成 | enc params | dec params | unique total | CoreML enc bytes | CoreML dec bytes | ONNX enc bytes | ONNX dec bytes | CoreML enc wall s | CoreML dec wall s | ONNX enc wall s | ONNX dec wall s | ONNX method (enc/dec) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| s130_ane_logits | 50,186,240 | 99,434,240 | 129,140,480 | 100368437 | 239836669 | 200831224 | 398058523 | 3.62 | 8.84 | 2.47 | 2.76 | dynamo / dynamo |
| s195_ane_logits | 81,477,120 | 138,195,456 | 195,096,576 | 162919556 | 325493503 | 325966241 | 552986659 | 5.29 | 11.17 | 3.15 | 3.4 | dynamo / dynamo |
| s400_ane_logits | 133,801,984 | 301,778,944 | 402,812,928 | 267517572 | 668870399 | 535159234 | 1207075317 | 7.09 | 20.33 | 3.85 | 5.02 | dynamo / dynamo |
| s195_ane_argmax | 81,477,120 | 138,195,456 | 195,096,576 | 162919556 | 325494837 | 325966241 | 552989481 | 5.65 | 11.96 | 3.95 | 3.27 | dynamo / dynamo |
| s195_plain_logits | 81,477,120 | 138,195,456 | 195,096,576 | 162868474 | 276284246 | 325999796 | 553033116 | 4.79 | 9.15 | 4.32 | 5.77 | dynamo / dynamo |

失敗の詳細は各 meta.json の `error` を参照。

## 2. PyTorch との一致（parity）

encoder は memory の最大絶対誤差。denoiser は PyTorch の memory を入力に与えた上での比較。

| 構成 | 対象 | ランタイム | 結果 |
|---|---|---|---|
| s130_ane_logits | encoder | coreml_cpu_only | max abs diff 5.96e-02, mean abs diff 9.57e-03 |
| s130_ane_logits | encoder | onnxruntime_cpu | max abs diff 7.23e-06, mean abs diff 1.15e-06 |
| s130_ane_logits | denoiser | coreml_cpu_only | max abs diff 3.29e-02, argmax 一致率 1.0000 (256 位置) |
| s130_ane_logits | denoiser | onnxruntime_cpu | max abs diff 3.81e-06, argmax 一致率 1.0000 (256 位置) |
| s195_ane_logits | encoder | coreml_cpu_only | max abs diff 6.08e-02, mean abs diff 9.88e-03 |
| s195_ane_logits | encoder | onnxruntime_cpu | max abs diff 7.25e-06, mean abs diff 1.20e-06 |
| s195_ane_logits | denoiser | coreml_cpu_only | max abs diff 4.08e-02, argmax 一致率 1.0000 (256 位置) |
| s195_ane_logits | denoiser | onnxruntime_cpu | max abs diff 4.77e-06, argmax 一致率 1.0000 (256 位置) |
| s400_ane_logits | encoder | coreml_cpu_only | max abs diff 7.51e-02, mean abs diff 1.16e-02 |
| s400_ane_logits | encoder | onnxruntime_cpu | max abs diff 8.76e-06, mean abs diff 1.42e-06 |
| s400_ane_logits | denoiser | coreml_cpu_only | max abs diff 5.07e-02, argmax 一致率 1.0000 (256 位置) |
| s400_ane_logits | denoiser | onnxruntime_cpu | max abs diff 6.44e-06, argmax 一致率 1.0000 (256 位置) |
| s195_ane_argmax | encoder | coreml_cpu_only | max abs diff 6.08e-02, mean abs diff 9.88e-03 |
| s195_ane_argmax | encoder | onnxruntime_cpu | max abs diff 7.25e-06, mean abs diff 1.20e-06 |
| s195_ane_argmax | denoiser | coreml_cpu_only | token 一致率 1.0000 (256 位置), confidence 最大絶対誤差 5.70e-06 |
| s195_ane_argmax | denoiser | onnxruntime_cpu | token 一致率 1.0000 (256 位置), confidence 最大絶対誤差 6.98e-10 |
| s195_plain_logits | encoder | coreml_cpu_only | max abs diff 4.89e-02, mean abs diff 8.24e-03 |
| s195_plain_logits | encoder | onnxruntime_cpu | max abs diff 6.91e-06, mean abs diff 1.21e-06 |
| s195_plain_logits | denoiser | coreml_cpu_only | max abs diff 3.89e-02, argmax 一致率 1.0000 (256 位置) |
| s195_plain_logits | denoiser | onnxruntime_cpu | max abs diff 4.17e-06, argmax 一致率 1.0000 (256 位置) |

## 3. ロード時間（ms）

| 構成 | 対象 | compute units | load pass1 | load pass2 |
|---|---|---|---:|---:|
| s130_ane_logits | encoder | CPU_ONLY | 293.1 | 299.6 |
| s130_ane_logits | encoder | CPU_AND_NE | 1165.2 | 1160.2 |
| s130_ane_logits | encoder | CPU_AND_GPU | 448.7 | 380.6 |
| s130_ane_logits | encoder | ALL | 1147.0 | 1181.6 |
| s130_ane_logits | denoiser | CPU_ONLY | 844.3 | 892.2 |
| s130_ane_logits | denoiser | CPU_AND_NE | 3699.5 | 4476.8 |
| s130_ane_logits | denoiser | CPU_AND_GPU | 1025.3 | 861.5 |
| s130_ane_logits | denoiser | ALL | 3767.7 | 3763.7 |
| s195_ane_logits | encoder | CPU_ONLY | 440.6 | 516.0 |
| s195_ane_logits | encoder | CPU_AND_NE | 1768.1 | 1998.7 |
| s195_ane_logits | encoder | CPU_AND_GPU | 709.7 | 661.9 |
| s195_ane_logits | encoder | ALL | 1828.3 | 1940.8 |
| s195_ane_logits | denoiser | CPU_ONLY | 1476.9 | 1427.4 |
| s195_ane_logits | denoiser | CPU_AND_NE | 5131.8 | 4741.9 |
| s195_ane_logits | denoiser | CPU_AND_GPU | 1415.1 | 1461.1 |
| s195_ane_logits | denoiser | ALL | 4488.1 | 4715.7 |
| s400_ane_logits | encoder | CPU_ONLY | 649.9 | 959.0 |
| s400_ane_logits | encoder | CPU_AND_NE | 2795.1 | 2407.0 |
| s400_ane_logits | encoder | CPU_AND_GPU | 1183.2 | 928.9 |
| s400_ane_logits | encoder | ALL | 2518.1 | 2287.8 |
| s400_ane_logits | denoiser | CPU_ONLY | 2491.7 | 2078.2 |
| s400_ane_logits | denoiser | CPU_AND_NE | 7121.8 | 9133.1 |
| s400_ane_logits | denoiser | CPU_AND_GPU | 2259.2 | 2629.3 |
| s400_ane_logits | denoiser | ALL | 9030.0 | 10003.9 |
| s195_ane_argmax | encoder | CPU_ONLY | 744.9 | 839.8 |
| s195_ane_argmax | encoder | CPU_AND_NE | 1905.7 | 1994.6 |
| s195_ane_argmax | encoder | CPU_AND_GPU | 829.6 | 980.5 |
| s195_ane_argmax | encoder | ALL | 2622.0 | 2224.4 |
| s195_ane_argmax | denoiser | CPU_ONLY | 1599.7 | 1640.0 |
| s195_ane_argmax | denoiser | CPU_AND_NE | 5432.4 | 5601.7 |
| s195_ane_argmax | denoiser | CPU_AND_GPU | 1634.4 | 1649.1 |
| s195_ane_argmax | denoiser | ALL | 5808.2 | 5943.3 |
| s195_plain_logits | encoder | CPU_ONLY | 728.5 | 757.2 |
| s195_plain_logits | encoder | CPU_AND_NE | 1837.9 | 2093.0 |
| s195_plain_logits | encoder | CPU_AND_GPU | 1004.5 | 764.3 |
| s195_plain_logits | encoder | ALL | 2049.3 | 1868.7 |
| s195_plain_logits | denoiser | CPU_ONLY | 1466.8 | 1426.3 |
| s195_plain_logits | denoiser | CPU_AND_NE | 4095.3 | 4347.7 |
| s195_plain_logits | denoiser | CPU_AND_GPU | 1588.9 | 1414.3 |
| s195_plain_logits | denoiser | ALL | 4487.1 | 4238.2 |

## 4. 推論遅延（ms、median / p10 / p90 / min、pass 1）

| 構成 | 対象 | compute units | 結果 | pass 2 median |
|---|---|---|---|---:|
| s130_ane_logits | encoder | CPU_ONLY | 6.40 / 6.22 / 6.76 / 6.17 | 6.57 |
| s130_ane_logits | encoder | CPU_AND_NE | 2.24 / 2.05 / 2.56 / 2.04 | 2.14 |
| s130_ane_logits | encoder | CPU_AND_GPU | 6.42 / 6.27 / 8.68 / 6.23 | 7.32 |
| s130_ane_logits | encoder | ALL | 2.09 / 2.06 / 2.21 / 2.04 | 2.12 |
| s130_ane_logits | denoiser | CPU_ONLY | 30.07 / 29.02 / 31.80 / 28.74 | 29.86 |
| s130_ane_logits | denoiser | CPU_AND_NE | 10.16 / 10.05 / 10.51 / 10.03 | 11.87 |
| s130_ane_logits | denoiser | CPU_AND_GPU | 25.37 / 24.92 / 25.81 / 24.22 | 25.66 |
| s130_ane_logits | denoiser | ALL | 9.98 / 9.87 / 10.36 / 9.77 | 9.94 |
| s195_ane_logits | encoder | CPU_ONLY | 11.97 / 11.43 / 13.71 / 11.18 | 12.44 |
| s195_ane_logits | encoder | CPU_AND_NE | 3.66 / 3.61 / 3.98 / 3.59 | 3.63 |
| s195_ane_logits | encoder | CPU_AND_GPU | 11.39 / 11.27 / 11.57 / 11.22 | 11.61 |
| s195_ane_logits | encoder | ALL | 3.59 / 3.57 / 3.64 / 3.57 | 3.90 |
| s195_ane_logits | denoiser | CPU_ONLY | 38.76 / 37.21 / 42.55 / 35.67 | 36.44 |
| s195_ane_logits | denoiser | CPU_AND_NE | 12.78 / 12.37 / 13.51 / 12.25 | 12.59 |
| s195_ane_logits | denoiser | CPU_AND_GPU | 32.47 / 31.94 / 34.46 / 31.65 | 33.21 |
| s195_ane_logits | denoiser | ALL | 12.35 / 12.25 / 12.52 / 12.17 | 12.48 |
| s400_ane_logits | encoder | CPU_ONLY | 20.68 / 19.97 / 31.12 / 19.74 | 19.47 |
| s400_ane_logits | encoder | CPU_AND_NE | 7.89 / 7.77 / 8.03 / 7.74 | 7.82 |
| s400_ane_logits | encoder | CPU_AND_GPU | 20.04 / 19.55 / 21.00 / 19.40 | 20.28 |
| s400_ane_logits | encoder | ALL | 7.80 / 7.75 / 7.93 / 7.74 | 7.77 |
| s400_ane_logits | denoiser | CPU_ONLY | 69.12 / 67.07 / 78.75 / 66.88 | 66.91 |
| s400_ane_logits | denoiser | CPU_AND_NE | 26.44 / 26.28 / 26.75 / 26.24 | 26.54 |
| s400_ane_logits | denoiser | CPU_AND_GPU | 61.54 / 61.10 / 62.42 / 60.69 | 62.29 |
| s400_ane_logits | denoiser | ALL | 26.50 / 26.25 / 26.94 / 26.15 | 26.97 |
| s195_ane_argmax | encoder | CPU_ONLY | 11.53 / 11.23 / 12.08 / 11.19 | 11.37 |
| s195_ane_argmax | encoder | CPU_AND_NE | 3.62 / 3.59 / 3.67 / 3.56 | 3.61 |
| s195_ane_argmax | encoder | CPU_AND_GPU | 11.48 / 11.35 / 11.95 / 11.30 | 11.49 |
| s195_ane_argmax | encoder | ALL | 4.15 / 3.94 / 6.55 / 3.87 | 3.98 |
| s195_ane_argmax | denoiser | CPU_ONLY | 35.79 / 34.76 / 38.25 / 34.65 | 35.79 |
| s195_ane_argmax | denoiser | CPU_AND_NE | 14.48 / 13.68 / 15.98 / 13.36 | 14.14 |
| s195_ane_argmax | denoiser | CPU_AND_GPU | 38.15 / 37.04 / 40.63 / 36.70 | 38.70 |
| s195_ane_argmax | denoiser | ALL | 13.96 / 13.53 / 15.57 / 13.26 | 14.52 |
| s195_plain_logits | encoder | CPU_ONLY | 14.02 / 12.52 / 21.50 / 12.23 | 12.53 |
| s195_plain_logits | encoder | CPU_AND_NE | 3.52 / 3.45 / 3.72 / 3.41 | 3.48 |
| s195_plain_logits | encoder | CPU_AND_GPU | 11.92 / 11.32 / 12.62 / 11.23 | 11.97 |
| s195_plain_logits | encoder | ALL | 3.55 / 3.46 / 3.78 / 3.44 | 3.40 |
| s195_plain_logits | denoiser | CPU_ONLY | 34.98 / 32.76 / 39.72 / 32.53 | 32.54 |
| s195_plain_logits | denoiser | CPU_AND_NE | 11.97 / 11.75 / 12.55 / 11.66 | 11.89 |
| s195_plain_logits | denoiser | CPU_AND_GPU | 30.50 / 30.26 / 31.37 / 30.13 | 31.35 |
| s195_plain_logits | denoiser | ALL | 11.96 / 11.82 / 12.09 / 11.75 | 11.95 |

## 5. CPU_AND_NE の compute plan（演算数、main のトップレベル）

| 構成 | 対象 | 演算総数 | NeuralEngine | GPU | CPU | 使用情報なし(const 等) | 状態 |
|---|---|---:|---:|---:|---:|---:|---|
| s130_ane_logits | encoder | 590 | 196 | 0 | 7 | 387 | ok |
| s130_ane_logits | denoiser | 1875 | 626 | 0 | 7 | 1242 | ok |
| s195_ane_logits | encoder | 774 | 258 | 0 | 7 | 509 | ok |
| s195_ane_logits | denoiser | 1875 | 626 | 0 | 7 | 1242 | ok |
| s400_ane_logits | encoder | 774 | 258 | 0 | 7 | 509 | ok |
| s400_ane_logits | denoiser | 2483 | 830 | 0 | 7 | 1646 | ok |
| s195_ane_argmax | encoder | 774 | 258 | 0 | 7 | 509 | ok |
| s195_ane_argmax | denoiser | 1884 | 628 | 0 | 8 | 1248 | ok |
| s195_plain_logits | encoder | 400 | 186 | 0 | 7 | 207 | ok |
| s195_plain_logits | denoiser | 1024 | 496 | 0 | 7 | 521 | ok |

## 6. onnxruntime CPUExecutionProvider（denoiser、ms）

| 構成 | pass | load ms | median / p10 / p90 / min |
|---|---:|---:|---|
| s130_ane_logits | 1 | 162.7 | 107.18 / 93.42 / 180.87 / 84.64 |
| s130_ane_logits | 2 | 50.1 | 99.08 / 91.32 / 140.03 / 87.03 |
| s195_ane_logits | 1 | 202.9 | 121.42 / 115.45 / 133.59 / 112.88 |
| s195_ane_logits | 2 | 61.5 | 119.17 / 115.76 / 137.93 / 112.40 |
| s400_ane_logits | 1 | 307.1 | 323.53 / 298.91 / 368.20 / 294.42 |
| s400_ane_logits | 2 | 121.2 | 327.53 / 293.18 / 382.50 / 290.44 |
| s195_ane_argmax | 1 | 260.3 | 166.72 / 153.61 / 205.25 / 140.47 |
| s195_ane_argmax | 2 | 73.4 | 168.20 / 156.39 / 188.07 / 154.11 |
| s195_plain_logits | 1 | 1800.9 | 76.12 / 72.00 / 79.64 / 70.66 |
| s195_plain_logits | 2 | 221.4 | 75.10 / 72.54 / 78.54 / 71.69 |
