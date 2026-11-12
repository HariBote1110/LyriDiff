# 教師 Gemma 4 26B スループット計測（Mac mini）— 生成表

tools/report.py が throughput_mac.json から生成。歌詞本文・訳文は含まない。曲は先頭 12 桁の sha256 で識別。

## 環境

- llama-server: `version: 9700 (9724f664e) built with AppleClang 21.0.0.21000099 for Darwin arm64`
- Python 3.12.13, macOS 26.6.2
- モデル: `gemma-4-26B_q4_0-it.gguf`（14439363584 bytes）
- 思考出力: `--reasoning off`。プローブで reasoning_content 0 文字、think/channel タグなしを確認
- 注: run B は run A の後に起動したため、モデルが OS のページキャッシュに残っていた（ロード時間は非比較）

## サーバ起動コマンド

- Run A: `/opt/homebrew/bin/llama-server -m /Volumes/ExtendSSD-W/LyriDiff/models/gemma-4-26B_q4_0-it.gguf --host 127.0.0.1 --port 18080 -ngl 999 -c 8192 -np 1 --jinja --reasoning off`
- Run B: `/opt/homebrew/bin/llama-server -m /Volumes/ExtendSSD-W/LyriDiff/models/gemma-4-26B_q4_0-it.gguf --host 127.0.0.1 --port 18081 -ngl 999 -c 32768 -np 4 --jinja --reasoning off`

## 要約

### Run A（1 スロット、逐次 1 スレッド）

| 項目 | 値 |
| --- | --- |
| songs run / selected | 40 / 40 |
| errors | 0 |
| wall s/song median | 19.86 |
| wall s/song p10 | 12.31 |
| wall s/song p90 | 30.78 |
| wall s/song max | 37.45 |
| generation tok/s median (server timings) | 23.69 |
| prompt tok/s median (server timings) | 257.74 |
| total wall s (all songs) | 827.82 |
| songs per hour | 173.95 |
| count_match | 39 / 40 |
| count_match rate | 0.97 |
| refusals | 0 |
| has_extra | 1 |
| finish_reason counts | stop: 40 |
| model load time s | 57.23 |
| peak RSS GiB (server process) | 5.8 |

### Run B（4 スロット、4 スレッド）

| 項目 | 値 |
| --- | --- |
| songs run / selected | 40 / 40 |
| errors | 0 |
| wall s/song median | 57.99 |
| wall s/song p10 | 34.06 |
| wall s/song p90 | 82.21 |
| wall s/song max | 109.32 |
| generation tok/s median (server timings) | 8.02 |
| prompt tok/s median (server timings) | 206.22 |
| total wall s (all songs) | 591.06 |
| songs per hour | 243.63 |
| count_match | 39 / 40 |
| count_match rate | 0.97 |
| refusals | 0 |
| has_extra | 1 |
| finish_reason counts | stop: 40 |
| model load time s | 3.03 |
| peak RSS GiB (server process) | 15.72 |

## 負荷（計測前後の uptime）

| run | タイミング | uptime |
| --- | --- | --- |
| A | 前 | 0:28  up 8 days, 25 mins, 2 users, load averages: 4.96 5.92 6.31 |
| A | 後 | 0:43  up 8 days, 39 mins, 2 users, load averages: 9.02 9.00 9.07 |
| B | 前 | 0:43  up 8 days, 39 mins, 2 users, load averages: 14.78 10.20 9.50 |
| B | 後 | 0:53  up 8 days, 49 mins, 2 users, load averages: 10.30 10.71 10.48 |

## 失敗（count_match 不一致・拒否・エラー）

- Run A: 1 件 — a31dc14a8efc:extra_output
- Run B: 1 件 — a31dc14a8efc:extra_output

## 曲別（Run A）

### Run A 曲別

| id | n_in | wall_s | prompt tok | completion tok | gen tok/s | finish | count_match | refusal | has_extra | error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 308332c27ec6 | 48 | 21.04 | 551 | 485 | 24.88 | stop | True | False | False | - |
| 68aedc890d46 | 34 | 18.89 | 523 | 430 | 25.15 | stop | True | False | False | - |
| 03a6fe2a576c | 56 | 37.45 | 828 | 758 | 23.1 | stop | True | False | False | - |
| 77f09209bb61 | 26 | 17.69 | 419 | 367 | 24 | stop | True | False | False | - |
| f1f05b4f40ef | 58 | 35.08 | 747 | 707 | 23.91 | stop | True | False | False | - |
| 6ec65ff248eb | 57 | 24.09 | 671 | 567 | 26.26 | stop | True | False | False | - |
| e1bb6eb8a49e | 56 | 33.68 | 877 | 850 | 27.58 | stop | True | False | False | - |
| 30490a525453 | 17 | 7.01 | 298 | 171 | 29.61 | stop | True | False | False | - |
| 2fdcc879b8ea | 30 | 13.76 | 447 | 338 | 27.32 | stop | True | False | False | - |
| 109d51424e2a | 39 | 18.88 | 535 | 455 | 26.42 | stop | True | False | False | - |
| 42b641912218 | 49 | 23.84 | 652 | 606 | 28.05 | stop | True | False | False | - |
| 98248c1ae690 | 57 | 24.36 | 618 | 558 | 24.94 | stop | True | False | False | - |
| 91d82156e7c9 | 34 | 18.55 | 412 | 314 | 18.41 | stop | True | False | False | - |
| 77f10073f7a6 | 34 | 19.49 | 479 | 399 | 22.65 | stop | True | False | False | - |
| b5e7ea338189 | 35 | 20.23 | 517 | 423 | 23.24 | stop | True | False | False | - |
| 4bed87bab459 | 34 | 24.56 | 572 | 515 | 22.86 | stop | True | False | False | - |
| be2070c04b8b | 50 | 13.66 | 389 | 293 | 24.45 | stop | True | False | False | - |
| 97ca8ef990dd | 58 | 30.46 | 761 | 632 | 22.98 | stop | True | False | False | - |
| 56fc4a1c6a39 | 36 | 21.55 | 552 | 467 | 23.89 | stop | True | False | False | - |
| 47883188d997 | 30 | 19.45 | 500 | 402 | 22.83 | stop | True | False | False | - |
| 11dc32defe11 | 33 | 19.29 | 502 | 419 | 24.17 | stop | True | False | False | - |
| 7ca6c02f0057 | 37 | 19.19 | 470 | 394 | 22.6 | stop | True | False | False | - |
| 211a620be1e2 | 41 | 33.87 | 821 | 681 | 22.12 | stop | True | False | False | - |
| 4e8dfcbd0f72 | 45 | 22.11 | 531 | 471 | 23.61 | stop | True | False | False | - |
| fc1e1297afd3 | 56 | 26.64 | 620 | 563 | 23.35 | stop | True | False | False | - |
| a68d70825032 | 46 | 24.06 | 640 | 506 | 23.49 | stop | True | False | False | - |
| 2c5a0cbebe05 | 47 | 25.29 | 656 | 521 | 23.14 | stop | True | False | False | - |
| a31dc14a8efc | 12 | 20.76 | 520 | 394 | 22.28 | stop | False | False | True | - |
| 38901620748b | 41 | 21.11 | 537 | 447 | 23.41 | stop | True | False | False | - |
| 0f489ec5cbb8 | 27 | 14.94 | 406 | 308 | 23.2 | stop | True | False | False | - |
| 198265cf2c6e | 28 | 15.66 | 450 | 334 | 23.89 | stop | True | False | False | - |
| 58b1b3977fe5 | 25 | 14.53 | 385 | 306 | 23.51 | stop | True | False | False | - |
| 645bfaf03932 | 21 | 10.21 | 335 | 221 | 24.87 | stop | True | False | False | - |
| 8f5192463455 | 15 | 10.34 | 326 | 216 | 23.84 | stop | True | False | False | - |
| 2c2bc7f64dbf | 20 | 11.73 | 337 | 249 | 23.77 | stop | True | False | False | - |
| 1322282d5f18 | 43 | 18.18 | 484 | 374 | 22.84 | stop | True | False | False | - |
| 3b4a2acbcbea | 40 | 22.47 | 605 | 462 | 23.36 | stop | True | False | False | - |
| f824b55b3e1f | 52 | 27 | 625 | 571 | 23.34 | stop | True | False | False | - |
| 51a682b82f0c | 24 | 12.94 | 396 | 272 | 24.02 | stop | True | False | False | - |
| 61d1be0a3751 | 37 | 12.38 | 382 | 261 | 23.81 | stop | True | False | False | - |

## 曲別（Run B）

### Run B 曲別

| id | n_in | wall_s | prompt tok | completion tok | gen tok/s | finish | count_match | refusal | has_extra | error |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 77f09209bb61 | 26 | 49.49 | 419 | 367 | 8.9 | stop | True | False | False | - |
| 68aedc890d46 | 34 | 59.88 | 523 | 429 | 8.31 | stop | True | False | False | - |
| 308332c27ec6 | 48 | 69.04 | 551 | 485 | 7.98 | stop | True | False | False | - |
| 03a6fe2a576c | 56 | 103.81 | 828 | 758 | 7.98 | stop | True | False | False | - |
| 30490a525453 | 17 | 21 | 298 | 171 | 8.86 | stop | True | False | False | - |
| 6ec65ff248eb | 57 | 73.95 | 671 | 567 | 8.03 | stop | True | False | False | - |
| f1f05b4f40ef | 58 | 93.18 | 747 | 692 | 7.72 | stop | True | False | False | - |
| 2fdcc879b8ea | 30 | 45.13 | 447 | 340 | 7.86 | stop | True | False | False | - |
| e1bb6eb8a49e | 56 | 109.32 | 877 | 842 | 8.01 | stop | True | False | False | - |
| 109d51424e2a | 39 | 61.44 | 535 | 455 | 7.71 | stop | True | False | False | - |
| 91d82156e7c9 | 34 | 40.49 | 412 | 314 | 8.39 | stop | True | False | False | - |
| 42b641912218 | 49 | 81.01 | 652 | 606 | 7.85 | stop | True | False | False | - |
| 98248c1ae690 | 57 | 75.17 | 618 | 558 | 7.72 | stop | True | False | False | - |
| 77f10073f7a6 | 34 | 53.98 | 479 | 397 | 7.67 | stop | True | False | False | - |
| b5e7ea338189 | 35 | 59.11 | 517 | 423 | 7.46 | stop | True | False | False | - |
| be2070c04b8b | 50 | 42.24 | 389 | 293 | 7.36 | stop | True | False | False | - |
| 4bed87bab459 | 34 | 71.34 | 572 | 515 | 7.5 | stop | True | False | False | - |
| 97ca8ef990dd | 58 | 80.68 | 761 | 632 | 8.25 | stop | True | False | False | - |
| 56fc4a1c6a39 | 36 | 59.02 | 552 | 461 | 8.19 | stop | True | False | False | - |
| 47883188d997 | 30 | 49.74 | 500 | 400 | 8.39 | stop | True | False | False | - |
| 11dc32defe11 | 33 | 56.96 | 502 | 419 | 7.7 | stop | True | False | False | - |
| 7ca6c02f0057 | 37 | 56.77 | 470 | 394 | 7.24 | stop | True | False | False | - |
| 4e8dfcbd0f72 | 45 | 65.79 | 531 | 474 | 8.02 | stop | True | False | False | - |
| fc1e1297afd3 | 56 | 71.54 | 620 | 563 | 8.32 | stop | True | False | False | - |
| 211a620be1e2 | 41 | 93.02 | 821 | 681 | 7.92 | stop | True | False | False | - |
| a68d70825032 | 46 | 65.61 | 640 | 506 | 8.13 | stop | True | False | False | - |
| 2c5a0cbebe05 | 47 | 66.43 | 656 | 521 | 8.23 | stop | True | False | False | - |
| a31dc14a8efc | 12 | 51.84 | 520 | 394 | 7.93 | stop | False | False | True | - |
| 38901620748b | 41 | 56.16 | 537 | 443 | 8.26 | stop | True | False | False | - |
| 0f489ec5cbb8 | 27 | 39.82 | 406 | 308 | 8.28 | stop | True | False | False | - |
| 198265cf2c6e | 28 | 41.18 | 450 | 333 | 8.65 | stop | True | False | False | - |
| 58b1b3977fe5 | 25 | 35.18 | 385 | 298 | 8.93 | stop | True | False | False | - |
| 645bfaf03932 | 21 | 31.22 | 335 | 221 | 7.56 | stop | True | False | False | - |
| 8f5192463455 | 15 | 32.48 | 326 | 216 | 6.97 | stop | True | False | False | - |
| 2c2bc7f64dbf | 20 | 36.41 | 337 | 246 | 7.99 | stop | True | False | False | - |
| 1322282d5f18 | 43 | 52.61 | 484 | 374 | 7.95 | stop | True | False | False | - |
| 3b4a2acbcbea | 40 | 59.32 | 605 | 462 | 8.3 | stop | True | False | False | - |
| 51a682b82f0c | 24 | 34.23 | 396 | 272 | 8.65 | stop | True | False | False | - |
| f824b55b3e1f | 52 | 65.97 | 625 | 571 | 9.04 | stop | True | False | False | - |
| 61d1be0a3751 | 37 | 27.85 | 382 | 261 | 10.49 | stop | True | False | False | - |
