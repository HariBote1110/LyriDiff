# LyriDiff M0 ベースライン固定記録（2026-12-21）

- 準拠仕様: [goals.md](goals.md)（v1.1）、[licensing.md](licensing.md)（v1.0）
- テスト状態: `pytest` 全 **431 件** 通過（`tests/test_v5.py` 6 件を含む）

## 1. 確定ベースライン（M0 ロック）

| 項目 | 値 |
| :--- | :--- |
| モデル重み | `ckpt/merged/v5_2_soup5050_best.pt`（Dual-ModernBERT 266.2M、v5.2 EMA + v5.1 50/50 Soup） |
| 固定デコーダ | `lyridiff/v5/translate.py --preset quality_v2`（`steps=64, remask=8, polish_lines=10, polish_candidates=2, two_pass=True, boundary_trunc_repair=True`） |
| `user39` 自動スコア（37 曲 / 1,418 行） | `chrF=46.95` / **`chrF++=43.82`** / `BLEU(mecab)=43.96` / `BLEU(char)=53.13` |
| `user39` ブラインド監査（Pure-EN 37 曲） | **A+B = 35.1% (13/37)**（A4 / B9 / C22 / D2）、**High = 38**（`stutter_or_garble` H17, `major_mistranslation` H8, `oov_or_case_garble` H4, `polarity_flip` H3, `omission_or_truncation` H3） |

## 2. v5.4-A / v5.4-B 監査結果（M0 時点での到達点・ピボット根拠）

| モデル | chrF++ | Pure-EN 37 A+B 率 | Grade (A/B/C/D) | High 欠陥 | `stutter` High | `polarity_flip` | `oov` High | 採否 |
| :--- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | :--- |
| `v5.2 + D1` (確定ベースライン) | **43.82** | **35.1%** (13/37) | 4 / 9 / 22 / 2 | 38 | 17 | 3 (H3) | 4 | **採用（現行正）** |
| `v5.4-A` (`soup5050_best`) | 42.89 | 27.0% (10/37) | 2 / 8 / 25 / 2 | 29 | **5** | 6 (H6) | 5 | 棄却 |
| `v5.4-B` (`soup5050_best`) | 43.06 | 32.4% (12/37) | **5** / 7 / 20 / 5 | **26** | 6 | 6 (H5) | 5 | 棄却 |

Guardrail #5（同一手法系統で 2 回連続ベースライン未達 → ピボット）により、現行 SFT 微調整系統は打ち切り、M1（ANE 上限スペック実測確定）を経て上位手法へピボットする。

## 3. 独立ホールドアウト評価セット（`holdout60_v1`）

- 生成スクリプト: `scripts/build_holdout60.py` / マニフェスト: `scripts/holdout60_manifest.json`
- ソース: `data/eval/lrclib_test.jsonl` & `data/eval/lrclib_test.teacher.jsonl`（`seed=20261221`）
- 規模: **60 曲 / 2,611 行**（`short_le24: 10`, `mid_25_48: 28`, `long_49_64: 12`, `xl_gt64: 10`）
- 非汚染検証: `user39_in.jsonl` との重複 **0 曲**
- チェックサム:
  - `holdout60_in.jsonl`: `f7ccc9f1fac73d98e75d20b67a087c9468f779d2a0c7f539468b915ebc8fc39e`
  - `holdout60.teacher.jsonl`: `13422ad227685bd8a65995f9d8c67d706b46478462756a62432d630bb91cd811`
- **確定ベースライン D1（`v5_2_soup5050_best.pt` + `--preset quality_v2`）自動評価結果**（`data/eval/v5_2_d1_holdout60.jsonl`、60 曲 / 2,611 行、推論時間 573.0 秒）:
  - 行数一致: **60 / 60（100%）**
  - スコア: `chrF = 43.65` / `chrF++ (raw) = 34.89` / `BLEU(ja-mecab) = 40.14` / `BLEU(char) = 49.35`
  - 表面欠陥: `empty = 0` / `repeated = 18` / `dup_punct = 0` / `bad_utf8_or_unk = 0` / `brackets = 2`

