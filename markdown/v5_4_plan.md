# LyriDiff v5.4 開発・実験計画

> [!NOTE]
> **ステータス（2026-12-21 アーカイブ）**: v5.4-A / v5.4-B の実験および 39 曲ブラインド品質監査は完了済みです。以降の品質ゲート・マイルストーン基準は最上位仕様である [goals.md](goals.md) を唯一の正（Single Source of Truth）として参照してください。

## 1. 背景と課題（v5.2〜v5.3・D1 監査からの知見）

- **分岐元ベースライン**: `ckpt/merged/v5_2_soup5050_best.pt`（v5.3 は少数テンプレート過学習で `35.1% -> 29.7%` へ劣化したため採用しない）
- **固定デコーダ**: `--preset quality_v2`（`D1_s64_2p_b2_trunc`：`steps=64, polish_candidates=2, boundary_trunc_repair=True`）
  - 語尾切断プローブ 12/12 解消、`omission_or_truncation` High `10 -> 3`、`chrF++=43.82 / BLEU=43.96`（過去最高）、`310.8s / 4971 MiB VRAM`。
- **残存ボトルネック（Pure-EN 37曲・D1 ブラインド監査）**:
  - A+B率: `35.1%`（A4 / B9 / C22 / D2）、総指摘 `151`（High `38` / Med `65` / Low `48`）
  - 上位 High 欠陥: `stutter_or_garble` (51 / **High 17**)、`major_mistranslation` (42 / **High 8**)、`oov_or_case_garble` (6 / **High 4**)、`polarity_flip` (3 / **High 3**)、`omission_or_truncation` (18 / **High 3**)、`voice_inversion` (6 / **High 2**)。

### 構造的原因
1. **学習–推論ミスマッチ**: `train.py` の `mdlm_loss` は `t ~ Uniform(0.05, 1.0)` かつ `JA_MASK_ID` のみ投入。推論終盤（残り 10〜30%）での同時アンマスク衝突や、Pass-2 での破損スパン修復を訓練していない。
2. **負例シグナルの不足**: `unlikelihood_weight=0.20` は直前・直後の同一トークン重複のみ抑止しており、活用崩れ・助詞衝突・OOV音写破損・極性反転に効かない。
3. **少数テンプレート過学習（v5.3 の教訓）**: 約160ユニーク文を450曲に展開し `aux_prob=0.14` で混ぜた結果、実曲分布からドリフトした。

## 2. 目標ゲート（Pure-EN 37曲、`user39` 非汚染）

- **Phase 1 中間ゲート**: `A+B >= 55%`、`High <= 18`、`stutter_or_garble High <= 7`、`chrF++ >= 44.3`
- **Phase 2 最終ゲート**: `A+B >= 65–75%`、`High <= 10–12`、`polarity_flip <= 1`、`oov_or_case_garble High <= 1`

## 3. 設計の3本柱

### 柱1: 学習目的のアップグレード（`lyridiff/v5/train.py`）
1. **Low-t 重点スケジューリング + 連続スパンマスク**:
   - 時刻分布を 50% Uniform + 50% Low-$t$ `[0.05, 0.35]` へ変更。
   - 30% の確率で 2〜5 トークンの連続スパンマスクを適用し、語幹＋活用語尾・助詞境界・カタカナ語の同時整合性を強化。
2. **Edit-Denoising（破損トークン自己修復学習）**:
   - ターゲット行の非マスク位置の 5〜8% に擬似破損（隣接トークン複製・助詞差し替え・1トークン削除シフト・ランダム置換）を注入し、元トークン復元の補助CE（`repair_ce_weight=0.25`）を追加。
3. **MDLM-SimPO（参照モデル不要・8GB VRAM 対応）**:
   - 自己生成エラー対 $(y^+, y^-)$ に対して、マスク化平均対数尤度差のマージン損失 $\max(0, \gamma - (\bar{\ell}(y^+) - \bar{\ell}(y^-)))$ ＋ SFT正則化（`lambda_sft=1.0`）を最適化。

### 柱2: データ戦略の刷新
1. **実コーパス Hard-Mining（`lyrics_train_d4`: 211,762曲 / 798万行）**:
   - 否定構文・比較否定・否定接頭辞、EN 3+サブワード分割の希少語/固有名詞、受動態/使役・行またぎ構文を高密度に含む実曲 5,000〜10,000曲規模を抽出。
2. **教師データ品質フィルタ**:
   - `lyrics_train_d4` 内の日本語側ノイズ（助詞連続・活用崩れ・長さ乖離・制御文字/文字化け）をスキャンし、FT 時のクリーン率を引き上げる。
3. **合成対照バンドルの多様化と混合率制限**:
   - 1,500ユニーク文以上へ拡充し、`aux_prob <= 0.05` に制限。

### 柱3: 実験ロードマップ（RTX 3070 Ti 8GB / 160W）

- **Phase 0（診断・データ構築）**: `lyrics_train_d4` 品質・分布スキャン → Hard-Mined 実バンドル構築 → `v5_2_soup5050_best` 自己生成エラー対 $(y^+, y^-)$ 収集（`user39` 完全除外）。
- **Phase 1（v5.4-A: SFT目的強化）**: `Low-t` + スパンマスク + 5%破損リペア + Hard-Mined 実データ（1,500–2,000 step, `cross_lr=4e-5`, `backbone_lr=8e-6`, `aux_prob=0.05`）→ Soup → `D1` 自動評価＆39曲ブラインド監査。
- **Phase 2（v5.4-B: MDLM-SimPO）**: Phase 1 最良から自己生成エラー対で SimPO + SFT正則化（500–800 step, `cross_lr=1.5e-5`, `backbone_lr=3e-6`）→ Soup → `D1` 最終39曲ブラインド監査。
- **Phase 3（分岐判断）**: ゲート未達かつ語彙・教師品質がボトルネックなら v5.5（教師再蒸留 / 語彙拡張）へ移行。
