# corpus_research ノート索引

新しい順。

- [v2-teacher.md](v2-teacher.md) — 追加の教師訳 15 万曲を Gemini API の Gemma 4 26B で作成（2026-11-28〜12-03。約 5.3 日、429 は 0 回、使える曲 99.57%。v1 と合わせて約 19.9 万曲・約 814 万行）

- [v1-teacher.md](v1-teacher.md) — v1 の教師訳 48,000 曲を Gemini API の Gemma 4 26B で作成（2026-11-14〜16。34.5 時間、429 は 0 回、使える曲 99.45%。選別後 49,719 曲・199.9 万行）
- [gemini-api-2000.md](gemini-api-2000.md) — Gemini API の Gemma 4 26B で試行の残り 1,800 曲を訳し、失敗込みの送信ペースを検証（2026-11-14。429 は 0 回、要求の 66.5% が 500、応答が返った曲 1,433・エラー 367、遮断 2。R1 採択、R2・R3・R4 棄却済み）
- [teacher-quality-api-vs-q4.md](teacher-quality-api-vs-q4.md) — 教師訳の品質比較（Gemini API の量子化なし と L4 の Q4）を評価役 gemma-4-31b-it の盲検で実施（2026-11-13〜14。189 曲。一致した 135 曲で API 101 対 L4 34。Q2・Q3 採択、Q1・Q4 棄却済み）
- [gemini-api-200.md](gemini-api-200.md) — Gemini API の Gemma 4 26B で試行と同じ 200 曲を訳す（2026-11-13。仮説 G1〜G4。思考を止める指定は `reasoning_effort: "minimal"` のみ有効）
- [pilot-2000.md](pilot-2000.md) — 試行 2,000 曲を Colab L4 + llama.cpp（Q4）で訳した結果（2026-11-13。使える曲 99.05%、拒否 0、16 並列で 1 時間 1,108 曲。P1・P3 採択、P2 棄却済み、P4・P5 未検証）
- [lrclib-distribution.md](lrclib-distribution.md) — LRCLIB ダンプの分布計測（2026-11-13。重複除去後の英語曲 2,750,922 曲・112,696,323 行。L1〜L3 採択。抽出時のディスク満杯事故と教訓を含む）
