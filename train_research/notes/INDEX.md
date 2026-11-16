# train_research ノート索引

新しい順。

- [v2-training-run.md](v2-training-run.md) — v2（曲全体 64 行）の学習と評価（2026-11-16〜17。32.2 CU、中断なし。一人称が混ざる曲が 18/38 → 9/33。ステップ数を揃えると 40 曲の chrF は v1 を上回り、test 100 曲では下回る）
- [v1-training-run.md](v1-training-run.md) — v1 の本番学習の実行記録（2026-11-16。セッションの消失、検証でのメモリ不足と小分け化、再開。約 91 CU、test chrF 29.1）
- [throughput-colab.md](throughput-colab.md) — 本番構成（s195）の学習速度を Colab の L4 / A100 で測る（2026-11-14〜15。L4 はバッチ 64 で 1 秒 73 例、A100 はバッチ 128 で 351 例。A100 が 1 例あたり 1.7 倍安い。T1〜T3 採択）
