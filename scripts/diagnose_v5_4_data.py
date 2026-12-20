"""Phase 0 diagnostic scan of `data/v5/bundles/lyrics_train_d4` for LyriDiff v5.4.

Computes aggregate statistics ONLY (zero lyric text is ever printed or saved):
  1. Teacher JA noise indicators (adjacent token repeats, particle collisions,
     broken inflection heuristics, length-ratio outliers, overlong >32 tok lines)
  2. Hard-pattern coverage (negation/prefix-negation, rare/OOV katakana targets,
     passive/causative/cooperative cues, parenthesized/numeric lines)
  3. Recommended clean + hard-mined song counts for v5.4 Phase 1 & Phase 2.

Usage:
  .venv/bin/python scripts/diagnose_v5_4_data.py --sample-songs 20000
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections import Counter
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer

from lyridiff.shards import Bundle

# Regex patterns on decoded text (used ONLY for boolean/count aggregation, never logged)
RE_NEG_EN = re.compile(
    r"\b(?:no\s+better|no\s+worse|no\s+longer|no\s+more|never|not|n't|nothing|nobody|nowhere|neither|nor|without|un[a-z]{4,}|in[a-z]{4,}|im[a-z]{4,}|[a-z]{3,}less)\b",
    re.IGNORECASE,
)
RE_KATAKANA_LONG = re.compile(r"[\u30A1-\u30FC]{4,}")
RE_DOUBLE_PARTICLE = re.compile(r"(?:ごとにが|を[^、。]{0,6}を|がが|をを|にに|のの|へへ|でで)")
RE_BROKEN_MORPH = re.compile(
    r"(?:宿ていた|鮮やかく|衰えれ|彩する|遠ざかりて|吊るっている|刻まれた込んだ|留ぬ|[ぁ-ん]てた|[一-龥]りながら|[ぁ-ん]いながら)"
)
RE_BROKEN_GRAMMAR_GEN = re.compile(
    r"(?:[ぁ-ん一-龥](?:ている|ていた|れる|られる|ない|たい)(?:だ|を|に|が)(?:$|[、。！？])|(?<![一-龥ぁ-ん])(?:を|が|に|へ|で)(?:$|[、。！？]))"
)
RE_NUMBER_UNIT_EN = re.compile(
    r"\b(?:one|two|three|four|five|six|seven|eight|nine|ten|hundred|thousand|million|day|days|hour|hours|minute|minutes|week|weeks|month|months|year|years|\d+)\b",
    re.IGNORECASE,
)
RE_VOICE_EN = re.compile(
    r"\b(?:been\s+\w+ed|was\s+\w+ed|were\s+\w+ed|be\s+\w+ed|don't\s+\w+|let\s+me|make\s+me|depends?\s+on|upon\s+this|told\s+me|telling\s+me)\b",
    re.IGNORECASE,
)


def main() -> None:
    ap = argparse.ArgumentParser(description="Phase 0 diagnostic scan of lyrics_train_d4 (aggregate stats only).")
    ap.add_argument("--bundle", default="data/v5/bundles/lyrics_train_d4")
    ap.add_argument("--en-tok", default="data/v5/en_tok/tokenizer.json")
    ap.add_argument("--ja-tok", default="data/v5/ja_tok_32k/tokenizer.json")
    ap.add_argument("--sample-songs", type=int, default=20000, help="Number of songs to sample (0 = all)")
    ap.add_argument("--seed", type=int, default=5400)
    ap.add_argument("--out-json", default="data/judge/v5_4_phase0_data_diag.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    b = Bundle(args.bundle)
    en_tok = Tokenizer.from_file(args.en_tok)
    ja_tok = Tokenizer.from_file(args.ja_tok)

    rng = np.random.default_rng(args.seed)
    n_total_songs = b.n_songs
    if args.sample_songs > 0 and args.sample_songs < n_total_songs:
        song_indices = np.sort(rng.choice(n_total_songs, size=args.sample_songs, replace=False))
    else:
        song_indices = np.arange(n_total_songs, dtype=np.int64)

    line_stats = Counter()
    song_stats = Counter()

    # Process in chunks of songs for fast batch decoding
    chunk_size = 500
    for c_start in range(0, len(song_indices), chunk_size):
        c_songs = song_indices[c_start : c_start + chunk_size]
        src_batch: list[list[int]] = []
        tgt_batch: list[list[int]] = []
        song_slices: list[tuple[int, int]] = []
        cursor = 0
        for j in c_songs:
            a, e = b.song_slice(int(j))
            for k in range(a, e):
                src_batch.append(b.src_line(k).tolist())
                tgt_batch.append(b.tgt_line(k).tolist())
            song_slices.append((cursor, cursor + (e - a)))
            cursor += (e - a)

        en_texts = en_tok.decode_batch(src_batch, skip_special_tokens=True)
        ja_texts = ja_tok.decode_batch(tgt_batch, skip_special_tokens=True)

        for (s_a, s_e) in song_slices:
            n_l = s_e - s_a
            if n_l == 0:
                continue
            song_flags = Counter()
            for idx in range(s_a, s_e):
                s_ids = src_batch[idx]
                t_ids = tgt_batch[idx]
                en = en_texts[idx]
                ja = ja_texts[idx]
                line_stats["total_lines"] += 1

                # Length & token-level checks
                if len(t_ids) > 32:
                    line_stats["overlong_tgt_gt32"] += 1
                    song_flags["has_overlong"] += 1
                if len(t_ids) == 0 or not ja.strip():
                    line_stats["empty_tgt"] += 1
                    song_flags["has_noise"] += 1
                    continue

                # Adjacent exact token repeat in JA teacher
                if len(t_ids) >= 2 and any(t_ids[p] == t_ids[p + 1] for p in range(len(t_ids) - 1)):
                    line_stats["ja_adj_tok_repeat"] += 1
                    song_flags["has_adj_rep"] += 1

                # Extreme length ratio
                en_chars = max(len(en.strip()), 1)
                ja_chars = len(ja.strip())
                ratio = ja_chars / en_chars
                if en_chars >= 15 and (ratio < 0.18 or ratio > 1.80):
                    line_stats["len_ratio_outlier"] += 1
                    song_flags["has_noise"] += 1

                # Noise heuristics on JA
                if RE_DOUBLE_PARTICLE.search(ja):
                    line_stats["ja_double_particle"] += 1
                    song_flags["has_noise"] += 1
                if RE_BROKEN_GRAMMAR_GEN.search(ja):
                    line_stats["ja_broken_ending"] += 1
                    song_flags["has_noise"] += 1

                # Hard-mining signals
                if RE_NEG_EN.search(en):
                    line_stats["hard_negation"] += 1
                    song_flags["neg_lines"] += 1
                if RE_KATAKANA_LONG.search(ja):
                    line_stats["hard_katakana_long"] += 1
                    song_flags["kata_lines"] += 1
                if RE_NUMBER_UNIT_EN.search(en):
                    line_stats["hard_number_unit"] += 1
                    song_flags["num_lines"] += 1
                if RE_VOICE_EN.search(en):
                    line_stats["hard_voice_cue"] += 1
                    song_flags["voice_lines"] += 1

                # Rare/OOV proxy: EN word split into >=3 subwords or high EN tok/word ratio
                words = en.split()
                if words and (len(s_ids) / len(words)) >= 1.8 and len(words) >= 3:
                    line_stats["hard_high_subword_en"] += 1
                    song_flags["rare_en_lines"] += 1

            song_stats["total_songs"] += 1
            if song_flags["has_overlong"] == 0 and song_flags["has_noise"] == 0:
                song_stats["clean_songs"] += 1
            if song_flags["has_noise"] > 0:
                song_stats["noisy_songs"] += 1
            if song_flags["has_overlong"] > 0:
                song_stats["overlong_songs"] += 1
            if song_flags["neg_lines"] >= 6:
                song_stats["hard_neg_rich_songs"] += 1
            if song_flags["kata_lines"] >= 4:
                song_stats["hard_kata_rich_songs"] += 1
            if song_flags["rare_en_lines"] >= 3:
                song_stats["hard_rare_en_songs"] += 1
            if song_flags["voice_lines"] >= 4:
                song_stats["hard_voice_rich_songs"] += 1
            if (
                song_flags["has_overlong"] == 0
                and song_flags["has_noise"] == 0
                and (
                    song_flags["neg_lines"] >= 6
                    or song_flags["kata_lines"] >= 4
                    or song_flags["rare_en_lines"] >= 3
                    or song_flags["voice_lines"] >= 4
                )
            ):
                song_stats["clean_hard_candidate_songs"] += 1

    dt = time.perf_counter() - t0
    nl = max(line_stats["total_lines"], 1)
    ns = max(song_stats["total_songs"], 1)
    scale = n_total_songs / ns

    report = {
        "bundle": args.bundle,
        "bundle_total_songs": n_total_songs,
        "bundle_total_lines": b.n_lines,
        "sampled_songs": ns,
        "sampled_lines": nl,
        "elapsed_sec": round(dt, 1),
        "line_rates_pct": {k: round(100.0 * v / nl, 3) for k, v in sorted(line_stats.items()) if k != "total_lines"},
        "song_rates_pct": {k: round(100.0 * v / ns, 2) for k, v in sorted(song_stats.items()) if k != "total_songs"},
        "estimated_full_corpus_songs": {
            k: int(round(v * scale)) for k, v in sorted(song_stats.items()) if k != "total_songs"
        },
    }

    out_path = Path(args.out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
