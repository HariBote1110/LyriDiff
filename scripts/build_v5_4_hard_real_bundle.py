"""Build the clean, Hard-Mined real-song bundle `data/v5/bundles/v5_4_hard_real` for LyriDiff v5.4.

Scans `data/v5/bundles/lyrics_train_d4` (211,762 real songs) and:
  1. Strictly excludes any song that shares >= 2 normalized lines with `data/eval/user39_in.jsonl`
     (zero eval contamination).
  2. Filters out noisy teacher songs (overlong >32 tok, empty lines, JA broken ending heuristic,
     JA double particle collision, >=2 adjacent exact token repeats, or extreme length ratio).
  3. Selects a balanced 8,000-song hard-mined real bundle across 4 high-leverage axes:
     - Negation / comparative negation / negative prefix rich
     - Rare / high-subword EN (OOV proxy) rich
     - Long Katakana loanword / proper-noun rich
     - Passive / causative / voice-cue rich

Zero lyric text is ever printed or written to logs/metadata.

Usage:
  PYTHONPATH=. .venv/bin/python scripts/build_v5_4_hard_real_bundle.py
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

from lyridiff.shards import Bundle, write_bundle

RE_NEG_EN = re.compile(
    r"\b(?:no\s+better|no\s+worse|no\s+longer|no\s+more|never|not|n't|nothing|nobody|nowhere|neither|nor|without|un[a-z]{4,}|in[a-z]{4,}|im[a-z]{4,}|[a-z]{3,}less)\b",
    re.IGNORECASE,
)
RE_KATAKANA_LONG = re.compile(r"[\u30A1-\u30FC]{4,}")
RE_DOUBLE_PARTICLE = re.compile(r"(?:ごとにが|を[^、。]{0,6}を|がが|をを|にに|のの|へへ|でで)")
RE_BROKEN_GRAMMAR_GEN = re.compile(
    r"(?:[ぁ-ん一-龥](?:ている|ていた|れる|られる|ない|たい)(?:だ|を|に|が)(?:$|[、。！？])|(?<![一-龥ぁ-ん])(?:を|が|に|へ|で)(?:$|[、。！？]))"
)
RE_VOICE_EN = re.compile(
    r"\b(?:been\s+\w+ed|was\s+\w+ed|were\s+\w+ed|be\s+\w+ed|don't\s+\w+|let\s+me|make\s+me|depends?\s+on|upon\s+this|told\s+me|telling\s+me)\b",
    re.IGNORECASE,
)
RE_NORM = re.compile(r"[^a-z0-9]+")


def norm_line(s: str) -> str:
    return RE_NORM.sub(" ", s.lower()).strip()


def load_eval_fingerprints(eval_jsonl: Path) -> set[str]:
    fps: set[str] = set()
    if not eval_jsonl.exists():
        return fps
    with open(eval_jsonl, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            for s in obj.get("src", []):
                nl = norm_line(s)
                if len(nl) >= 12:
                    fps.add(nl)
    return fps


def main() -> None:
    ap = argparse.ArgumentParser(description="Build clean Hard-Mined real bundle for LyriDiff v5.4.")
    ap.add_argument("--src-bundle", default="data/v5/bundles/lyrics_train_d4")
    ap.add_argument("--eval-jsonl", default="data/eval/user39_in.jsonl")
    ap.add_argument("--en-tok", default="data/v5/en_tok/tokenizer.json")
    ap.add_argument("--ja-tok", default="data/v5/ja_tok_32k/tokenizer.json")
    ap.add_argument("--out-bundle", default="data/v5/bundles/v5_4_hard_real")
    ap.add_argument("--target-songs", type=int, default=8000)
    ap.add_argument("--seed", type=int, default=5401)
    args = ap.parse_args()

    t0 = time.perf_counter()
    b = Bundle(args.src_bundle)
    en_tok = Tokenizer.from_file(args.en_tok)
    ja_tok = Tokenizer.from_file(args.ja_tok)
    eval_fps = load_eval_fingerprints(Path(args.eval_jsonl))

    stats = Counter()
    # Store candidate tuples: (song_idx, score, neg_c, rare_c, kata_c, voice_c, n_lines)
    candidates: list[tuple[int, float, int, int, int, int, int]] = []

    chunk_size = 1000
    for c_start in range(0, b.n_songs, chunk_size):
        c_end = min(b.n_songs, c_start + chunk_size)
        src_batch: list[list[int]] = []
        tgt_batch: list[list[int]] = []
        song_meta: list[tuple[int, int, int]] = []
        cursor = 0
        for j in range(c_start, c_end):
            a, e = b.song_slice(j)
            n_l = e - a
            if n_l < 8 or n_l > 200:
                stats["skip_len_range"] += 1
                continue
            # Fast pre-check: any tgt line > 32 tokens
            if (b.tgt_lengths[a:e] > 32).any() or (b.tgt_lengths[a:e] == 0).any():
                stats["skip_overlong_or_empty"] += 1
                continue
            for k in range(a, e):
                src_batch.append(b.src_line(k).tolist())
                tgt_batch.append(b.tgt_line(k).tolist())
            song_meta.append((j, cursor, cursor + n_l))
            cursor += n_l

        if not song_meta:
            continue

        en_texts = en_tok.decode_batch(src_batch, skip_special_tokens=True)
        ja_texts = ja_tok.decode_batch(tgt_batch, skip_special_tokens=True)

        for j, s_a, s_e in song_meta:
            n_l = s_e - s_a
            noisy = False
            eval_hits = 0
            adj_rep_lines = 0
            neg_c = 0
            rare_c = 0
            kata_c = 0
            voice_c = 0

            for idx in range(s_a, s_e):
                s_ids = src_batch[idx]
                t_ids = tgt_batch[idx]
                en = en_texts[idx]
                ja = ja_texts[idx]
                if not ja.strip():
                    noisy = True
                    break

                nl = norm_line(en)
                if len(nl) >= 12 and nl in eval_fps:
                    eval_hits += 1
                    if eval_hits >= 2:
                        break

                if len(t_ids) >= 2 and any(t_ids[p] == t_ids[p + 1] for p in range(len(t_ids) - 1)):
                    adj_rep_lines += 1
                    if adj_rep_lines >= 2:
                        noisy = True
                        break

                en_chars = max(len(en.strip()), 1)
                ja_chars = len(ja.strip())
                ratio = ja_chars / en_chars
                if en_chars >= 15 and (ratio < 0.18 or ratio > 1.80):
                    noisy = True
                    break

                if RE_DOUBLE_PARTICLE.search(ja) or RE_BROKEN_GRAMMAR_GEN.search(ja):
                    noisy = True
                    break

                if RE_NEG_EN.search(en):
                    neg_c += 1
                if RE_KATAKANA_LONG.search(ja):
                    kata_c += 1
                if RE_VOICE_EN.search(en):
                    voice_c += 1
                words = en.split()
                if words and (len(s_ids) / len(words)) >= 1.8 and len(words) >= 3:
                    rare_c += 1

            if eval_hits >= 2:
                stats["excluded_eval_overlap"] += 1
                continue
            if noisy:
                stats["excluded_noisy"] += 1
                continue

            stats["clean_songs"] += 1
            # Require at least one hard axis to be meaningfully represented
            if neg_c >= 5 or rare_c >= 3 or kata_c >= 4 or voice_c >= 4:
                # Density + breadth score favoring multi-axis hard songs
                axes_hit = int(neg_c >= 5) + int(rare_c >= 3) + int(kata_c >= 4) + int(voice_c >= 4)
                score = (
                    1.5 * min(neg_c / n_l, 0.45)
                    + 2.0 * min(rare_c / n_l, 0.35)
                    + 1.0 * min(kata_c / n_l, 0.45)
                    + 1.5 * min(voice_c / n_l, 0.35)
                    + 0.35 * axes_hit
                )
                candidates.append((j, score, neg_c, rare_c, kata_c, voice_c, n_l))

    stats["total_candidates"] = len(candidates)

    # Balanced selection across the 4 axes + top multi-axis score
    rng = np.random.default_rng(args.seed)
    chosen_set: set[int] = set()
    chosen_list: list[tuple[int, float, int, int, int, int, int]] = []
    quota = args.target_songs // 4

    def pick_axis(key_fn, limit: int):
        ranked = sorted(candidates, key=lambda x: (-key_fn(x), -x[1]))
        added = 0
        for item in ranked:
            if item[0] in chosen_set:
                continue
            chosen_set.add(item[0])
            chosen_list.append(item)
            added += 1
            if added >= limit:
                break

    # Pick top per axis (by rate per line) so all 4 axes are guaranteed strong coverage
    pick_axis(lambda x: x[3] / max(x[6], 1), quota)  # rare_en
    pick_axis(lambda x: x[2] / max(x[6], 1), quota)  # negation
    pick_axis(lambda x: x[5] / max(x[6], 1), quota)  # voice
    pick_axis(lambda x: x[4] / max(x[6], 1), args.target_songs - len(chosen_list))  # katakana

    # Deterministic shuffle of chosen song order
    perm = rng.permutation(len(chosen_list))
    selected = [chosen_list[int(i)] for i in perm]

    def song_iter():
        for j, *_ in selected:
            a, e = b.song_slice(j)
            yield ([b.src_line(k) for k in range(a, e)], [b.tgt_line(k) for k in range(a, e)])

    meta = {
        "format": b.meta.get("format", "v5_dual_modernbert"),
        "en_model": b.meta.get("en_model", "answerdotai/ModernBERT-base"),
        "en_vocab_size": b.meta.get("en_vocab_size", 50368),
        "ja_tok_sha256": b.meta.get("ja_tok_sha256", ""),
        "ja_vocab_size": b.meta.get("ja_vocab_size", 32768),
        "source_bundle": args.src_bundle,
        "selection": "v5_4_hard_real_clean_4axis_balanced",
        "seed": args.seed,
    }
    out_meta = write_bundle(args.out_bundle, song_iter(), meta=meta)
    dt = time.perf_counter() - t0

    summary = {
        "elapsed_sec": round(dt, 1),
        "scan_stats": dict(stats),
        "selected_songs": len(selected),
        "selected_axis_coverage": {
            "neg_rich_ge5": sum(1 for x in selected if x[2] >= 5),
            "rare_en_rich_ge3": sum(1 for x in selected if x[3] >= 3),
            "kata_rich_ge4": sum(1 for x in selected if x[4] >= 4),
            "voice_rich_ge4": sum(1 for x in selected if x[5] >= 4),
        },
        "out_bundle": args.out_bundle,
        "bundle_meta": {
            "n_songs": out_meta["n_songs"],
            "n_lines": out_meta["n_lines"],
            "n_src_tokens": out_meta["n_src_tokens"],
            "n_tgt_tokens": out_meta["n_tgt_tokens"],
        },
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
