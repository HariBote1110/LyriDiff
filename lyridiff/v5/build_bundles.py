"""Tokenise pair JSONL/TSV files into v5 bundles using ModernBERT-base (EN) and pruned modernbert-ja-130m (JA).

Usage:
  python -m lyridiff.v5.build_bundles \
    --ja-tok data/v5/ja_tok_32k/tokenizer.json \
    --en-tok data/v5/en_tok/tokenizer.json \
    --songs-jsonl data/v1/pairs/train.jsonl data/v2/pairs/train.jsonl \
    --out-dir data/v5/bundles/lyrics_train_d4
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from tokenizers import Tokenizer
from transformers import AutoTokenizer

from lyridiff.pairs_io import iter_song_segments, iter_tsv_pairs, length_stats
from lyridiff.shards import Bundle, write_bundle
from lyridiff.v5.vocab import ORIG_EN_MODEL

SLOT_CANDIDATES = (24, 32, 40, 48, 64)


def _segments(tsv_paths: list[str], song_paths: list[str], meta: dict):
    for path in tsv_paths:
        for en, ja in iter_tsv_pairs(path):
            meta["n_tsv_pairs"] += 1
            yield [en], [ja]
    for path in song_paths:
        for src, tgt in iter_song_segments(path):
            meta["n_song_segments"] += 1
            yield src, tgt


def _encode_pending(en_backend: Tokenizer, ja_tok: Tokenizer, pending: list[tuple[list[str], list[str]]]):
    src_flat = [line for src, _ in pending for line in src]
    tgt_flat = [line for _, tgt in pending for line in tgt]
    src_encs = en_backend.encode_batch(src_flat, add_special_tokens=False)
    tgt_encs = ja_tok.encode_batch(tgt_flat, add_special_tokens=False)
    pos = 0
    for src, tgt in pending:
        n = len(src)
        yield (
            [e.ids for e in src_encs[pos : pos + n]],
            [e.ids for e in tgt_encs[pos : pos + n]],
        )
        pos += n


def _tokenised_songs(en_backend: Tokenizer, ja_tok: Tokenizer, segments, batch_lines: int):
    pending, pending_lines = [], 0
    for src, tgt in segments:
        pending.append((src, tgt))
        pending_lines += len(src)
        if pending_lines >= batch_lines:
            yield from _encode_pending(en_backend, ja_tok, pending)
            pending, pending_lines = [], 0
    if pending:
        yield from _encode_pending(en_backend, ja_tok, pending)


def build_v5_bundle(
    ja_tok_path: str | Path,
    out_dir: str | Path,
    songs_jsonl: list[str] | None = None,
    tsv_files: list[str] | None = None,
    en_tok_path: str | Path | None = None,
    en_model: str = ORIG_EN_MODEL,
    batch_lines: int = 20000,
) -> dict:
    songs_jsonl = songs_jsonl or []
    tsv_files = tsv_files or []
    if not songs_jsonl and not tsv_files:
        raise ValueError("At least one --songs-jsonl or --tsv is required")

    if en_tok_path:
        en_backend = Tokenizer.from_file(str(en_tok_path))
    else:
        en_hf = AutoTokenizer.from_pretrained(en_model)
        en_backend = en_hf.backend_tokenizer
    ja_tok = Tokenizer.from_file(str(ja_tok_path))
    ja_sha = hashlib.sha256(Path(ja_tok_path).read_bytes()).hexdigest()

    meta = {
        "format": "v5_dual_modernbert",
        "en_model": en_model,
        "en_vocab_size": en_backend.get_vocab_size(),
        "ja_tok_sha256": ja_sha,
        "ja_vocab_size": ja_tok.get_vocab_size(),
        "inputs": [Path(p).name for p in tsv_files + songs_jsonl],
        "n_tsv_pairs": 0,
        "n_song_segments": 0,
    }
    segs = _segments(tsv_files, songs_jsonl, meta)
    write_bundle(out_dir, _tokenised_songs(en_backend, ja_tok, segs, batch_lines), meta)

    b = Bundle(out_dir)
    song_en_lens = np.empty(b.n_songs, dtype=np.int64)
    for j in range(b.n_songs):
        a, e = b.song_slice(j)
        n_l = e - a
        song_en_lens[j] = int(b.src_lengths[a:e].sum()) + max(0, n_l - 1) + 2

    summary = {
        "out_dir": str(out_dir),
        "n_songs": b.n_songs,
        "n_lines": b.n_lines,
        "n_src_tokens": b.meta["n_src_tokens"],
        "n_tgt_tokens": b.meta["n_tgt_tokens"],
        "src_line": length_stats(b.src_lengths, SLOT_CANDIDATES),
        "tgt_line": length_stats(b.tgt_lengths, SLOT_CANDIDATES),
        "song_en_packed": {
            "mean": float(song_en_lens.mean()) if b.n_songs else 0.0,
            "p90": float(np.percentile(song_en_lens, 90)) if b.n_songs else 0.0,
            "p99": float(np.percentile(song_en_lens, 99)) if b.n_songs else 0.0,
            "max": int(song_en_lens.max()) if b.n_songs else 0,
            "fit_512": float(np.mean(song_en_lens <= 512)) if b.n_songs else 0.0,
            "fit_1024": float(np.mean(song_en_lens <= 1024)) if b.n_songs else 0.0,
        },
    }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Build v5 Dual-ModernBERT token bundle.")
    ap.add_argument("--ja-tok", required=True, help="Path to pruned JA tokenizer.json")
    ap.add_argument("--en-tok", default=None, help="Optional local EN tokenizer.json path")
    ap.add_argument("--songs-jsonl", nargs="*", default=[])
    ap.add_argument("--tsv", nargs="*", default=[])
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--batch-lines", type=int, default=20000)
    args = ap.parse_args()
    summary = build_v5_bundle(
        ja_tok_path=args.ja_tok,
        en_tok_path=args.en_tok,
        out_dir=args.out_dir,
        songs_jsonl=args.songs_jsonl,
        tsv_files=args.tsv,
        batch_lines=args.batch_lines,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
