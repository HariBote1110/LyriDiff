"""Command-line entry point: tokenise pair files into a bundle and report token-length statistics.

Usage: python -m lyridiff.cli.build_bundle --tokeniser MODEL.model [--tsv FILE ...]
           [--songs-jsonl FILE ...] --out-dir DIR [--batch-lines N] [--summary FILE]

Each TSV pair becomes a one-line song; each song JSONL object becomes one song. Inputs are streamed
in order (all --tsv files, then all --songs-jsonl files) and tokenised in batches of about
--batch-lines lines. Prints one JSON line with numbers only (also written to --summary if given).
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from lyridiff.pairs_io import iter_song_segments, iter_tsv_pairs, length_stats
from lyridiff.shards import Bundle, write_bundle
from lyridiff.tokeniser import Tokeniser

SLOT_CANDIDATES = (24, 32, 40, 48, 64)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Tokenise pair files into a LyriDiff bundle.")
    parser.add_argument("--tokeniser", required=True, help="SentencePiece model file (.model)")
    parser.add_argument("--tsv", nargs="*", default=[], help="pair TSV files (english<TAB>japanese)")
    parser.add_argument("--songs-jsonl", nargs="*", default=[], help="song JSONL files")
    parser.add_argument("--out-dir", required=True, help="bundle directory to write")
    parser.add_argument("--batch-lines", type=int, default=20000,
                        help="approximate number of lines tokenised per encode_batch call")
    parser.add_argument("--summary", default=None, help="optional path for the summary JSON")
    return parser


def _segments(tsv_paths, song_paths, meta: dict):
    """Yield (src_lines, tgt_lines) per song, counting inputs into `meta` as they are consumed."""
    for path in tsv_paths:
        for en, ja in iter_tsv_pairs(path):
            meta["n_tsv_pairs"] += 1
            yield [en], [ja]
    for path in song_paths:
        for src, tgt in iter_song_segments(path):
            meta["n_song_segments"] += 1
            yield src, tgt


def _encode_pending(tokeniser: Tokeniser, pending):
    src_ids = tokeniser.encode_batch([line for src, _ in pending for line in src])
    tgt_ids = tokeniser.encode_batch([line for _, tgt in pending for line in tgt])
    pos = 0
    for src, tgt in pending:
        n = len(src)
        yield src_ids[pos:pos + n], tgt_ids[pos:pos + n]
        pos += n


def _tokenised_songs(tokeniser: Tokeniser, segments, batch_lines: int):
    """Yield tokenised songs, encoding about `batch_lines` lines at a time."""
    pending, pending_lines = [], 0
    for src, tgt in segments:
        pending.append((src, tgt))
        pending_lines += len(src)
        if pending_lines >= batch_lines:
            yield from _encode_pending(tokeniser, pending)
            pending, pending_lines = [], 0
    if pending:
        yield from _encode_pending(tokeniser, pending)


def _both_fit(src: np.ndarray, tgt: np.ndarray) -> dict:
    if src.size == 0:
        return {str(s): 0.0 for s in SLOT_CANDIDATES}
    return {str(s): float(np.mean((src <= s) & (tgt <= s))) for s in SLOT_CANDIDATES}


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if not args.tsv and not args.songs_jsonl:
        parser.error("at least one --tsv or --songs-jsonl input is required")
    if args.batch_lines < 1:
        parser.error("--batch-lines must be at least 1")

    tokeniser = Tokeniser(args.tokeniser)
    meta = {
        "tokeniser_sha256": tokeniser.sha256(),
        "vocab_size": tokeniser.vocab_size,
        "inputs": [Path(p).name for p in args.tsv + args.songs_jsonl],
        "n_tsv_pairs": 0,
        "n_song_segments": 0,
    }
    # The counters are filled while write_bundle consumes the generator; write_bundle copies
    # `meta` only after consuming all songs, so the final counts land in meta.json.
    segments = _segments(args.tsv, args.songs_jsonl, meta)
    try:
        write_bundle(args.out_dir, _tokenised_songs(tokeniser, segments, args.batch_lines), meta)
    except ValueError as exc:
        # Messages from the readers and the bundle writer carry no input text.
        print(f"error: {exc}", file=sys.stderr)
        return 1

    bundle = Bundle(args.out_dir)
    summary = {
        "n_songs": bundle.n_songs,
        "n_lines": bundle.n_lines,
        "n_tsv_pairs": bundle.meta["n_tsv_pairs"],
        "n_song_segments": bundle.meta["n_song_segments"],
        "n_src_tokens": bundle.meta["n_src_tokens"],
        "n_tgt_tokens": bundle.meta["n_tgt_tokens"],
        "src": length_stats(bundle.src_lengths, SLOT_CANDIDATES),
        "tgt": length_stats(bundle.tgt_lengths, SLOT_CANDIDATES),
        "both_fit": _both_fit(bundle.src_lengths, bundle.tgt_lengths),
    }
    text = json.dumps(summary)
    if args.summary:
        Path(args.summary).parent.mkdir(parents=True, exist_ok=True)
        Path(args.summary).write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
