"""Command-line entry point: write plain text lines for SentencePiece training.

Usage: python -m lyridiff.cli.make_tokeniser_corpus [--tsv FILE ...] [--songs-jsonl FILE ...]
           --out FILE [--max-pairs-per-file N] [--seed S]

Each kept pair writes its English text and its Japanese text as one line each (empty sides are
not written). With --max-pairs-per-file N, each input file keeps each of its pairs with probability
N / (pairs in that file), so the sample is unbiased; a file with at most N pairs is kept whole.
Prints one JSON line with numbers only.
"""

import argparse
import json
import random
import sys
from collections.abc import Callable, Iterator
from pathlib import Path

from lyridiff.pairs_io import iter_song_segments, iter_tsv_pairs


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Collect plain text lines for tokeniser training.")
    parser.add_argument("--tsv", nargs="*", default=[], help="pair TSV files (english<TAB>japanese)")
    parser.add_argument("--songs-jsonl", nargs="*", default=[], help="song JSONL files")
    parser.add_argument("--out", required=True, help="output text file, one sentence per line")
    parser.add_argument("--max-pairs-per-file", type=int, default=0,
                        help="keep about this many pairs per input file (0 = all)")
    parser.add_argument("--seed", type=int, default=0, help="seed for the sampling")
    return parser


def _normalise(text: str) -> str:
    # Collapse all whitespace (including line breaks inside a JSON string) so one sentence is one line.
    return " ".join(text.split())


def _tsv_pairs(path: str) -> Callable[[], Iterator[tuple[str, str]]]:
    return lambda: iter_tsv_pairs(path)


def _song_pairs(path: str) -> Callable[[], Iterator[tuple[str, str]]]:
    def pairs():
        for src, tgt in iter_song_segments(path):
            yield from zip(src, tgt)
    return pairs


def _process_file(make_pairs, out_f, budget: int, rng: random.Random) -> tuple[dict, int]:
    """Write the kept pairs of one input file; return (per-file counts, lines written)."""
    total = sum(1 for _ in make_pairs())
    keep_p = 1.0 if budget <= 0 or total <= budget else budget / total
    seen = kept = lines = 0
    for en, ja in make_pairs():
        seen += 1
        if keep_p < 1.0 and rng.random() >= keep_p:
            continue
        kept += 1
        for text in (en, ja):
            norm = _normalise(text)
            if norm:
                out_f.write(norm + "\n")
                lines += 1
    return {"pairs_seen": seen, "pairs_kept": kept}, lines


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if not args.tsv and not args.songs_jsonl:
        parser.error("at least one --tsv or --songs-jsonl input is required")

    rng = random.Random(args.seed)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tsv_stats, song_stats = [], []
    lines_written = 0
    try:
        with open(out, "w", encoding="utf-8") as out_f:
            for path in args.tsv:
                stats, n = _process_file(_tsv_pairs(path), out_f, args.max_pairs_per_file, rng)
                tsv_stats.append(stats)
                lines_written += n
            for path in args.songs_jsonl:
                stats, n = _process_file(_song_pairs(path), out_f, args.max_pairs_per_file, rng)
                song_stats.append(stats)
                lines_written += n
    except ValueError as exc:
        # Messages from the readers carry line numbers only, never text.
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(json.dumps({
        "tsv_files": tsv_stats,
        "songs_files": song_stats,
        "lines_written": lines_written,
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
