"""Command-line entry point: translate songs with a checkpoint and score against references.

Usage: python -m lyridiff.cli.evaluate --checkpoint CKPT --tokeniser SPM.model --songs SONGS.jsonl --out HYP.jsonl

Writes hypotheses as JSONL and prints one JSON line of counts and scores (numbers and ids only,
never song text).
"""

import argparse
import json
import sys
import time

from lyridiff.checkpoint import model_from_checkpoint
from lyridiff.metrics import score_songs
from lyridiff.tokeniser import Tokeniser
from lyridiff.translate import translate_songs


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Translate songs with a LyriDiff checkpoint and score them.")
    parser.add_argument("--checkpoint", required=True, help="training checkpoint (.pt)")
    parser.add_argument("--tokeniser", required=True, help="SentencePiece model path (.model)")
    parser.add_argument("--songs", required=True, help="JSONL, each line {\"id\", \"lines\": [...]}")
    parser.add_argument("--refs", help="optional JSONL of reference translations, same shape as --songs")
    parser.add_argument("--out", required=True, help="output JSONL of hypotheses")
    parser.add_argument("--steps", type=int, default=16)
    parser.add_argument("--ctx", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="translate only the first N songs")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--raw-weights", action="store_true", help="use the raw weights instead of EMA")
    return parser


def _read_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)

    model, _ = model_from_checkpoint(args.checkpoint, use_ema=not args.raw_weights, device=args.device)
    tokeniser = Tokeniser(args.tokeniser)
    songs = _read_jsonl(args.songs)
    if args.limit is not None:
        songs = songs[: args.limit]
    refs = None
    if args.refs:
        refs = {row["id"]: row["lines"] for row in _read_jsonl(args.refs)}

    hyp_songs: dict = {}
    n_songs = n_lines = n_truncated = 0
    start = time.perf_counter()
    with open(args.out, "w", encoding="utf-8") as out:
        for result in translate_songs(
            model, tokeniser, songs, steps=args.steps, ctx=args.ctx, device=args.device
        ):
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
            hyp_songs[result["id"]] = result["lines"]
            n_songs += 1
            n_lines += len(result["lines"])
            n_truncated += len(result["truncated"])
    seconds = time.perf_counter() - start

    summary = {
        "songs": n_songs,
        "lines": n_lines,
        "truncated_lines": n_truncated,
        "seconds": round(seconds, 3),
        "songs_per_second": round(n_songs / seconds, 3) if seconds > 0 else 0.0,
    }
    if refs is not None:
        summary["scores"] = score_songs(hyp_songs, refs)
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
