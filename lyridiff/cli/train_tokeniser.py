"""Command-line entry point: train the SentencePiece tokeniser.

Usage: python -m lyridiff.cli.train_tokeniser --input FILE [FILE ...] --model-prefix PREFIX
"""

import argparse
import json
import sys

from lyridiff.config import VOCAB_SIZE
from lyridiff.tokeniser import Tokeniser, train_tokeniser


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the LyriDiff SentencePiece tokeniser.")
    parser.add_argument("--input", nargs="+", required=True, help="UTF-8 text files, one sentence per line")
    parser.add_argument("--model-prefix", required=True, help="output path prefix (.model and .vocab)")
    parser.add_argument("--vocab-size", type=int, default=VOCAB_SIZE)
    parser.add_argument("--character-coverage", type=float, default=0.9995)
    parser.add_argument("--input-sentence-size", type=int, default=0)
    parser.add_argument("--num-threads", type=int, default=4)
    parser.add_argument("--byte-fallback", action="store_true",
                        help="encode characters missing from the vocabulary as byte pieces, not <unk>")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    train_tokeniser(
        input_files=args.input,
        model_prefix=args.model_prefix,
        vocab_size=args.vocab_size,
        character_coverage=args.character_coverage,
        input_sentence_size=args.input_sentence_size,
        num_threads=args.num_threads,
        byte_fallback=args.byte_fallback,
    )
    model_path = args.model_prefix + ".model"
    tokeniser = Tokeniser(model_path)
    print(json.dumps({
        "model": model_path,
        "vocab_size": tokeniser.vocab_size,
        "sha256": tokeniser.sha256(),
    }))
    return 0


if __name__ == "__main__":
    sys.exit(main())
