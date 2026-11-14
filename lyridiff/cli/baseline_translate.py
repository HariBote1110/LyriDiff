"""Comparison baseline: translate songs line by line with an existing public EN→JA model.

Usage: python -m lyridiff.cli.baseline_translate --songs SONGS.jsonl --out HYP.jsonl [--refs REFS.jsonl]

Writes hypotheses as JSONL (same shape as the evaluation CLI) and prints one JSON line of counts
and, with --refs, scores (numbers only, never song text).
"""

import argparse
import json
import sys
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator

from lyridiff.metrics import score_songs


def translate_songs(
    songs: Iterable[dict],
    translate_batch: Callable[[list[str]], list[str]],
    batch_size: int = 32,
) -> Iterator[dict]:
    """Yield each song with its lines translated, in input order.

    Empty lines (after strip) are not sent and come back as "". Within a song, identical lines
    are translated once. Unique non-empty lines are sent in batches of at most batch_size; a
    batch may span songs.
    """
    if batch_size < 1:
        raise ValueError("batch_size must be at least 1")

    songs = list(songs)
    # Per song: the unique non-empty lines to send, keyed by the stripped text.
    unique_per_song: list[list[str]] = []
    flat: list[tuple[int, str]] = []
    for index, song in enumerate(songs):
        unique = list(dict.fromkeys(line.strip() for line in song["lines"] if line.strip()))
        unique_per_song.append(unique)
        flat.extend((index, text) for text in unique)

    translations: list[dict[str, str]] = [{} for _ in songs]
    for start in range(0, len(flat), batch_size):
        chunk = flat[start : start + batch_size]
        texts = [text for _, text in chunk]
        results = translate_batch(texts)
        if len(results) != len(texts):
            raise ValueError(f"translate_batch returned {len(results)} results for {len(texts)} lines")
        for (index, text), result in zip(chunk, results):
            translations[index][text] = result.strip()

    for index, song in enumerate(songs):
        lines = []
        for line in song["lines"]:
            key = line.strip()
            lines.append(translations[index][key] if key else "")
        yield {"id": song["id"], "lines": lines}


def make_hf_translator(
    model_name: str, device: str, max_new_tokens: int, num_beams: int
) -> Callable[[list[str]], list[str]]:
    """Load a Hugging Face seq2seq translation model and return a batch translate function."""
    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSeq2SeqLM.from_pretrained(model_name).to(device)
    model.eval()

    def translate(batch: list[str]) -> list[str]:
        enc = tokenizer(batch, return_tensors="pt", padding=True, truncation=True).to(device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, num_beams=num_beams)
        decoded = tokenizer.batch_decode(out, skip_special_tokens=True)
        return [text.strip() for text in decoded]

    return translate


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Translate songs line by line with an existing EN→JA model.")
    parser.add_argument("--model", default="staka/fugumt-en-ja", help="Hugging Face model id")
    parser.add_argument("--songs", required=True, help="JSONL, each line {\"id\", \"lines\": [...]}")
    parser.add_argument("--refs", help="optional JSONL of reference translations, same shape as --songs")
    parser.add_argument("--out", required=True, help="output JSONL of hypotheses")
    parser.add_argument("--limit", type=int, default=None, help="translate only the first N songs")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--num-beams", type=int, default=4)
    parser.add_argument("--device", default="cpu", help="cpu or mps")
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

    songs = _read_jsonl(args.songs)
    if args.limit is not None:
        songs = songs[: args.limit]
    refs = None
    if args.refs:
        refs = {row["id"]: row["lines"] for row in _read_jsonl(args.refs)}

    translator = make_hf_translator(args.model, args.device, args.max_new_tokens, args.num_beams)
    sent = Counter()

    def counting_translator(batch: list[str]) -> list[str]:
        sent["lines"] += len(batch)
        return translator(batch)

    hyp_songs: dict = {}
    n_songs = n_lines = 0
    start = time.perf_counter()
    with open(args.out, "w", encoding="utf-8") as out:
        for result in translate_songs(songs, counting_translator, batch_size=args.batch_size):
            out.write(json.dumps(result, ensure_ascii=False) + "\n")
            hyp_songs[result["id"]] = result["lines"]
            n_songs += 1
            n_lines += len(result["lines"])
    seconds = time.perf_counter() - start

    summary = {
        "songs": n_songs,
        "lines": n_lines,
        "lines_sent": sent["lines"],
        "seconds": round(seconds, 3),
        "lines_per_second": round(sent["lines"] / seconds, 3) if seconds > 0 else 0.0,
    }
    if refs is not None:
        summary["scores"] = score_songs(hyp_songs, refs)
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
