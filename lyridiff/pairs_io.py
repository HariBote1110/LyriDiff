"""Shared readers for the two input formats and length statistics (see markdown/model-spec.md, section 6).

Pair TSV: UTF-8, one pair per line, `english<TAB>japanese`. Each pair is an independent sentence pair.
Song JSONL: one object per line `{"id": int, "seg": int, "src": [...], "tgt": [...]}`, with
`len(src) == len(tgt) >= 1`; the lines of one object are consecutive lines of one song segment.

Error messages never contain the text of the input (only line numbers and counts).
"""

import json
from collections.abc import Iterator

import numpy as np


def _strip_newline(line: str) -> str:
    if line.endswith("\n"):
        line = line[:-1]
        if line.endswith("\r"):
            line = line[:-1]
    return line


def iter_tsv_pairs(path) -> Iterator[tuple[str, str]]:
    """Yield (english, japanese) for each line holding exactly one tab; other lines are skipped."""
    with open(path, encoding="utf-8") as f:
        for line in f:
            parts = _strip_newline(line).split("\t")
            if len(parts) == 2:
                yield parts[0], parts[1]


def iter_song_segments(path) -> Iterator[tuple[list[str], list[str]]]:
    """Yield (src_lines, tgt_lines) for each JSON object line, validating the lengths."""
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                raise ValueError(f"line {lineno}: not valid JSON") from None
            if not isinstance(record, dict):
                raise ValueError(f"line {lineno}: not a JSON object")
            src = record.get("src")
            tgt = record.get("tgt")
            if not isinstance(src, list) or not isinstance(tgt, list):
                raise ValueError(f"line {lineno}: 'src' and 'tgt' must be lists")
            if len(src) == 0:
                raise ValueError(f"line {lineno}: segment has no lines")
            if len(src) != len(tgt):
                raise ValueError(
                    f"line {lineno}: {len(src)} source lines but {len(tgt)} target lines"
                )
            yield src, tgt


def length_stats(lengths: np.ndarray, slot_candidates=(24, 32, 40, 48, 64)) -> dict:
    """Summarise token lengths as plain Python numbers.

    `over[str(S)]` is the share of lengths strictly greater than S.
    """
    arr = np.asarray(lengths).reshape(-1)
    n = int(arr.size)
    over_keys = [str(int(s)) for s in slot_candidates]
    if n == 0:
        return {
            "n": 0, "mean": 0.0, "p50": 0.0, "p90": 0.0, "p99": 0.0, "p999": 0.0, "max": 0,
            "over": {k: 0.0 for k in over_keys},
        }
    return {
        "n": n,
        "mean": float(np.mean(arr)),
        "p50": float(np.percentile(arr, 50)),
        "p90": float(np.percentile(arr, 90)),
        "p99": float(np.percentile(arr, 99)),
        "p999": float(np.percentile(arr, 99.9)),
        "max": int(np.max(arr)),
        "over": {k: float(np.mean(arr > int(k))) for k in over_keys},
    }
