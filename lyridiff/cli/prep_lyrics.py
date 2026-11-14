"""v1 の歌詞（英語の行）と教師応答から、学習用の訳の組を split ごとに書き出す。

各曲は lyridiff.prep.lyric_pairs で区間に分けられ、区間ごとに 1 行の JSON にする:
{"id": 曲の id, "seg": 曲の中の 0 始まりの区間番号, "src": [...], "tgt": [...]}
split が無い曲は train に入れる。報告は件数だけで、歌詞の本文は出さない。
"""

import argparse
import collections
import json
from pathlib import Path

from lyridiff import prep
from lyridiff.filter import REASONS as LINE_REASONS

SPLITS = ("train", "val", "test")
SONG_REASONS = ("no_result", "http_error", "blocked", "unaligned")
ALL_LINE_REASONS = tuple(LINE_REASONS) + ("special",)


def _new_stats() -> dict:
    return {
        "songs_in": 0,
        "songs_kept": 0,
        "songs_no_segments": 0,
        "segments": 0,
        "lines_in": 0,
        "lines_kept": 0,
        "song_reasons": {reason: 0 for reason in SONG_REASONS},
        "line_reasons": {reason: 0 for reason in ALL_LINE_REASONS},
    }


def _add(total: dict, part: dict) -> None:
    for key in ("songs_in", "songs_kept", "songs_no_segments", "segments", "lines_in", "lines_kept"):
        total[key] += part[key]
    for group in ("song_reasons", "line_reasons"):
        for reason, count in part[group].items():
            total[group][reason] += count


def _iter_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--songs", required=True)
    parser.add_argument("--results", nargs="+", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--summary", required=True)
    args = parser.parse_args(argv)

    out_dir = Path(args.out_dir)
    summary_path = Path(args.summary)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path.parent.mkdir(parents=True, exist_ok=True)

    results = prep.best_results(args.results)
    stats = {split: _new_stats() for split in SPLITS}

    handles = {split: open(out_dir / f"{split}.jsonl", "w", encoding="utf-8", newline="\n") for split in SPLITS}
    try:
        for song in _iter_jsonl(args.songs):
            split = song.get("split", "train")
            if split not in SPLITS:
                raise ValueError(f"unknown split {split!r} for song {song['id']}")
            part = stats[split]
            part["songs_in"] += 1

            segments, counter = prep.lyric_pairs(song, results.get(song["id"]))
            song_level = [reason for reason in SONG_REASONS if counter[reason]]
            for reason in song_level:
                part["song_reasons"][reason] += counter[reason]
            part["lines_in"] += counter["lines_in"]
            part["lines_kept"] += counter["lines_kept"]
            for reason in ALL_LINE_REASONS:
                part["line_reasons"][reason] += counter[reason]
            part["segments"] += len(segments)

            if segments:
                part["songs_kept"] += 1
            elif not song_level:
                part["songs_no_segments"] += 1

            for seg_no, (src, tgt) in enumerate(segments):
                record = {"id": song["id"], "seg": seg_no, "src": src, "tgt": tgt}
                handles[split].write(json.dumps(record, ensure_ascii=False) + "\n")
    finally:
        for handle in handles.values():
            handle.close()

    totals = _new_stats()
    for split in SPLITS:
        _add(totals, stats[split])
    summary = {"splits": stats, "totals": totals}
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(totals, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
