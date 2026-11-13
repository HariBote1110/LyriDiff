"""Aggregate statistics for the LRCLIB scan and extract. Numbers only.

Usage: python tools/lrclib_stats.py
Reads: artefacts/scan_checkpoint.json, notes/raw/join_timing.json, the extract DB.
Writes: notes/raw/lrclib_stats.json and notes/raw/lrclib_stats.md
No lyric text, titles or artist names are written; artists appear only as counts.
"""

import json
import math
import platform
import re
import sqlite3
import sys
from collections import Counter
from pathlib import Path

from scan_lrclib import CHECKPOINT, OUT_DB

CORPUS_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = CORPUS_DIR / "notes" / "raw"
ARTEFACTS = CORPUS_DIR / "artefacts"


def pct(counter, p):
    """Nearest-rank percentile of a Counter of values (rank = ceil(p*N))."""
    n = sum(counter.values())
    if n == 0:
        return None
    rank = max(1, math.ceil(p * n))
    cum = 0
    for value in sorted(counter):
        cum += counter[value]
        if cum >= rank:
            return value
    return None


def summarise(counter, ps=(0.0, 0.01, 0.10, 0.5, 0.90, 0.99, 0.999, 1.0)):
    n = sum(counter.values())
    total = sum(v * c for v, c in counter.items())
    out = {"n": n, "mean": round(total / n, 4) if n else None}
    names = {0.0: "min", 0.01: "p1", 0.10: "p10", 0.5: "median",
             0.90: "p90", 0.99: "p99", 0.999: "p99_9", 1.0: "max"}
    for p in ps:
        out[names[p]] = pct(counter, p)
    return out


def scan_section(ckpt):
    tot = ckpt["stats"]["totals"]
    timings = ckpt["chunk_timings"]
    seconds = sum(t["seconds"] for t in timings)
    rows = sum(t["rows"] for t in timings)
    return {
        "chunks_completed": len(ckpt["done_chunks"]),
        "chunks_total": len(range(ckpt["min_id"], ckpt["max_id"] + 1, ckpt["chunk_size"])),
        "totals": tot,
        "chunk_seconds_sum": round(seconds, 1),
        "rows_per_second": round(rows / seconds, 1) if seconds else None,
        "peak_rss_mb_from_logs": peak_rss_from_logs(),
    }


def peak_rss_from_logs():
    peaks = []
    for log in ARTEFACTS.glob("scan*.log"):
        for m in re.finditer(r"peak_rss_mb ([\d.]+)", log.read_text(encoding="utf-8")):
            peaks.append(float(m.group(1)))
    return max(peaks) if peaks else None


def histogram_section(ckpt):
    stats = ckpt["stats"]
    ascii_hist = [
        {"bin": f"{i / 10:.1f}-{(i + 1) / 10:.1f}" if i < 9 else "0.9-1.0", "count": c}
        for i, c in enumerate(stats["hist_ascii_10"])
    ]
    stop_hist = [
        {"bin": f"{i * 0.05:.2f}-{(i + 1) * 0.05:.2f}", "count": c}
        for i, c in enumerate(stats["hist_stop_005"])
    ]
    row_labels = ["ascii <0.5", "ascii 0.5-0.9", "ascii 0.9-0.97", "ascii >0.97"]
    col_labels = ["stop <0.05", "stop 0.05-0.15", "stop 0.15-0.25", "stop >=0.25"]
    cells = [
        {"row": row_labels[r], **{col_labels[c]: stats["cells_ascii_x_stop"][r][c] for c in range(4)}}
        for r in range(4)
    ]
    return {"ascii_hist_10": ascii_hist, "stop_hist_005": stop_hist, "cells": cells}


def extract_section(conn):
    q = lambda sql: conn.execute(sql).fetchone()[0]
    strict_n = q("SELECT count(*) FROM songs WHERE strict = 1")
    strict_title = q(
        "SELECT count(*) FROM (SELECT 1 FROM songs WHERE strict = 1 "
        "GROUP BY artist_key, title_key)"
    )
    keep_n = q("SELECT count(*) FROM songs WHERE keep = 1")
    dedupe = {
        "strict_rows": strict_n,
        "after_title_artist_dedupe": strict_title,
        "after_text_dedupe_keep1": keep_n,
        "removed_by_title_artist": strict_n - strict_title,
        "share_removed_by_title_artist": round(1 - strict_title / strict_n, 6) if strict_n else None,
        "removed_by_text": strict_title - keep_n,
        "share_removed_by_text_of_title_survivors": round(1 - keep_n / strict_title, 6) if strict_title else None,
        "share_removed_overall": round(1 - keep_n / strict_n, 6) if strict_n else None,
    }
    return dedupe


def keep_section(conn):
    lines_per_song = Counter()
    unique_per_song = Counter()
    unique_ratio = Counter()
    chars_per_line = Counter()
    lines_total = 0
    unique_pairs = 0
    synced = 0
    songs = 0
    artist_songs = Counter()
    duration = Counter()
    over = {60: 0, 80: 0, 100: 0, 120: 0}

    cur = conn.execute(
        "SELECT n_lines, n_unique_lines, has_synced, artist_key, duration, lines_json "
        "FROM songs WHERE keep = 1"
    )
    for n_lines, n_unique, has_synced, artist_key, dur, lines_json in cur:
        songs += 1
        lines = json.loads(lines_json)
        lines_per_song[n_lines] += 1
        unique_per_song[n_unique] += 1
        unique_ratio[round(n_unique / n_lines, 4)] += 1
        lines_total += n_lines
        unique_pairs += n_unique
        synced += has_synced
        artist_songs[artist_key] += 1
        if dur is not None:
            duration[int(round(dur))] += 1
        for line in lines:
            length = len(line)
            chars_per_line[length] += 1
            for k in over:
                if length > k:
                    over[k] += 1

    char_lines = sum(chars_per_line.values())
    per_artist = Counter(artist_songs.values())
    ranked = sorted(artist_songs.values(), reverse=True)
    top100 = sum(ranked[:100])
    top1000 = sum(ranked[:1000])
    return {
        "songs": songs,
        "lines_per_song": summarise(lines_per_song),
        "chars_per_line": summarise(chars_per_line, ps=(0.5, 0.9, 0.99, 0.999, 1.0)),
        "share_lines_longer_than": {
            str(k): round(v / char_lines, 6) for k, v in over.items()
        } if char_lines else {},
        "total_lines": lines_total,
        "total_unique_song_line_pairs": unique_pairs,
        "unique_line_ratio_per_song": {
            "median": pct(unique_ratio, 0.5),
            "p10": pct(unique_ratio, 0.10),
            "p90": pct(unique_ratio, 0.90),
        },
        "share_has_synced": round(synced / songs, 6) if songs else None,
        "distinct_artist_keys": len(artist_songs),
        "songs_per_artist": summarise(per_artist, ps=(0.5, 0.9, 0.99, 1.0)),
        "share_songs_top100_artists": round(top100 / songs, 6) if songs else None,
        "share_songs_top1000_artists": round(top1000 / songs, 6) if songs else None,
        "duration_seconds": {
            "n": sum(duration.values()),
            "median": pct(duration, 0.5),
            "p10": pct(duration, 0.10),
            "p90": pct(duration, 0.90),
        },
    }


def environment_section(ckpt):
    timing = json.loads((RAW_DIR / "join_timing.json").read_text(encoding="utf-8"))
    return {
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "scan_python": ckpt["python"],
        "scan_sqlite": ckpt["sqlite"],
        "join_direction": ckpt["join"],
        "join_timing_summary_rows_per_second": timing["summary"],
        "join_timing_chosen_by_median": timing["chosen"],
        "chunk_size_track_ids": ckpt["chunk_size"],
        "scan_started_at": ckpt["started_at"],
        "output_db_bytes": Path(OUT_DB).stat().st_size,
    }


def to_markdown(doc):
    lines = ["# LRCLIB 統計（数値のみ）", ""]
    lines.append("## スキャン全体")
    lines.append("")
    lines.append("| 項目 | 値 |")
    lines.append("| :--- | ---: |")
    for k, v in doc["scan"]["totals"].items():
        lines.append(f"| {k} | {v} |")
    lines.append("")
    lines.append("## 英語候補の重複除去（strict）")
    lines.append("")
    for k, v in doc["extract_dedupe"].items():
        lines.append(f"- {k}: {v}")
    lines.append("")
    lines.append("## ascii_ratio のヒストグラム（非空曲）")
    lines.append("")
    lines.append("| bin | count |")
    lines.append("| :--- | ---: |")
    for r in doc["histograms"]["ascii_hist_10"]:
        lines.append(f"| {r['bin']} | {r['count']} |")
    lines.append("")
    lines.append("## en_stop_ratio のヒストグラム（非空曲、0.05 刻み）")
    lines.append("")
    lines.append("| bin | count |")
    lines.append("| :--- | ---: |")
    for r in doc["histograms"]["stop_hist_005"]:
        lines.append(f"| {r['bin']} | {r['count']} |")
    lines.append("")
    lines.append("## ascii x stop の 2 次元度数（非空曲）")
    lines.append("")
    cols = [k for k in doc["histograms"]["cells"][0] if k != "row"]
    lines.append("| " + " | ".join(["row"] + cols) + " |")
    lines.append("| " + " | ".join([":---"] + ["---:"] * len(cols)) + " |")
    for r in doc["histograms"]["cells"]:
        lines.append("| " + " | ".join([r["row"]] + [str(r[c]) for c in cols]) + " |")
    lines.append("")
    lines.append("## keep=1 の曲")
    lines.append("")
    for k, v in doc["keep1"].items():
        lines.append(f"- {k}: {json.dumps(v, ensure_ascii=False)}")
    lines.append("")
    lines.append("## 環境")
    lines.append("")
    for k, v in doc["environment"].items():
        lines.append(f"- {k}: {json.dumps(v, ensure_ascii=False)}")
    lines.append("")
    return "\n".join(lines)


def main():
    ckpt = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    conn = sqlite3.connect(f"file:{OUT_DB}?mode=ro", uri=True)
    doc = {
        "scan": scan_section(ckpt),
        "histograms": histogram_section(ckpt),
        "extract_dedupe": extract_section(conn),
        "keep1": keep_section(conn),
        "environment": environment_section(ckpt),
    }
    conn.close()
    (RAW_DIR / "lrclib_stats.json").write_text(
        json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    (RAW_DIR / "lrclib_stats.md").write_text(to_markdown(doc), encoding="utf-8")
    print("wrote lrclib_stats.json and lrclib_stats.md", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
