"""Scan every track's current lyrics once; write English candidates to the extract.

Usage:
  python tools/scan_lrclib.py [--max-chunks N]

Restartable: completed chunks are recorded in artefacts/scan_checkpoint.json
(written after each chunk's output commit). Re-running skips them. Chunk
inserts use INSERT OR IGNORE, so a chunk redone after a crash is harmless.

Join direction: tracks-driven (see notes/raw/join_timing.json and the research
note for the evidence and the reason it was chosen).
"""

import argparse
import json
import os
import platform
import resource
import sqlite3
import sys
import time
from pathlib import Path

from lyrics_text import (
    ascii_ratio,
    classify,
    en_stop_ratio,
    key_normalise,
    song_lines,
    text_sha1,
)

SRC_URI = "file:/Volumes/ExtendSSD-W/LyriDiff/lrclib.sqlite3?immutable=1"
OUT_DB = "/Volumes/ExtendSSD-W/LyriDiff/data/lrclib_en.sqlite3"
CORPUS_DIR = Path(__file__).resolve().parents[1]
CHECKPOINT = CORPUS_DIR / "artefacts" / "scan_checkpoint.json"
CHUNK_SIZE = 100_000  # track ids per chunk

SQL_TRACKS_DRIVEN = """
    SELECT t.id, t.name, t.artist_name, t.duration, l.id, l.plain_lyrics,
           l.synced_lyrics, l.instrumental
    FROM tracks AS t LEFT JOIN lyrics AS l ON l.id = t.last_lyrics_id
    WHERE t.id BETWEEN ? AND ?
"""

SCHEMA = """
CREATE TABLE IF NOT EXISTS songs (
    track_id INTEGER PRIMARY KEY,
    lyrics_id INTEGER,
    name TEXT,
    artist TEXT,
    artist_key TEXT,
    title_key TEXT,
    duration REAL,
    has_synced INTEGER,
    n_lines INTEGER,
    n_unique_lines INTEGER,
    ascii_ratio REAL,
    en_stop_ratio REAL,
    strict INTEGER,
    text_sha1 TEXT,
    lines_json TEXT
)
"""

INSERT = """
INSERT OR IGNORE INTO songs (track_id, lyrics_id, name, artist, artist_key,
    title_key, duration, has_synced, n_lines, n_unique_lines, ascii_ratio,
    en_stop_ratio, strict, text_sha1, lines_json)
VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
"""

TOTAL_KEYS = (
    "tracks_visited", "with_lyrics_row", "no_lyrics_row", "instrumental",
    "empty_text", "has_plain", "has_synced", "non_empty_songs",
    "english_candidates", "english_strict",
)


def new_stats():
    return {
        "totals": {k: 0 for k in TOTAL_KEYS},
        "hist_ascii_10": [0] * 10,
        "hist_stop_005": [0] * 20,
        "cells_ascii_x_stop": [[0] * 4 for _ in range(4)],
    }


def merge_stats(into, chunk):
    for k in TOTAL_KEYS:
        into["totals"][k] += chunk["totals"][k]
    for i, v in enumerate(chunk["hist_ascii_10"]):
        into["hist_ascii_10"][i] += v
    for i, v in enumerate(chunk["hist_stop_005"]):
        into["hist_stop_005"][i] += v
    for r in range(4):
        for c in range(4):
            into["cells_ascii_x_stop"][r][c] += chunk["cells_ascii_x_stop"][r][c]


def ascii_class(a):
    if a < 0.5:
        return 0
    if a < 0.9:
        return 1
    if a <= 0.97:
        return 2
    return 3


def stop_class(s):
    if s < 0.05:
        return 0
    if s < 0.15:
        return 1
    if s < 0.25:
        return 2
    return 3


def process_chunk(src, out, lo, hi):
    stats = new_stats()
    tot = stats["totals"]
    batch = []
    for tid, name, artist, duration, lid, plain, synced, instr in src.execute(
        SQL_TRACKS_DRIVEN, (lo, hi)
    ):
        tot["tracks_visited"] += 1
        if lid is None:
            tot["no_lyrics_row"] += 1
            continue
        tot["with_lyrics_row"] += 1
        plain = plain or ""
        synced = synced or ""
        has_plain = bool(plain.strip())
        has_synced = bool(synced.strip())
        tot["has_plain"] += has_plain
        tot["has_synced"] += has_synced
        if instr:
            tot["instrumental"] += 1
            continue
        lines = song_lines(plain, synced)
        if not lines:
            tot["empty_text"] += 1
            continue
        a = ascii_ratio(lines)
        s = en_stop_ratio(lines)
        n = len(lines)
        tot["non_empty_songs"] += 1
        stats["hist_ascii_10"][min(int(a * 10), 9)] += 1
        stats["hist_stop_005"][min(int(s * 20), 19)] += 1
        stats["cells_ascii_x_stop"][ascii_class(a)][stop_class(s)] += 1
        candidate, strict = classify(a, s, n)
        if not candidate:
            continue
        tot["english_candidates"] += 1
        tot["english_strict"] += strict
        batch.append((
            tid, lid, name or "", artist or "",
            key_normalise(artist), key_normalise(name),
            duration, int(has_synced), n, len(set(lines)),
            a, s, int(strict), text_sha1(lines),
            json.dumps(lines, ensure_ascii=False),
        ))
    out.executemany(INSERT, batch)
    out.commit()
    return stats


def load_checkpoint():
    if CHECKPOINT.exists():
        return json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    return None


def save_checkpoint(ckpt):
    tmp = CHECKPOINT.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(ckpt, indent=1), encoding="utf-8")
    os.replace(tmp, CHECKPOINT)


def peak_rss_mb():
    # macOS reports ru_maxrss in bytes
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-chunks", type=int, default=None,
                    help="stop after completing this many new chunks")
    args = ap.parse_args()

    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    Path(OUT_DB).parent.mkdir(parents=True, exist_ok=True)

    src = sqlite3.connect(SRC_URI, uri=True)
    src.execute("PRAGMA query_only = 1")
    out = sqlite3.connect(OUT_DB)
    out.execute("PRAGMA journal_mode = DELETE")
    out.execute("PRAGMA synchronous = NORMAL")
    out.execute(SCHEMA)
    out.commit()

    ckpt = load_checkpoint()
    if ckpt is None:
        lo_id, hi_id = src.execute("SELECT min(id), max(id) FROM tracks").fetchone()
        ckpt = {
            "chunk_size": CHUNK_SIZE,
            "join": "tracks",
            "min_id": lo_id,
            "max_id": hi_id,
            "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version,
            "done_chunks": [],
            "chunk_timings": [],
            "stats": new_stats(),
            "started_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        }
        save_checkpoint(ckpt)
    done = set(ckpt["done_chunks"])
    chunk_starts = list(range(ckpt["min_id"], ckpt["max_id"] + 1, ckpt["chunk_size"]))
    print(f"chunks total={len(chunk_starts)} done={len(done)}", flush=True)

    new_done = 0
    run_t0 = time.perf_counter()
    for idx, lo in enumerate(chunk_starts):
        if idx in done:
            continue
        if args.max_chunks is not None and new_done >= args.max_chunks:
            break
        hi = min(lo + ckpt["chunk_size"] - 1, ckpt["max_id"])
        t0 = time.perf_counter()
        stats = process_chunk(src, out, lo, hi)
        dt = time.perf_counter() - t0
        merge_stats(ckpt["stats"], stats)
        ckpt["done_chunks"].append(idx)
        rows = stats["totals"]["tracks_visited"]
        ckpt["chunk_timings"].append({"chunk": idx, "rows": rows, "seconds": round(dt, 3)})
        save_checkpoint(ckpt)
        new_done += 1
        total_rows = sum(t["rows"] for t in ckpt["chunk_timings"])
        elapsed = time.perf_counter() - run_t0
        print(
            f"chunk {idx}/{len(chunk_starts)} ids {lo}-{hi} rows {rows} "
            f"sec {dt:.1f} rate {rows / dt if dt else 0:.0f}/s "
            f"session_rows {total_rows} session_elapsed {elapsed:.0f}s "
            f"peak_rss_mb {peak_rss_mb()}",
            flush=True,
        )
    out.close()
    src.close()
    print(f"finished this run: {new_done} chunks; complete="
          f"{len(ckpt['done_chunks']) == len(chunk_starts)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
