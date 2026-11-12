"""Time the two join directions (tracks-driven vs lyrics-driven) on fresh id ranges.

Usage: python tools/probe_join.py OUT_JSON
Each direction is timed on the same numeric id window: track ids for A, lyrics
ids for B. The row sets differ (ids are not aligned), so the comparison is
throughput per row, not per identical row set. Ranges are cold-ish (not read
before in this session) and the order alternates between repetitions.
"""

import json
import platform
import sqlite3
import sys
import time

SRC_URI = "file:/Volumes/ExtendSSD-W/LyriDiff/lrclib.sqlite3?immutable=1"

SQL_TRACKS_DRIVEN = """
    SELECT t.id, t.name, t.artist_name, t.duration, l.id, l.plain_lyrics,
           l.synced_lyrics, l.instrumental
    FROM tracks AS t LEFT JOIN lyrics AS l ON l.id = t.last_lyrics_id
    WHERE t.id BETWEEN ? AND ?
"""
SQL_LYRICS_DRIVEN = """
    SELECT t.id, t.name, t.artist_name, t.duration, l.id, l.plain_lyrics,
           l.synced_lyrics, l.instrumental
    FROM lyrics AS l CROSS JOIN tracks AS t ON t.last_lyrics_id = l.id
    WHERE l.id BETWEEN ? AND ?
"""

STARTS = [8_000_000, 17_000_000, 31_000_000]
WINDOW = 20_000


def timed(conn, sql, lo, hi):
    t0 = time.perf_counter()
    rows = 0
    text_bytes = 0
    for row in conn.execute(sql, (lo, hi)):
        rows += 1
        text_bytes += len(row[5] or "") + len(row[6] or "")
    return time.perf_counter() - t0, rows, text_bytes


def main(out_json):
    conn = sqlite3.connect(SRC_URI, uri=True)
    conn.execute("PRAGMA query_only = 1")
    samples = []
    for i, start in enumerate(STARTS):
        order = ["tracks", "lyrics"] if i % 2 == 0 else ["lyrics", "tracks"]
        for direction in order:
            sql = SQL_TRACKS_DRIVEN if direction == "tracks" else SQL_LYRICS_DRIVEN
            seconds, rows, text_bytes = timed(conn, sql, start, start + WINDOW)
            samples.append({
                "direction": direction,
                "id_window": [start, start + WINDOW],
                "rows": rows,
                "text_bytes": text_bytes,
                "seconds": round(seconds, 3),
                "rows_per_second": round(rows / seconds, 1) if seconds else None,
            })
            print(direction, start, rows, round(seconds, 2), flush=True)
    summary = {}
    for direction in ("tracks", "lyrics"):
        rates = sorted(s["rows_per_second"] for s in samples if s["direction"] == direction)
        summary[direction] = {"median_rows_per_second": rates[len(rates) // 2]}
    result = {
        "python": platform.python_version(),
        "sqlite": sqlite3.sqlite_version,
        "window_size_ids": WINDOW,
        "samples": samples,
        "summary": summary,
        "chosen": "tracks" if summary["tracks"]["median_rows_per_second"]
        >= summary["lyrics"]["median_rows_per_second"] else "lyrics",
    }
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=2, ensure_ascii=False)
    print(json.dumps(summary), "chosen:", result["chosen"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1])
