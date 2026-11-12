"""After the scan: create indexes on the extract, then set keep by the dedupe rule.

Usage: python tools/finalise_extract.py

Space-conscious (the extract is tens of GB on a nearly full SSD):
- Temp files for sorts go to a directory on the SSD (TMPDIR), not the internal disk.
- Index builds run with journal_mode=OFF. CREATE INDEX does not modify the songs
  table's existing pages; a build interrupted by a crash leaves only a partial
  index, which is dropped and rebuilt on the next run (DROP INDEX IF EXISTS).
  The default rollback journal grew to about 25 GB during the first attempt and
  filled the disk.
- apply_dedupe adds keep with DEFAULT 0 and updates survivors in committed batches.
"""

import os
import shutil
import sqlite3
import sys
from pathlib import Path

from lyrics_text import apply_dedupe
from scan_lrclib import OUT_DB

TMP_DIR = Path(OUT_DB).parent / "tmp"
MIN_FREE_BYTES = 2 * 1024**3

INDEXES = [
    ("idx_songs_artist_title", "artist_key, title_key"),
    ("idx_songs_text_sha1", "text_sha1"),
    ("idx_songs_strict", "strict"),
]


def free_bytes(path):
    stat = os.statvfs(path)
    return stat.f_bavail * stat.f_frsize


def build_indexes(conn):
    conn.execute("PRAGMA journal_mode = OFF")
    for name, cols in INDEXES:
        if free_bytes(Path(OUT_DB).parent) < MIN_FREE_BYTES:
            raise SystemExit(f"free space below threshold before {name}; stopping")
        conn.execute(f"DROP INDEX IF EXISTS {name}")
        conn.execute(f"CREATE INDEX {name} ON songs ({cols})")
        print(f"built {name}", flush=True)
    conn.execute("PRAGMA journal_mode = DELETE")


def main():
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(TMP_DIR)
    conn = sqlite3.connect(OUT_DB)
    build_indexes(conn)
    conn.execute("PRAGMA synchronous = NORMAL")
    apply_dedupe(conn)
    kept = conn.execute("SELECT count(*) FROM songs WHERE keep = 1").fetchone()[0]
    strict = conn.execute("SELECT count(*) FROM songs WHERE strict = 1").fetchone()[0]
    print(f"strict={strict} keep={kept}", flush=True)
    conn.close()
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
