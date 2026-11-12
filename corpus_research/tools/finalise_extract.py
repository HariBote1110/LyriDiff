"""After the scan: create indexes on the extract, then set keep by the dedupe rule.

Usage: python tools/finalise_extract.py

Space and I/O notes (the extract is about 48 GB on a nearly full exFAT SSD):
- Temp files for sorts go to a directory on the SSD (TMPDIR), not the internal disk.
- Indexes are created with IF NOT EXISTS; a finished index is kept.
- apply_dedupe rewrites rows in committed track_id ranges (see lyrics_text.py),
  so the rollback journal of any one step stays bounded. A first attempt ran a
  single UPDATE over all rows, grew a rollback journal to about 25 GB and filled
  the disk; that journal then needed about 2.5 hours to roll back.
"""

import os
import shutil
import sqlite3
import sys
import time
from pathlib import Path

from lyrics_text import apply_dedupe
from scan_lrclib import OUT_DB

TMP_DIR = Path(OUT_DB).parent / "tmp"

INDEXES = [
    ("idx_songs_artist_title", "artist_key, title_key"),
    ("idx_songs_text_sha1", "text_sha1"),
    ("idx_songs_strict", "strict"),
]


def build_indexes(conn):
    for name, cols in INDEXES:
        t0 = time.time()
        conn.execute(f"CREATE INDEX IF NOT EXISTS {name} ON songs ({cols})")
        conn.commit()
        print(f"index {name} ready in {time.time() - t0:.0f}s", flush=True)


def main():
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(TMP_DIR)
    conn = sqlite3.connect(OUT_DB)
    build_indexes(conn)
    t0 = time.time()
    last = {"t": t0}

    def progress(lo, hi):
        now = time.time()
        if now - last["t"] >= 60:
            last["t"] = now
            print(f"dedupe progress: track_id up to {hi} elapsed {now - t0:.0f}s", flush=True)

    apply_dedupe(conn, progress=progress)
    print(f"dedupe done in {time.time() - t0:.0f}s", flush=True)
    kept = conn.execute("SELECT count(*) FROM songs WHERE keep = 1").fetchone()[0]
    strict = conn.execute("SELECT count(*) FROM songs WHERE strict = 1").fetchone()[0]
    print(f"strict={strict} keep={kept}", flush=True)
    conn.close()
    shutil.rmtree(TMP_DIR, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
