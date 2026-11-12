"""Independent cross-checks of the extract and of the committed statistics.

Usage:
  python tools/verify_extract.py            # extract checks + leak check
  python tools/verify_extract.py --source   # also count(*) FROM tracks on the source (slow)
Writes notes/raw/lrclib_verify.json (numbers and booleans only).
"""

import json
import random
import sqlite3
import sys
import time
from pathlib import Path

from scan_lrclib import CHECKPOINT, OUT_DB, SRC_URI

CORPUS_DIR = Path(__file__).resolve().parents[1]
RAW_DIR = CORPUS_DIR / "notes" / "raw"
WINDOW = 20
SAMPLE = 200


def leak_check(conn, raw_texts):
    rng = random.Random(20261113)
    # sampled from keep=1 rows, the population the statistics describe
    ids = [r[0] for r in conn.execute("SELECT track_id FROM songs WHERE keep = 1")]
    picked = rng.sample(ids, min(SAMPLE, len(ids)))
    hits = 0
    windows_checked = 0
    for tid in picked:
        lines_json = conn.execute(
            "SELECT lines_json FROM songs WHERE track_id = ?", (tid,)
        ).fetchone()[0]
        for line in json.loads(lines_json):
            for i in range(len(line) - WINDOW + 1):
                windows_checked += 1
                window = line[i:i + WINDOW]
                if any(window in text for text in raw_texts):
                    hits += 1
    return {
        "sampled_rows": len(picked),
        "windows_checked": windows_checked,
        "windows_found_in_committed_files": hits,
        "passed": hits == 0,
    }


def main():
    want_source = "--source" in sys.argv
    result = {}
    conn = sqlite3.connect(f"file:{OUT_DB}?mode=ro", uri=True)
    q = lambda sql, *a: conn.execute(sql, a).fetchone()[0]

    result["integrity_check"] = q("PRAGMA integrity_check")
    result["rows"] = q("SELECT count(*) FROM songs")
    result["strict_1"] = q("SELECT count(*) FROM songs WHERE strict = 1")
    result["keep_1"] = q("SELECT count(*) FROM songs WHERE keep = 1")
    result["dup_artist_title_among_keep"] = q(
        "SELECT count(*) FROM (SELECT 1 FROM songs WHERE keep = 1 "
        "GROUP BY artist_key, title_key HAVING count(*) > 1)")
    result["dup_text_sha1_among_keep"] = q(
        "SELECT count(*) FROM (SELECT 1 FROM songs WHERE keep = 1 "
        "GROUP BY text_sha1 HAVING count(*) > 1)")

    ckpt = json.loads(CHECKPOINT.read_text(encoding="utf-8"))
    tot = ckpt["stats"]["totals"]
    total_chunks = len(range(ckpt["min_id"], ckpt["max_id"] + 1, ckpt["chunk_size"]))
    result["checkpoint"] = {
        "chunks_done": len(ckpt["done_chunks"]),
        "chunks_total": total_chunks,
        "all_done": len(set(ckpt["done_chunks"])) == total_chunks,
    }
    result["checkpoint_vs_sql"] = {
        "english_candidates_match": tot["english_candidates"] == result["rows"],
        "english_strict_match": tot["english_strict"] == result["strict_1"],
    }
    result["checkpoint_totals"] = tot

    raw_texts = []
    for path in sorted(RAW_DIR.glob("*")):
        if path.name == "lrclib_verify.json" or not path.is_file():
            continue
        raw_texts.append(path.read_text(encoding="utf-8", errors="replace"))
    result["leak_check"] = leak_check(conn, raw_texts)
    conn.close()

    if want_source:
        t0 = time.time()
        src = sqlite3.connect(SRC_URI, uri=True)
        src.execute("PRAGMA query_only = 1")
        n = src.execute("SELECT count(*) FROM tracks").fetchone()[0]
        src.close()
        result["source_tracks_count"] = n
        result["source_count_seconds"] = round(time.time() - t0, 1)
        result["tracks_visited_equals_source_count"] = tot["tracks_visited"] == n

    (RAW_DIR / "lrclib_verify.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
