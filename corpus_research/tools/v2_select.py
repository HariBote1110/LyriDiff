"""v2 selection of 150,000 more English songs from the LRCLIB extract.

Continues the deterministic walk of v1_select and pilot_select (same seed, eligibility,
held-out exclusion, artist cap counted over the whole walk, pre-processing and language
detector). The first 50,000 accepted ids must equal data/v1/songs.jsonl in order; otherwise
nothing is written. The walk runs in resumable chunks (--walk-budget walk positions per
call) so that each call fits a foreground time limit. Walk progress and the accepted
songs (with lyrics) live in --work-dir on the external SSD, never on the internal disk.

Outputs: data/v2/songs.jsonl (the new songs only), data/v2/shards/k0..k3.jsonl, and the
numbers-only summary notes/raw/v2_select.json.
"""

import argparse
import json
import os
import resource
import sqlite3
import time
from collections import Counter
from pathlib import Path

from pilot_select import (
    ARTIST_CAP,
    DB_URI,
    LYRIC_DIR,
    PILOT_SEED,
    RAW_DIR,
    eligible_ids,
    load_held_out,
    make_lingua_detector,
    ordered_ids,
    run_selection,
    summarise_songs,
    write_jsonl,
)
from v1_select import (
    EXCLUSION_REASONS,
    PilotMismatch,
    assign_shards,
    check_pilot_prefix,
    split_counts,
    split_for_artist,
)

V1_SONGS = Path("/Users/yuki/GitHub/LyriDiff/data/v1/songs.jsonl")
V1_N = 50000
TARGET_NEW = 150000
SHARDS = 4
WORK_DIR = Path("/Volumes/ExtendSSD-W/LyriDiff/v2_walk")
OUT_DIR = Path("/Users/yuki/GitHub/LyriDiff/data/v2")
WALK_BUDGET = 80000  # walk positions per call (about 5 minutes of detection)


class V2Error(Exception):
    """A v1/v2 consistency check failed (split or artist conflict)."""


# ---------- resumable walk ----------

def new_state():
    return {
        "next_index": 0,
        "accepted": 0,
        "accepted_bytes": 0,
        "per_artist": {},
        "stats": {"walked": 0, "skipped": {}, "heldout": {}, "non_english_codes": {},
                  "lang_checked": 0, "lang_english": 0, "n_lines_mismatch": 0},
        "calls": 0,
        "wall_s": 0.0,
        "peak_rss_mb": 0.0,
    }


def merge_stats(total, seg):
    total["walked"] += seg["walked"]
    for key in ("lang_checked", "lang_english", "n_lines_mismatch"):
        total[key] += seg[key]
    for key in ("skipped", "heldout", "non_english_codes"):
        for name, count in seg[key].items():
            total[key][name] = total[key].get(name, 0) + count


def advance(conn, order, held, detect, state, budget, target_total, cap=ARTIST_CAP):
    """Walk up to `budget` positions of `order` from state['next_index'].

    Mutates `state` (position, accepted count, artist-cap counts, stats) and returns the
    songs accepted in this call. The artist cap is counted over the whole walk because the
    counts are carried in state['per_artist'].
    """
    segment = order[state["next_index"]:state["next_index"] + budget]
    remaining = target_total - state["accepted"]
    if remaining <= 0 or not segment:
        return []
    per_artist = Counter(state["per_artist"])
    accepted, seg_stats = run_selection(conn, segment, held, detect, target=remaining, cap=cap,
                                        per_artist=per_artist)
    state["next_index"] += seg_stats["walked"]
    state["accepted"] += len(accepted)
    state["per_artist"] = dict(per_artist)
    merge_stats(state["stats"], seg_stats)
    return accepted


def save_state(path, state):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(state, f, ensure_ascii=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_state(path):
    if not Path(path).exists():
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def read_jsonl(path):
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def append_accepted(path, records, state):
    """Append accepted songs (private keys kept) and record the new byte length in state."""
    with open(path, "a+b") as f:
        f.truncate(state["accepted_bytes"])
        f.seek(state["accepted_bytes"])
        for rec in records:
            f.write((json.dumps(rec, ensure_ascii=False) + "\n").encode("utf-8"))
        f.flush()
        os.fsync(f.fileno())
        state["accepted_bytes"] = f.tell()


# ---------- verification and output ----------

def check_artist_splits(records):
    """Every artist must sit in exactly one split across the given records."""
    seen = {}
    for rec in records:
        seen.setdefault(rec["_artist_key"], set()).add(rec["split"])
    conflicts = sum(1 for splits in seen.values() if len(splits) > 1)
    if conflicts:
        raise V2Error(f"{conflicts} artists appear in more than one split")


def verify_and_split(walk, v1_records):
    """Check the v1 prefix, assign splits, check v1's stored splits and artist consistency.

    Returns the new songs (walk positions after the v1 prefix) with a split assigned.
    """
    check_pilot_prefix([r["id"] for r in walk], [r["id"] for r in v1_records])
    for rec in walk:
        rec["split"] = split_for_artist(rec["_artist_key"])
    for i, v1 in enumerate(v1_records):
        if walk[i]["split"] != v1["split"]:
            raise V2Error(f"split differs from v1 at walk position {i}")
    check_artist_splits(walk)
    return walk[len(v1_records):]


def write_outputs(out_dir, records, shards=SHARDS):
    out = Path(out_dir)
    (out / "shards").mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "songs.jsonl", records)
    for k, shard in enumerate(assign_shards(records, shards)):
        write_jsonl(out / "shards" / f"k{k}.jsonl", shard)


def finalise(walk, v1_records, out_dir, shards=SHARDS):
    """Verify against v1, then write the new songs. Writes nothing when a check fails."""
    new = verify_and_split(walk, v1_records)
    write_outputs(out_dir, new, shards=shards)
    return new


# ---------- command line ----------

def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=DB_URI)
    parser.add_argument("--lyrics", default=LYRIC_DIR)
    parser.add_argument("--v1-songs", default=str(V1_SONGS))
    parser.add_argument("--work-dir", default=str(WORK_DIR))
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    parser.add_argument("--raw-dir", default=str(RAW_DIR))
    parser.add_argument("--target-new", type=int, default=TARGET_NEW)
    parser.add_argument("--walk-budget", type=int, default=WALK_BUDGET)
    args = parser.parse_args(argv)

    t0 = time.time()
    v1_records = read_jsonl(args.v1_songs)
    if len(v1_records) != V1_N:
        raise SystemExit(f"v1 has {len(v1_records)} songs, expected {V1_N}")
    total = V1_N + args.target_new

    work = Path(args.work_dir)
    work.mkdir(parents=True, exist_ok=True)
    state_path, acc_path = work / "state.json", work / "walk_accepted.jsonl"
    state = load_state(state_path) or new_state()

    conn = sqlite3.connect(args.db, uri=True)
    detect, lingua_version = make_lingua_detector()
    held = load_held_out(args.lyrics)
    order = ordered_ids(eligible_ids(conn), PILOT_SEED)
    if state["accepted"] < total:
        accepted = advance(conn, order, held, detect, state, budget=args.walk_budget, target_total=total)
        append_accepted(acc_path, accepted, state)
    conn.close()

    state["calls"] += 1
    state["wall_s"] += time.time() - t0
    state["peak_rss_mb"] = max(state["peak_rss_mb"],
                               round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 1))
    save_state(state_path, state)
    if state["accepted"] < total:
        print(json.dumps({"done": False, "accepted": state["accepted"], "target": total,
                          "next_index": state["next_index"], "order_len": len(order)}))
        return None

    walk = read_jsonl(acc_path)
    try:
        new = finalise(walk, v1_records, args.out_dir)
    except PilotMismatch as exc:
        raise SystemExit(f"v1 prefix check failed: {exc}")
    except V2Error as exc:
        raise SystemExit(f"consistency check failed: {exc}")
    stats = state["stats"]
    result = {
        "lingua_version": lingua_version,
        "v1_songs": V1_N,
        "target_new": args.target_new,
        "walked": stats["walked"],
        "accepted_total": state["accepted"],
        "accepted_new": len(new),
        "distinct_artists_total": len(state["per_artist"]),
        "skipped": {k: stats["skipped"].get(k, 0) for k in EXCLUSION_REASONS},
        "heldout_any_songs": stats["heldout"].get("any", 0),
        "non_english_codes": dict(Counter(stats["non_english_codes"]).most_common()),
        "n_lines_mismatch": stats["n_lines_mismatch"],
        "prefix_check": "passed",
        "artist_split_check": "passed",
        "split_counts": split_counts(new),
        "accepted_summary": summarise_songs(new),
        "outputs": {"songs": len(new), "shards": SHARDS,
                    "shard_sizes": [len(s) for s in assign_shards(new, SHARDS)]},
        "walk_calls": state["calls"],
        "wall_s": {"selection_total": round(state["wall_s"], 1), "finalise": round(time.time() - t0, 1)},
        "peak_rss_mb": state["peak_rss_mb"],
    }
    raw = Path(args.raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    with open(raw / "v2_select.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    print(json.dumps({"done": True, "accepted_new": len(new), "walked": stats["walked"],
                      "prefix_check": "passed"}))
    return result


if __name__ == "__main__":
    main()
