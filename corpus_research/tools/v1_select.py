"""v1 selection of 50,000 English songs from the LRCLIB extract.

Continues the deterministic walk of pilot_select (same seed, eligibility,
held-out exclusion, artist cap, pre-processing and language detector). The first
2,000 accepted ids must equal the pilot's songs.jsonl in order; otherwise nothing
is written. Each song gets a train/val/test split by artist, and the songs not in
the pilot are written as the teacher-translation input, sharded round-robin.

Lyric text is written only under --out-dir (data/v1/). Summaries contain numbers only.
"""

import argparse
import hashlib
import json
import os
import resource
import sqlite3
import statistics
import time
from collections import Counter
from pathlib import Path

from pilot_select import (
    ARTIST_CAP,
    DB_URI,
    LYRIC_DIR,
    PILOT_DIR,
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

TARGET = 50000
SHARDS = 4
SPLIT_SEED = "lyridiff-split-1"
OUT_DIR = Path("/Users/yuki/GitHub/LyriDiff/data/v1")
PILOT_SONGS = Path(PILOT_DIR) / "songs.jsonl"
EXCLUSION_REASONS = ("heldout", "artist_cap", "too_few_lines", "long_line", "non_english")


class PilotMismatch(Exception):
    """The first accepted ids do not reproduce the pilot selection."""


def split_for_artist(artist_key):
    """Deterministic split by artist: 1 % test, 1 % val, the rest train."""
    digest = hashlib.sha1((SPLIT_SEED + ":" + artist_key).encode("utf-8")).hexdigest()
    bucket = int(digest, 16) % 100
    if bucket == 0:
        return "test"
    if bucket == 1:
        return "val"
    return "train"


def shard_index(position, n_shards):
    """Shard for the song at 0-based `position` in todo.jsonl (round-robin)."""
    return position % n_shards


def assign_shards(records, n_shards):
    shards = [[] for _ in range(n_shards)]
    for i, rec in enumerate(records):
        shards[shard_index(i, n_shards)].append(rec)
    return shards


def todo_records(accepted, pilot_ids):
    """Accepted songs whose id is not in the pilot, in walk order."""
    pilot = set(pilot_ids)
    return [rec for rec in accepted if rec["id"] not in pilot]


def check_pilot_prefix(accepted_ids, pilot_ids):
    """The first len(pilot_ids) accepted ids must equal the pilot ids, in order."""
    n = len(pilot_ids)
    if len(accepted_ids) < n:
        raise PilotMismatch(f"only {len(accepted_ids)} accepted, pilot has {n}")
    if list(accepted_ids[:n]) != list(pilot_ids):
        first_diff = next(i for i in range(n) if accepted_ids[i] != pilot_ids[i])
        raise PilotMismatch(f"first difference at walk position {first_diff}")


def split_counts(records):
    counts = {name: {"songs": 0, "lines": 0} for name in ("train", "val", "test")}
    for rec in records:
        counts[rec["split"]]["songs"] += 1
        counts[rec["split"]]["lines"] += rec["n_lines"]
    return counts


def read_pilot_ids(path):
    ids = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            ids.append(json.loads(line)["id"])
    return ids


def write_markdown(path, r):
    """Code-generated summary of the v1 selection (numbers only)."""
    s = r["accepted_summary"]
    h = r["held_out"]
    sk = r["skipped"]
    pt, pa, ps = s["prep_totals"], s["prep_songs_affected"], s["prep_share_songs_affected"]
    lps, cpl = s["lines_per_song"], s["chars_per_line"]
    sp = r["split_counts"]
    rows = [
        "# v1 の 5 万曲の選曲（数値のみ、コード生成）",
        "",
        f"- 処理系: lingua-language-detector {r['lingua_version']}",
        f"- 対象（行数 8〜120 の曲）: {r['eligible_songs']:,}",
        f"- 目標: {r['target']:,} 曲、歩いた曲: {r['walked']:,}、採用: {r['accepted']:,}",
        f"- パイロットの 2,000 曲との接頭辞一致の検査: {r['pilot_prefix_check']}",
        f"- 選曲の壁時計時間: {r['wall_s']['selection']} s、ピーク RSS: {r['peak_rss_mb']} MB",
        "",
        "## 除外（理由ごと）",
        f"- 保留曲（歌詞の一致）: {h['songs_skipped_sha1']}、保留曲（タイトルの一致）: {h['songs_skipped_title']}、いずれか: {h['songs_skipped_any']}（保留ファイル {h['files']} 件）",
        f"- アーティスト上限: {sk['artist_cap']}",
        f"- 前処理後の行数不足: {sk['too_few_lines']}",
        f"- 100 文字超の行: {sk['long_line']}",
        f"- 非英語（言語判定器）: {sk['non_english']}、内訳コード: {r['non_english_codes']}",
        "",
        "## 分割（アーティスト単位）",
        f"- train: {sp['train']['songs']:,} 曲、{sp['train']['lines']:,} 行",
        f"- val: {sp['val']['songs']:,} 曲、{sp['val']['lines']:,} 行",
        f"- test: {sp['test']['songs']:,} 曲、{sp['test']['lines']:,} 行",
        "",
        "## 出力",
        f"- songs.jsonl: {r['outputs']['songs']:,} 曲",
        f"- todo.jsonl（パイロット除く）: {r['outputs']['todo']:,} 曲",
        f"- shards: {r['outputs']['shards']}（各 {r['outputs']['shard_sizes']}）",
        "",
        "## 前処理（採用曲）",
        f"- 角括弧の見出し行の削除: {pt['dropped_square']} 行、影響を受けた曲 {pa['dropped_square']}（{ps['dropped_square']:.4f}）",
        f"- 繰り返し指示行の削除: {pt['dropped_repeat']} 行、影響を受けた曲 {pa['dropped_repeat']}（{ps['dropped_repeat']:.4f}）",
        f"- 丸括弧行の保持: {pt['kept_round']} 行、影響を受けた曲 {pa['kept_round']}（{ps['kept_round']:.4f}）",
        f"- 末尾の繰り返し表記の除去: {pt['stripped_suffix']} 行、影響を受けた曲 {pa['stripped_suffix']}（{ps['stripped_suffix']:.4f}）",
        f"- 行数（曲あたり）: 最小 {lps['min']}、p10 {lps['p10']}、中央値 {lps['median']}、p90 {lps['p90']}、最大 {lps['max']}",
        f"- 1 行の文字数: 中央値 {cpl['median']}、p99 {cpl['p99']}、最大 {cpl['max']}",
        f"- 総行数: {s['total_lines']:,}",
        f"- 異なるアーティスト数: {s['distinct_artists']:,}（曲あたり最大 {s['max_songs_per_artist']}）",
        f"- has_synced の割合: {s['share_has_synced']:.4f}",
        f"- 露骨な語を含む曲: {s['explicit_songs']:,}（{s['explicit_share_songs']:.4f}）、露骨な語を含む行: {s['explicit_lines']:,}（{s['explicit_share_lines']:.4f}）",
        "",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(rows))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=DB_URI)
    parser.add_argument("--lyrics", default=LYRIC_DIR)
    parser.add_argument("--pilot-songs", default=str(PILOT_SONGS))
    parser.add_argument("--out-dir", default=str(OUT_DIR))
    parser.add_argument("--raw-dir", default=str(RAW_DIR))
    parser.add_argument("--target", type=int, default=TARGET)
    parser.add_argument("--shards", type=int, default=SHARDS)
    parser.add_argument("--no-pilot-check", action="store_true")
    args = parser.parse_args(argv)

    t0 = time.time()
    pilot_ids = read_pilot_ids(args.pilot_songs)
    conn = sqlite3.connect(args.db, uri=True)
    detect, lingua_version = make_lingua_detector()
    held = load_held_out(args.lyrics)
    eligible = eligible_ids(conn)
    order = ordered_ids(eligible, PILOT_SEED)
    accepted, stats = run_selection(conn, order, held, detect, target=args.target, cap=ARTIST_CAP)
    conn.close()
    t_select = time.time() - t0

    if len(accepted) != args.target:
        raise SystemExit(f"accepted {len(accepted)} songs, expected {args.target}")
    if args.no_pilot_check:
        pilot_check = "skipped"
    else:
        try:
            check_pilot_prefix([r["id"] for r in accepted], pilot_ids)
        except PilotMismatch as exc:
            raise SystemExit(f"pilot prefix check failed: {exc}")
        pilot_check = "passed"

    for rec in accepted:
        rec["split"] = split_for_artist(rec["_artist_key"])
    todo = todo_records(accepted, pilot_ids)
    shards = assign_shards(todo, args.shards)

    out = Path(args.out_dir)
    (out / "shards").mkdir(parents=True, exist_ok=True)
    write_jsonl(out / "songs.jsonl", accepted)
    write_jsonl(out / "todo.jsonl", todo)
    for k, shard in enumerate(shards):
        write_jsonl(out / "shards" / f"k{k}.jsonl", shard)

    summary = summarise_songs(accepted)
    result = {
        "lingua_version": lingua_version,
        "target": args.target,
        "eligible_songs": len(eligible),
        "held_out": {"files": held.n_files, "sha1_values": len(held.sha1s), "title_keys": len(held.title_keys),
                     "songs_skipped_sha1": stats["heldout"]["sha1"], "songs_skipped_title": stats["heldout"]["title"],
                     "songs_skipped_any": stats["heldout"]["any"]},
        "walked": stats["walked"],
        "skipped": {k: stats["skipped"][k] for k in EXCLUSION_REASONS},
        "accepted": stats["accepted"],
        "non_english_codes": dict(stats["non_english_codes"].most_common()),
        "n_lines_mismatch": stats["n_lines_mismatch"],
        "pilot_prefix_check": pilot_check,
        "pilot_songs": len(pilot_ids),
        "split_counts": split_counts(accepted),
        "accepted_summary": summary,
        "outputs": {"songs": len(accepted), "todo": len(todo), "shards": len(shards),
                    "shard_sizes": [len(s) for s in shards]},
        "wall_s": {"selection": round(t_select, 1), "total": round(time.time() - t0, 1)},
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 1),
    }
    raw = Path(args.raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    with open(raw / "v1_selection.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    write_markdown(raw / "v1_selection.md", result)
    print(json.dumps({"accepted": stats["accepted"], "walked": stats["walked"], "todo": len(todo),
                      "pilot_prefix_check": pilot_check}))
    return result


if __name__ == "__main__":
    main()
