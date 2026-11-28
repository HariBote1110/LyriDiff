"""Pilot selection of 2,000 English songs from the LRCLIB extract (decisions in notes/pilot-2000.md).

Walks a deterministic pseudo-random order, applies the held-out exclusion,
the artist cap, pre-processing and a language detector, and writes the pilot
input files. Lyric text is written only under data/pilot/.
"""

import argparse
import hashlib
import json
import math
import os
import sqlite3
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "teacher_research" / "tools"))

from lyrics_text import key_normalise, text_sha1  # noqa: E402
from lyrics import load_text, parse_lines  # noqa: E402
from pilot_prep import explicit_line_flags, prepare  # noqa: E402

PILOT_SEED = "lyridiff-pilot-1"
LANGCHECK_SEED = "lyridiff-langcheck-1"
ELIG_MIN, ELIG_MAX = 8, 120
TARGET = 2000
ARTIST_CAP = 2
LANGCHECK_N = 5000
SHIFT = 26  # track_id < 2**26 (max is about 4.0e7)

DB_URI = "file:/Volumes/ExtendSSD-W/LyriDiff/data/lrclib_en_keep.sqlite3?mode=ro"
LYRIC_DIR = "/Users/yuki/Library/Application Support/ux-music/Lyrics/"
PILOT_DIR = "/Users/yuki/GitHub/LyriDiff/data/pilot"
RAW_DIR = HERE.parent / "notes" / "raw"

TRANSLATION_MARK = ".ja."


class HeldOut:
    def __init__(self, sha1s, title_keys, n_files):
        self.sha1s = set(sha1s)
        self.title_keys = set(title_keys)
        self.n_files = n_files


def title_keys_for_stem(stem):
    keys = {key_normalise(stem)}
    for part in stem.split(" - "):
        keys.add(key_normalise(part))
    return keys


def held_out_from_parts(sha1s, stems):
    keys = set()
    for stem in stems:
        keys |= title_keys_for_stem(stem)
    return HeldOut(sha1s, keys, n_files=len(stems))


def load_held_out(folder):
    """Hash every non-translation file's lines and collect title keys from its stem."""
    sha1s, stems = set(), []
    for name in sorted(os.listdir(folder)):
        path = os.path.join(folder, name)
        if TRANSLATION_MARK in name or not os.path.isfile(path):
            continue
        stem = name.rsplit(".", 1)[0] if "." in name else name
        stems.append(stem)
        sha1s.add(text_sha1(parse_lines(load_text(path))))
    held = held_out_from_parts(sha1s, stems)
    return held


def walk_key(seed_name, track_id):
    digest = hashlib.sha1(f"{seed_name}:{track_id}".encode("utf-8")).hexdigest()
    return int(digest[:16], 16)


def ordered_ids(ids, seed_name):
    """Ascending by walk key, ties by track_id (64-bit prefix of the sha1 hex)."""
    assert all(0 <= i < (1 << SHIFT) for i in ids)
    return sorted(ids, key=lambda i: (walk_key(seed_name, i) << SHIFT) | i)


def eligible_ids(conn):
    return [r[0] for r in conn.execute(
        "SELECT track_id FROM songs WHERE n_lines BETWEEN ? AND ? ORDER BY track_id",
        (ELIG_MIN, ELIG_MAX))]


def percentile(values, p):
    """Nearest-rank percentile; values need not be sorted."""
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(p * len(ordered)))
    return ordered[rank - 1]


def new_stats():
    return {
        "walked": 0,
        "skipped": Counter(),
        "heldout": Counter(),
        "non_english_codes": Counter(),
        "lang_checked": 0,
        "lang_english": 0,
        "n_lines_mismatch": 0,
    }


def run_selection(conn, ordered, held, detect, target=TARGET, cap=ARTIST_CAP, per_artist=None):
    """Walk `ordered` and return (accepted_records, stats). Records carry private _keys.

    `per_artist` (a Counter) carries the artist-cap counts of earlier walk segments and is
    updated in place; omit it for a fresh walk.
    """
    stats = new_stats()
    accepted = []
    if per_artist is None:
        per_artist = Counter()
    for tid in ordered:
        if len(accepted) >= target:
            break
        stats["walked"] += 1
        artist_key, title_key, sha, n_lines, has_synced = conn.execute(
            "SELECT artist_key, title_key, text_sha1, n_lines, has_synced FROM songs WHERE track_id = ?",
            (tid,)).fetchone()
        in_sha = sha in held.sha1s
        in_title = key_normalise(title_key) in held.title_keys
        if in_sha:
            stats["heldout"]["sha1"] += 1
        if in_title:
            stats["heldout"]["title"] += 1
        if in_sha or in_title:
            stats["heldout"]["any"] += 1
            stats["skipped"]["heldout"] += 1
            continue
        if per_artist[artist_key] >= cap:
            stats["skipped"]["artist_cap"] += 1
            continue
        lines = json.loads(conn.execute(
            "SELECT lines_json FROM songs WHERE track_id = ?", (tid,)).fetchone()[0])
        if n_lines != len(lines):
            stats["n_lines_mismatch"] += 1
        kept, prep, reject = prepare(lines)
        if reject:
            stats["skipped"][reject] += 1
            continue
        code, conf = detect("\n".join(kept))
        stats["lang_checked"] += 1
        if code != "en":
            stats["skipped"]["non_english"] += 1
            stats["non_english_codes"][code] += 1
            continue
        stats["lang_english"] += 1
        per_artist[artist_key] += 1
        flags = explicit_line_flags(kept)
        accepted.append({
            "id": tid,
            "lines": kept,
            "n_lines": len(kept),
            "has_synced": int(has_synced),
            "explicit_lines": sum(flags),
            "lang_conf_en": conf,
            "_artist_key": artist_key,
            "_prep": prep,
        })
    stats["accepted"] = len(accepted)
    return accepted, stats


def run_langcheck(conn, ordered, detect, n=LANGCHECK_N):
    out = {"sampled": 0, "no_text": 0, "detected": 0, "english": 0,
           "other_codes": Counter(), "confs": []}
    for tid in ordered[:n]:
        lines = json.loads(conn.execute(
            "SELECT lines_json FROM songs WHERE track_id = ?", (tid,)).fetchone()[0])
        out["sampled"] += 1
        kept, _, _ = prepare(lines)
        if not kept:
            out["no_text"] += 1
            continue
        code, conf = detect("\n".join(kept))
        out["detected"] += 1
        out["confs"].append(conf)
        if code == "en":
            out["english"] += 1
        else:
            out["other_codes"][code] += 1
    detected = out["detected"]
    return {
        "sampled": out["sampled"],
        "no_text": out["no_text"],
        "detected": detected,
        "english": out["english"],
        "share": (out["english"] / detected) if detected else None,
        "other_codes": dict(out["other_codes"].most_common()),
        "conf_p1": percentile(out["confs"], 0.01),
        "conf_p10": percentile(out["confs"], 0.10),
        "conf_median": statistics.median(out["confs"]) if out["confs"] else None,
    }


def make_lingua_detector():
    """Return (detect, version). detect(text) -> (ISO 639-1 code of top language, English confidence)."""
    from importlib.metadata import version
    from lingua import Language, LanguageDetectorBuilder

    detector = LanguageDetectorBuilder.from_all_languages().build()

    def detect(text):
        values = detector.compute_language_confidence_values(text)
        if not values:
            return "none", 0.0
        top = values[0]
        english = next((v.value for v in values if v.language == Language.ENGLISH), 0.0)
        return top.language.iso_code_639_1.name.lower(), english

    return detect, version("lingua-language-detector")


def write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            public = {k: v for k, v in rec.items() if not k.startswith("_")}
            f.write(json.dumps(public, ensure_ascii=False) + "\n")


def summarise_songs(accepted):
    n_songs = len(accepted)
    lines_per = [r["n_lines"] for r in accepted]
    all_lines = [ln for r in accepted for ln in r["lines"]]
    chars = [len(ln) for ln in all_lines]
    prep_totals = Counter()
    prep_affected = Counter()
    for r in accepted:
        for key, val in r["_prep"].items():
            prep_totals[key] += val
            if val:
                prep_affected[key] += 1
    flagged_songs = sum(1 for r in accepted if r["explicit_lines"] > 0)
    flagged_lines = sum(r["explicit_lines"] for r in accepted)
    return {
        "songs": n_songs,
        "prep_totals": {k: prep_totals[k] for k in ("dropped_square", "dropped_repeat", "kept_round", "stripped_suffix")},
        "prep_songs_affected": {k: prep_affected[k] for k in ("dropped_square", "dropped_repeat", "kept_round", "stripped_suffix")},
        "prep_share_songs_affected": {k: prep_affected[k] / n_songs for k in ("dropped_square", "dropped_repeat", "kept_round", "stripped_suffix")},
        "lines_per_song": {
            "min": min(lines_per), "p10": percentile(lines_per, 0.10),
            "median": statistics.median(lines_per), "p90": percentile(lines_per, 0.90),
            "max": max(lines_per),
        },
        "total_lines": len(all_lines),
        "chars_per_line": {
            "median": statistics.median(chars), "p99": percentile(chars, 0.99), "max": max(chars),
        },
        "distinct_artists": len({r["_artist_key"] for r in accepted}),
        "share_has_synced": sum(r["has_synced"] for r in accepted) / n_songs,
        "explicit_songs": flagged_songs,
        "explicit_share_songs": flagged_songs / n_songs,
        "explicit_lines": flagged_lines,
        "explicit_share_lines": flagged_lines / len(all_lines),
        "max_songs_per_artist": max(Counter(r["_artist_key"] for r in accepted).values()),
    }


def write_markdown(path, r):
    """Code-generated summary of the selection statistics (numbers only)."""
    s = r["accepted_summary"]
    lc = r["langcheck_5000"]
    h = r["held_out"]
    sk = r["skipped"]
    pt, pa, ps = s["prep_totals"], s["prep_songs_affected"], s["prep_share_songs_affected"]
    lps, cpl = s["lines_per_song"], s["chars_per_line"]
    rows = [
        "# 試行 2,000 曲の選曲（数値のみ、コード生成）",
        "",
        f"- 処理系: lingua-language-detector {r['lingua_version']}",
        f"- 対象（行数 8〜120 の曲）: {r['eligible_songs']:,}",
        f"- 歩いた曲: {r['walked']:,} / 採用: {r['accepted']:,}",
        f"- 選曲の壁時計時間: {r['wall_s']['selection']} s、ピーク RSS: {r.get('peak_rss_mb', 'n/a')} MB",
        "",
        "## 除外（理由ごと）",
        f"- 保留曲（歌詞の一致）: {h['songs_skipped_sha1']}、保留曲（タイトルの一致）: {h['songs_skipped_title']}、いずれか: {h['songs_skipped_any']}（保留ファイル {h['files']} 件）",
        f"- アーティスト上限: {sk['artist_cap']}",
        f"- 前処理後の行数不足: {sk['too_few_lines']}",
        f"- 100 文字超の行: {sk['long_line']}",
        f"- 非英語（言語判定器）: {sk['non_english']}、内訳コード: {r['non_english_codes']}",
        "",
        "## 言語判定",
        f"- パイロット walk: 判定 {r['pilot_lang_check']['checked']:,}、英語 {r['pilot_lang_check']['english']:,}、割合 {r['pilot_lang_check']['share']:.4f}",
        f"- 独立 5,000 曲（seed lyridiff-langcheck-1、前処理のみ）: 英語 {lc['english']:,} / {lc['detected']:,}、割合 {lc['share']:.4f}",
        f"- 独立 5,000 曲の他の判定コード: {lc['other_codes']}",
        f"- 独立 5,000 曲の英語信頼度: p1 {lc['conf_p1']:.4f}、p10 {lc['conf_p10']:.4f}、中央値 {lc['conf_median']:.4f}",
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
        f"- 露骨な語を含む曲: {s['explicit_songs']}（{s['explicit_share_songs']:.4f}）、露骨な語を含む行: {s['explicit_lines']}（{s['explicit_share_lines']:.4f}）",
        "",
    ]
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(rows))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default=DB_URI)
    parser.add_argument("--lyrics", default=LYRIC_DIR)
    parser.add_argument("--out-dir", default=PILOT_DIR)
    parser.add_argument("--raw-dir", default=str(RAW_DIR))
    args = parser.parse_args(argv)

    t0 = time.time()
    conn = sqlite3.connect(args.db, uri=True)
    detect, lingua_version = make_lingua_detector()
    held = load_held_out(args.lyrics)
    eligible = eligible_ids(conn)
    order = ordered_ids(eligible, PILOT_SEED)
    accepted, stats = run_selection(conn, order, held, detect)
    t_select = time.time() - t0
    if len(accepted) != TARGET:
        raise SystemExit(f"accepted {len(accepted)} songs, expected {TARGET}")

    os.makedirs(args.out_dir, exist_ok=True)
    write_jsonl(os.path.join(args.out_dir, "songs.jsonl"), accepted)
    write_jsonl(os.path.join(args.out_dir, "songs_200.jsonl"), accepted[:200])
    write_jsonl(os.path.join(args.out_dir, "songs_rest.jsonl"), accepted[200:])

    t1 = time.time()
    lc_order = ordered_ids(eligible, LANGCHECK_SEED)
    langcheck = run_langcheck(conn, lc_order, detect, LANGCHECK_N)
    t_lc = time.time() - t1
    conn.close()

    summary = summarise_songs(accepted)
    result = {
        "lingua_version": lingua_version,
        "eligible_songs": len(eligible),
        "held_out": {"files": held.n_files, "sha1_values": len(held.sha1s), "title_keys": len(held.title_keys),
                     "songs_skipped_sha1": stats["heldout"]["sha1"], "songs_skipped_title": stats["heldout"]["title"],
                     "songs_skipped_any": stats["heldout"]["any"]},
        "walked": stats["walked"],
        "skipped": {k: stats["skipped"][k] for k in ("heldout", "artist_cap", "too_few_lines", "long_line", "non_english")},
        "accepted": stats["accepted"],
        "non_english_codes": dict(stats["non_english_codes"].most_common()),
        "pilot_lang_check": {"checked": stats["lang_checked"], "english": stats["lang_english"],
                             "share": stats["lang_english"] / stats["lang_checked"] if stats["lang_checked"] else None},
        "n_lines_mismatch": stats["n_lines_mismatch"],
        "langcheck_5000": langcheck,
        "accepted_summary": summary,
        "wall_s": {"selection": round(t_select, 1), "langcheck": round(t_lc, 1)},
    }
    raw = Path(args.raw_dir)
    raw.mkdir(parents=True, exist_ok=True)
    import resource
    result["accepted"] = stats["accepted"]
    result["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024 * 1024), 1)
    with open(raw / "pilot_selection.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    write_markdown(raw / "pilot_selection.md", result)
    print(json.dumps({"accepted": stats["accepted"], "walked": stats["walked"]}))
    return result


if __name__ == "__main__":
    main()
