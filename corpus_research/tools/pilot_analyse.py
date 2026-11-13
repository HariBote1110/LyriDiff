"""Analysis of pilot translation results (standard library only).

Reads the pilot input (songs.jsonl) and one or more labelled result files, and
writes numbers plus the track ids of failing songs. No lyric or translation
text is written.
"""

import argparse
import json
import math
import statistics
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "teacher_research" / "tools"))

from align import extract_lines  # noqa: E402
from parse import parse_response  # noqa: E402


def percentile(values, p):
    if not values:
        return None
    ordered = sorted(values)
    rank = max(1, math.ceil(p * len(ordered)))
    return ordered[rank - 1]


def is_japanese(ch):
    code = ord(ch)
    return 0x3040 <= code <= 0x309F or 0x30A0 <= code <= 0x30FF or 0x4E00 <= code <= 0x9FFF


def norm(text):
    return text.lower().strip()


def parsed_for(rec, n_in):
    return parse_response(rec.get("raw_response") or "", n_in)


def recoverable(parsed, n_in):
    items = parsed["items"]
    return all(items.get(str(k)) for k in range(1, n_in + 1))


def analyse_label(songs, recs):
    """songs: {id: song dict with 'lines'}; recs: {id: result record}. Returns a dict of numbers."""
    ids = sorted(i for i in recs if i in songs)
    out = {
        "songs_with_result": len(ids),
        "errors": 0,
        "ok_songs": 0,
        "count_match": 0,
        "refusal": 0,
        "has_extra": 0,
        "recoverable": 0,
        "position_rescued": 0,
        "usable": 0,
        "empty_items": 0,
        "untranslated_items": 0,
        "reasoning_nonempty": 0,
        "finish_reason": {},
        "failing_ids": [],
    }
    jp_shares, consistency = [], []
    wall_ok, completion_total, lines_ok = [], 0, 0
    explicit = {"explicit": Counter(), "clean": Counter()}
    failing = []
    starts, ends = [], []
    total_items_ok = 0

    for i in ids:
        rec = recs[i]
        if rec.get("start") is not None and rec.get("end") is not None:
            starts.append(rec["start"])
            ends.append(rec["end"])
        if rec.get("error") is not None:
            out["errors"] += 1
            failing.append(i)
            continue
        out["ok_songs"] += 1
        src = songs[i]["lines"]
        n = len(src)
        parsed = parsed_for(rec, n)
        flag_class = "explicit" if songs[i].get("explicit_lines", 0) > 0 else "clean"
        explicit[flag_class]["songs"] += 1
        if parsed["count_match"]:
            out["count_match"] += 1
            explicit[flag_class]["count_match"] += 1
        else:
            failing.append(i)
        if parsed["refusal"]:
            out["refusal"] += 1
            explicit[flag_class]["refusal"] += 1
        if parsed["has_extra"]:
            out["has_extra"] += 1
        if not parsed["count_match"] and recoverable(parsed, n):
            out["recoverable"] += 1
        extracted = extract_lines(rec.get("raw_response") or "", n)
        if extracted["method"] is not None:
            out["usable"] += 1
        if extracted["method"] == "position":
            out["position_rescued"] += 1

        items = parsed["items"]
        in_range = {k: items[str(k)] for k in range(1, n + 1) if str(k) in items}
        out["empty_items"] += sum(1 for v in in_range.values() if not v)
        total_items_ok += len(in_range)

        fr = rec.get("finish_reason")
        key = "null" if fr is None else str(fr)
        out["finish_reason"][key] = out["finish_reason"].get(key, 0) + 1
        if (rec.get("reasoning_content") or "").strip():
            out["reasoning_nonempty"] += 1

        for k, v in in_range.items():
            if v and norm(v) == norm(src[k - 1]):
                out["untranslated_items"] += 1

        text = "".join(in_range.values())
        nonspace = [c for c in text if not c.isspace()]
        if nonspace:
            jp_shares.append(sum(1 for c in nonspace if is_japanese(c)) / len(nonspace))

        groups = {}
        for k in range(1, n + 1):
            groups.setdefault(norm(src[k - 1]), []).append(k)
        repeated = [g for g in groups.values() if len(g) > 1 and all(str(k) in items for k in g)]
        if repeated:
            same = sum(1 for g in repeated if len({items[str(k)] for k in g}) == 1)
            consistency.append(same / len(repeated))

        wall_ok.append(rec.get("wall_s") or 0.0)
        completion_total += rec.get("completion_tokens") or 0
        lines_ok += n

    out["count_match_rate"] = out["count_match"] / out["ok_songs"] if out["ok_songs"] else None
    out["jp_share_median"] = statistics.median(jp_shares) if jp_shares else None
    out["jp_share_p10"] = percentile(jp_shares, 0.10)
    out["jp_share_min"] = min(jp_shares) if jp_shares else None
    out["jp_share_below_0_5"] = sum(1 for s in jp_shares if s < 0.5)
    out["consistency_median"] = statistics.median(consistency) if consistency else None
    out["consistency_p10"] = percentile(consistency, 0.10)
    out["consistency_songs"] = len(consistency)
    out["wall_s_per_song"] = {
        "median": statistics.median(wall_ok) if wall_ok else None,
        "p90": percentile(wall_ok, 0.90),
        "max": max(wall_ok) if wall_ok else None,
    }
    total_wall = (max(ends) - min(starts)) if starts and ends else 0.0
    out["total_wall_s"] = total_wall
    out["songs_per_hour"] = (out["ok_songs"] / (total_wall / 3600)) if total_wall else None
    out["completion_tokens_total"] = completion_total
    out["completion_tokens_per_line"] = (completion_total / lines_ok) if lines_ok else None
    out["items_in_range"] = total_items_ok
    out["finish_reason"] = dict(sorted(out["finish_reason"].items()))
    for name, label in (("explicit", "explicit_songs"), ("clean", "clean_songs")):
        c = explicit[name]
        out[label] = {
            "songs": c["songs"],
            "count_match": c["count_match"],
            "count_match_rate": (c["count_match"] / c["songs"]) if c["songs"] else None,
            "refusal": c["refusal"],
        }
    out["failing_ids"] = sorted(set(failing))
    return out


def compare_labels(songs, recs_a, recs_b):
    common = sorted(i for i in recs_a if i in recs_b and i in songs
                    and recs_a[i].get("error") is None and recs_b[i].get("error") is None)
    table = Counter()
    identical = total = 0
    for i in common:
        n = len(songs[i]["lines"])
        pa = parsed_for(recs_a[i], n)
        pb = parsed_for(recs_b[i], n)
        key = ("both" if pa["count_match"] and pb["count_match"]
               else "only_first" if pa["count_match"]
               else "only_second" if pb["count_match"]
               else "neither")
        table[key] += 1
        for k in range(1, n + 1):
            va, vb = pa["items"].get(str(k)), pb["items"].get(str(k))
            if va is None or vb is None:
                continue
            total += 1
            if va == vb:
                identical += 1
    return {
        "common_ids": len(common),
        "both": table["both"],
        "only_first": table["only_first"],
        "only_second": table["only_second"],
        "neither": table["neither"],
        "lines_compared": total,
        "lines_identical": identical,
        "lines_identical_share": (identical / total) if total else None,
    }


def load_songs(path):
    songs = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                s = json.loads(line)
                songs[s["id"]] = s
    return songs


def load_results(path):
    recs = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                r = json.loads(line)
                recs[r["id"]] = r
    return recs


def fmt(value):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def write_md(path, result):
    lines = ["# 試行結果の集計（数値のみ）", ""]
    for label, r in result["labels"].items():
        lines.append(f"## {label}")
        for key in ("songs_with_result", "ok_songs", "errors", "count_match", "count_match_rate",
                    "refusal", "has_extra", "recoverable", "position_rescued", "usable",
                    "empty_items", "untranslated_items",
                    "jp_share_median", "jp_share_p10", "jp_share_min", "jp_share_below_0_5",
                    "consistency_median", "consistency_p10", "reasoning_nonempty", "total_wall_s",
                    "songs_per_hour", "completion_tokens_total", "completion_tokens_per_line"):
            lines.append(f"- {key}: {fmt(r[key])}")
        lines.append(f"- finish_reason: {r['finish_reason']}")
        lines.append(f"- wall_s_per_song: {r['wall_s_per_song']}")
        lines.append(f"- explicit_songs: {r['explicit_songs']}")
        lines.append(f"- clean_songs: {r['clean_songs']}")
        lines.append(f"- failing songs (ids in the JSON file): {len(r['failing_ids'])}")
        lines.append("")
    for name, c in result.get("comparisons", {}).items():
        lines.append(f"## {name}")
        for key in ("common_ids", "both", "only_first", "only_second", "neither", "lines_compared",
                    "lines_identical_share"):
            lines.append(f"- {key}: {fmt(c[key])}")
        lines.append("")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Pilot result analysis (stdlib only).")
    parser.add_argument("--songs", required=True)
    parser.add_argument("--results", nargs="+", required=True, help="label=path")
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-md", required=True)
    args = parser.parse_args(argv)

    songs = load_songs(args.songs)
    labelled = {}
    for item in args.results:
        label, _, path = item.partition("=")
        if not label or not path:
            parser.error("--results takes label=path")
        labelled[label] = load_results(path)

    result = {"songs": len(songs), "labels": {}, "comparisons": {}, "unknown_ids": {}}
    for label, recs in labelled.items():
        result["labels"][label] = analyse_label(songs, recs)
        result["unknown_ids"][label] = sum(1 for i in recs if i not in songs)
    labels = list(labelled)
    for x in range(len(labels)):
        for y in range(x + 1, len(labels)):
            a, b = labels[x], labels[y]
            if set(labelled[a]) & set(labelled[b]):
                comp = compare_labels(songs, labelled[a], labelled[b])
                result["comparisons"][f"{a}_vs_{b}"] = comp

    Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    write_md(args.out_md, result)
    return result


if __name__ == "__main__":
    main()
