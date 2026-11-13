"""Analysis of pairwise judge results (Python 3.10+, standard library only).

Reads the judge_pairs output files (one or two passes) and writes numbers plus song ids.
No lyric or translation text is read into the output.
"""

import argparse
import json
import math
from pathlib import Path

CRITERIA = ("accuracy", "naturalness", "tone", "overall")
TIE = "tie"


def sign_test_p(k, n):
    """Exact two-sided sign test p-value for k successes out of n non-tie trials."""
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1))
    return min(1.0, 2 * tail / 2 ** n)


def read_records(path):
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                records.append(json.loads(line))
    return records


def _by_id(recs):
    by = {}
    for rec in recs:
        by[rec["id"]] = rec  # a later record for the same song replaces an earlier one
    return by


def _counts(label_a, label_b):
    return {label_a: 0, label_b: 0, TIE: 0}


def _mean(total, n):
    return total / n if n else None


def _summarise(recs, label_a, label_b):
    """Criterion counts, position share and error/softened sums for records that have a verdict."""
    criteria = {c: _counts(label_a, label_b) for c in CRITERIA}
    errors = {label_a: 0, label_b: 0}
    softened = {label_a: 0, label_b: 0}
    non_tie = 0
    picked_a = 0
    for rec in recs:
        by = rec["by_system"]
        for c in CRITERIA:
            if by[c] in criteria[c]:
                criteria[c][by[c]] += 1
        for lab in (label_a, label_b):
            errors[lab] += by["errors"].get(lab, 0)
            softened[lab] += by["softened"].get(lab, 0)
        choice = rec["verdict"]["overall"]
        if choice != TIE:
            non_tie += 1
            if choice == "A":
                picked_a += 1
    n = len(recs)
    return {
        "criteria": criteria,
        "shown_a_picked_share": picked_a / non_tie if non_tie else None,
        "errors_sum": errors,
        "errors_mean": {lab: _mean(errors[lab], n) for lab in (label_a, label_b)},
        "softened_sum": softened,
        "softened_mean": {lab: _mean(softened[lab], n) for lab in (label_a, label_b)},
    }


def _pass_stats(recs, label_a, label_b):
    by = _by_id(recs)
    with_verdict = [r for r in by.values() if r.get("verdict") is not None]
    out = {
        "songs": len(by),
        "with_verdict": len(with_verdict),
        "no_verdict": sorted(i for i, r in by.items() if r.get("verdict") is None and r.get("error") is None),
        "errors": sum(1 for r in by.values() if r.get("error") is not None),
    }
    out.update(_summarise(with_verdict, label_a, label_b))
    explicit = [r for r in with_verdict if r.get("explicit") is True]
    clean = [r for r in with_verdict if r.get("explicit") is not True]
    out["explicit"] = {
        "true": {"songs": len(explicit), **_summarise(explicit, label_a, label_b)},
        "false": {"songs": len(clean), **_summarise(clean, label_a, label_b)},
    }
    return out


def _combined(recs1, recs2, label_a, label_b):
    by1, by2 = _by_id(recs1), _by_id(recs2)
    v1 = [r for r in by1.values() if r.get("verdict") is not None]
    v2 = [r for r in by2.values() if r.get("verdict") is not None]
    common = sorted(i for i in by1 if i in by2 and by1[i].get("verdict") is not None
                    and by2[i].get("verdict") is not None)
    consistent = [i for i in common if by1[i]["by_system"]["overall"] == by2[i]["by_system"]["overall"]]

    # Criterion counts use the pass-1 verdicts of the overall-consistent songs.
    consistent_criteria = {}
    for c in CRITERIA:
        counts = _counts(label_a, label_b)
        for i in consistent:
            counts[by1[i]["by_system"][c]] += 1
        k, n = counts[label_a], counts[label_a] + counts[label_b]
        consistent_criteria[c] = {**counts, "sign_test_p": sign_test_p(k, n)}

    split = {"explicit": _counts(label_a, label_b), "clean": _counts(label_a, label_b)}
    for i in consistent:
        group = "explicit" if by1[i].get("explicit") is True else "clean"
        split[group][by1[i]["by_system"]["overall"]] += 1

    both = _summarise(v1 + v2, label_a, label_b)
    both_explicit = _summarise([r for r in v1 + v2 if r.get("explicit") is True], label_a, label_b)
    x, y = both_explicit["softened_sum"][label_a], both_explicit["softened_sum"][label_b]
    rel_diff = abs(x - y) / max(x, y) if max(x, y) else 0.0

    return {
        "common_songs": len(common),
        "overall_consistent": len(consistent),
        "overall_consistent_share": len(consistent) / len(common) if common else None,
        "consistent_criteria": consistent_criteria,
        "consistent_overall_split": split,
        "errors_sum_both": both["errors_sum"],
        "softened_sum_both": both["softened_sum"],
        "explicit_errors_sum_both": both_explicit["errors_sum"],
        "explicit_softened_sum_both": both_explicit["softened_sum"],
        "softened_explicit_rel_diff": rel_diff,
    }


def analyse(recs1, recs2, label_a, label_b):
    result = {"label_a": label_a, "label_b": label_b, "pass1": _pass_stats(recs1, label_a, label_b)}
    if recs2 is not None:
        result["pass2"] = _pass_stats(recs2, label_a, label_b)
        result["combined"] = _combined(recs1, recs2, label_a, label_b)
    return result


def fmt(value):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.4f}"
    return str(value)


def _kv(d, label_a, label_b):
    return ", ".join(f"{k}={fmt(d[k])}" for k in (label_a, label_b, TIE) if k in d)


def _pair_kv(d, label_a, label_b):
    return ", ".join(f"{k}={fmt(d[k])}" for k in (label_a, label_b) if k in d)


def _pass_lines(name, s, label_a, label_b):
    lines = [f"## {name}"]
    for key in ("songs", "with_verdict", "errors"):
        lines.append(f"- {key}: {fmt(s[key])}")
    ids = ", ".join(str(i) for i in s["no_verdict"]) or "none"
    lines.append(f"- no_verdict: {len(s['no_verdict'])} (ids: {ids})")
    for c in CRITERIA:
        lines.append(f"- {c}: {_kv(s['criteria'][c], label_a, label_b)}")
    lines.append(f"- shown_a_picked_share: {fmt(s['shown_a_picked_share'])}")
    lines.append(f"- errors_sum: {_pair_kv(s['errors_sum'], label_a, label_b)}")
    lines.append(f"- errors_mean: {_pair_kv(s['errors_mean'], label_a, label_b)}")
    lines.append(f"- softened_sum: {_pair_kv(s['softened_sum'], label_a, label_b)}")
    lines.append(f"- softened_mean: {_pair_kv(s['softened_mean'], label_a, label_b)}")
    for flag, title in (("true", "explicit"), ("false", "clean")):
        e = s["explicit"][flag]
        lines.append(f"- {title} songs: {fmt(e['songs'])}")
        for c in CRITERIA:
            lines.append(f"- {title} {c}: {_kv(e['criteria'][c], label_a, label_b)}")
        lines.append(f"- {title} errors_sum: {_pair_kv(e['errors_sum'], label_a, label_b)}")
        lines.append(f"- {title} softened_sum: {_pair_kv(e['softened_sum'], label_a, label_b)}")
    lines.append("")
    return lines


def _combined_lines(c, label_a, label_b):
    lines = ["## combined"]
    lines.append(f"- common_songs: {fmt(c['common_songs'])}")
    lines.append(f"- overall_consistent: {fmt(c['overall_consistent'])}")
    lines.append(f"- overall_consistent_share: {fmt(c['overall_consistent_share'])}")
    for crit in CRITERIA:
        d = c["consistent_criteria"][crit]
        lines.append(f"- consistent {crit}: {_kv(d, label_a, label_b)}, sign_test_p={fmt(d['sign_test_p'])}")
    for group in ("explicit", "clean"):
        lines.append(f"- consistent overall {group}: {_kv(c['consistent_overall_split'][group], label_a, label_b)}")
    lines.append(f"- errors_sum_both: {_pair_kv(c['errors_sum_both'], label_a, label_b)}")
    lines.append(f"- softened_sum_both: {_pair_kv(c['softened_sum_both'], label_a, label_b)}")
    lines.append(f"- explicit_errors_sum_both: {_pair_kv(c['explicit_errors_sum_both'], label_a, label_b)}")
    lines.append(f"- explicit_softened_sum_both: {_pair_kv(c['explicit_softened_sum_both'], label_a, label_b)}")
    lines.append(f"- softened_explicit_rel_diff: {fmt(c['softened_explicit_rel_diff'])}")
    lines.append("")
    return lines


def write_md(path, result):
    la, lb = result["label_a"], result["label_b"]
    lines = ["# 盲検判定の集計（数値のみ）", ""]
    lines += _pass_lines("pass1", result["pass1"], la, lb)
    if "pass2" in result:
        lines += _pass_lines("pass2", result["pass2"], la, lb)
    if "combined" in result:
        lines += _combined_lines(result["combined"], la, lb)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Analysis of pairwise judge results (stdlib only).")
    parser.add_argument("--pass1", required=True)
    parser.add_argument("--pass2", default=None)
    parser.add_argument("--label-a", required=True)
    parser.add_argument("--label-b", required=True)
    parser.add_argument("--out-json", required=True)
    parser.add_argument("--out-md", required=True)
    args = parser.parse_args(argv)

    recs1 = read_records(args.pass1)
    recs2 = read_records(args.pass2) if args.pass2 else None
    result = analyse(recs1, recs2, args.label_a, args.label_b)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
        f.write("\n")
    write_md(args.out_md, result)


if __name__ == "__main__":
    main()
