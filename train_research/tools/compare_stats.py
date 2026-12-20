"""Aggregate quality statistics for LyriDiff evaluation outputs (plan.md 8.9).

Reads prediction files written by lyridiff.cli.evaluate together with the source
set and the teacher-reference set, and prints aggregate counts only. It never
prints line contents: the inputs contain lyrics.

Definitions (fixed here; the historical throwaway script used the same ones):

- mixed first-person songs: a song whose predicted lines contain at least two
  distinct forms from FIRST_PERSON. The denominator is the number of songs whose
  predicted lines contain at least one form.
- repeated lines: predicted lines in which some substring of length 2..6 occurs
  twice in a row.
- doubled-punctuation lines: predicted lines containing any of DOUBLED_PUNCT.
- empty lines: predicted lines that are empty while the source line is not.
- brackets: over the lines whose teacher line contains a bracket character, how
  many predicted lines contain a bracket character (kept) and how many have a
  balanced bracket sequence (matched).

Usage:
    python train_research/tools/compare_stats.py --source SET.jsonl \
        --teacher TEACHER.jsonl --pred LABEL=PREDS.jsonl [--pred ...]
"""

import argparse
import json
import sys
from pathlib import Path

# First-person forms: boku, ore, watashi, atashi, uchi.
FIRST_PERSON = ["\u50d5", "\u4ffa", "\u79c1", "\u3042\u305f\u3057", "\u3046\u3061"]
# Doubled punctuation: ideographic comma/full stop combinations.
DOUBLED_PUNCT = ["\u3001\u3001", "\u3002\u3002", "\u3001\u3002", "\u3002\u3001"]
BRACKET_PAIRS = {
    "\uff08": "\uff09",
    "\u3010": "\u3011",
    "\u300c": "\u300d",
    "\u300e": "\u300f",
    "(": ")",
    "[": "]",
}
BRACKET_CHARS = set(BRACKET_PAIRS) | set(BRACKET_PAIRS.values())
CLOSERS = set(BRACKET_PAIRS.values())


def load_songs(path):
    """Return {id: lines} for a jsonl file of {"id", "lines"} records."""
    songs = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            songs[rec["id"]] = list(rec["lines"])
    return songs


def has_repeat(line):
    for n in range(2, 7):
        for i in range(len(line) - 2 * n + 1):
            if line[i : i + n] == line[i + n : i + 2 * n]:
                return True
    return False


def _is_ja_char(ch):
    return ("\u3040" <= ch <= "\u309f") or ("\u4e00" <= ch <= "\u9fff")


def has_char_stutter3(line):
    """Same hiragana or kanji repeated 3+ times in a row (e.g. 'るるる')."""
    for i in range(len(line) - 2):
        if _is_ja_char(line[i]) and line[i] == line[i + 1] == line[i + 2]:
            return True
    return False


def has_two_char_repeat(line):
    """Whole line collapsed to a single Japanese character repeated twice."""
    s = line.strip()
    return len(s) == 2 and _is_ja_char(s[0]) and s[0] == s[1]


def is_collapsed_short(line, src_line):
    """Severely under-translated non-empty line relative to source length."""
    s = src_line.strip()
    h = line.strip()
    if not s or not h:
        return False
    if len(s) >= 12 and len(h) <= 2:
        return True
    if len(s) >= 20 and (len(h) / len(s)) < 0.15:
        return True
    return False


def is_low_unique_ratio(line):
    """4+ char line whose unique-character ratio collapses to <= 0.45."""
    h = line.strip()
    return len(h) >= 4 and (len(set(h)) / len(h)) <= 0.45


def brackets_balanced(line):
    stack = []
    for ch in line:
        if ch in BRACKET_PAIRS:
            stack.append(BRACKET_PAIRS[ch])
        elif ch in CLOSERS:
            if not stack or stack[-1] != ch:
                return False
            stack.pop()
    return not stack


def stats_for(pred, source, teacher):
    n_songs = 0
    n_lines = 0
    empty = 0
    repeated = 0
    doubled = 0
    stutter3 = 0
    two_char_rep = 0
    collapsed_short = 0
    low_uniq = 0
    broken_lines = 0
    fp_denominator = 0
    fp_mixed = 0
    bracket_lines = 0
    bracket_kept = 0
    bracket_matched = 0
    for song_id, pred_lines in pred.items():
        src_lines = source.get(song_id)
        tea_lines = teacher.get(song_id)
        if src_lines is None or tea_lines is None:
            continue
        n_songs += 1
        forms = set()
        for i, line in enumerate(pred_lines):
            n_lines += 1
            src_line = src_lines[i] if i < len(src_lines) else ""
            if line == "" and src_line.strip() != "":
                empty += 1
            if has_repeat(line):
                repeated += 1
            if any(p in line for p in DOUBLED_PUNCT):
                doubled += 1
            c_st3 = has_char_stutter3(line)
            c_2r = has_two_char_repeat(line)
            c_col = is_collapsed_short(line, src_line)
            c_lu = is_low_unique_ratio(line)
            stutter3 += int(c_st3)
            two_char_rep += int(c_2r)
            collapsed_short += int(c_col)
            low_uniq += int(c_lu)
            if c_st3 or c_2r or c_col or c_lu:
                broken_lines += 1
            for form in FIRST_PERSON:
                if form in line:
                    forms.add(form)
            tea_line = tea_lines[i] if i < len(tea_lines) else ""
            if any(ch in BRACKET_CHARS for ch in tea_line):
                bracket_lines += 1
                if any(ch in BRACKET_CHARS for ch in line):
                    bracket_kept += 1
                    if brackets_balanced(line):
                        bracket_matched += 1
        if forms:
            fp_denominator += 1
            if len(forms) >= 2:
                fp_mixed += 1
    return {
        "songs": n_songs,
        "lines": n_lines,
        "empty_lines": empty,
        "repeated_lines": repeated,
        "repeated_pct": round(100.0 * repeated / n_lines, 1) if n_lines else 0.0,
        "doubled_punct_lines": doubled,
        "doubled_punct_pct": round(100.0 * doubled / n_lines, 1) if n_lines else 0.0,
        "stutter3_lines": stutter3,
        "two_char_rep_lines": two_char_rep,
        "collapsed_short_lines": collapsed_short,
        "low_uniq_lines": low_uniq,
        "broken_lines": broken_lines,
        "broken_pct": round(100.0 * broken_lines / n_lines, 1) if n_lines else 0.0,
        "first_person_mixed": fp_mixed,
        "first_person_songs": fp_denominator,
        "bracket_lines": bracket_lines,
        "bracket_kept": bracket_kept,
        "bracket_matched": bracket_matched,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Aggregate stats for evaluation outputs.")
    parser.add_argument("--source", required=True, help="eval input set jsonl (id, lines)")
    parser.add_argument("--teacher", required=True, help="teacher reference jsonl (id, lines)")
    parser.add_argument(
        "--pred", action="append", required=True,
        help="LABEL=predictions.jsonl (repeatable)",
    )
    args = parser.parse_args(argv)

    source = load_songs(Path(args.source))
    teacher = load_songs(Path(args.teacher))
    for spec in args.pred:
        label, _, file = spec.partition("=")
        if not file:
            print(f"bad --pred {spec!r}, expected LABEL=FILE", file=sys.stderr)
            return 2
        pred = load_songs(Path(file))
        s = stats_for(pred, source, teacher)
        print(
            f"{label}: songs={s['songs']} lines={s['lines']} "
            f"empty={s['empty_lines']} repeated={s['repeated_lines']} ({s['repeated_pct']}%) "
            f"doubled_punct={s['doubled_punct_lines']} ({s['doubled_punct_pct']}%) "
            f"broken={s['broken_lines']} ({s['broken_pct']}%, "
            f"st3={s['stutter3_lines']}/2r={s['two_char_rep_lines']}/col={s['collapsed_short_lines']}/lu={s['low_uniq_lines']}) "
            f"first_person_mixed={s['first_person_mixed']}/{s['first_person_songs']} "
            f"brackets kept={s['bracket_kept']} matched={s['bracket_matched']} "
            f"of {s['bracket_lines']}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
