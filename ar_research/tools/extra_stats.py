"""Two extra statistics for prediction files: untranslated lines and unknown-token lines.

Prints numbers only (no lyric text) as a Markdown table.
"""

import argparse
import json
import re
import sys

JAPANESE_RE = re.compile(r"[぀-ゟ゠-ヿ一-鿿ｦ-ﾟ]")
ASCII_LETTER_RE = re.compile(r"[A-Za-z]")
UNKNOWN_TOKEN = "⁇"  # DOUBLE QUESTION MARK


def untranslated_line(line):
    """True when the line has an ASCII letter and no Japanese character."""
    s = line.strip()
    if not s:
        return False
    if not ASCII_LETTER_RE.search(s):
        return False
    return JAPANESE_RE.search(s) is None


def unknown_token_line(line):
    return UNKNOWN_TOKEN in line


def parse_labelled(arg):
    label, _, path = arg.partition("=")
    if not label or not path:
        raise ValueError("expected LABEL=PATH")
    return label, path


def pred_summary(path):
    songs = lines = untranslated = unknown = 0
    with open(path, encoding="utf-8") as f:
        for raw in f:
            if not raw.strip():
                continue
            row = json.loads(raw)
            songs += 1
            for line in row["lines"]:
                lines += 1
                if untranslated_line(line):
                    untranslated += 1
                if unknown_token_line(line):
                    unknown += 1
    pct = round(100.0 * untranslated / lines, 1) if lines else 0.0
    return {
        "songs": songs,
        "lines": lines,
        "untranslated": untranslated,
        "untranslated_pct": pct,
        "unknown_token": unknown,
    }


def meta_summary(path):
    songs = matched = 0
    total_seconds = 0.0
    with open(path, encoding="utf-8") as f:
        for raw in f:
            if not raw.strip():
                continue
            m = json.loads(raw)
            songs += 1
            if m.get("count_match"):
                matched += 1
            total_seconds += float(m.get("seconds", 0.0))
    mean = round(total_seconds / songs, 2) if songs else 0.0
    return {"songs": songs, "count_match_songs": matched, "mean_seconds": mean}


def render_table(headers, rows):
    out = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    for row in rows:
        out.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(out)


def main(argv=None):
    p = argparse.ArgumentParser(description="Untranslated and unknown-token statistics.")
    p.add_argument("--pred", action="append", required=True, metavar="LABEL=PATH")
    p.add_argument("--meta", action="append", default=[], metavar="LABEL=PATH")
    args = p.parse_args(argv)

    metas = dict(parse_labelled(m) for m in args.meta)
    headers = ["label", "songs", "lines", "untranslated", "untranslated %", "unknown token lines",
               "count_match songs", "mean s"]
    rows = []
    for spec in args.pred:
        label, path = parse_labelled(spec)
        s = pred_summary(path)
        if label in metas:
            m = meta_summary(metas[label])
            match = f"{m['count_match_songs']}/{m['songs']}"
            mean = m["mean_seconds"]
        else:
            match, mean = "-", "-"
        rows.append([label, s["songs"], s["lines"], s["untranslated"], s["untranslated_pct"],
                     s["unknown_token"], match, mean])
    print(render_table(headers, rows))
    return 0


if __name__ == "__main__":
    sys.exit(main())
