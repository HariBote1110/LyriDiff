"""Build a self-contained HTML side-by-side review page for lyric translations.

Columns: source (原文), teacher (教師), then each --col label in the given order.
Output is refused unless it lies under the repo's data/ directory or /Volumes/ExtendSSD-W/.
"""

import argparse
import html
import json
import os
import sys

REPO = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
ALLOWED_ROOTS = [os.path.join(REPO, "data"), "/Volumes/ExtendSSD-W"]

CSS = """
:root { --bg:#fafafa; --fg:#1d1d1f; --line:#d0d0d6; --head:#eeeef2; --num:#6e6e73; }
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) { --bg:#1c1c1e; --fg:#f2f2f7; --line:#3a3a3c; --head:#2c2c2e; --num:#98989d; }
}
:root[data-theme="dark"] { --bg:#1c1c1e; --fg:#f2f2f7; --line:#3a3a3c; --head:#2c2c2e; --num:#98989d; }
body { background: var(--bg); color: var(--fg); font-family: -apple-system, "Hiragino Sans", sans-serif;
       margin: 16px; }
h2 { font-size: 16px; margin: 24px 0 8px; }
.wrap { overflow-x: auto; max-width: 100%; }
table { border-collapse: collapse; min-width: 100%; font-size: 14px; }
th, td { border: 1px solid var(--line); padding: 4px 8px; text-align: left; vertical-align: top;
         white-space: pre-wrap; min-width: 9em; }
thead th { position: sticky; top: 0; background: var(--head); z-index: 1; }
td.n, th.n { color: var(--num); text-align: right; min-width: 2.5em; position: sticky; left: 0;
             background: var(--bg); }
"""


def is_allowed_out(path):
    resolved = os.path.realpath(os.path.abspath(path))
    for root in ALLOWED_ROOTS:
        real_root = os.path.realpath(root)
        if resolved == real_root or resolved.startswith(real_root + os.sep):
            return True
    return False


def read_map(path):
    out = {}
    with open(path, encoding="utf-8") as f:
        for raw in f:
            if not raw.strip():
                continue
            row = json.loads(raw)
            out[row["id"]] = row["lines"]
    return out


def read_rows(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for raw in f:
            if raw.strip():
                rows.append(json.loads(raw))
    return rows


def _cell(text):
    return f'<td class="c">{html.escape(text)}</td>'


def build_html(sources, teacher, cols):
    e = html.escape
    headers = ["原文", "教師"] + [label for label, _ in cols]
    parts = [
        "<!doctype html>",
        '<html lang="ja"><head>',
        '<meta charset="utf-8">',
        '<meta name="viewport" content="width=device-width, initial-scale=1">',
        "<title>Stage 0 review</title>",
        f"<style>{CSS}</style>",
        "</head><body>",
        "<h1 style=\"font-size:18px\">ステージ0 目視レビュー</h1>",
    ]
    for song in sources:
        sid = song["id"]
        src = song["lines"]
        t_lines = teacher.get(sid, [])
        col_lines = [vals.get(sid, []) for _, vals in cols]
        parts.append(f"<h2>曲 {e(str(sid))}</h2>")
        parts.append('<div class="wrap"><table><thead><tr><th class="n">行</th>')
        parts.extend(f"<th>{e(h)}</th>" for h in headers)
        parts.append("</tr></thead><tbody>")
        for k, text in enumerate(src):
            parts.append(f'<tr><td class="n">{k + 1}</td>')
            parts.append(_cell(text))
            parts.append(_cell(t_lines[k] if k < len(t_lines) else ""))
            for vals in col_lines:
                parts.append(_cell(vals[k] if k < len(vals) else ""))
            parts.append("</tr>")
        parts.append("</tbody></table></div>")
    parts.append("</body></html>")
    return "\n".join(parts)


def _parse_labelled(arg):
    label, _, path = arg.partition("=")
    if not label or not path:
        raise ValueError("expected LABEL=PATH")
    return label, path


def main(argv=None):
    p = argparse.ArgumentParser(description="Build the stage 0 side-by-side review page.")
    p.add_argument("--source", required=True)
    p.add_argument("--teacher", required=True)
    p.add_argument("--col", action="append", default=[], metavar="LABEL=PATH")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)

    if not is_allowed_out(args.out):
        sys.stderr.write("refused: --out must be under the repo data/ directory or /Volumes/ExtendSSD-W/\n")
        return 2

    sources = read_rows(args.source)
    teacher = read_map(args.teacher)
    cols = []
    for spec in args.col:
        label, path = _parse_labelled(spec)
        cols.append((label, read_map(path)))

    page = build_html(sources, teacher, cols)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(page)
    sys.stdout.write(f"wrote {os.path.getsize(args.out)} bytes\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
