"""Positional line extraction from a teacher response (Python 3.10+, standard library only).

A response is usable when its item lines can be taken as the n_in source lines. Two rules:
- "count_match": parse_response says the numbering is exactly 1..n_in; lines are taken by number.
- "position": the numbering is wrong (repeated or skipped numbers) but the response holds exactly
  n_in item lines, no other non-blank line, and no empty text; lines are taken in appearance order.
"""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "teacher_research" / "tools"))

from parse import FULLWIDTH_DIGITS, ITEM_RE, parse_response  # noqa: E402


def extract_lines(text, n_in):
    """Return {"lines": list[str] | None, "method": "count_match" | "position" | None}."""
    if n_in <= 0:
        return {"lines": None, "method": None}
    text = text or ""
    parsed = parse_response(text, n_in)
    if parsed["count_match"]:
        items = parsed["items"]
        return {"lines": [items[str(k)] for k in range(1, n_in + 1)], "method": "count_match"}

    texts = []
    non_item_lines = 0
    for raw in text.translate(FULLWIDTH_DIGITS).splitlines():
        if not raw.strip():
            continue
        m = ITEM_RE.match(raw)
        if not m:
            non_item_lines += 1
            continue
        texts.append(m.group(2).strip())
    if len(texts) == n_in and non_item_lines == 0 and all(texts):
        return {"lines": texts, "method": "position"}
    return {"lines": None, "method": None}
