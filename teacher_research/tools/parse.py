"""Response parsing and count-match metrics (fixed by the benchmark decisions)."""

import re

FULLWIDTH_DIGITS = str.maketrans("０１２３４５６７８９", "0123456789")
ITEM_RE = re.compile(r"^\s*(\d+)[.)、．:：]\s*(.*)$")


def parse_response(text, n_in):
    normalised = text.translate(FULLWIDTH_DIGITS)
    items = {}
    all_numbers = []
    non_item_lines = 0
    for raw in normalised.splitlines():
        if not raw.strip():
            continue
        m = ITEM_RE.match(raw)
        if not m:
            non_item_lines += 1
            continue
        num = int(m.group(1))
        all_numbers.append(num)
        items.setdefault(num, m.group(2).strip())

    found_in_range = {k for k in items if 1 <= k <= n_in}
    duplicates = len(all_numbers) != len(set(all_numbers))
    out_of_range = any(k > n_in or k < 1 for k in all_numbers)
    has_extra = out_of_range or non_item_lines > 0 or duplicates
    count_match = (
        not has_extra
        and found_in_range == set(range(1, n_in + 1))
        and all(items[k] for k in range(1, n_in + 1))
    )
    return {
        "n_in": n_in,
        "n_items": len(found_in_range),
        "has_extra": has_extra,
        "count_match": count_match,
        "refusal": len(all_numbers) == 0,
        "non_item_lines": non_item_lines,
        "duplicate_numbers": duplicates,
        "items": {str(k): v for k, v in sorted(items.items())},
    }
