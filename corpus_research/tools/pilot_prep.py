"""Pre-processing of stored lyric lines for the 2,000-song pilot.

Rules are fixed by corpus_research/notes/pilot-2000.md (decisions for the pilot).
Functions return values only; nothing here writes lyric text.
"""

import re

SQUARE_RE = re.compile(r"^\s*\[[^\]]*\]\s*$")
REPEAT_RE = re.compile(
    r"^\s*[\(\[]?\s*(?:x\s*\d+|\d+\s*x|repeat(?:\s+\d+)?(?:\s+times)?)\s*[\)\]]?\s*$",
    re.IGNORECASE,
)
ROUND_RE = re.compile(r"^\s*\([^()]*\)\s*$")
SUFFIX_RE = re.compile(r"\s*[\(\[]\s*x\s*\d+\s*[\)\]]\s*$", re.IGNORECASE)
TOKEN_RE = re.compile(r"[a-z']+")

MIN_LINES = 8
MAX_LINE_CHARS = 100

# Explicit-language flag: a fixed list of 34 common English profanities and
# explicit sexual / violent slang (34 entries). EXPLICIT_EXACT must match a whole token;
# EXPLICIT_PREFIXES match when the token starts with the stem.
EXPLICIT_EXACT = frozenset({
    "ass", "dick", "dicks", "cock", "cocks", "cum", "pussy", "pussies", "tits",
    "nipple", "nipples", "sex", "sexy", "fag", "fags", "dildo", "hoe",
})
EXPLICIT_PREFIXES = (
    "fuck", "shit", "bitch", "bastard", "cunt", "whore", "slut", "piss",
    "motherfuck", "asshole", "porn", "orgasm", "horny", "blowjob", "rape",
    "faggot", "damn",
)

ZERO_STATS = {"dropped_square": 0, "dropped_repeat": 0, "kept_round": 0, "stripped_suffix": 0}


def _normalise_token(tok):
    if tok.endswith("in'"):
        return tok[:-3] + "ing"
    return tok


def is_explicit_line(line):
    for raw in TOKEN_RE.findall(line.lower()):
        tok = _normalise_token(raw)
        if tok in EXPLICIT_EXACT or tok.startswith(EXPLICIT_PREFIXES):
            return True
    return False


def explicit_line_flags(lines):
    return [is_explicit_line(line) for line in lines]


def prepare(lines):
    """Apply the pre-processing rules to stored lines.

    Returns (kept_lines, stats, reject_reason). reject_reason is None or one of
    'too_few_lines' (fewer than 8 lines remain) and 'long_line' (a line over
    100 characters). The line-count upper bound (120) is checked upstream.
    """
    stats = dict(ZERO_STATS)
    kept = []
    for raw in lines:
        if SQUARE_RE.match(raw):
            stats["dropped_square"] += 1
            continue
        if REPEAT_RE.match(raw):
            stats["dropped_repeat"] += 1
            continue
        line = raw
        if ROUND_RE.match(line):
            stats["kept_round"] += 1
        stripped = SUFFIX_RE.sub("", line).strip()
        if stripped != line.strip():
            stats["stripped_suffix"] += 1
        line = stripped
        if not line:
            stats["dropped_repeat"] += 1
            continue
        kept.append(line)
    if len(kept) < MIN_LINES:
        return kept, stats, "too_few_lines"
    if any(len(line) > MAX_LINE_CHARS for line in kept):
        return kept, stats, "long_line"
    return kept, stats, None
