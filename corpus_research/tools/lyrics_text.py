"""Lyrics text preparation, English-candidate classification and text-level dedupe.

Rules follow corpus_research/notes/lrclib-distribution.md (decisions in the
research plan). Nothing here writes lyric text anywhere except through the
caller; functions return values only.
"""

import hashlib
import re

TS_RE = re.compile(r"\[\d{1,3}[:.]\d{2}(?:[.:]\d{1,3})?\]")
WORD_RE = re.compile(r"<\d{1,3}:\d{2}(?:\.\d{1,3})?>")
META_RE = re.compile(r"^\[[a-zA-Z]+:.*\]$")
TOKEN_RE = re.compile(r"[a-z']+")

EN_STOP = frozenset({
    "the", "and", "you", "to", "my", "it", "of", "that", "is", "your", "be",
    "for", "we", "but", "with", "this", "don't", "i'm", "know", "when", "what",
    "just", "like", "if", "can", "are", "not", "do", "have", "was", "they",
    "she", "her", "from", "will", "there", "i", "so", "it's", "never", "can't",
    "i'll", "we're", "you're",
})


def key_normalise(value):
    """Lower-case and collapse whitespace runs; None becomes ''."""
    return " ".join((value or "").lower().split())


def choose_source_text(plain, synced):
    """Plain lyrics when non-blank; otherwise synced lyrics with tags removed."""
    if plain and plain.strip():
        return plain
    if not synced:
        return ""
    return WORD_RE.sub("", TS_RE.sub("", synced))


def split_lines(text):
    """Split, strip, drop empty lines and LRC metadata lines. Keeps duplicates."""
    lines = []
    for raw in text.split("\n"):
        line = raw.strip()
        if not line or META_RE.match(line):
            continue
        lines.append(line)
    return lines


def song_lines(plain, synced):
    """The song's lines according to the source-choice and line rules."""
    return split_lines(choose_source_text(plain, synced))


def ascii_ratio(lines):
    """Fraction of ASCII characters in the concatenated lines (no separator)."""
    text = "".join(lines)
    if not text:
        return 0.0
    return sum(1 for ch in text if ord(ch) < 128) / len(text)


def en_stop_ratio(lines):
    """Fraction of [a-z']+ tokens (lower-cased) that belong to EN_STOP."""
    tokens = TOKEN_RE.findall("\n".join(lines).lower())
    if not tokens:
        return 0.0
    return sum(1 for tok in tokens if tok in EN_STOP) / len(tokens)


def classify(ascii_value, stop_value, n_lines):
    """Return (candidate, strict) for the given statistics."""
    candidate = (
        ascii_value >= 0.90 and stop_value >= 0.15 and 4 <= n_lines <= 400
    )
    strict = (
        ascii_value > 0.97 and stop_value >= 0.25 and 8 <= n_lines <= 200
    )
    return candidate, strict


def text_sha1(lines):
    """SHA-1 of lines lower-cased with non letter/digit characters removed."""
    normalised = (
        "".join(ch for ch in line.lower() if ch.isalnum()) for line in lines
    )
    return hashlib.sha1("\n".join(normalised).encode("utf-8")).hexdigest()


def apply_dedupe(conn, batch_size=5000):
    """Set songs.keep by the two-step rule over strict=1 rows.

    Step 1: per (artist_key, title_key), keep one row preferring has_synced=1,
    then larger n_lines, then smaller track_id. Step 2: among step-1 survivors,
    per text_sha1 keep the smallest track_id.

    Space-conscious for a large table: the keep column is added with DEFAULT 0
    (metadata only, no row rewrite), and only survivors are updated, in
    committed batches, so the rewrite never needs the whole table's worth of
    free space at once.
    """
    columns = {row[1] for row in conn.execute("PRAGMA table_info(songs)")}
    if "keep" not in columns:
        conn.execute("ALTER TABLE songs ADD COLUMN keep INTEGER DEFAULT 0")
    else:
        conn.execute("UPDATE songs SET keep = 0 WHERE keep <> 0")
    conn.commit()
    conn.execute("DROP TABLE IF EXISTS temp._dedupe_step1")
    conn.execute("DROP TABLE IF EXISTS temp._dedupe_survivors")
    conn.execute(
        """
        CREATE TEMP TABLE _dedupe_step1 AS
        SELECT track_id, text_sha1 FROM (
            SELECT track_id, text_sha1,
                   ROW_NUMBER() OVER (
                       PARTITION BY artist_key, title_key
                       ORDER BY has_synced DESC, n_lines DESC, track_id ASC
                   ) AS rn
            FROM songs
            WHERE strict = 1
        ) WHERE rn = 1
        """
    )
    conn.execute(
        """
        CREATE TEMP TABLE _dedupe_survivors AS
        SELECT track_id FROM (
            SELECT track_id,
                   ROW_NUMBER() OVER (
                       PARTITION BY text_sha1 ORDER BY track_id ASC
                   ) AS rn
            FROM _dedupe_step1
        ) WHERE rn = 1
        """
    )
    conn.commit()
    last = -(2 ** 62)
    while True:
        ids = [
            row[0] for row in conn.execute(
                "SELECT track_id FROM _dedupe_survivors "
                "WHERE track_id > ? ORDER BY track_id LIMIT ?",
                (last, batch_size),
            )
        ]
        if not ids:
            break
        conn.executemany(
            "UPDATE songs SET keep = 1 WHERE track_id = ?", [(i,) for i in ids]
        )
        conn.commit()
        last = ids[-1]
    conn.execute("DROP TABLE _dedupe_step1")
    conn.execute("DROP TABLE _dedupe_survivors")
    conn.commit()
