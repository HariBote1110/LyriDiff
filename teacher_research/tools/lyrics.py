"""Lyric loading, line extraction and English-song selection (decisions in teacher_research notes)."""

import hashlib
import os
import re

TIMESTAMP_RE = re.compile(r"\[\d{2}[:.]\d{2}[.]\d{2,3}\]")
METADATA_RE = re.compile(r"^\[[a-z]+:")
INTERLUDE_MARKERS = {"[間奏]", "[interlude]", "(interlude)"}
ENGLISH_THRESHOLD = 0.97


def load_text(path):
    with open(path, "rb") as f:
        return f.read().decode("utf-8", errors="replace")


def parse_lines(text):
    """Return the song's line list: timestamps removed, metadata and interludes dropped."""
    kept = []
    for raw in text.splitlines():
        line = TIMESTAMP_RE.sub("", raw).strip()
        if not line:
            continue
        if METADATA_RE.match(line):
            continue
        if line.lower() in INTERLUDE_MARKERS:
            continue
        kept.append(line)
    return kept


def ascii_ratio(lines):
    joined = "".join(lines)
    if not joined:
        return 0.0
    ascii_count = sum(1 for ch in joined if ord(ch) < 128)
    return ascii_count / len(joined)


def is_english(lines):
    return ascii_ratio(lines) > ENGLISH_THRESHOLD


def is_candidate(name):
    if ".ja." in name:
        return False
    return name.endswith(".lrc") or name.endswith(".txt")


def select_english_songs(directory):
    """Return [(filename, lines)] for English songs, sorted by filename (run order)."""
    selected = []
    for name in sorted(os.listdir(directory)):
        if not is_candidate(name):
            continue
        path = os.path.join(directory, name)
        if not os.path.isfile(path):
            continue
        lines = parse_lines(load_text(path))
        if lines and is_english(lines):
            selected.append((name, lines))
    return selected


def hashed_id(filename):
    """First 12 hex chars of sha256(filename): the only song identifier allowed in committed files."""
    return hashlib.sha256(filename.encode("utf-8")).hexdigest()[:12]
