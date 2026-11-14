"""教師訳の行単位の選別（モデルを使わない規則のみ）。

行を落とすと、その行を含む窓は学習に使わず、曲をそこで区切る。
報告は規則ごとの件数だけで、行の本文は出さない。
"""

import collections
import re

REASONS = ("empty", "identical", "no_japanese", "length_ratio", "repeated_char")

_ASCII_LETTER = re.compile(r"[a-zA-Z]")
_JAPANESE = re.compile(
    "[ぁ-ゟ"  # hiragana
    "゠-ヿ"  # katakana (includes the long-vowel mark)
    "ｦ-ﾟ"  # half-width katakana
    "一-鿿"  # CJK unified ideographs
    "㐀-䶿"  # CJK unified ideographs extension A
    "々]"  # iteration mark 々
)
_REPEATED_CHAR = re.compile(r"(.)\1{9,}", re.DOTALL)


def _ascii_letter_count(text):
    return len(_ASCII_LETTER.findall(text))


def _has_japanese(text):
    return _JAPANESE.search(text) is not None


def _has_long_run(text):
    return _REPEATED_CHAR.search(text) is not None


def line_drop_reason(src, tgt):
    """行の組を落とすなら理由（REASONS の一つ）を、残すなら None を返す。"""
    src = src.strip()
    tgt = tgt.strip()
    src_is_substantive = _ascii_letter_count(src) > 3

    if tgt == "":
        return "empty"
    if tgt == src and src_is_substantive:
        return "identical"
    if src_is_substantive and not _has_japanese(tgt):
        return "no_japanese"
    if len(src) >= 10 and (len(tgt) > 3 * len(src) or 10 * len(tgt) < len(src)):
        return "length_ratio"
    if _has_long_run(tgt) and not _has_long_run(src):
        return "repeated_char"
    return None


def split_song(src_lines, tgt_lines):
    """1 曲の並行リストを、落とさなかった行の連続する区間に分ける。

    戻り値は (区間の列, Counter) で、区間は (原文の行, 訳の行) の組。
    Counter には規則ごとの落とした件数と、lines_in / lines_kept / segments を入れる。
    """
    if len(src_lines) != len(tgt_lines):
        raise ValueError(
            f"line count mismatch: {len(src_lines)} source vs {len(tgt_lines)} target"
        )

    counter = collections.Counter({reason: 0 for reason in REASONS})
    segments = []
    current_src = []
    current_tgt = []

    for src, tgt in zip(src_lines, tgt_lines):
        counter["lines_in"] += 1
        reason = line_drop_reason(src, tgt)
        if reason is None:
            counter["lines_kept"] += 1
            current_src.append(src)
            current_tgt.append(tgt)
            continue

        counter[reason] += 1
        if current_src:
            segments.append((current_src, current_tgt))
            current_src, current_tgt = [], []

    if current_src:
        segments.append((current_src, current_tgt))

    counter["segments"] = len(segments)
    return segments, counter


def filter_songs(songs):
    """(原文の行, 訳の行) の列を受け取り、全曲の区間と合計の Counter を返す。"""
    all_segments = []
    total = collections.Counter({reason: 0 for reason in REASONS})
    total.update({"lines_in": 0, "lines_kept": 0, "segments": 0})
    total["songs_in"] = 0
    total["songs_with_drops"] = 0

    for src_lines, tgt_lines in songs:
        segments, counter = split_song(src_lines, tgt_lines)
        all_segments.extend(segments)
        for key, value in counter.items():
            total[key] += value
        total["songs_in"] += 1
        if any(counter[reason] for reason in REASONS):
            total["songs_with_drops"] += 1

    return all_segments, total
