"""教師訳の行単位の選別（モデルを使わない規則のみ）。

行を落とすと、その行を含む窓は学習に使わず、曲をそこで区切る。
報告は規則ごとの件数だけで、行の本文は出さない。
"""

import collections
import re

REASONS = ("empty", "identical", "no_japanese", "length_ratio", "repeated_char", "romaji")

_ASCII_LETTER = re.compile(r"[a-zA-Z]")
_ASCII_WORD = re.compile(r"[A-Za-z]+")
_JAPANESE = re.compile(
    "[ぁ-ゟ"  # hiragana
    "゠-ヿ"  # katakana (includes the long-vowel mark)
    "ｦ-ﾟ"  # half-width katakana
    "一-鿿"  # CJK unified ideographs
    "㐀-䶿"  # CJK unified ideographs extension A
    "々]"  # iteration mark 々
)
_REPEATED_CHAR = re.compile(r"(.)\1{9,}", re.DOTALL)

# Strictly matches Japanese romaji (Hepburn + Kunrei, geminates, long vowels, coda n).
_ROMAJI_SYLLABLE = (
    r"(?:"
    r"[kstpbgzjdc](?=[kstpbgzjdc])"  # geminate sokuon (kk, tt, pp, ss, tch, etc.)
    r"|(?:sh|ch|ts|ky|gy|ny|hy|by|py|my|ry|sy|ty|zy|dy|fy|kw|gw)[aiueo]"
    r"|[kgsztdnhbpmyrwfjv][aiueo]"
    r"|[aiueo]"
    r"|n(?![aiueoy])"  # moraic n before consonant or word end
    r")"
)
_ROMAJI_WORD_RE = re.compile(rf"^{_ROMAJI_SYLLABLE}+$")

# Common English words that happen to match romaji syllable rules (e.g. "no", "to", "me", "go", "so", "be", "he", "we", "do", "in", "on", "an", "my", "by", "or", "oh", "ah", "ha", "na", "la", "da", "ya", "yo", "hey", "too", "see", "man", "can", "run", "sun", "fun", "one", "two", "now", "how", "who", "you", "say", "day", "way", "may", "pay", "boy", "joy", "toy", "cry", "try", "sky", "fly", "dry", "shy", "why", "die", "lie", "tie", "pie", "eye", "ice", "age", "are", "our", "out", "but", "not", "for", "her", "him", "his", "she", "the", "and", "all", "new", "old", "big", "red", "bad", "sad", "mad", "hot", "wet", "yet", "get", "let", "set", "met", "pet", "bet", "net", "pen", "ten", "men", "hen", "den", "zen", "sin", "win", "tin", "pin", "bin", "fin", "kin", "son", "ton", "won", "gun", "bun", "nun", "ban", "fan", "pan", "tan", "van", "ran", "man", "mama", "papa", "baby", "home", "come", "some", "time", "mine", "fine", "line", "nine", "wine", "bone", "done", "gone", "none", "tone", "zone", "hope", "more", "here", "make", "take", "wake", "fake", "cake", "lake", "sake", "hate", "fate", "gate", "late", "mate", "date", "rate", "save", "wave", "gave", "have", "move", "love", "live", "give", "five", "dive", "fire", "wire", "tire", "hire", "care", "dare", "bare", "rare", "same", "name", "game", "fame", "came", "tame", "hide", "ride", "side", "wide", "tide", "fade", "made", "wade", "safe", "cafe", "face", "race", "pace", "base", "case", "rose", "nose", "pose", "lose", "note", "vote", "bite", "kite", "site", "cute", "mute", "tune", "june", "rude", "nude", "dude", "huge", "pure", "sure", "cure", "more", "sore", "core", "bore", "tore", "wore", "zero", "hero", "echo", "solo", "auto", "into", "onto", "over", "even", "ever", "open", "only", "upon", "away", "stay", "play", "pray", "gray", "okay", "yeah", "ooh", "ahh", "whoa", "woah", "uh", "um", "mm", "hmm")
_AMBIGUOUS_SHORT_OR_ENGLISH = frozenset({
    "a", "i", "o", "u", "e",
    "in", "on", "an", "no", "to", "so", "do", "go", "me", "be", "he", "we",
    "oh", "ah", "ha", "na", "da", "ya", "yo", "eh", "uh", "mm", "hm",
    "man", "can", "ran", "tan", "van", "pan", "fan", "ban",
    "men", "ten", "pen", "den", "hen", "zen",
    "sin", "win", "tin", "pin", "bin", "fin", "kin",
    "son", "ton", "won", "sun", "run", "fun", "gun", "bun", "nun",
    "too", "see", "bee", "fee", "tea", "sea", "pea",
    "die", "tie", "pie", "aye", "eye",
    "one", "two", "are", "her", "his", "him", "she", "the", "and", "for", "but", "not", "you", "now", "how", "who",
    "mama", "papa", "nana", "babe", "baby", "home", "come", "some", "time", "mine", "fine", "nine", "wine",
    "bone", "done", "gone", "none", "tone", "zone", "hope", "more", "here", "make", "take", "wake", "fake",
    "hate", "fate", "gate", "mate", "date", "rate", "save", "wave", "gave", "have", "move", "have",
    "fire", "wire", "tire", "hire", "care", "dare", "bare", "rare", "same", "name", "game", "fame", "came", "tame",
    "hide", "ride", "side", "wide", "tide", "fade", "made", "wade", "safe", "base", "rose", "nose", "pose",
    "note", "vote", "bite", "kite", "site", "mute", "tune", "june", "rude", "nude", "dude", "pure", "sure",
    "sore", "bore", "tore", "wore", "zero", "hero", "solo", "into", "onto", "even", "open", "upon",
    "away", "yeah", "ooh", "ahh", "whoa", "woah", "okay", "banana", "karaoke", "anime", "ninja", "samurai", "tsunami", "sushi", "ramen",
})


def _ascii_letter_count(text):
    return len(_ASCII_LETTER.findall(text))


def _has_japanese(text):
    return _JAPANESE.search(text) is not None


def _has_long_run(text):
    return _REPEATED_CHAR.search(text) is not None


def is_romaji_word(word: str) -> bool:
    """Return True if an ASCII word strictly decomposes into Japanese romaji morae."""
    w = word.lower()
    if not w or not w.isascii():
        return False
    return _ROMAJI_WORD_RE.match(w) is not None


def is_romaji_line(text: str) -> bool:
    """Heuristic detector for romanised Japanese lyrics lines (avoids false positives on English)."""
    if _has_japanese(text):
        return False
    words = [w.lower() for w in _ASCII_WORD.findall(text)]
    if len(words) < 3:
        return False
    romaji_hits = [w for w in words if is_romaji_word(w)]
    if len(romaji_hits) / len(words) < 0.8:
        return False
    # Require distinctive non-English romaji tokens (>= 4 chars and not in common English words).
    distinctive = [
        w for w in romaji_hits
        if len(w) >= 4 and w not in _AMBIGUOUS_SHORT_OR_ENGLISH
    ]
    if len(distinctive) >= 2:
        return True
    if len(distinctive) == 1 and len(distinctive[0]) >= 5 and len(romaji_hits) == len(words):
        return True
    return False


def is_romaji_song(lines) -> bool:
    """Return True if a song's source lines are predominantly romanised Japanese."""
    substantive = [line for line in lines if _ascii_letter_count(line) > 3]
    if len(substantive) < 4:
        return False
    hits = sum(1 for line in substantive if is_romaji_line(line))
    return hits >= 3 and (hits / len(substantive)) >= 0.4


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
    if is_romaji_line(src):
        return "romaji"
    return None


def split_song(src_lines, tgt_lines):
    """1 曲の並行リストを、落とさなかった行の連続する区間に分ける。

    戻り値は (区間の列, Counter) で、区間は (原文の行, 訳の行) の組。
    Counter には規則ごとの落とした件数と、lines_in / lines_kept / segments を入れる。
    曲全体がローマ字日本語と判定された場合は、その曲の全行を romaji として落とす。
    """
    if len(src_lines) != len(tgt_lines):
        raise ValueError(
            f"line count mismatch: {len(src_lines)} source vs {len(tgt_lines)} target"
        )

    counter = collections.Counter({reason: 0 for reason in REASONS})
    if is_romaji_song(src_lines):
        counter["lines_in"] = len(src_lines)
        counter["lines_kept"] = 0
        counter["romaji"] = len(src_lines)
        counter["segments"] = 0
        return [], counter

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
