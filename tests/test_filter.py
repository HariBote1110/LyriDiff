"""lyridiff.filter の行単位の選別規則と曲の区切りのテスト。

テストの原文・訳文は、すべて筆者が作った短い文である。
"""

import collections

import pytest

from lyridiff.filter import REASONS, filter_songs, line_drop_reason, split_song


def jp(n):
    """重複の少ない 10 字の周期から、長さ n の日本語の文字列を作る。"""
    return ("あいうえおかきくけこ" * (n // 10 + 1))[:n]


# --- 規則 1: empty -----------------------------------------------------------

def test_empty_target_is_dropped():
    assert line_drop_reason("Hello there friend", "") == "empty"


def test_whitespace_only_target_is_dropped_as_empty():
    assert line_drop_reason("Hello there friend", "  \t ") == "empty"


def test_non_empty_target_is_not_dropped_as_empty():
    assert line_drop_reason("Hello there friend", jp(5)) is None


# --- 規則 2: identical -------------------------------------------------------

def test_identical_with_four_ascii_letters_is_dropped():
    assert line_drop_reason("Hello there", "Hello there") == "identical"


def test_identical_compares_after_strip():
    assert line_drop_reason("  Hello there ", "Hello there") == "identical"


def test_identical_with_exactly_four_letters_is_dropped():
    assert line_drop_reason("a1b2c3d", "a1b2c3d") == "identical"


def test_identical_with_exactly_three_letters_is_not_dropped():
    assert line_drop_reason("a1b2c3", "a1b2c3") is None


def test_identical_but_different_text_is_not_dropped():
    assert line_drop_reason("Hello there", "こんにちは") is None


# --- 規則 3: no_japanese -----------------------------------------------------

def test_no_japanese_with_four_letters_is_dropped():
    assert line_drop_reason("Hello there", "123 !?") == "no_japanese"


def test_no_japanese_with_exactly_four_letters_is_dropped():
    assert line_drop_reason("a1b2c3d", "123") == "no_japanese"


def test_no_japanese_with_exactly_three_letters_is_not_dropped():
    assert line_drop_reason("a1b2c3", "123") is None


def test_japanese_in_target_prevents_no_japanese():
    assert line_drop_reason("Hello there", "はい") is None


@pytest.mark.parametrize(
    "tgt",
    [
        "あいうえお",  # hiragana
        "カタカナ",  # katakana
        "漢字",  # kanji (CJK unified ideographs)
        "ラーメン",  # long-vowel mark ー is in the katakana range
        "ｶﾀｶﾅ",  # half-width katakana
        "人々",  # iteration mark 々
    ],
)
def test_japanese_scripts_are_recognised(tgt):
    assert line_drop_reason("Hello there", tgt) is None


@pytest.mark.parametrize("tgt", ["1234!?", "ABC xyz", "+-*/"])
def test_digits_punctuation_and_latin_are_not_japanese(tgt):
    assert line_drop_reason("Hello there", tgt) == "no_japanese"


# --- 規則 4: length_ratio ----------------------------------------------------

def test_source_of_nine_characters_is_not_checked_for_length():
    assert line_drop_reason("abcdefghi", jp(40)) is None


def test_source_of_nine_characters_with_short_target_is_not_checked():
    assert line_drop_reason("abcdefghi", "あ") is None


def test_target_at_exactly_three_times_source_is_not_dropped():
    assert line_drop_reason("abcdefghij", jp(30)) is None


def test_target_above_three_times_source_is_dropped():
    assert line_drop_reason("abcdefghij", jp(31)) == "length_ratio"


def test_target_at_exactly_one_tenth_of_source_is_not_dropped():
    assert line_drop_reason("abcdefghij", "あ") is None


def test_target_below_one_tenth_of_source_is_dropped():
    assert line_drop_reason("abcdefghijklmnopqrst", "あ") == "length_ratio"


def test_target_at_one_tenth_of_twenty_character_source_is_not_dropped():
    assert line_drop_reason("abcdefghijklmnopqrst", jp(2)) is None


# --- 規則 5: repeated_char ---------------------------------------------------

def test_target_with_ten_repeats_is_dropped():
    assert line_drop_reason("abcdefghij", "あ" * 10) == "repeated_char"


def test_target_with_nine_repeats_is_not_dropped():
    assert line_drop_reason("abcdefghij", "あ" * 9 + "い") is None


def test_repeats_also_present_in_source_are_not_dropped():
    assert line_drop_reason("aaaaaaaaaa", "あ" * 10) is None


def test_nine_repeats_in_source_do_not_excuse_ten_in_target():
    assert line_drop_reason("a" * 9 + "b", "あ" * 10) == "repeated_char"


# --- 例外: 記号・間投詞だけの原文 ----------------------------------------------

@pytest.mark.parametrize(
    "src, tgt",
    [
        ("Oh", "Oh"),
        ("La", "ラ"),
        ("...", "..."),
        ("(x2)", "(x2)"),
        ("(x2)", "x2"),
        ("Oh", "Yeah"),
        ("Oh!", "123"),
    ],
)
def test_interjections_and_symbols_are_never_dropped_by_rules_2_or_3(src, tgt):
    assert line_drop_reason(src, tgt) is None


# --- 規則の順序 ----------------------------------------------------------------

def test_empty_wins_over_length_ratio():
    assert line_drop_reason("Hello there friend", "") == "empty"


def test_identical_wins_over_no_japanese():
    assert line_drop_reason("Hello there", "Hello there") == "identical"


def test_no_japanese_wins_over_length_ratio():
    assert line_drop_reason("Hello there friend", "x") == "no_japanese"


def test_length_ratio_wins_over_repeated_char():
    assert line_drop_reason("abcdefghij", "あ" * 40) == "length_ratio"


# --- split_song --------------------------------------------------------------

K1 = ("I walk home tonight", "私は今夜家に帰る")
K2 = ("Dark streets below", "暗い通りの下で")
K3 = ("Now the rain falls", "今雨が降る")
K4 = ("We sing out loud", "声を上げて歌う")
K5 = ("Goodbye my friend", "さようなら友よ")

D_EMPTY = ("Hello there friend", "")
D_IDENT = ("Hello there friend", "Hello there friend")
D_NOJP = ("I walk home tonight", "walk home")
D_RATIO = ("I walk home tonight", "あ")
D_REP = ("I walk home tonight", "あ" * 10)


def columns(pairs):
    """(原文, 訳) の組の列を、2 本の並行リストに分ける。"""
    return [p[0] for p in pairs], [p[1] for p in pairs]


def test_split_song_with_drops_at_start_middle_and_end():
    pairs = [D_EMPTY, K1, K2, D_IDENT, D_NOJP, K3, K4, D_RATIO, K5, D_REP]
    src, tgt = columns(pairs)

    segments, counter = split_song(src, tgt)

    assert segments == [
        (["I walk home tonight", "Dark streets below"], ["私は今夜家に帰る", "暗い通りの下で"]),
        (["Now the rain falls", "We sing out loud"], ["今雨が降る", "声を上げて歌う"]),
        (["Goodbye my friend"], ["さようなら友よ"]),
    ]
    assert dict(counter) == {
        "empty": 1,
        "identical": 1,
        "no_japanese": 1,
        "length_ratio": 1,
        "repeated_char": 1,
        "romaji": 0,
        "lines_in": 10,
        "lines_kept": 5,
        "segments": 3,
    }


def test_split_song_without_drops_returns_one_segment_equal_to_input():
    src, tgt = columns([K1, K2, K3])

    segments, counter = split_song(src, tgt)

    assert segments == [(src, tgt)]
    assert counter["lines_in"] == 3
    assert counter["lines_kept"] == 3
    assert counter["segments"] == 1
    assert all(counter[reason] == 0 for reason in REASONS)


def test_split_song_keeps_original_unstripped_strings():
    src = ["  I walk home tonight  "]
    tgt = [" 私は今夜家に帰る "]

    segments, _ = split_song(src, tgt)

    assert segments == [(["  I walk home tonight  "], [" 私は今夜家に帰る "])]


def test_split_song_with_all_lines_dropped_has_no_segments():
    src, tgt = columns([D_EMPTY, D_IDENT, D_NOJP, D_RATIO, D_REP])

    segments, counter = split_song(src, tgt)

    assert segments == []
    assert counter["lines_in"] == 5
    assert counter["lines_kept"] == 0
    assert counter["segments"] == 0
    assert counter["empty"] == 1
    assert counter["identical"] == 1
    assert counter["no_japanese"] == 1
    assert counter["length_ratio"] == 1
    assert counter["repeated_char"] == 1


def test_split_song_length_mismatch_raises_without_line_text():
    with pytest.raises(ValueError) as info:
        split_song(["SECRET one two"], ["SECRET", "x"])

    message = str(info.value)
    assert message
    assert "SECRET" not in message


# --- filter_songs ------------------------------------------------------------

def test_filter_songs_aggregates_segments_and_counters():
    song_a = columns([K1, K2, K3])
    song_b = columns([D_EMPTY, K4, D_RATIO, K5, D_REP])
    song_c = columns([D_IDENT, D_NOJP])
    songs = [song_a, song_b, song_c]

    per_song = [split_song(src, tgt) for src, tgt in songs]
    expected_segments = [seg for segs, _ in per_song for seg in segs]
    expected = {
        key: sum(counter[key] for _, counter in per_song)
        for key in list(REASONS) + ["lines_in", "lines_kept", "segments"]
    }
    expected["songs_in"] = len(songs)
    expected["songs_with_drops"] = sum(
        1 for _, counter in per_song if sum(counter[r] for r in REASONS) > 0
    )

    segments, counter = filter_songs(iter(songs))

    assert segments == expected_segments
    assert len(segments) == 3
    for key, value in expected.items():
        assert counter[key] == value, key
    assert counter["songs_in"] == 3
    assert counter["songs_with_drops"] == 2
    assert counter["lines_in"] == 10
    assert counter["lines_kept"] == 5


def test_filter_songs_propagates_length_mismatch():
    with pytest.raises(ValueError):
        filter_songs([(["a"], ["b", "c"])])


# --- 規則 6: romaji ----------------------------------------------------------

def test_romaji_lines_and_songs_are_dropped():
    from lyridiff.filter import is_romaji_line, is_romaji_song

    assert is_romaji_line("kokoro no naka de kimi wo omou")
    assert is_romaji_line("yozora no hoshi ga hikaru kara")
    assert line_drop_reason("kokoro no naka de kimi wo omou", "心の中で君を想う") == "romaji"
    assert not is_romaji_line("I walk home tonight under the rain")
    assert not is_romaji_line("Come home to me one more time")
    assert not is_romaji_line("Oh no, do not go away")

    romaji_song = [
        "kokoro no naka de kimi wo omou",
        "yozora no hoshi ga hikaru kara",
        "tsuki no hikari wo sagashiteru",
        "arigatou to tsutaetai yo",
        "Oh yeah",
    ]
    assert is_romaji_song(romaji_song)
    segments, counter = split_song(romaji_song, ["心の中で君を想う"] * len(romaji_song))
    assert segments == []
    assert counter["romaji"] == len(romaji_song)
    assert counter["lines_kept"] == 0

    english_song = [
        "I walk home tonight",
        "Dark streets below",
        "Now the rain falls",
        "We sing out loud",
    ]
    assert not is_romaji_song(english_song)
