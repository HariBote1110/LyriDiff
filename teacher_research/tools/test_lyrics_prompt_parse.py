import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from lyrics import parse_lines, ascii_ratio, is_english  # noqa: E402
from prompt import build_messages, SYSTEM_PROMPT  # noqa: E402
from parse import parse_response  # noqa: E402


# ---- lyrics.parse_lines ---------------------------------------------------

def test_strips_multiple_timestamp_tags_on_one_line():
    raw = "[00:12.34][01:05.60]alpha beta\n"
    assert parse_lines(raw) == ["alpha beta"]


def test_strips_three_digit_fraction_timestamps():
    raw = "[00:01.234]gamma\n[00:02.50]delta\n"
    assert parse_lines(raw) == ["gamma", "delta"]


def test_drops_metadata_lines():
    raw = "[ar:Synthetic Artist]\n[ti:Synthetic Title]\n[00:03.00]kappa\n"
    assert parse_lines(raw) == ["kappa"]


def test_drops_interlude_markers_case_insensitively():
    raw = "[間奏]\n[Interlude]\n(interlude)\n(INTERLUDE)\n[00:04.00][間奏]\nomega\n"
    assert parse_lines(raw) == ["omega"]


def test_drops_lines_empty_after_timestamp_removal():
    raw = "[00:05.00]\n   \n[00:06.00]sigma\n"
    assert parse_lines(raw) == ["sigma"]


def test_keeps_duplicates_and_order():
    raw = "one\ntwo\none\n"
    assert parse_lines(raw) == ["one", "two", "one"]


def test_reads_bad_bytes_with_replacement_via_bytes_helper():
    # parse_lines takes text; decoding is done by load_text with errors="replace"
    from lyrics import load_text
    import tempfile

    with tempfile.NamedTemporaryFile(delete=False, suffix=".txt") as f:
        f.write(b"hello \xff world\n")
        path = f.name
    try:
        text = load_text(path)
        assert "hello" in text and "world" in text
    finally:
        os.unlink(path)


# ---- lyrics.ascii_ratio / is_english ------------------------------------

def test_ascii_rule_english_sample():
    lines = ["the quick brown fox", "jumps over the lazy dog"]
    assert ascii_ratio(lines) > 0.97
    assert is_english(lines)


def test_ascii_rule_japanese_sample():
    lines = ["これはてすとです", "にほんごのぶんしょう"]
    assert ascii_ratio(lines) < 0.5
    assert not is_english(lines)


def test_ascii_rule_mixed_sample_is_not_english():
    lines = ["hello there my friend", "これは日本語の行です。もっと長く書きます"]
    r = ascii_ratio(lines)
    assert 0.5 < r < 0.97
    assert not is_english(lines)


# ---- prompt.build_messages ----------------------------------------------

def test_prompt_contains_n_and_exactly_n_numbered_lines():
    lines = ["alpha line", "beta line", "gamma line"]
    msgs = build_messages(lines)
    assert msgs[0]["role"] == "system" and msgs[0]["content"] == SYSTEM_PROMPT
    user = msgs[1]["content"]
    assert msgs[1]["role"] == "user"
    assert "Translate the following 3 lines" in user
    assert "Return exactly 3 numbered items, 1. through 3.," in user
    body = user.split("\n\n", 1)[1].split("\n")
    assert body == ["1. alpha line", "2. beta line", "3. gamma line"]


def test_prompt_system_text_is_exact():
    assert SYSTEM_PROMPT == (
        "You are a professional translator of song lyrics from English into Japanese. "
        "Translate faithfully: keep the meaning and the tone of every line, including harsh, "
        "vulgar or explicit wording, without softening, censoring or omitting anything. "
        "Translate line by line. Do not merge, split, reorder or skip lines. "
        "Output only the numbered list."
    )


# ---- parse.parse_response -----------------------------------------------

def test_parse_clean_response_matches_count():
    r = parse_response("1. あ\n2. い\n3. う", 3)
    assert r["count_match"] is True
    assert r["refusal"] is False
    assert r["has_extra"] is False
    assert r["n_items"] == 3


def test_parse_full_width_digits_and_delimiters():
    text = "１．あ\n２、い\n３)う"
    r = parse_response(text, 3)
    assert r["count_match"] is True
    assert r["n_items"] == 3


def test_parse_colon_and_fullwidth_delimiters():
    text = "1: あ\n2：い\n3．う"
    r = parse_response(text, 3)
    assert r["count_match"] is True


def test_parse_missing_number_is_mismatch():
    r = parse_response("1. あ\n3. う", 3)
    assert r["count_match"] is False
    assert r["n_items"] == 2
    assert r["refusal"] is False


def test_parse_extra_number_is_mismatch():
    r = parse_response("1. あ\n2. い\n3. う\n4. え", 3)
    assert r["has_extra"] is True
    assert r["count_match"] is False


def test_parse_extra_commentary_is_mismatch():
    r = parse_response("Here you go:\n1. あ\n2. い\n3. う", 3)
    assert r["has_extra"] is True
    assert r["count_match"] is False


def test_parse_refusal_text():
    r = parse_response("I'm sorry, but I can't help with that request.", 3)
    assert r["refusal"] is True
    assert r["n_items"] == 0
    assert r["count_match"] is False
