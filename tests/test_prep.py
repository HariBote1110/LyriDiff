"""lyridiff.prep の整形規則・読み取り・教師訳の組み立てのテスト。

原文・訳文は、すべて筆者が作った短い文である。
"""

import io
import json
import tarfile
import zipfile
from collections import Counter

import pytest

from lyridiff import prep


# --- 正規化 -------------------------------------------------------------------

def test_normalise_text_maps_fullwidth_to_halfwidth():
    assert prep.normalise_text("ＡＢＣ１２３") == "ABC123"


def test_normalise_text_collapses_whitespace_runs_and_strips():
    assert prep.normalise_text("  one\t two\n\nthree  ") == "one two three"


def test_normalise_text_turns_ideographic_space_into_one_space():
    assert prep.normalise_text("猫　が") == "猫 が"


# --- 特殊文字列 ---------------------------------------------------------------

@pytest.mark.parametrize("token", ["<pad>", "<unk>", "<s>", "</s>", "<mask>", "<sep>"])
def test_has_special_detects_each_token(token):
    assert prep.has_special(f"abc {token} def")


def test_has_special_ignores_ordinary_angle_brackets():
    assert not prep.has_special("a <b> c")


# --- general_drop_reason -------------------------------------------------------

GOOD_EN = "The cat sat on the mat."
GOOD_JA = "猫がマットの上に座った。"


def test_good_pair_is_kept():
    assert prep.general_drop_reason(GOOD_EN, GOOD_JA) is None


def test_empty_side_is_dropped_as_empty():
    assert prep.general_drop_reason("", GOOD_JA) == "empty"
    assert prep.general_drop_reason(GOOD_EN, "  \t ") == "empty"


def test_special_string_on_either_side_is_dropped():
    assert prep.general_drop_reason("The <mask> cat.", GOOD_JA) == "special"
    assert prep.general_drop_reason(GOOD_EN, "猫<pad>です。") == "special"


def test_too_long_side_is_dropped_and_max_chars_is_respected():
    assert prep.general_drop_reason("a" * 201, "猫") == "too_long"
    assert prep.general_drop_reason(GOOD_EN, "猫" * 201) == "too_long"
    assert prep.general_drop_reason("The cat.", "猫", max_chars=3) == "too_long"
    assert prep.general_drop_reason("a" * 200, "猫" * 100) is None


@pytest.mark.parametrize("char", ["ぁ", "ァ", "ｱ", "猫", "々", "㐀"])
def test_each_japanese_character_class_counts_as_japanese(char):
    assert prep.general_drop_reason("The cat sat.", char * 3) is None


def test_target_without_japanese_is_no_japanese():
    assert prep.general_drop_reason("The cat sat on the mat.", "Cat on the mat.") == "no_japanese"


def test_source_without_ascii_letter_is_no_latin():
    assert prep.general_drop_reason("123 !!", "猫") == "no_latin"


def test_identical_pair_with_japanese_is_identical():
    assert prep.general_drop_reason("Tokyo 東京 tower", "Tokyo 東京 tower") == "identical"


def test_length_ratio_too_long_target_is_dropped():
    assert prep.general_drop_reason("Hi there friend.", "猫" * 60) == "length_ratio"


def test_length_ratio_too_short_target_is_dropped():
    assert prep.general_drop_reason("This is a long English sentence.", "あ") == "length_ratio"


def test_length_ratio_ignores_short_source():
    assert prep.general_drop_reason("Hi there", "あ") is None


def test_length_ratio_accepts_normal_ratio():
    assert prep.general_drop_reason("Hi there friend.", "友達が来た。") is None


def test_empty_is_checked_before_special():
    assert prep.general_drop_reason("", "<mask>") == "empty"


def test_special_is_checked_before_too_long():
    assert prep.general_drop_reason("The <mask> cat.", "猫" * 300) == "special"


def test_too_long_is_checked_before_no_japanese():
    assert prep.general_drop_reason("a" * 201, "a" * 201) == "too_long"


def test_no_japanese_is_checked_before_identical():
    assert prep.general_drop_reason("ab cd", "ab cd") == "no_japanese"


def test_no_latin_is_checked_before_identical():
    assert prep.general_drop_reason("猫が好き。", "猫が好き。") == "no_latin"


def test_reason_names_are_the_documented_ones():
    assert prep.GENERAL_REASONS == (
        "empty", "special", "too_long", "no_japanese", "no_latin", "length_ratio", "identical",
    )


# --- pair_key / is_val_pair ----------------------------------------------------

def test_pair_key_is_16_bytes_and_stable():
    key = prep.pair_key("The cat.", "猫。")
    assert isinstance(key, bytes)
    assert len(key) == 16
    assert key == prep.pair_key("The cat.", "猫。")


def test_pair_key_is_sensitive_to_each_side():
    base = prep.pair_key("The cat.", "猫。")
    assert prep.pair_key("The dog.", "猫。") != base
    assert prep.pair_key("The cat.", "犬。") != base


def test_pair_key_ignores_differences_removed_by_normalisation():
    base = prep.pair_key("The cat sat.", "猫が座った。")
    assert prep.pair_key("The  cat\tsat.", "猫が座った。") == base
    assert prep.pair_key("The cat sat.", "猫が座った。　") == base
    assert prep.pair_key("The cat sat.", "猫が座った。 ") == base
    assert prep.pair_key("ＴＨＥ cat sat.", "猫が座った。") == prep.pair_key("THE cat sat.", "猫が座った。")


def test_is_val_pair_rate_is_about_one_in_a_thousand():
    keys = [prep.pair_key(f"sentence number {i}.", f"文番号{i}。") for i in range(200_000)]
    hits = sum(prep.is_val_pair(key) for key in keys)
    assert 150 <= hits <= 250


def test_is_val_pair_uses_first_eight_bytes_as_big_endian_integer():
    assert prep.is_val_pair(bytes(8) + b"\x01" * 8)
    assert not prep.is_val_pair((1).to_bytes(8, "big") + bytes(8))
    assert prep.is_val_pair((5).to_bytes(8, "big") + bytes(8), modulo=5)


# --- read_moses_zip -----------------------------------------------------------

def _write_zip(path, members):
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)


def test_read_moses_zip_yields_line_pairs_in_order(tmp_path):
    zp = tmp_path / "c.zip"
    _write_zip(zp, {
        "README": "x",
        "LICENSE": "y",
        "dir/Corp.en-ja.en": "The cat.\nThe dog.\n",
        "dir/Corp.en-ja.ja": "猫。\n犬。\n",
    })
    assert list(prep.read_moses_zip(zp)) == [("The cat.", "猫。"), ("The dog.", "犬。")]


def test_read_moses_zip_rejects_two_english_members(tmp_path):
    zp = tmp_path / "c.zip"
    _write_zip(zp, {"a.en": "x\n", "b.en": "y\n", "a.ja": "猫\n"})
    with pytest.raises(ValueError):
        list(prep.read_moses_zip(zp))


def test_read_moses_zip_rejects_missing_japanese_member(tmp_path):
    zp = tmp_path / "c.zip"
    _write_zip(zp, {"a.en": "x\n"})
    with pytest.raises(ValueError):
        list(prep.read_moses_zip(zp))


@pytest.mark.parametrize("en, ja", [("a\nb\n", "猫\n"), ("a\n", "猫\n犬\n")])
def test_read_moses_zip_rejects_line_count_mismatch(tmp_path, en, ja):
    zp = tmp_path / "c.zip"
    _write_zip(zp, {"a.en": en, "a.ja": ja})
    with pytest.raises(ValueError):
        list(prep.read_moses_zip(zp))


def test_read_moses_zip_replaces_invalid_utf8(tmp_path):
    zp = tmp_path / "c.zip"
    _write_zip(zp, {"a.en": b"The \xff cat.\n", "a.ja": "猫。\n".encode("utf-8")})
    pairs = list(prep.read_moses_zip(zp))
    assert len(pairs) == 1
    assert "�" in pairs[0][0]
    assert pairs[0][1] == "猫。"


# --- read_tsv_tar -------------------------------------------------------------

def _write_tar(path, members):
    with tarfile.open(path, "w:gz") as tf:
        for name, data in members.items():
            raw = data.encode("utf-8")
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            tf.addfile(info, io.BytesIO(raw))


def test_read_tsv_tar_reads_named_member_and_skips_short_lines(tmp_path):
    tp = tmp_path / "j.tar.gz"
    _write_tar(tp, {
        "split/train": "The cat.\t猫。\nshort line\nThe dog.\t犬。\textra\n",
        "split/dev": "Other.\tほか。\n",
    })
    assert list(prep.read_tsv_tar(tp, ["split/train"], 0, 1)) == [
        ("The cat.", "猫。"),
        ("The dog.", "犬。"),
    ]


def test_read_tsv_tar_respects_column_order(tmp_path):
    tp = tmp_path / "j.tar.gz"
    _write_tar(tp, {"split/train": "The cat.\t猫。\n"})
    assert list(prep.read_tsv_tar(tp, ["split/train"], 1, 0)) == [("猫。", "The cat.")]


def test_read_tsv_tar_reads_only_the_listed_members(tmp_path):
    tp = tmp_path / "j.tar.gz"
    _write_tar(tp, {"split/train": "A.\tあ\n", "split/dev": "B.\tい\n"})
    assert list(prep.read_tsv_tar(tp, ["split/dev"], 0, 1)) == [("B.", "い")]


# --- best_results -------------------------------------------------------------

def _rec(id_, raw="", finish="stop", error=None, n_in=2):
    return {"id": id_, "n_in": n_in, "raw_response": raw, "finish_reason": finish, "error": error}


def _write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def test_best_results_takes_first_success_after_failures(tmp_path):
    p = tmp_path / "a.jsonl"
    _write_jsonl(p, [
        _rec(1, error="HTTP 500", finish=None),
        _rec(1, raw="1. あ\n2. い", finish="length"),
        _rec(1, raw="1. A", finish="stop"),
        _rec(1, raw="1. B", finish="stop"),
    ])
    out = prep.best_results([str(p)])
    assert out[1]["raw_response"] == "1. A"


def test_best_results_keeps_last_record_when_no_success(tmp_path):
    p = tmp_path / "a.jsonl"
    _write_jsonl(p, [_rec(2, error="E1", finish=None), _rec(2, error="E2", finish=None)])
    assert prep.best_results([str(p)])[2]["error"] == "E2"


def test_best_results_reads_all_files_in_order(tmp_path):
    a = tmp_path / "a.jsonl"
    b = tmp_path / "b.jsonl"
    _write_jsonl(a, [_rec(3, error="E1"), _rec(5, raw="1. p", finish="stop")])
    _write_jsonl(b, [_rec(3, raw="1. x", finish="stop"), _rec(5, raw="1. q", finish="stop")])
    out = prep.best_results([str(a), str(b)])
    assert out[3]["raw_response"] == "1. x"
    assert out[5]["raw_response"] == "1. p"


# --- lyric_pairs --------------------------------------------------------------

SONG = {
    "id": 7,
    "lines": [
        "The first line of the song.",
        "Five six seven eight nine.",
        "The last line of the song.",
    ],
}
FIRST_JA = "歌の最初の行です。"
LAST_JA = "歌の最後の行です。"


def _ok_result(raw, finish="stop", error=None):
    return {"id": 7, "n_in": 3, "raw_response": raw, "finish_reason": finish, "error": error}


def test_lyric_pairs_no_result_drops_song():
    segments, counter = prep.lyric_pairs(SONG, None)
    assert segments == []
    assert counter["no_result"] == 1


def test_lyric_pairs_http_error_drops_song():
    segments, counter = prep.lyric_pairs(SONG, _ok_result("", finish=None, error="HTTP 429"))
    assert segments == []
    assert counter["http_error"] == 1
    assert counter["blocked"] == 0


def test_lyric_pairs_blocked_response_drops_song():
    raw = f"1. {FIRST_JA}\n2. 二つ目\n3. {LAST_JA}"
    segments, counter = prep.lyric_pairs(SONG, _ok_result(raw, finish="content_filter"))
    assert segments == []
    assert counter["blocked"] == 1


def test_lyric_pairs_unaligned_response_drops_song():
    segments, counter = prep.lyric_pairs(SONG, _ok_result("1. 一\n2. 二"))
    assert segments == []
    assert counter["unaligned"] == 1


def test_lyric_pairs_cuts_song_at_a_bad_middle_line():
    raw = f"1. {FIRST_JA}\n2. Five six seven eight nine.\n3. {LAST_JA}"
    segments, counter = prep.lyric_pairs(SONG, _ok_result(raw))
    assert segments == [
        (["The first line of the song."], [FIRST_JA]),
        (["The last line of the song."], [LAST_JA]),
    ]
    assert counter["identical"] == 1
    assert counter["lines_in"] == 3
    assert counter["lines_kept"] == 2
    assert counter["segments"] == 2


def test_lyric_pairs_counts_mask_in_translation_as_special_and_cuts():
    raw = f"1. {FIRST_JA}\n2. 二つ目 <mask>\n3. {LAST_JA}"
    segments, counter = prep.lyric_pairs(SONG, _ok_result(raw))
    assert len(segments) == 2
    assert counter["special"] == 1
    assert counter["lines_kept"] == 2


def test_lyric_pairs_counts_special_in_source_as_special_and_cuts():
    song = dict(SONG, lines=["The first line of the song.", "Five <pad> six seven.", "The last line of the song."])
    raw = f"1. {FIRST_JA}\n2. 二つ目の行です。\n3. {LAST_JA}"
    segments, counter = prep.lyric_pairs(song, _ok_result(raw))
    assert len(segments) == 2
    assert counter["special"] == 1


def test_lyric_pairs_returns_counter_instance():
    _, counter = prep.lyric_pairs(SONG, None)
    assert isinstance(counter, Counter)
