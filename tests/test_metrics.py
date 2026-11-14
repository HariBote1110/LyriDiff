"""lyridiff/metrics.py: chrF / BLEU（ja-mecab）と行数の検査（markdown/model-spec.md, section 8）。

文は検査用に作った架空の文。実在の歌詞は使わない。
"""

import pytest

from lyridiff.metrics import (
    corpus_bleu_ja,
    corpus_chrf,
    line_count_mismatches,
    score_songs,
)

REFS = [
    "私は昨日、川のそばで静かに歌を歌った。",
    "星の光が窓辺にやさしく差し込んでいた。",
    "明日の朝、海へ行く電車に乗ろう。",
    "雨の音を聞きながら、古い手紙を読み返した。",
    "あなたの笑顔が、いつも私の心を温めてくれる。",
]
# One word differs from the reference in each sentence.
NEAR = [
    "私は昨日、川のそばで静かに踊った。",
    "星の光が窓辺にやさしく差し込んでいた。",
    "明日の朝、海へ行く電車に乗ろう。",
    "雨の音を聞きながら、新しい手紙を読み返した。",
    "あなたの笑顔が、いつも私の心を照らしてくれる。",
]
# Unrelated words throughout.
WORSE = [
    "猫がテーブルの下で眠っている。",
    "数字の計算は難しいと思う。",
    "今日の天気は分からない。",
    "机の上に青い鉛筆が置いてある。",
    "遠くの山は白く雪に覆われていた。",
]


def test_identical_hypotheses_score_100():
    assert corpus_chrf(REFS, REFS) == pytest.approx(100.0)
    assert corpus_bleu_ja(REFS, REFS) == pytest.approx(100.0)


def test_worse_hypothesis_scores_lower_than_near_hypothesis():
    assert corpus_chrf(NEAR, REFS) < 100.0
    assert corpus_chrf(WORSE, REFS) < corpus_chrf(NEAR, REFS)
    assert corpus_bleu_ja(WORSE, REFS) < corpus_bleu_ja(NEAR, REFS)


def test_japanese_is_tokenised_for_bleu():
    # With ja-mecab, shared words give a non-zero BLEU even though one word differs.
    score = corpus_bleu_ja(NEAR, REFS)
    assert score > 0.0
    assert score < 100.0


def test_length_mismatch_between_lists_raises():
    with pytest.raises(ValueError):
        corpus_chrf(REFS[:3], REFS)
    with pytest.raises(ValueError):
        corpus_bleu_ja(REFS, REFS[:2])


def test_line_count_mismatches_lists_only_ids_in_both():
    hyp = {"a": ["x", "y"], "b": ["x"], "c": ["x", "y", "z"]}
    ref = {"a": ["p", "q"], "b": ["p", "q"], "d": ["p"]}
    assert line_count_mismatches(hyp, ref) == ["b"]


def test_score_songs_skips_empty_refs_and_counts_problems():
    ref = {
        "s1": ["私は昨日、川のそばで歌った。", "", "星の光が窓辺に差し込んでいた。"],
        "s2": ["明日の朝、海へ行こう。", "雨の音を聞いている。"],
        "s3": ["あなたの笑顔が心を温める。"],
        "s4": ["遠くの山は白い。"],
    }
    hyp = {
        "s1": ["私は昨日、川のそばで踊った。", "これは余分な行です。", ""],
        "s2": ["明日の朝、海へ行こう。"],  # line count differs from the reference: skipped
        "s3": ["あなたの笑顔が心を温める。"],
        "s5": ["ids only in hypotheses are ignored"],
    }
    result = score_songs(hyp, ref)

    # s1: the empty reference line is skipped, so 2 lines are scored; the hypothesis line
    # for the third reference line is empty and counts as an empty hypothesis line.
    # s3: 1 line. s2 is a line count mismatch and s4 is missing from the hypotheses.
    assert result["songs"] == 2
    assert result["lines_scored"] == 3
    assert result["line_count_mismatches"] == ["s2"]
    assert result["empty_hyp_lines"] == 1
    assert 0.0 <= result["chrf"] <= 100.0
    assert 0.0 <= result["bleu"] <= 100.0
    assert set(result) >= {
        "songs", "lines_scored", "chrf", "bleu", "line_count_mismatches", "empty_hyp_lines",
    }


def test_score_songs_returns_plain_numbers_for_perfect_match():
    ref = {"s1": ["明日の朝、海へ行こう。"]}
    result = score_songs({"s1": ["明日の朝、海へ行こう。"]}, ref)
    assert isinstance(result["chrf"], float)
    assert isinstance(result["bleu"], float)
    assert result["chrf"] == pytest.approx(100.0)
    assert result["bleu"] == pytest.approx(100.0)
    assert result["line_count_mismatches"] == []
    assert result["empty_hyp_lines"] == 0
