"""chrF・BLEU（sacrebleu、日本語は ja-mecab）と行数の検査（markdown/model-spec.md, section 8）。

歌詞の本文は例外文・ログに出さない。
"""

from collections.abc import Mapping

from sacrebleu.metrics import BLEU, CHRF

_CHRF = CHRF()
_BLEU_JA = BLEU(tokenize="ja-mecab")


def _check_lengths(hyps: list[str], refs: list[str]) -> None:
    if len(hyps) != len(refs):
        raise ValueError(f"hypothesis count {len(hyps)} differs from reference count {len(refs)}")


def corpus_chrf(hyps: list[str], refs: list[str]) -> float:
    """Corpus chrF (chrF2 with sacrebleu defaults), 0 to 100."""
    _check_lengths(hyps, refs)
    if not hyps:
        return 0.0
    return float(_CHRF.corpus_score(list(hyps), [list(refs)]).score)


def corpus_bleu_ja(hyps: list[str], refs: list[str]) -> float:
    """Corpus BLEU with ja-mecab tokenisation, 0 to 100."""
    _check_lengths(hyps, refs)
    if not hyps:
        return 0.0
    return float(_BLEU_JA.corpus_score(list(hyps), [list(refs)]).score)


def line_count_mismatches(hyp_songs: Mapping, ref_songs: Mapping) -> list:
    """Return the ids present in both mappings whose number of lines differs (sorted)."""
    common = set(hyp_songs) & set(ref_songs)
    return sorted(
        (i for i in common if len(hyp_songs[i]) != len(ref_songs[i])),
        key=str,
    )


def score_songs(hyp_songs: Mapping, ref_songs: Mapping) -> dict:
    """Score line by line over the songs present in both mappings with equal line counts.

    Lines whose reference is empty (after strip) are skipped. A hypothesis line that is empty
    where the reference is not is counted in empty_hyp_lines and still scored.
    """
    mismatches = line_count_mismatches(hyp_songs, ref_songs)
    scorable = sorted(
        (i for i in set(hyp_songs) & set(ref_songs) if i not in set(mismatches)),
        key=str,
    )

    hyps: list[str] = []
    refs: list[str] = []
    empty_hyp = 0
    for song_id in scorable:
        for hyp, ref in zip(hyp_songs[song_id], ref_songs[song_id]):
            if not ref.strip():
                continue
            if not hyp.strip():
                empty_hyp += 1
            hyps.append(hyp)
            refs.append(ref)

    return {
        "songs": len(scorable),
        "lines_scored": len(refs),
        "chrf": corpus_chrf(hyps, refs),
        "bleu": corpus_bleu_ja(hyps, refs),
        "line_count_mismatches": mismatches,
        "empty_hyp_lines": empty_hyp,
    }
