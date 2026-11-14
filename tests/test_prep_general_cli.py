"""lyridiff.cli.prep_general のエンドツーエンドのテスト（筆者が作った合成データのみ）。"""

import hashlib
import io
import json
import tarfile
import zipfile

from lyridiff import prep
from lyridiff.cli import prep_general


JESC_TRAIN = [
    ("The cat sat on the mat.", "猫がマットの上に座った。"),
    ("Good morning everyone.", "おはようございます。"),
    ("Hello.", ""),
    ("Tokyo 東京 tower", "Tokyo 東京 tower"),
    ("The <mask> here.", "ここにあります。"),
]
TATOEBA_EN = [
    "The cat sat on the mat.",
    "I like green tea.",
    "The weather is nice today.",
    "See you tomorrow.",
]
TATOEBA_JA = [
    "猫がマットの上に座った。",
    "緑茶が好きです。",
    "今日は天気がいいですね。",
    "また明日。",
]
KFTT_EN = ["A short sentence here.", "Ten chars and more.", "The mat again."]
KFTT_JA = ["短い文がここにあります。", "あ", "The mat again."]
DEV_ONLY = ("Dev only sentence.", "開発用の文。")
ALL_SENTENCES = (
    [s for pair in JESC_TRAIN for s in pair]
    + TATOEBA_EN + TATOEBA_JA + KFTT_EN + KFTT_JA + list(DEV_ONLY)
)


def _make_raw(raw_dir):
    raw_dir.mkdir()
    # JESC-like tar.gz: tab-separated English, Japanese; the dev member must be ignored.
    with tarfile.open(raw_dir / "jesc_split.tar.gz", "w:gz") as tf:
        train = "\n".join(f"{en}\t{ja}" for en, ja in JESC_TRAIN) + "\nno tab line\n"
        dev = f"{DEV_ONLY[0]}\t{DEV_ONLY[1]}\n"
        for name, text in (("split/train", train), ("split/dev", dev)):
            raw = text.encode("utf-8")
            info = tarfile.TarInfo(name)
            info.size = len(raw)
            tf.addfile(info, io.BytesIO(raw))
    # Moses-style zips.
    with zipfile.ZipFile(raw_dir / "tatoeba.zip", "w") as zf:
        zf.writestr("README", "x")
        zf.writestr("Tatoeba.en-ja.en", "\n".join(TATOEBA_EN) + "\n")
        zf.writestr("Tatoeba.en-ja.ja", "\n".join(TATOEBA_JA) + "\n")
    with zipfile.ZipFile(raw_dir / "kftt.zip", "w") as zf:
        zf.writestr("README", "x")
        zf.writestr("KFTT.en-ja.en", "\n".join(KFTT_EN) + "\n")
        zf.writestr("KFTT.en-ja.ja", "\n".join(KFTT_JA) + "\n")


def _run(tmp_path, capsys, corpora):
    raw_dir = tmp_path / "raw"
    _make_raw(raw_dir)
    out_dir = tmp_path / "out"
    summary = tmp_path / "summary.json"
    rc = prep_general.main([
        "--raw-dir", str(raw_dir),
        "--out-dir", str(out_dir),
        "--corpora", *corpora,
        "--summary", str(summary),
    ])
    stdout = capsys.readouterr().out
    return rc, raw_dir, out_dir, summary, stdout


def _tsv_lines(path):
    if not path.exists():
        return []
    return path.read_text(encoding="utf-8").splitlines()


def test_writes_tsv_files_and_summary_counts_add_up(tmp_path, capsys):
    rc, raw_dir, out_dir, summary_path, stdout = _run(
        tmp_path, capsys, ["jesc", "tatoeba", "kftt"]
    )
    assert rc == 0
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    for corpus, stats in summary["corpora"].items():
        dropped = sum(stats["dropped"].values())
        assert stats["read"] == stats["kept_train"] + stats["kept_val"] + dropped + stats["duplicates"], corpus

    # Exact counts for the synthetic data.
    jesc, tatoeba, kftt = summary["corpora"]["jesc"], summary["corpora"]["tatoeba"], summary["corpora"]["kftt"]
    assert jesc["read"] == 5
    assert jesc["dropped"]["empty"] == 1
    assert jesc["dropped"]["identical"] == 1
    assert jesc["dropped"]["special"] == 1
    assert jesc["duplicates"] == 0
    assert tatoeba["read"] == 4
    assert tatoeba["duplicates"] == 1
    assert kftt["read"] == 3
    assert kftt["dropped"]["length_ratio"] == 1
    assert kftt["dropped"]["no_japanese"] == 1

    totals = summary["totals"]
    assert totals["read"] == 12
    assert totals["duplicates"] == 1
    assert totals["kept_train"] + totals["kept_val"] == 6

    # The totals line on stdout is the same totals, as one JSON line.
    printed = json.loads(stdout.strip().splitlines()[-1])
    assert printed["read"] == 12
    assert printed["kept_train"] + printed["kept_val"] == 6


def test_output_files_match_kept_counts_and_routing(tmp_path, capsys):
    rc, _, out_dir, summary_path, _ = _run(tmp_path, capsys, ["jesc", "tatoeba", "kftt"])
    assert rc == 0
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    all_lines = []
    for corpus, stats in summary["corpora"].items():
        train_lines = _tsv_lines(out_dir / f"{corpus}.train.tsv")
        val_lines = _tsv_lines(out_dir / f"{corpus}.val.tsv")
        assert len(train_lines) == stats["kept_train"], corpus
        assert len(val_lines) == stats["kept_val"], corpus
        for line in train_lines:
            en, ja = line.split("\t")
            assert not prep.is_val_pair(prep.pair_key(en, ja))
        for line in val_lines:
            en, ja = line.split("\t")
            assert prep.is_val_pair(prep.pair_key(en, ja))
        all_lines += train_lines + val_lines

    for line in all_lines:
        assert line.count("\t") == 1
    assert len(all_lines) == 6


def test_cross_corpus_duplicate_is_removed_from_the_later_corpus(tmp_path, capsys):
    rc, _, out_dir, _, _ = _run(tmp_path, capsys, ["jesc", "tatoeba", "kftt"])
    assert rc == 0
    cat_pair = "The cat sat on the mat.\t猫がマットの上に座った。"
    kept_copies = [
        line
        for corpus in ("jesc", "tatoeba", "kftt")
        for suffix in ("train", "val")
        for line in _tsv_lines(out_dir / f"{corpus}.{suffix}.tsv")
        if line == cat_pair
    ]
    assert len(kept_copies) == 1


def test_dev_member_and_short_lines_are_not_read(tmp_path, capsys):
    rc, _, out_dir, summary_path, _ = _run(tmp_path, capsys, ["jesc"])
    assert rc == 0
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["corpora"]["jesc"]["read"] == 5
    assert "開発用の文。" not in (out_dir / "jesc.train.tsv").read_text(encoding="utf-8")


def test_summary_has_no_corpus_text_and_hashes_archives(tmp_path, capsys):
    rc, raw_dir, _, summary_path, stdout = _run(tmp_path, capsys, ["jesc", "tatoeba", "kftt"])
    assert rc == 0
    summary_text = summary_path.read_text(encoding="utf-8")
    for sentence in ALL_SENTENCES:
        if not sentence:
            continue
        assert sentence not in summary_text
        assert sentence not in stdout
    summary = json.loads(summary_text)
    for archive in ("jesc_split.tar.gz", "tatoeba.zip", "kftt.zip"):
        digest = hashlib.sha256((raw_dir / archive).read_bytes()).hexdigest()
        assert digest in summary_text
    assert "wall_seconds" in summary


def test_corpora_order_decides_which_copy_is_kept(tmp_path, capsys):
    rc, _, out_dir, summary_path, _ = _run(tmp_path, capsys, ["tatoeba", "jesc", "kftt"])
    assert rc == 0
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["corpora"]["tatoeba"]["duplicates"] == 0
    assert summary["corpora"]["jesc"]["duplicates"] == 1
