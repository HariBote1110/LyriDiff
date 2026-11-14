"""Tests for lyridiff.cli.build_bundle (model-spec sections 6.1 and 2; bundle format from lyridiff.shards)."""

import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from lyridiff.cli.build_bundle import main
from lyridiff.pairs_io import iter_song_segments, iter_tsv_pairs
from lyridiff.shards import Bundle
from lyridiff.tokeniser import Tokeniser, train_tokeniser

REPO_ROOT = Path(__file__).resolve().parent.parent
SLOTS = (24, 32, 40, 48, 64)
NPY_FILES = [
    "src_ids.npy", "tgt_ids.npy", "src_line_offsets.npy",
    "tgt_line_offsets.npy", "song_line_offsets.npy",
]

EN_WORDS = [
    "love", "night", "river", "light", "dream", "heart", "fire", "home", "rain", "sky",
    "I", "you", "we", "the", "and", "is", "walking", "falling", "singing", "Tokyo", "morning",
]
JA_WORDS = [
    "愛", "夜", "心", "星", "今日は", "ありがとう", "こころ", "空", "雨", "歌",
    "私", "あなた", "東京", "さよなら", "朝", "光",
]


def _sentence(rng: random.Random) -> str:
    if rng.random() < 0.5:
        return " ".join(rng.choice(EN_WORDS) for _ in range(rng.randint(3, 8)))
    return "".join(rng.choice(JA_WORDS) for _ in range(rng.randint(2, 6))) + rng.choice(["。", "！", ""])


@pytest.fixture(scope="session")
def model_path(tmp_path_factory):
    base = tmp_path_factory.mktemp("tokeniser")
    rng = random.Random(0)
    corpus = base / "train.txt"
    corpus.write_text("\n".join(_sentence(rng) for _ in range(600)) + "\n", encoding="utf-8")
    prefix = str(base / "tok")
    train_tokeniser([str(corpus)], prefix, vocab_size=200)
    return prefix + ".model"


@pytest.fixture(scope="session")
def tokeniser(model_path):
    return Tokeniser(model_path)


def _write_tsv(path: Path, pairs) -> Path:
    path.write_text("".join(f"{en}\t{ja}\n" for en, ja in pairs), encoding="utf-8")
    return path


def _write_songs(path: Path, segments) -> Path:
    path.write_text(
        "".join(json.dumps({"id": n, "seg": 0, "src": s, "tgt": t}, ensure_ascii=False) + "\n"
                for n, (s, t) in enumerate(segments)),
        encoding="utf-8",
    )
    return path


def _random_pairs(rng: random.Random, n: int):
    return [(_sentence(rng), _sentence(rng)) for _ in range(n)]


def _random_segments(rng: random.Random, n: int):
    segments = []
    for _ in range(n):
        k = rng.randint(1, 5)
        segments.append(([_sentence(rng) for _ in range(k)], [_sentence(rng) for _ in range(k)]))
    return segments


def _assert_close(actual, expected):
    """Compare nested dicts of numbers, with floats compared approximately."""
    if isinstance(expected, dict):
        assert isinstance(actual, dict) and set(actual) == set(expected)
        for key in expected:
            _assert_close(actual[key], expected[key])
    else:
        assert actual == pytest.approx(expected), (actual, expected)


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    d = tmp_path_factory.mktemp("inputs")
    rng = random.Random(1)
    tsv = _write_tsv(d / "pairs.tsv", [
        ("I walking in the rain", "雨の中を歩く"),
        ("the morning is singing", "朝は歌う"),
        ("Tokyo night", "東京の夜"),
    ])
    songs = _write_songs(d / "songs.jsonl", [
        (["the river and the sky", "we falling"], ["川と空", "私たちは落ちる"]),
        (["dream"], ["夢"]),
    ])
    return tsv, songs


def _expected_songs(tsv: Path, songs: Path):
    """Songs in bundle order, as lists of raw text lines (computed from the inputs, not from the bundle)."""
    out = []
    for en, ja in iter_tsv_pairs(tsv):
        out.append(([en], [ja]))
    for src, tgt in iter_song_segments(songs):
        out.append((list(src), list(tgt)))
    return out


def _run(argv, capsys):
    code = main(argv)
    out, _ = capsys.readouterr()
    return code, out


def test_bundle_has_songs_in_order_and_every_line_matches_encode(tmp_path, model_path, tokeniser, inputs, capsys):
    tsv, songs = inputs
    out = tmp_path / "bundle"
    code, _ = _run(["--tokeniser", model_path, "--tsv", str(tsv), "--songs-jsonl", str(songs),
                    "--out-dir", str(out)], capsys)
    assert code == 0

    expected = _expected_songs(tsv, songs)
    bundle = Bundle(out)
    assert bundle.n_songs == len(expected) == 5
    assert bundle.n_lines == sum(len(src) for src, _ in expected)

    line = 0
    for j, (src_texts, tgt_texts) in enumerate(expected):
        first, end = bundle.song_slice(j)
        assert (first, end) == (line, line + len(src_texts))
        for src_text, tgt_text in zip(src_texts, tgt_texts):
            assert bundle.src_line(line).tolist() == tokeniser.encode(src_text)
            assert bundle.tgt_line(line).tolist() == tokeniser.encode(tgt_text)
            line += 1


def test_meta_carries_tokeniser_identity_and_counts(tmp_path, model_path, tokeniser, inputs, capsys):
    tsv, songs = inputs
    out = tmp_path / "bundle"
    _run(["--tokeniser", model_path, "--tsv", str(tsv), "--songs-jsonl", str(songs),
          "--out-dir", str(out)], capsys)

    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    assert meta["tokeniser_sha256"] == tokeniser.sha256()
    assert meta["vocab_size"] == tokeniser.vocab_size
    assert meta["inputs"] == [tsv.name, songs.name]
    assert meta["n_tsv_pairs"] == 3
    assert meta["n_song_segments"] == 2
    assert meta["n_songs"] == 5
    assert meta["n_lines"] == 3 + 2 + 1


def test_batch_size_does_not_change_the_bundle(tmp_path, model_path, capsys):
    rng = random.Random(5)
    tsv = _write_tsv(tmp_path / "many.tsv", _random_pairs(rng, 60))
    songs = _write_songs(tmp_path / "many.jsonl", _random_segments(rng, 25))

    small = tmp_path / "small"
    large = tmp_path / "large"
    _run(["--tokeniser", model_path, "--tsv", str(tsv), "--songs-jsonl", str(songs),
          "--out-dir", str(small), "--batch-lines", "3"], capsys)
    _run(["--tokeniser", model_path, "--tsv", str(tsv), "--songs-jsonl", str(songs),
          "--out-dir", str(large)], capsys)

    for name in NPY_FILES:
        a, b = np.load(small / name), np.load(large / name)
        assert a.dtype == b.dtype, name
        assert np.array_equal(a, b), name
    assert (small / "meta.json").read_text(encoding="utf-8") == (large / "meta.json").read_text(encoding="utf-8")


def test_summary_matches_values_recomputed_from_the_bundle(tmp_path, model_path, inputs, capsys):
    tsv, songs = inputs
    out = tmp_path / "bundle"
    summary_path = tmp_path / "summary.json"
    code, stdout = _run(["--tokeniser", model_path, "--tsv", str(tsv), "--songs-jsonl", str(songs),
                         "--out-dir", str(out), "--summary", str(summary_path)], capsys)
    assert code == 0

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert json.loads(stdout) == summary
    assert len(stdout.splitlines()) == 1

    src = np.diff(np.load(out / "src_line_offsets.npy"))
    tgt = np.diff(np.load(out / "tgt_line_offsets.npy"))

    def stats(lengths):
        return {
            "n": int(lengths.size),
            "mean": float(np.mean(lengths)),
            "p50": float(np.percentile(lengths, 50)),
            "p90": float(np.percentile(lengths, 90)),
            "p99": float(np.percentile(lengths, 99)),
            "p999": float(np.percentile(lengths, 99.9)),
            "max": int(np.max(lengths)),
            "over": {str(s): float(np.mean(lengths > s)) for s in SLOTS},
        }

    _assert_close(summary["src"], stats(src))
    _assert_close(summary["tgt"], stats(tgt))
    _assert_close(summary["both_fit"], {str(s): float(np.mean((src <= s) & (tgt <= s))) for s in SLOTS})
    assert summary["n_lines"] == 6
    assert summary["n_songs"] == 5
    assert summary["n_tsv_pairs"] == 3
    assert summary["n_song_segments"] == 2


def test_stdout_has_no_input_text(tmp_path, model_path, capsys):
    secret_en = "invented phrase alpha"
    secret_ja = "作り話のことば"
    tsv = _write_tsv(tmp_path / "a.tsv", [(secret_en, secret_ja)])
    out = tmp_path / "bundle"
    code, stdout = _run(["--tokeniser", model_path, "--tsv", str(tsv), "--out-dir", str(out)], capsys)
    assert code == 0
    assert secret_en not in stdout and secret_ja not in stdout
    assert len(stdout.splitlines()) == 1


def test_no_inputs_is_an_error(tmp_path, model_path):
    with pytest.raises(SystemExit) as info:
        main(["--tokeniser", model_path, "--out-dir", str(tmp_path / "bundle")])
    assert info.value.code != 0


def test_module_runs_as_script(tmp_path, model_path, inputs):
    tsv, songs = inputs
    out = tmp_path / "bundle"
    result = subprocess.run(
        [sys.executable, "-m", "lyridiff.cli.build_bundle", "--tokeniser", model_path,
         "--tsv", str(tsv), "--songs-jsonl", str(songs), "--out-dir", str(out)],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert (out / "meta.json").exists()
