"""Tests for lyridiff.cli.make_tokeniser_corpus (model-spec section 2: tokeniser training text)."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from lyridiff.cli.make_tokeniser_corpus import main
from lyridiff.pairs_io import iter_song_segments, iter_tsv_pairs

REPO_ROOT = Path(__file__).resolve().parent.parent

EN_WORDS = ["river", "night", "I", "you", "falling", "dream", "Tokyo", "light"]
JA_WORDS = ["愛", "夜", "心", "星", "雨", "空", "東京", "光"]


def _en(i: int) -> str:
    return f"{EN_WORDS[i % len(EN_WORDS)]} {EN_WORDS[(i * 3) % len(EN_WORDS)]} line{i}"


def _ja(i: int) -> str:
    return f"{JA_WORDS[i % len(JA_WORDS)]}{JA_WORDS[(i * 5) % len(JA_WORDS)]}。{i}"


def _write_tsv(path: Path, pairs) -> Path:
    path.write_text("".join(f"{en}\t{ja}\n" for en, ja in pairs), encoding="utf-8")
    return path


def _write_songs(path: Path, segments) -> Path:
    lines = []
    for n, (src, tgt) in enumerate(segments):
        lines.append(json.dumps({"id": n, "seg": 0, "src": src, "tgt": tgt}, ensure_ascii=False))
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return path


def _run(argv, capsys):
    code = main(argv)
    out, _ = capsys.readouterr()
    return code, out


def _read_lines(path: Path) -> list[str]:
    return path.read_text(encoding="utf-8").splitlines()


def test_all_pairs_become_two_lines_each_in_order(tmp_path, capsys):
    tsv = _write_tsv(tmp_path / "a.tsv", [(_en(i), _ja(i)) for i in range(3)])
    songs = _write_songs(tmp_path / "s.jsonl", [
        (["the first line", "the second line"], ["最初の行", "二つ目の行"]),
        (["another song"], ["別の歌"]),
    ])
    out = tmp_path / "corpus.txt"

    code, _ = _run(["--tsv", str(tsv), "--songs-jsonl", str(songs), "--out", str(out)], capsys)

    assert code == 0
    expected = []
    for en, ja in iter_tsv_pairs(tsv):
        expected += [en, ja]
    for src, tgt in iter_song_segments(songs):
        for en, ja in zip(src, tgt):
            expected += [en, ja]
    assert _read_lines(out) == expected
    assert len(expected) == 2 * (3 + 3)


def test_sampling_keeps_roughly_n_pairs_per_file(tmp_path, capsys):
    pairs = [(_en(i), _ja(i)) for i in range(1000)]
    tsv = _write_tsv(tmp_path / "big.tsv", pairs)
    out = tmp_path / "corpus.txt"

    code, stdout = _run(
        ["--tsv", str(tsv), "--out", str(out), "--max-pairs-per-file", "100", "--seed", "3"],
        capsys,
    )

    assert code == 0
    summary = json.loads(stdout)
    kept = summary["tsv_files"][0]["pairs_kept"]
    assert summary["tsv_files"][0]["pairs_seen"] == 1000
    assert 60 <= kept <= 140  # binomial(1000, 0.1): mean 100, sd about 9.5
    assert len(_read_lines(out)) == 2 * kept
    assert summary["lines_written"] == 2 * kept


def test_sampling_is_reproducible_for_a_seed_and_differs_for_another(tmp_path, capsys):
    tsv = _write_tsv(tmp_path / "big.tsv", [(_en(i), _ja(i)) for i in range(500)])
    songs = _write_songs(tmp_path / "s.jsonl", [
        ([_en(i) for i in range(j, j + 3)], [_ja(i) for i in range(j, j + 3)]) for j in range(0, 300, 3)
    ])

    def run(seed: int) -> bytes:
        out = tmp_path / f"corpus_{seed}.txt"
        _run(["--tsv", str(tsv), "--songs-jsonl", str(songs), "--out", str(out),
              "--max-pairs-per-file", "50", "--seed", str(seed)], capsys)
        return out.read_bytes()

    first = run(0)
    assert run(0) == first
    assert run(1) != first


def test_pairs_within_budget_are_all_kept(tmp_path, capsys):
    tsv = _write_tsv(tmp_path / "small.tsv", [(_en(i), _ja(i)) for i in range(5)])
    out = tmp_path / "corpus.txt"

    _run(["--tsv", str(tsv), "--out", str(out), "--max-pairs-per-file", "100"], capsys)

    assert len(_read_lines(out)) == 10


def test_empty_sides_are_not_written(tmp_path, capsys):
    tsv = _write_tsv(tmp_path / "a.tsv", [
        ("", _ja(0)),
        (_en(1), "   "),
        (_en(2), _ja(2)),
    ])
    out = tmp_path / "corpus.txt"

    code, stdout = _run(["--tsv", str(tsv), "--out", str(out)], capsys)

    assert code == 0
    assert _read_lines(out) == [_ja(0), _en(1), _en(2), _ja(2)]
    assert all(line.strip() for line in _read_lines(out))
    assert json.loads(stdout)["lines_written"] == 4


def test_no_inputs_is_an_error(tmp_path, capsys):
    with pytest.raises(SystemExit) as info:
        main(["--out", str(tmp_path / "corpus.txt")])
    assert info.value.code != 0
    assert not (tmp_path / "corpus.txt").exists()


def test_stdout_is_one_json_line_with_numbers_only(tmp_path, capsys):
    secret_en = "invented sentence alpha"
    secret_ja = "作り話の文ベータ"
    tsv = _write_tsv(tmp_path / "a.tsv", [(secret_en, secret_ja), (_en(1), _ja(1))])
    songs = _write_songs(tmp_path / "s.jsonl", [([secret_en], [secret_ja])])
    out = tmp_path / "corpus.txt"

    code, stdout = _run(["--tsv", str(tsv), "--songs-jsonl", str(songs), "--out", str(out)], capsys)

    assert code == 0
    assert len(stdout.splitlines()) == 1
    assert secret_en not in stdout and secret_ja not in stdout
    summary = json.loads(stdout)

    def leaves(value):
        if isinstance(value, dict):
            for v in value.values():
                yield from leaves(v)
        elif isinstance(value, list):
            for v in value:
                yield from leaves(v)
        else:
            yield value

    assert all(isinstance(v, int) and not isinstance(v, bool) for v in leaves(summary))
    assert summary["tsv_files"] == [{"pairs_seen": 2, "pairs_kept": 2}]
    assert summary["songs_files"] == [{"pairs_seen": 1, "pairs_kept": 1}]
    assert summary["lines_written"] == 6


def test_module_runs_as_script(tmp_path):
    tsv = _write_tsv(tmp_path / "a.tsv", [(_en(0), _ja(0))])
    out = tmp_path / "corpus.txt"
    result = subprocess.run(
        [sys.executable, "-m", "lyridiff.cli.make_tokeniser_corpus", "--tsv", str(tsv), "--out", str(out)],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    assert len(_read_lines(out)) == 2
