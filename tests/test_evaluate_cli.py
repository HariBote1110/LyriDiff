"""lyridiff/cli/evaluate.py の端から端までの検査（markdown/model-spec.md, section 8）。

手で組んだ tiny のチェックポイントと、学習用の文から作った SentencePiece で動かす。
標準出力は JSON 1 行で、数値と id の列だけを含み、歌詞の本文を含まない。
"""

import json
import random
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from lyridiff.cli.evaluate import main
from lyridiff.config import CanvasConfig, preset
from lyridiff.model import LyriDiffModel
from lyridiff.tokeniser import Tokeniser, train_tokeniser

REPO_ROOT = Path(__file__).resolve().parent.parent
CANVAS = CanvasConfig(k_lines=4, slot_len=8)
EN_WORDS = [
    "love", "night", "river", "light", "dream", "heart", "fire", "home", "rain",
    "sky", "you", "the", "and", "walking", "falling", "singing", "morning",
]
JA_WORDS = ["愛", "夜", "心", "星", "雨", "歌", "私", "朝", "光", "空"]

SONGS = {
    "s1": ["love and the night", "", "river light dream", "heart rain"],
    "s2": ["walking into the morning", "fire home"],
    "s3": ["sky you we", "singing in the rain", "愛と夜の星", "dream"],
}


@pytest.fixture(scope="module")
def tokeniser_path(tmp_path_factory):
    rng = random.Random(1)
    sentences = []
    for _ in range(400):
        if rng.random() < 0.6:
            sentences.append(" ".join(rng.choice(EN_WORDS) for _ in range(rng.randint(3, 8))))
        else:
            sentences.append("".join(rng.choice(JA_WORDS) for _ in range(rng.randint(2, 6))) + "。")
    base = tmp_path_factory.mktemp("tok_cli")
    corpus = base / "train.txt"
    corpus.write_text("\n".join(sentences) + "\n", encoding="utf-8")
    prefix = str(base / "lyridiff")
    train_tokeniser([str(corpus)], prefix, vocab_size=200)
    return prefix + ".model"


@pytest.fixture(scope="module")
def checkpoint_path(tokeniser_path, tmp_path_factory):
    vocab = Tokeniser(tokeniser_path).vocab_size
    torch.manual_seed(0)
    cfg = preset("tiny", vocab=vocab, canvas=CANVAS)
    raw = {k: v.clone() for k, v in LyriDiffModel(cfg).state_dict().items()}
    torch.manual_seed(1)
    ema = {k: v.clone() for k, v in LyriDiffModel(cfg).state_dict().items()}
    path = tmp_path_factory.mktemp("ckpt") / "latest.pt"
    torch.save(
        {
            "model": raw,
            "ema": ema,
            "step": 7,
            "model_config": {"preset": "tiny", "vocab": vocab, "k_lines": 4, "slot_len": 8},
        },
        path,
    )
    return str(path)


def _write_jsonl(path: Path, rows: list[dict]) -> str:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return str(path)


@pytest.fixture
def song_files(tmp_path):
    songs = _write_jsonl(
        tmp_path / "songs.jsonl",
        [{"id": k, "lines": v, "extra": "ignored"} for k, v in SONGS.items()],
    )
    refs = _write_jsonl(
        tmp_path / "refs.jsonl",
        [{"id": k, "lines": [f"参照の文{i}です。" if x else "" for i, x in enumerate(v)]} for k, v in SONGS.items()],
    )
    return songs, refs


def _base_args(checkpoint, tokeniser, songs, out, *extra):
    return [
        "--checkpoint", checkpoint,
        "--tokeniser", tokeniser,
        "--songs", songs,
        "--out", out,
        "--steps", "2",
        "--ctx", "1",
        *extra,
    ]


def test_end_to_end_writes_hypotheses_and_prints_one_json_line(
    checkpoint_path, tokeniser_path, song_files, tmp_path, capsys
):
    songs, refs = song_files
    out = tmp_path / "hyp.jsonl"

    code = main(_base_args(checkpoint_path, tokeniser_path, songs, str(out), "--refs", refs))

    assert code == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == list(SONGS)
    for row in rows:
        assert len(row["lines"]) == len(SONGS[row["id"]])
        assert isinstance(row["truncated"], list)

    stdout_lines = capsys.readouterr().out.strip().splitlines()
    assert len(stdout_lines) == 1
    summary = json.loads(stdout_lines[0])
    assert summary["songs"] == len(SONGS)
    assert summary["lines"] == sum(len(v) for v in SONGS.values())
    assert "scores" in summary
    assert summary["scores"]["songs"] == len(SONGS)
    assert 0.0 <= summary["scores"]["chrf"] <= 100.0
    assert isinstance(summary["seconds"], (int, float))
    assert isinstance(summary["songs_per_second"], (int, float))


def test_summary_contains_no_song_text(checkpoint_path, tokeniser_path, song_files, tmp_path, capsys):
    songs, refs = song_files
    out = tmp_path / "hyp.jsonl"
    main(_base_args(checkpoint_path, tokeniser_path, songs, str(out), "--refs", refs))
    stdout = capsys.readouterr().out
    for lines in SONGS.values():
        for text in lines:
            if text:
                assert text not in stdout


def test_without_refs_there_are_no_scores(checkpoint_path, tokeniser_path, song_files, tmp_path, capsys):
    songs, _ = song_files
    out = tmp_path / "hyp.jsonl"
    assert main(_base_args(checkpoint_path, tokeniser_path, songs, str(out))) == 0
    summary = json.loads(capsys.readouterr().out.strip())
    assert "scores" not in summary
    assert summary["songs"] == len(SONGS)


def test_limit_takes_first_n_songs(checkpoint_path, tokeniser_path, song_files, tmp_path, capsys):
    songs, _ = song_files
    out = tmp_path / "hyp.jsonl"
    assert main(_base_args(checkpoint_path, tokeniser_path, songs, str(out), "--limit", "2")) == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == ["s1", "s2"]
    summary = json.loads(capsys.readouterr().out.strip())
    assert summary["songs"] == 2


def test_raw_weights_flag_runs(checkpoint_path, tokeniser_path, song_files, tmp_path, capsys):
    songs, _ = song_files
    out = tmp_path / "hyp_raw.jsonl"
    assert main(_base_args(checkpoint_path, tokeniser_path, songs, str(out), "--raw-weights")) == 0
    assert len(out.read_text(encoding="utf-8").splitlines()) == len(SONGS)


def test_module_is_runnable_with_python_m(tmp_path):
    result = subprocess.run(
        [sys.executable, "-m", "lyridiff.cli.evaluate", "--help"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0
    assert "--checkpoint" in result.stdout
