"""lyridiff/cli/baseline_translate.py の検査。モデルは取得せず、偽の翻訳関数で動かす。

文は検査用に作った架空の文。実在の歌詞は使わない。
標準出力は JSON 1 行で、数値だけを含み、曲の本文を含まない。
"""

import json
from collections import Counter

import pytest

from lyridiff.cli import baseline_translate
from lyridiff.cli.baseline_translate import main, translate_songs


class FakeTranslator:
    """Records every batch it receives and returns a marked copy of each line."""

    def __init__(self):
        self.batches: list[list[str]] = []

    def __call__(self, batch: list[str]) -> list[str]:
        self.batches.append(list(batch))
        return ["訳:" + line for line in batch]

    @property
    def sent(self) -> Counter:
        return Counter(text for batch in self.batches for text in batch)


SONGS = [
    {"id": 1, "lines": ["love and the night", "", "river light dream", "love and the night"]},
    {"id": 2, "lines": ["fire home", "   ", "sky you we"]},
    {"id": 3, "lines": ["dream", "dream", "dream", "rain"]},
]


def test_line_counts_are_preserved():
    out = list(translate_songs(SONGS, FakeTranslator(), batch_size=2))
    assert [len(r["lines"]) for r in out] == [len(s["lines"]) for s in SONGS]


def test_song_order_and_ids_are_preserved():
    out = list(translate_songs(SONGS, FakeTranslator(), batch_size=2))
    assert [r["id"] for r in out] == [s["id"] for s in SONGS]


def test_empty_lines_are_not_sent_and_come_back_empty():
    fake = FakeTranslator()
    out = list(translate_songs(SONGS, fake, batch_size=32))
    assert all(text.strip() for text in fake.sent)
    assert out[0]["lines"][1] == ""
    assert out[1]["lines"][1] == ""


def test_translations_are_placed_on_the_matching_lines():
    out = list(translate_songs(SONGS, FakeTranslator(), batch_size=32))
    assert out[0]["lines"] == ["訳:love and the night", "", "訳:river light dream", "訳:love and the night"]
    assert out[2]["lines"] == ["訳:dream", "訳:dream", "訳:dream", "訳:rain"]


def test_duplicates_within_a_song_are_translated_once():
    fake = FakeTranslator()
    list(translate_songs([{"id": 1, "lines": ["same", "same", "same"]}], fake, batch_size=32))
    assert fake.sent["same"] == 1


def test_batch_sizes_never_exceed_the_limit():
    fake = FakeTranslator()
    list(translate_songs(SONGS, fake, batch_size=3))
    assert fake.batches
    assert all(0 < len(batch) <= 3 for batch in fake.batches)


def test_each_unique_non_empty_line_is_sent_once_per_song():
    fake = FakeTranslator()
    list(translate_songs(SONGS, fake, batch_size=3))
    expected = Counter()
    for song in SONGS:
        expected.update({line.strip() for line in song["lines"] if line.strip()})
    assert fake.sent == expected


def test_accepts_a_generator_of_songs():
    out = list(translate_songs((s for s in SONGS), FakeTranslator(), batch_size=4))
    assert len(out) == len(SONGS)


def test_wrong_batch_result_length_raises():
    def broken(batch):
        return batch[:-1]

    with pytest.raises(ValueError):
        list(translate_songs([{"id": 1, "lines": ["a", "b"]}], broken, batch_size=8))


def test_non_positive_batch_size_raises():
    with pytest.raises(ValueError):
        list(translate_songs(SONGS, FakeTranslator(), batch_size=0))


def _write_jsonl(path, rows):
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return str(path)


@pytest.fixture
def fake_model(monkeypatch):
    fake = FakeTranslator()
    calls = []

    def factory(model_name, device, max_new_tokens, num_beams):
        calls.append((model_name, device, max_new_tokens, num_beams))
        return fake

    monkeypatch.setattr(baseline_translate, "make_hf_translator", factory)
    fake.factory_calls = calls
    return fake


def test_main_writes_output_and_prints_one_json_line_without_song_text(fake_model, tmp_path, capsys):
    songs = _write_jsonl(tmp_path / "songs.jsonl", [{"id": s["id"], "lines": s["lines"]} for s in SONGS])
    out = tmp_path / "hyp.jsonl"

    code = main(["--songs", songs, "--out", str(out)])

    assert code == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == [s["id"] for s in SONGS]
    assert [len(r["lines"]) for r in rows] == [len(s["lines"]) for s in SONGS]

    stdout_lines = capsys.readouterr().out.strip().splitlines()
    assert len(stdout_lines) == 1
    summary = json.loads(stdout_lines[0])
    assert summary["songs"] == len(SONGS)
    assert summary["lines"] == sum(len(s["lines"]) for s in SONGS)
    assert summary["lines_sent"] == sum(fake_model.sent.values())
    assert "scores" not in summary
    assert isinstance(summary["seconds"], (int, float))
    assert isinstance(summary["lines_per_second"], (int, float))
    for song in SONGS:
        for text in song["lines"]:
            if text.strip():
                assert text not in stdout_lines[0]


def test_main_passes_options_to_the_translator_factory(fake_model, tmp_path, capsys):
    songs = _write_jsonl(tmp_path / "songs.jsonl", [{"id": 1, "lines": ["dream"]}])
    main([
        "--songs", songs, "--out", str(tmp_path / "hyp.jsonl"),
        "--model", "example/model", "--device", "mps",
        "--max-new-tokens", "50", "--num-beams", "2", "--batch-size", "5",
    ])
    assert fake_model.factory_calls == [("example/model", "mps", 50, 2)]
    capsys.readouterr()


def test_main_with_refs_reports_scores(fake_model, tmp_path, capsys):
    songs = _write_jsonl(tmp_path / "songs.jsonl", [{"id": s["id"], "lines": s["lines"]} for s in SONGS])
    refs = _write_jsonl(
        tmp_path / "refs.jsonl",
        [{"id": s["id"], "lines": [f"参照の文{i}です。" if line.strip() else "" for i, line in enumerate(s["lines"])]}
         for s in SONGS],
    )
    assert main(["--songs", songs, "--out", str(tmp_path / "hyp.jsonl"), "--refs", refs]) == 0
    summary = json.loads(capsys.readouterr().out.strip())
    assert summary["scores"]["songs"] == len(SONGS)
    assert 0.0 <= summary["scores"]["chrf"] <= 100.0


def test_main_limit_takes_first_n_songs(fake_model, tmp_path, capsys):
    songs = _write_jsonl(tmp_path / "songs.jsonl", [{"id": s["id"], "lines": s["lines"]} for s in SONGS])
    out = tmp_path / "hyp.jsonl"
    assert main(["--songs", songs, "--out", str(out), "--limit", "2"]) == 0
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert [r["id"] for r in rows] == [1, 2]
    assert json.loads(capsys.readouterr().out.strip())["songs"] == 2
