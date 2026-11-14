"""lyridiff.cli.prep_lyrics のエンドツーエンドのテスト（筆者が作った合成の歌詞だけを使う）。"""

import json

from lyridiff.cli import prep_lyrics


SONGS = [
    {"id": 1, "lines": ["The cat sat on the mat.", "Good morning everyone."], "n_lines": 2,
     "has_synced": True, "explicit_lines": 0, "lang_conf_en": 0.99, "split": "train"},
    {"id": 2, "lines": ["Hello again, my friend.", "See you on the road."], "n_lines": 2,
     "has_synced": False, "explicit_lines": 0, "lang_conf_en": 0.97, "split": "val"},
    {"id": 3, "lines": ["Night falls over the city.", "Lights come on one by one."], "n_lines": 2,
     "has_synced": False, "explicit_lines": 0, "lang_conf_en": 0.95, "split": "test"},
    {"id": 4, "lines": ["Thank you very much."], "n_lines": 1,
     "has_synced": False, "explicit_lines": 0, "lang_conf_en": 0.90},
    {"id": 5, "lines": ["Nothing was ever written here."], "n_lines": 1,
     "has_synced": False, "explicit_lines": 0, "lang_conf_en": 0.90, "split": "train"},
    {"id": 6, "lines": ["The first line of the song.", "The middle line of the song.",
                        "The last line of the song."], "n_lines": 3,
     "has_synced": False, "explicit_lines": 0, "lang_conf_en": 0.92, "split": "train"},
    {"id": 7, "lines": ["Rain on the window."], "n_lines": 1,
     "has_synced": False, "explicit_lines": 0, "lang_conf_en": 0.93, "split": "test"},
]

ALL_SONG_TEXT = [line for song in SONGS for line in song["lines"]]


def _record(song_id, raw, finish="stop", error=None, n_in=2):
    return {"id": song_id, "n_in": n_in, "raw_response": raw, "finish_reason": finish, "error": error}


RESULTS_A = [
    _record(2, "", finish=None, error="HTTP 500"),
    _record(1, "1. 猫がマットの上に座った。\n2. おはようございます。"),
    _record(4, "1. どうもありがとう。", n_in=1),
    _record(6, "1. 歌の最初の行です。\n2. 二つ目 <mask>\n3. 歌の最後の行です。", n_in=3),
    _record(3, "1. 夜が街に降りる。\n2. 灯りが一つずつ灯る。"),
    _record(7, "1. 窓に雨。", finish="content_filter", n_in=1),
]
RESULTS_B = [
    _record(2, "1. また会いましょう、友よ。\n2. 道で会おう。"),
]


def _write_jsonl(path, records):
    with open(path, "w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")


def _read_jsonl(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def _run(tmp_path, capsys):
    songs_path = tmp_path / "songs.jsonl"
    res_a = tmp_path / "a.jsonl"
    res_b = tmp_path / "b.jsonl"
    _write_jsonl(songs_path, SONGS)
    _write_jsonl(res_a, RESULTS_A)
    _write_jsonl(res_b, RESULTS_B)
    out_dir = tmp_path / "out"
    summary_path = tmp_path / "summary.json"
    rc = prep_lyrics.main([
        "--songs", str(songs_path),
        "--results", str(res_a), str(res_b),
        "--out-dir", str(out_dir),
        "--summary", str(summary_path),
    ])
    stdout = capsys.readouterr().out
    return rc, out_dir, summary_path, stdout


def test_split_routing_and_seg_numbering(tmp_path, capsys):
    rc, out_dir, _, _ = _run(tmp_path, capsys)
    assert rc == 0

    train = _read_jsonl(out_dir / "train.jsonl")
    val = _read_jsonl(out_dir / "val.jsonl")
    test = _read_jsonl(out_dir / "test.jsonl")

    # Song 4 has no split key and must go to train; song 5 has no result and writes nothing.
    assert [(r["id"], r["seg"]) for r in train] == [(1, 0), (4, 0), (6, 0), (6, 1)]
    assert [(r["id"], r["seg"]) for r in val] == [(2, 0)]
    assert [(r["id"], r["seg"]) for r in test] == [(3, 0)]

    assert train[0] == {
        "id": 1,
        "seg": 0,
        "src": ["The cat sat on the mat.", "Good morning everyone."],
        "tgt": ["猫がマットの上に座った。", "おはようございます。"],
    }
    # The middle line has <mask> and cuts song 6 into two segments.
    assert train[2]["src"] == ["The first line of the song."]
    assert train[3]["src"] == ["The last line of the song."]


def test_failed_attempt_is_replaced_by_later_success(tmp_path, capsys):
    rc, out_dir, _, _ = _run(tmp_path, capsys)
    assert rc == 0
    val = _read_jsonl(out_dir / "val.jsonl")
    assert val[0]["tgt"] == ["また会いましょう、友よ。", "道で会おう。"]


def test_summary_counts_add_up_per_split(tmp_path, capsys):
    rc, _, summary_path, _ = _run(tmp_path, capsys)
    assert rc == 0
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    splits = summary["splits"]

    for name, stats in splits.items():
        dropped_songs = stats["songs_no_segments"] + sum(stats["song_reasons"].values())
        assert stats["songs_in"] == stats["songs_kept"] + dropped_songs, name

    assert splits["train"]["songs_in"] == 4
    assert splits["train"]["songs_kept"] == 3
    assert splits["train"]["song_reasons"]["no_result"] == 1
    assert splits["train"]["segments"] == 4
    assert splits["train"]["lines_kept"] == 5
    assert splits["val"]["songs_in"] == 1
    assert splits["val"]["songs_kept"] == 1
    assert splits["test"]["songs_in"] == 2
    assert splits["test"]["songs_kept"] == 1
    assert splits["test"]["song_reasons"]["blocked"] == 1

    totals = summary["totals"]
    assert totals["songs_in"] == len(SONGS)
    assert totals["segments"] == sum(stats["segments"] for stats in splits.values())
    assert totals["line_reasons"]["special"] == 1


def test_stdout_and_summary_contain_no_song_text(tmp_path, capsys):
    rc, _, summary_path, stdout = _run(tmp_path, capsys)
    assert rc == 0
    summary_text = summary_path.read_text(encoding="utf-8")
    for line in ALL_SONG_TEXT:
        assert line not in stdout
        assert line not in summary_text
    for record in RESULTS_A + RESULTS_B:
        if record["raw_response"]:
            assert record["raw_response"] not in stdout
    totals = json.loads(stdout.strip().splitlines()[-1])
    assert totals["segments"] == 6
