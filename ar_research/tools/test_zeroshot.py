"""Tests for zeroshot.py (no network, no LM Studio; fake chat functions only)."""

import json
import os
import sys
import urllib.error

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from zeroshot import (  # noqa: E402
    apply_no_think_suffix,
    build_request_body,
    extract_chat_result,
    make_chat_fn,
    run_songs,
    strip_think,
    translate_song,
)

LINES = ["alpha beta", "gamma delta"]


def fake_chat(content, **extra):
    def chat(messages):
        result = {"content": content, "completion_tokens": 5, "finish_reason": "stop"}
        result.update(extra)
        return result

    return chat


def test_closed_think_block_is_stripped_and_flagged():
    chat = fake_chat("<think>private scratch</think>\n1. 甲\n2. 乙")
    out = translate_song(LINES, chat)
    assert out["lines"] == ["甲", "乙"]
    assert out["meta"]["had_think"] is True
    assert out["meta"]["count_match"] is True


def test_unterminated_think_block_makes_whole_response_empty():
    chat = fake_chat("<think>private scratch with no end 1. 甲")
    out = translate_song(LINES, chat)
    assert out["lines"] == ["", ""]
    assert out["meta"]["had_think"] is True
    assert out["meta"]["n_items"] == 0


def test_separate_reasoning_flag_sets_had_think():
    chat = fake_chat("1. 甲\n2. 乙", had_reasoning=True)
    out = translate_song(LINES, chat)
    assert out["lines"] == ["甲", "乙"]
    assert out["meta"]["had_think"] is True


def test_no_think_means_had_think_false():
    out = translate_song(LINES, fake_chat("1. 甲\n2. 乙"))
    assert out["meta"]["had_think"] is False


def test_missing_item_becomes_empty_string():
    out = translate_song(LINES, fake_chat("1. 甲"))
    assert out["lines"] == ["甲", ""]
    assert out["meta"]["n_items"] == 1
    assert out["meta"]["count_match"] is False


def test_extra_and_out_of_range_items_are_ignored_but_reported():
    out = translate_song(LINES, fake_chat("1. 甲\n2. 乙\n3. 丙"))
    assert out["lines"] == ["甲", "乙"]
    assert out["meta"]["has_extra"] is True
    assert out["meta"]["count_match"] is False


def test_output_length_always_equals_input_length():
    samples = [
        "",
        "no numbers at all",
        "1. a\n2. b\n3. c\n4. d",
        "5. x\n9. y",
        "1. a\n1. b",
    ]
    for n in (1, 2, 3):
        lines = [f"line {i}" for i in range(n)]
        for text in samples:
            out = translate_song(lines, fake_chat(text))
            assert len(out["lines"]) == n


def test_error_path_gives_empty_lines_and_no_body_text():
    class FakeHTTPError(Exception):
        code = 503

    def failing(messages):
        raise FakeHTTPError("SECRET body alpha")

    out = translate_song(LINES, failing)
    assert out["lines"] == ["", ""]
    assert out["meta"]["error"] == "FakeHTTPError 503"
    assert "SECRET" not in json.dumps(out["meta"])


def test_error_without_status_has_class_name_only():
    def failing(messages):
        raise ValueError("SECRET detail")

    out = translate_song(LINES, failing)
    assert out["meta"]["error"] == "ValueError"
    assert "SECRET" not in json.dumps(out["meta"])


def test_meta_has_required_keys_and_no_lyrics():
    out = translate_song(LINES, fake_chat("1. 甲\n2. 乙"))
    keys = {
        "n_in", "n_items", "count_match", "has_extra", "refusal",
        "non_item_lines", "had_think", "completion_tokens", "finish_reason",
    }
    assert keys <= set(out["meta"])
    assert out["meta"]["completion_tokens"] == 5
    assert out["meta"]["finish_reason"] == "stop"
    assert "alpha" not in json.dumps(out["meta"])


def test_strip_think_handles_multiple_blocks():
    text, had = strip_think("<think>a</think>1. x<think>b</think>\n2. y")
    assert had is True
    assert "think" not in text
    assert "1. x" in text and "2. y" in text


def test_strip_think_no_block():
    text, had = strip_think("1. x")
    assert text == "1. x"
    assert had is False


def test_build_request_body_fields():
    messages = [{"role": "user", "content": "x"}]
    body = build_request_body("model-a", messages, 4096)
    assert body == {
        "model": "model-a",
        "messages": messages,
        "temperature": 0,
        "max_tokens": 4096,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def test_extract_chat_result_reads_content_usage_and_reasoning():
    resp = {
        "choices": [
            {
                "finish_reason": "length",
                "message": {"content": "1. a", "reasoning_content": "hidden"},
            }
        ],
        "usage": {"completion_tokens": 7},
    }
    out = extract_chat_result(resp)
    assert out["content"] == "1. a"
    assert out["completion_tokens"] == 7
    assert out["finish_reason"] == "length"
    assert out["had_reasoning"] is True


def test_extract_chat_result_without_usage():
    resp = {"choices": [{"finish_reason": "stop", "message": {"content": "1. a"}}]}
    out = extract_chat_result(resp)
    assert out["completion_tokens"] is None
    assert out["had_reasoning"] is False


def test_make_chat_fn_retries_twice_then_succeeds():
    calls = []
    sleeps = []

    def post(url, body):
        calls.append(url)
        if len(calls) < 3:
            raise urllib.error.URLError("refused")
        return {"choices": [{"finish_reason": "stop", "message": {"content": "1. a"}}]}

    chat = make_chat_fn(
        "model-a", "http://localhost:1234/v1", 8192, post=post, sleep=sleeps.append
    )
    out = chat([{"role": "user", "content": "x"}])
    assert out["content"] == "1. a"
    assert len(calls) == 3
    assert sleeps == [5, 5]
    assert calls[0] == "http://localhost:1234/v1/chat/completions"


def test_make_chat_fn_gives_up_after_three_attempts():
    calls = []

    def post(url, body):
        calls.append(url)
        raise urllib.error.URLError("refused")

    chat = make_chat_fn("m", "http://localhost:1234/v1", 8192, post=post, sleep=lambda s: None)
    try:
        chat([])
    except urllib.error.URLError:
        pass
    else:
        raise AssertionError("expected URLError to propagate")
    assert len(calls) == 3


def test_run_songs_resume_skips_existing_ids(tmp_path):
    songs = [
        {"id": 1, "lines": ["a1", "a2"]},
        {"id": 2, "lines": ["b1"]},
        {"id": 3, "lines": ["c1", "c2", "c3"]},
    ]
    out = tmp_path / "preds.jsonl"
    meta = tmp_path / "preds.meta.jsonl"
    out.write_text(json.dumps({"id": 1, "lines": ["x", "y"]}) + "\n", encoding="utf-8")

    seen = []

    def chat(messages):
        seen.append(1)
        return {"content": "1. p\n2. q\n3. r", "completion_tokens": 3, "finish_reason": "stop"}

    summary = run_songs(songs, chat, str(out), str(meta))
    preds = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert [p["id"] for p in preds] == [1, 2, 3]
    assert preds[0]["lines"] == ["x", "y"]  # untouched
    assert len(seen) == 2  # only ids 2 and 3 were translated
    metas = [json.loads(l) for l in meta.read_text(encoding="utf-8").splitlines()]
    assert [m["id"] for m in metas] == [2, 3]
    assert summary["songs"] == 3


def test_run_songs_preserves_input_order_and_line_counts(tmp_path):
    songs = [{"id": 7, "lines": ["a"]}, {"id": 5, "lines": ["b", "c"]}]
    out = tmp_path / "p.jsonl"
    meta = tmp_path / "p.meta.jsonl"
    run_songs(songs, fake_chat("1. x\n2. y"), str(out), str(meta))
    preds = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
    assert [p["id"] for p in preds] == [7, 5]
    assert [len(p["lines"]) for p in preds] == [1, 2]



def test_no_think_suffix_appends_to_last_user_message_only():
    messages = [
        {"role": "system", "content": "sys text"},
        {"role": "user", "content": "user text"},
    ]
    out = apply_no_think_suffix(messages)
    assert out[1]["content"] == "user text /no_think"
    assert out[0] == {"role": "system", "content": "sys text"}


def test_no_think_suffix_does_not_mutate_input():
    import copy

    messages = [
        {"role": "system", "content": "sys text"},
        {"role": "user", "content": "user text"},
    ]
    before = copy.deepcopy(messages)
    apply_no_think_suffix(messages)
    assert messages == before


def test_translate_song_sends_suffix_and_records_flag():
    seen = []

    def chat(messages):
        seen.append(messages)
        return {"content": "1. 甲\n2. 乙", "completion_tokens": 2, "finish_reason": "stop"}

    out = translate_song(LINES, chat, no_think_suffix=True)
    assert seen[0][-1]["content"].endswith(" /no_think")
    assert out["meta"]["no_think_suffix"] is True


def test_translate_song_default_has_no_suffix_and_flag_false():
    seen = []

    def chat(messages):
        seen.append(messages)
        return {"content": "1. 甲\n2. 乙", "completion_tokens": 2, "finish_reason": "stop"}

    out = translate_song(LINES, chat)
    assert not seen[0][-1]["content"].endswith("/no_think")
    assert out["meta"]["no_think_suffix"] is False
