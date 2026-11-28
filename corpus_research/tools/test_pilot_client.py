"""Tests for translate_client against an in-process fake OpenAI-style server (synthetic text only)."""

import json
import os
import threading
import http.server
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import translate_client as tc  # noqa: E402
from prompt import build_messages  # noqa: E402


class FakeHandler(http.server.BaseHTTPRequestHandler):
    hits = []
    flaky_seen = set()
    lock = threading.Lock()
    paths = []
    auth_headers = []
    count429 = {}
    count5xx = {}

    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        text = json.dumps(body["messages"], ensure_ascii=False)
        with FakeHandler.lock:
            FakeHandler.hits.append(body)
            FakeHandler.paths.append(self.path)
            FakeHandler.auth_headers.append(self.headers.get("Authorization"))
        if "__RATE429_TWICE__" in text or "__RATE429_ALWAYS__" in text or "__RETRY_AFTER__" in text:
            with FakeHandler.lock:
                n = FakeHandler.count429.get(text, 0)
                FakeHandler.count429[text] = n + 1
            if "__RATE429_ALWAYS__" in text or ("__RATE429_TWICE__" in text and n < 2):
                self._send(429, "rate limited")
                return
            if "__RETRY_AFTER__" in text and n < 1:
                self._send(429, "rate limited", headers={"Retry-After": "0.01"})
                return
        if "__FIVE00_THRICE__" in text or "__FIVE00_ALWAYS__" in text:
            with FakeHandler.lock:
                n = FakeHandler.count5xx.get(text, 0)
                FakeHandler.count5xx[text] = n + 1
            if "__FIVE00_ALWAYS__" in text or n < 3:
                self._send(500, "Internal error encountered.")
                return
        if "__FAIL400__" in text:
            self._send(400, "x" * 2000)
            return
        if "__FLAKY500__" in text:
            with FakeHandler.lock:
                first = text not in FakeHandler.flaky_seen
                FakeHandler.flaky_seen.add(text)
            if first:
                self._send(500, "server boom")
                return
        user = body["messages"][1]["content"]
        n = sum(1 for ln in user.split("\n") if ln[:1].isdigit() and ". " in ln[:5])
        content = "\n".join(f"{i}. ja{i}" for i in range(1, n + 1))
        message = {"content": content, "reasoning_content": "r"}
        if "__THINK__" in text:
            message = {"content": "<thought>synthetic plan</thought>\n" + content}
        payload = {
            "choices": [{"message": message, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
            "timings": {"predicted_ms": 3.0},
        }
        self._send(200, json.dumps(payload))

    def _send(self, code, text, headers=None):
        data = text.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def server():
    FakeHandler.hits = []
    FakeHandler.flaky_seen = set()
    FakeHandler.paths = []
    FakeHandler.auth_headers = []
    FakeHandler.count429 = {}
    FakeHandler.count5xx = {}
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FakeHandler)
    t = threading.Thread(target=srv.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()
    srv.server_close()


def song(i, tag="ok"):
    return {"id": i, "lines": [f"synthetic {tag} {i} {k}" for k in range(1, 9)]}


def write_input(path, songs):
    with open(path, "w", encoding="utf-8") as f:
        for s in songs:
            f.write(json.dumps(s, ensure_ascii=False) + "\n")


def read_out(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def test_request_body_contains_messages_and_extra_merge(server, tmp_path):
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    write_input(inp, [song(1)])
    tc.run(server, "m", str(inp), str(out), concurrency=1, limit=None, max_tokens=123,
           timeout=10, extra_body={"top_k": 1, "temperature_extra": None})
    body = FakeHandler.hits[0]
    assert body["model"] == "m"
    assert body["messages"] == build_messages(song(1)["lines"])
    assert body["temperature"] == 0
    assert body["max_tokens"] == 123
    assert body["stream"] is False
    assert body["top_k"] == 1


def test_success_record_fields(server, tmp_path):
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    write_input(inp, [song(2)])
    summary = tc.run(server, "m", str(inp), str(out), concurrency=1, limit=None, max_tokens=50, timeout=10, extra_body=None)
    rec = read_out(out)[0]
    assert rec["id"] == 2 and rec["n_in"] == 8 and rec["error"] is None
    assert rec["reasoning_content"] == "r"
    assert rec["finish_reason"] == "stop"
    assert rec["prompt_tokens"] == 11 and rec["completion_tokens"] == 7
    assert rec["timings"] == {"predicted_ms": 3.0}
    assert rec["end"] >= rec["start"] and rec["wall_s"] >= 0
    assert summary["attempted"] == 1 and summary["ok"] == 1 and summary["errors"] == 0


def test_resume_skips_completed_ids(server, tmp_path):
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    write_input(inp, [song(1), song(2)])
    out.write_text(json.dumps({"id": 1, "error": None}) + "\n", encoding="utf-8")
    tc.run(server, "m", str(inp), str(out), concurrency=1, limit=None, max_tokens=50, timeout=10, extra_body=None)
    assert len(FakeHandler.hits) == 1
    ids = [r["id"] for r in read_out(out)]
    assert ids == [1, 2]


def test_http_400_is_recorded_without_retry(server, tmp_path):
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    write_input(inp, [song(3, tag="__FAIL400__")])
    summary = tc.run(server, "m", str(inp), str(out), concurrency=1, limit=None, max_tokens=50, timeout=10, extra_body=None)
    rec = read_out(out)[0]
    assert rec["error"] is not None and "400" in rec["error"]
    assert len(rec["error"]) <= 600
    assert len(FakeHandler.hits) == 1
    assert summary["errors"] == 1


def test_500_then_200_is_retried_once(server, tmp_path, monkeypatch):
    monkeypatch.setattr(tc, "RETRY_DELAY_S", 0.01)
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    write_input(inp, [song(4, tag="__FLAKY500__")])
    tc.run(server, "m", str(inp), str(out), concurrency=1, limit=None, max_tokens=50, timeout=10, extra_body=None)
    rec = read_out(out)[0]
    assert rec["error"] is None
    assert len(FakeHandler.hits) == 2


def test_concurrent_writes_are_complete_lines(server, tmp_path):
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    write_input(inp, [song(i) for i in range(1, 31)])
    tc.run(server, "m", str(inp), str(out), concurrency=8, limit=None, max_tokens=50, timeout=10, extra_body=None)
    recs = read_out(out)
    assert sorted(r["id"] for r in recs) == list(range(1, 31))


def test_limit_applies_to_pending_songs(server, tmp_path):
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    write_input(inp, [song(i) for i in range(1, 6)])
    tc.run(server, "m", str(inp), str(out), concurrency=2, limit=2, max_tokens=50, timeout=10, extra_body=None)
    assert len(read_out(out)) == 2


# --- endpoint path ---

def test_default_endpoint_path_is_v1_chat_completions(server, tmp_path):
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    write_input(inp, [song(1)])
    tc.run(server, "m", str(inp), str(out), concurrency=1, limit=None, max_tokens=50, timeout=10, extra_body=None)
    assert FakeHandler.paths == ["/v1/chat/completions"]


def test_custom_endpoint_path_is_used(server, tmp_path):
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    write_input(inp, [song(1)])
    tc.run(server, "m", str(inp), str(out), concurrency=1, limit=None, max_tokens=50, timeout=10,
           extra_body=None, endpoint_path="/chat/completions")
    assert FakeHandler.paths == ["/chat/completions"]
    assert read_out(out)[0]["error"] is None


# --- api key ---

def test_api_key_file_sends_bearer_header_stripped(server, tmp_path):
    inp, out, key = tmp_path / "in.jsonl", tmp_path / "out.jsonl", tmp_path / "key.txt"
    write_input(inp, [song(1)])
    key.write_text("  fake-key-123\n", encoding="utf-8")
    tc.run(server, "m", str(inp), str(out), concurrency=1, limit=None, max_tokens=50, timeout=10,
           extra_body=None, api_key_file=str(key))
    assert FakeHandler.auth_headers == ["Bearer fake-key-123"]


def test_no_api_key_sends_no_authorization_header(server, tmp_path):
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    write_input(inp, [song(1)])
    tc.run(server, "m", str(inp), str(out), concurrency=1, limit=None, max_tokens=50, timeout=10, extra_body=None)
    assert FakeHandler.auth_headers == [None]


def test_empty_api_key_file_raises_value_error(server, tmp_path):
    inp, out, key = tmp_path / "in.jsonl", tmp_path / "out.jsonl", tmp_path / "key.txt"
    write_input(inp, [song(1)])
    key.write_text("  \n", encoding="utf-8")
    with pytest.raises(ValueError):
        tc.run(server, "m", str(inp), str(out), concurrency=1, limit=None, max_tokens=50, timeout=10,
               extra_body=None, api_key_file=str(key))


def test_api_key_never_appears_in_output_or_console(server, tmp_path, capsys):
    inp, out, key = tmp_path / "in.jsonl", tmp_path / "out.jsonl", tmp_path / "key.txt"
    write_input(inp, [song(3, tag="__FAIL400__"), song(4, tag="__RATE429_ALWAYS__")])
    key.write_text("fake-key-123\n", encoding="utf-8")
    tc.run(server, "m", str(inp), str(out), concurrency=1, limit=None, max_tokens=50, timeout=10,
           extra_body=None, api_key_file=str(key), max_retries_429=1)
    captured = capsys.readouterr()
    assert "fake-key-123" not in out.read_text(encoding="utf-8")
    assert "fake-key-123" not in captured.out
    assert "fake-key-123" not in captured.err
    assert len(read_out(out)) == 2


# --- 429 handling ---

def test_429_twice_then_200_is_retried_and_counted(server, tmp_path, monkeypatch):
    monkeypatch.setattr(tc, "RETRY_429_BASE_S", 0.001)
    monkeypatch.setattr(tc, "RETRY_429_CAP_S", 0.01)
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    write_input(inp, [song(5, tag="__RATE429_TWICE__")])
    summary = tc.run(server, "m", str(inp), str(out), concurrency=1, limit=None, max_tokens=50, timeout=10,
                     extra_body=None)
    rec = read_out(out)[0]
    assert rec["error"] is None
    assert rec["retries_429"] == 2
    assert rec["attempts"] == 3
    assert len(FakeHandler.hits) == 3
    assert summary["retries_429"] == 2


def test_retry_after_header_is_honoured(server, tmp_path, monkeypatch):
    waits = []
    monkeypatch.setattr(tc.time, "sleep", lambda s: waits.append(s))
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    write_input(inp, [song(6, tag="__RETRY_AFTER__")])
    tc.run(server, "m", str(inp), str(out), concurrency=1, limit=None, max_tokens=50, timeout=10, extra_body=None)
    rec = read_out(out)[0]
    assert rec["error"] is None
    assert waits == [0.01]


def test_permanent_429_is_recorded_after_max_retries(server, tmp_path, monkeypatch):
    monkeypatch.setattr(tc, "RETRY_429_BASE_S", 0.001)
    monkeypatch.setattr(tc, "RETRY_429_CAP_S", 0.01)
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    write_input(inp, [song(7, tag="__RATE429_ALWAYS__")])
    summary = tc.run(server, "m", str(inp), str(out), concurrency=1, limit=None, max_tokens=50, timeout=10,
                     extra_body=None, max_retries_429=2)
    rec = read_out(out)[0]
    assert rec["error"].startswith("HttpStatusError: HTTP 429")
    assert rec["attempts"] == 3
    assert rec["retries_429"] == 2
    assert summary["errors"] == 1


def test_429_does_not_consume_the_5xx_retry(server, tmp_path, monkeypatch):
    monkeypatch.setattr(tc, "RETRY_429_BASE_S", 0.001)
    monkeypatch.setattr(tc, "RETRY_429_CAP_S", 0.01)
    monkeypatch.setattr(tc, "RETRY_DELAY_S", 0.01)
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    write_input(inp, [song(8, tag="__RATE429_TWICE__")])
    tc.run(server, "m", str(inp), str(out), concurrency=1, limit=None, max_tokens=50, timeout=10, extra_body=None)
    rec = read_out(out)[0]
    assert rec["error"] is None
    assert rec["attempts"] == 3


# --- thought separation ---

def test_split_thought_no_tag_returns_content_unchanged():
    assert tc.split_thought("  1. a\n") == ("  1. a\n", "")


def test_split_thought_closed_block_before_answer():
    assert tc.split_thought("<thought>hmm</thought>\n1. a") == ("1. a", "hmm")


def test_split_thought_two_blocks():
    answer, thought = tc.split_thought("<thought>t1</thought>\n1. a\n<thought>t2</thought>\n2. b")
    assert answer == "1. a\n\n2. b"
    assert thought == "t1\nt2"


def test_split_thought_unclosed_block_takes_rest_as_thought():
    assert tc.split_thought("1. a\n<thought>still thinking\n2. b") == ("1. a", "still thinking\n2. b")


def test_split_thought_block_spanning_lines():
    assert tc.split_thought("<thought>line one\nline two</thought>\n1. a") == ("1. a", "line one\nline two")


# --- parse_success ---

def test_parse_success_separates_thought_from_content():
    payload = {
        "choices": [{"message": {"content": "<thought>synthetic plan</thought>\n1. ja1"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 5, "completion_tokens": 3, "total_tokens": 8},
    }
    parsed = tc.parse_success(payload)
    assert parsed["raw_response"] == "1. ja1"
    assert parsed["reasoning_content"] == "synthetic plan"
    assert parsed["thought_in_content"] is True
    assert parsed["total_tokens"] == 8


def test_parse_success_prefers_reasoning_content_field():
    payload = {
        "choices": [{"message": {"content": "<thought>ignored</thought>1. ja1", "reasoning_content": "rc"}}],
    }
    parsed = tc.parse_success(payload)
    assert parsed["reasoning_content"] == "rc"
    assert parsed["total_tokens"] is None


def test_thought_in_content_end_to_end(server, tmp_path):
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    write_input(inp, [song(9, tag="__THINK__")])
    tc.run(server, "m", str(inp), str(out), concurrency=1, limit=None, max_tokens=50, timeout=10, extra_body=None)
    rec = read_out(out)[0]
    assert rec["raw_response"] == "1. ja1\n2. ja2\n3. ja3\n4. ja4\n5. ja5\n6. ja6\n7. ja7\n8. ja8"
    assert rec["reasoning_content"] == "synthetic plan"
    assert rec["thought_in_content"] is True
    assert rec["total_tokens"] == 18


# --- configurable 5xx back-off retries ---

def test_500_three_times_then_200_is_retried_with_max_retries_5xx(server, tmp_path, monkeypatch):
    monkeypatch.setattr(tc, "RETRY_5XX_BASE_S", 0.001)
    monkeypatch.setattr(tc, "RETRY_5XX_CAP_S", 0.01)
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    write_input(inp, [song(10, tag="__FIVE00_THRICE__")])
    summary = tc.run(server, "m", str(inp), str(out), concurrency=1, limit=None, max_tokens=50, timeout=10,
                     extra_body=None, max_retries_5xx=5)
    rec = read_out(out)[0]
    assert rec["error"] is None
    assert rec["retries_5xx"] == 3
    assert rec["attempts"] == 4
    assert summary["retries_5xx"] == 3


def test_permanent_500_is_recorded_after_max_retries_5xx(server, tmp_path, monkeypatch):
    monkeypatch.setattr(tc, "RETRY_5XX_BASE_S", 0.001)
    monkeypatch.setattr(tc, "RETRY_5XX_CAP_S", 0.01)
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    write_input(inp, [song(11, tag="__FIVE00_ALWAYS__")])
    tc.run(server, "m", str(inp), str(out), concurrency=1, limit=None, max_tokens=50, timeout=10,
           extra_body=None, max_retries_5xx=2)
    rec = read_out(out)[0]
    assert rec["error"].startswith("HttpStatusError: HTTP 500")
    assert rec["attempts"] == 3
    assert rec["retries_5xx"] == 2


def test_default_5xx_retry_is_single_retry(server, tmp_path, monkeypatch):
    monkeypatch.setattr(tc, "RETRY_DELAY_S", 0.01)
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    write_input(inp, [song(12, tag="__FIVE00_ALWAYS__")])
    tc.run(server, "m", str(inp), str(out), concurrency=1, limit=None, max_tokens=50, timeout=10, extra_body=None)
    rec = read_out(out)[0]
    assert rec["error"].startswith("HttpStatusError: HTTP 500")
    assert rec["attempts"] == 2
    assert rec["retries_5xx"] == 1


def test_5xx_back_off_waits_grow_exponentially(server, tmp_path, monkeypatch):
    waits = []
    monkeypatch.setattr(tc.time, "sleep", lambda s: waits.append(s))
    monkeypatch.setattr(tc.random, "uniform", lambda a, b: 0.0)
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    write_input(inp, [song(13, tag="__FIVE00_THRICE__")])
    tc.run(server, "m", str(inp), str(out), concurrency=1, limit=None, max_tokens=50, timeout=10,
           extra_body=None, max_retries_5xx=5)
    assert waits == [2.0, 4.0, 8.0]


# --- request pacing and stop conditions (fake clock and fake post_once only) ---

class FakeClock:
    def __init__(self, start=1000.0):
        self.now = start
        self.slept = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds


def test_estimate_input_tokens_divides_content_chars_by_2_5_rounding_up():
    body = {"messages": [{"role": "system", "content": "abcde"}, {"role": "user", "content": "abcdef"}]}
    assert tc.estimate_input_tokens(body) == 5  # 11 chars / 2.5 = 4.4 -> 5
    assert tc.estimate_input_tokens({"messages": [{"role": "user", "content": "abcde"}]}) == 2


def test_gate_grants_up_to_max_rpm_then_waits_for_window_to_free():
    clock = FakeClock()
    gate = tc.RequestGate(max_rpm=2, clock=clock, sleep=clock.sleep)
    assert gate.acquire(1) is True
    assert gate.acquire(1) is True
    assert clock.now == 1000.0
    assert gate.acquire(1) is True
    assert clock.now >= 1060.0
    assert gate.attempts == 3
    assert gate.stopped is None


def test_gate_respects_max_input_tpm_over_the_window():
    clock = FakeClock()
    gate = tc.RequestGate(max_input_tpm=10, clock=clock, sleep=clock.sleep)
    assert gate.acquire(6) is True
    assert gate.acquire(5) is True  # 11 > 10: must wait for the first grant to leave the window
    assert clock.now >= 1060.0
    assert gate.attempts == 2


def test_gate_grants_oversized_request_on_empty_window():
    clock = FakeClock()
    gate = tc.RequestGate(max_input_tpm=10, clock=clock, sleep=clock.sleep)
    assert gate.acquire(25) is True
    assert clock.now == 1000.0
    assert gate.attempts == 1


def test_gate_max_requests_closes_and_sets_stopped():
    clock = FakeClock()
    gate = tc.RequestGate(max_requests=2, clock=clock, sleep=clock.sleep)
    assert gate.acquire(1) is True
    assert gate.acquire(1) is True
    assert gate.acquire(1) is False
    assert gate.stopped == "max_requests"
    assert gate.attempts == 2


def test_gate_stop_on_429_closes_only_on_429():
    clock = FakeClock()
    gate = tc.RequestGate(stop_on_429=True, clock=clock, sleep=clock.sleep)
    assert gate.acquire(1) is True
    gate.note_status(500)
    assert gate.stopped is None
    gate.note_status(429)
    assert gate.stopped == "429"
    assert gate.acquire(1) is False


def test_gate_without_stop_on_429_ignores_429():
    gate = tc.RequestGate()
    gate.note_status(429)
    assert gate.stopped is None


def test_gate_returns_false_when_stopped_during_wait():
    clock = FakeClock()

    def sleep_then_429(seconds):
        clock.sleep(seconds)
        gate.note_status(429)

    gate = tc.RequestGate(max_rpm=1, stop_on_429=True, clock=clock, sleep=sleep_then_429)
    assert gate.acquire(1) is True
    assert gate.acquire(1) is False
    assert gate.attempts == 1


def test_request_with_retries_counts_each_retry_against_gate(monkeypatch):
    monkeypatch.setattr(tc.time, "sleep", lambda s: None)
    monkeypatch.setattr(tc, "RETRY_5XX_BASE_S", 0.001)
    monkeypatch.setattr(tc, "RETRY_5XX_CAP_S", 0.01)
    calls = []

    def fake_post(url, body, timeout, headers=None):
        calls.append(1)
        if len(calls) < 3:
            raise tc.HttpStatusError(500, "boom")
        return {"choices": []}

    monkeypatch.setattr(tc, "post_once", fake_post)
    clock = FakeClock()
    gate = tc.RequestGate(clock=clock, sleep=clock.sleep)
    out = tc.request_with_retries("http://x", {}, 10, max_retries_5xx=5, gate=gate, input_tokens=3)
    assert out["error"] is None
    assert out["attempts"] == 3
    assert gate.attempts == 3


def test_request_with_retries_stops_retrying_when_gate_closes(monkeypatch):
    monkeypatch.setattr(tc.time, "sleep", lambda s: None)
    monkeypatch.setattr(tc, "RETRY_5XX_BASE_S", 0.001)
    monkeypatch.setattr(tc, "RETRY_5XX_CAP_S", 0.01)
    calls = []

    def fake_post(url, body, timeout, headers=None):
        calls.append(1)
        raise tc.HttpStatusError(500, "boom")

    monkeypatch.setattr(tc, "post_once", fake_post)
    gate = tc.RequestGate(max_requests=2)
    out = tc.request_with_retries("http://x", {}, 10, max_retries_5xx=5, gate=gate)
    assert len(calls) == 2
    assert out["attempts"] == 2
    assert out["error"].startswith("HttpStatusError: HTTP 500")


def test_request_with_retries_never_posts_when_gate_is_closed(monkeypatch):
    calls = []
    monkeypatch.setattr(tc, "post_once", lambda *a, **k: calls.append(1))
    gate = tc.RequestGate(max_requests=0)
    out = tc.request_with_retries("http://x", {}, 10, gate=gate)
    assert calls == []
    assert out["attempts"] == 0
    assert out["error"] == "NotSent: request gate closed"


def test_request_with_retries_stops_after_429_when_gate_stops_on_429(monkeypatch):
    waits = []
    monkeypatch.setattr(tc.time, "sleep", lambda s: waits.append(s))
    calls = []

    def fake_post(url, body, timeout, headers=None):
        calls.append(1)
        raise tc.HttpStatusError(429, "rate limited")

    monkeypatch.setattr(tc, "post_once", fake_post)
    gate = tc.RequestGate(stop_on_429=True)
    out = tc.request_with_retries("http://x", {}, 10, gate=gate)
    assert len(calls) == 1
    assert waits == []
    assert out["error"].startswith("HttpStatusError: HTTP 429")


def test_run_max_requests_writes_only_sent_songs(server, tmp_path):
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    write_input(inp, [song(i) for i in range(1, 6)])
    summary = tc.run(server, "m", str(inp), str(out), concurrency=1, limit=None, max_tokens=50, timeout=10,
                     extra_body=None, max_requests=2)
    assert [r["id"] for r in read_out(out)] == [1, 2]
    assert summary["http_attempts"] == 2
    assert summary["not_sent"] == 3
    assert summary["errors"] == 0
    assert summary["stopped"] == "max_requests"
    assert len(FakeHandler.hits) == 2


def test_run_stop_on_429_stops_and_main_returns_3(server, tmp_path):
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    write_input(inp, [song(1, tag="__RATE429_ALWAYS__"), song(2), song(3)])
    summary = tc.run(server, "m", str(inp), str(out), concurrency=1, limit=None, max_tokens=50, timeout=10,
                     extra_body=None, stop_on_429=True)
    assert summary["stopped"] == "429"
    assert summary["http_attempts"] == 1
    assert summary["not_sent"] == 2
    assert [r["id"] for r in read_out(out)] == [1]
    assert len(FakeHandler.hits) == 1


def test_main_exit_code_is_3_on_429_stop(server, tmp_path):
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    write_input(inp, [song(1, tag="__RATE429_ALWAYS__"), song(2)])
    code = tc.main(["--base-url", server, "--model", "m", "--input", str(inp), "--output", str(out),
                    "--concurrency", "1", "--stop-on-429"])
    assert code == 3


def test_run_without_new_options_reports_defaults(server, tmp_path):
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    write_input(inp, [song(1), song(2)])
    summary = tc.run(server, "m", str(inp), str(out), concurrency=1, limit=None, max_tokens=50, timeout=10,
                     extra_body=None)
    assert summary["http_attempts"] == 2
    assert summary["not_sent"] == 0
    assert summary["stopped"] is None
    assert len(read_out(out)) == 2


def test_main_exit_code_is_0_without_429_stop(server, tmp_path):
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    write_input(inp, [song(1)])
    code = tc.main(["--base-url", server, "--model", "m", "--input", str(inp), "--output", str(out),
                    "--concurrency", "1"])
    assert code == 0


class WallClock:
    def __init__(self, now):
        self.now = now

    def __call__(self):
        return self.now


def test_gate_closes_at_deadline_and_records_why():
    clock = FakeClock()
    wall = WallClock(1500.0)
    gate = tc.RequestGate(deadline=1600.0, wall_clock=wall, clock=clock, sleep=clock.sleep)
    assert gate.acquire(1) is True
    wall.now = 1600.0
    assert gate.acquire(1) is False
    assert gate.attempts == 1
    assert gate.stopped == "deadline"


def test_gate_deadline_is_checked_before_retries_post_again(monkeypatch):
    clock = FakeClock()
    wall = WallClock(1500.0)
    gate = tc.RequestGate(deadline=1600.0, wall_clock=wall, clock=clock, sleep=clock.sleep)
    posts = []

    def fake_post(url, body, timeout, headers=None):
        posts.append(1)
        wall.now = 1700.0  # the deadline passes while the first attempt is in flight
        raise tc.HttpStatusError(500, "synthetic")

    monkeypatch.setattr(tc, "post_once", fake_post)
    res = tc.request_with_retries("http://x", {}, 10, max_retries_5xx=3, gate=gate)
    assert len(posts) == 1
    assert res["attempts"] == 1
    assert gate.stopped == "deadline"


def test_run_with_past_deadline_sends_nothing(server, tmp_path):
    import time as _time
    inp, out = tmp_path / "in.jsonl", tmp_path / "out.jsonl"
    write_input(inp, [song(1), song(2)])
    summary = tc.run(server, "m", str(inp), str(out), concurrency=1, limit=None, max_tokens=50, timeout=10,
                     extra_body=None, deadline=_time.time() - 1)
    assert summary["http_attempts"] == 0
    assert summary["not_sent"] == 2
    assert summary["stopped"] == "deadline"
    assert not out.exists() or out.stat().st_size == 0
    assert FakeHandler.hits == []
