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

    def log_message(self, *args):
        pass

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(length).decode("utf-8"))
        text = json.dumps(body["messages"], ensure_ascii=False)
        with FakeHandler.lock:
            FakeHandler.hits.append(body)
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
        payload = {
            "choices": [{"message": {"content": content, "reasoning_content": "r"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 11, "completion_tokens": 7},
            "timings": {"predicted_ms": 3.0},
        }
        self._send(200, json.dumps(payload))

    def _send(self, code, text):
        data = text.encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)


@pytest.fixture
def server():
    FakeHandler.hits = []
    FakeHandler.flaky_seen = set()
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
