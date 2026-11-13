"""Tests for judge_pairs and the shared retry helper, against in-process fake servers (synthetic text only)."""

import http.server
import json
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import translate_client as tc  # noqa: E402

FAKE_KEY = "sk-synthetic-judge-key-0001"


def chat_payload(content, finish="stop"):
    return json.dumps({
        "choices": [{"message": {"content": content}, "finish_reason": finish}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15},
    })


@pytest.fixture
def make_server():
    """Factory: respond(body, index) -> (status, text) or (status, text, headers)."""
    servers = []

    def factory(respond):
        rec = {"bodies": [], "auth": []}
        lock = threading.Lock()

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                length = int(self.headers.get("Content-Length", 0))
                body = json.loads(self.rfile.read(length).decode("utf-8"))
                with lock:
                    idx = len(rec["bodies"])
                    rec["bodies"].append(body)
                    rec["auth"].append(self.headers.get("Authorization"))
                out = respond(body, idx)
                status, text = out[0], out[1]
                headers = out[2] if len(out) > 2 else {}
                data = text.encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                for k, v in headers.items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(data)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        servers.append(srv)
        return f"http://127.0.0.1:{srv.server_address[1]}/v1/chat/completions", rec

    yield factory
    for srv in servers:
        srv.shutdown()
        srv.server_close()


def test_request_with_retries_success_returns_payload(make_server):
    url, rec = make_server(lambda body, i: (200, chat_payload("1. x")))
    res = tc.request_with_retries(url, {"model": "m", "messages": []}, 10, api_key=FAKE_KEY)
    assert res["error"] is None
    assert res["payload"]["choices"][0]["message"]["content"] == "1. x"
    assert res["attempts"] == 1 and res["retries_429"] == 0 and res["retries_5xx"] == 0
    assert rec["auth"][0] == f"Bearer {FAKE_KEY}"


def test_request_with_retries_redacts_key_on_client_error(make_server):
    url, _ = make_server(lambda body, i: (400, f"bad request echoing {FAKE_KEY}"))
    res = tc.request_with_retries(url, {"model": "m"}, 10, api_key=FAKE_KEY)
    assert res["payload"] is None
    assert res["attempts"] == 1
    assert res["error"].startswith("HTTP 400")
    assert FAKE_KEY not in res["error"]
    assert "[REDACTED]" in res["error"]


def test_request_with_retries_counts_429_retry(make_server):
    url, _ = make_server(lambda body, i: (429, "slow down", {"Retry-After": "0.01"}) if i == 0
                         else (200, chat_payload("ok")))
    res = tc.request_with_retries(url, {"model": "m"}, 10, max_retries_429=3)
    assert res["error"] is None and res["payload"] is not None
    assert res["attempts"] == 2 and res["retries_429"] == 1 and res["retries_5xx"] == 0


def test_request_with_retries_gives_up_after_5xx_budget(make_server, monkeypatch):
    monkeypatch.setattr(tc, "RETRY_DELAY_S", 0.01)
    url, rec = make_server(lambda body, i: (500, "boom"))
    res = tc.request_with_retries(url, {"model": "m"}, 10, max_retries_5xx=1)
    assert res["payload"] is None
    assert res["error"].startswith("HTTP 500")
    assert res["attempts"] == 2 and res["retries_5xx"] == 1
    assert len(rec["bodies"]) == 2
