"""Dependency-free translation client for the pilot (Python 3.10+, standard library only).

Sends each song to an OpenAI-style /v1/chat/completions endpoint using the fixed
prompt in teacher_research/tools/prompt.py, and appends one JSON record per song
to the output file. Resumable: songs already present with error == null are skipped.
"""

import argparse
import json
import math
import os
import random
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, time as dtime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "teacher_research" / "tools"))

from prompt import build_messages  # noqa: E402

RETRY_DELAY_S = 5.0
RETRY_429_BASE_S = 5.0
RETRY_429_CAP_S = 60.0
RETRY_AFTER_CAP_S = 120.0
RETRY_5XX_BASE_S = 2.0
RETRY_5XX_CAP_S = 30.0
DEFAULT_ENDPOINT_PATH = "/v1/chat/completions"
ERROR_BODY_CHARS = 500
PROGRESS_EVERY = 25
THOUGHT_OPEN = "<thought>"
THOUGHT_BLOCK_RE = re.compile(r"<thought>(.*?)</thought>", re.DOTALL)
CHARS_PER_INPUT_TOKEN = 2.5
GATE_WINDOW_S = 60.0
GATE_POLL_S = 1.0
QUOTA_TZ = ZoneInfo("America/Los_Angeles")  # Gemini API quota days roll over at Pacific midnight
QUOTA_MARGIN_S = 60.0  # no attempt is admitted in the last minute of a quota day


def quota_window(now):
    """Return (quota day, deadline epoch) for the Pacific quota day containing `now`.

    The deadline is the next Pacific midnight minus QUOTA_MARGIN_S. A pass that admits its
    attempts only before the deadline sends every attempt on that quota day.
    """
    local = datetime.fromtimestamp(now, QUOTA_TZ)
    day = local.date()
    next_midnight = datetime.combine(day + timedelta(days=1), dtime(0, 0), tzinfo=QUOTA_TZ)
    return day.isoformat(), next_midnight.timestamp() - QUOTA_MARGIN_S


def load_done(path):
    done = set()
    if not os.path.exists(path):
        return done
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            if rec.get("error") is None:
                done.add(rec["id"])
    return done


def build_body(model, lines, max_tokens, extra_body):
    body = {
        "model": model,
        "messages": build_messages(lines),
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
    }
    if extra_body:
        body.update(extra_body)
    return body


def estimate_input_tokens(body):
    chars = sum(len(m["content"]) for m in body.get("messages", [])
                if isinstance(m.get("content"), str))
    return math.ceil(chars / CHARS_PER_INPUT_TOKEN)


def read_api_key(path):
    with open(os.path.expanduser(path), encoding="utf-8") as f:
        key = f.read().strip()
    if not key:
        raise ValueError("API key file is empty")
    return key


def build_headers(api_key):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def parse_retry_after(value):
    if value is None:
        return None
    try:
        secs = float(value)
    except (TypeError, ValueError):
        return None
    if secs != secs or secs < 0:
        return None
    return secs


def wait_429(k, retry_after):
    if retry_after is not None:
        return min(retry_after, RETRY_AFTER_CAP_S)
    return min(RETRY_429_BASE_S * 2 ** k, RETRY_429_CAP_S)


def wait_5xx(k):
    base = min(RETRY_5XX_BASE_S * 2 ** k, RETRY_5XX_CAP_S)
    return base + random.uniform(0.0, 1.0) * RETRY_5XX_BASE_S / 2


class HttpStatusError(Exception):
    def __init__(self, code, text, retry_after=None):
        super().__init__(f"HTTP {code}: {text[:ERROR_BODY_CHARS]}")
        self.code = code
        self.retry_after = retry_after


def post_once(url, body, timeout, headers=None):
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers=headers or build_headers(None), method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        text = exc.read().decode("utf-8", errors="replace")
        retry_after = parse_retry_after(exc.headers.get("Retry-After")) if exc.headers else None
        raise HttpStatusError(exc.code, text, retry_after=retry_after)


def split_thought(content):
    if THOUGHT_OPEN not in content:
        return content, ""
    thoughts = THOUGHT_BLOCK_RE.findall(content)
    rest = THOUGHT_BLOCK_RE.sub("", content)
    open_at = rest.find(THOUGHT_OPEN)
    if open_at != -1:
        thoughts.append(rest[open_at + len(THOUGHT_OPEN):])
        rest = rest[:open_at]
    return rest.strip(), "\n".join(thoughts)


def is_retryable(exc):
    if isinstance(exc, HttpStatusError):
        return exc.code >= 500
    if isinstance(exc, socket.timeout):
        return False
    return isinstance(exc, (urllib.error.URLError, ConnectionError))


def parse_success(payload):
    choice = (payload.get("choices") or [{}])[0]
    message = choice.get("message") or {}
    usage = payload.get("usage") or {}
    content = message.get("content") or ""
    answer, thought = split_thought(content)
    return {
        "raw_response": answer,
        "reasoning_content": message.get("reasoning_content") or thought,
        "thought_in_content": THOUGHT_OPEN in content,
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "timings": payload.get("timings"),
    }


class RequestGate:
    """Thread-safe pacing and stop conditions, counting every HTTP attempt (failed ones included)."""

    def __init__(self, max_rpm=None, max_input_tpm=None, max_requests=None, stop_on_429=False,
                 clock=time.monotonic, sleep=time.sleep, deadline=None, wall_clock=time.time):
        if max_rpm is not None and max_rpm <= 0:
            raise ValueError("max_rpm must be positive")
        if max_input_tpm is not None and max_input_tpm <= 0:
            raise ValueError("max_input_tpm must be positive")
        self.max_rpm = max_rpm
        self.max_input_tpm = max_input_tpm
        self.max_requests = max_requests
        self.stop_on_429 = stop_on_429
        self.deadline = deadline  # epoch seconds; no attempt is admitted at or after it
        self.attempts = 0
        self.stopped = None
        self._clock = clock
        self._sleep = sleep
        self._wall = wall_clock
        self._lock = threading.Lock()
        self._window = []  # (time, tokens) of granted attempts, oldest first

    def _prune(self, now):
        while self._window and now - self._window[0][0] >= GATE_WINDOW_S:
            self._window.pop(0)

    def _admissible(self, tokens):
        if self.max_rpm is not None and len(self._window) >= self.max_rpm:
            return False
        if self._window and self.max_input_tpm is not None:
            if sum(k for _, k in self._window) + tokens > self.max_input_tpm:
                return False
        return True

    def acquire(self, tokens):
        """Return True when one attempt is granted; False when the gate is closed."""
        while True:
            with self._lock:
                if self.stopped is not None:
                    return False
                if self.deadline is not None and self._wall() >= self.deadline:
                    self.stopped = "deadline"
                    return False
                if self.max_requests is not None and self.attempts >= self.max_requests:
                    self.stopped = "max_requests"
                    return False
                now = self._clock()
                self._prune(now)
                if self._admissible(tokens):
                    self._window.append((now, tokens))
                    self.attempts += 1
                    return True
                wait = self._window[0][0] + GATE_WINDOW_S - now
            self._sleep(min(wait, GATE_POLL_S))

    def note_status(self, code):
        if self.stop_on_429 and code == 429:
            with self._lock:
                if self.stopped is None:
                    self.stopped = "429"


def request_with_retries(url, body, timeout, api_key=None, max_retries_429=8, max_retries_5xx=1,
                         gate=None, input_tokens=0):
    """POST body and retry on 429, 5xx and one connection error. Never raises.

    Returns {"payload", "error", "attempts", "retries_429", "retries_5xx"}; the error
    string has the API key redacted. With a gate, every POST (first attempt and each retry)
    must be admitted by gate.acquire first; a closed gate ends the loop without posting.
    """
    headers = build_headers(api_key)
    out = {"payload": None, "error": None, "attempts": 0, "retries_429": 0, "retries_5xx": 0}
    conn_retried = False
    while True:
        if gate is not None and not gate.acquire(input_tokens):
            if out["attempts"] == 0:
                out["error"] = "NotSent: request gate closed"
            break
        out["attempts"] += 1
        try:
            out["payload"] = post_once(url, body, timeout, headers)
            out["error"] = None
            break
        except Exception as exc:  # recorded, never raised
            out["error"] = f"{type(exc).__name__}: {str(exc)[:ERROR_BODY_CHARS]}"
            if api_key:
                out["error"] = out["error"].replace(api_key, "[REDACTED]")
            if gate is not None and isinstance(exc, HttpStatusError):
                gate.note_status(exc.code)
                if gate.stopped is not None:
                    break
            retries_429 = out["retries_429"]
            retries_5xx = out["retries_5xx"]
            if isinstance(exc, HttpStatusError) and exc.code == 429 and retries_429 < max_retries_429:
                time.sleep(wait_429(retries_429, exc.retry_after))
                out["retries_429"] += 1
                continue
            if isinstance(exc, HttpStatusError) and exc.code >= 500:
                if retries_5xx < max_retries_5xx:
                    time.sleep(RETRY_DELAY_S if max_retries_5xx <= 1 else wait_5xx(retries_5xx))
                    out["retries_5xx"] += 1
                    continue
                break
            if not conn_retried and is_retryable(exc):
                conn_retried = True
                time.sleep(RETRY_DELAY_S)
                continue
            break
    return out


def translate_one(url, song, model, max_tokens, timeout, extra_body, api_key=None, max_retries_429=8,
                  max_retries_5xx=1, gate=None):
    lines = song["lines"]
    body = build_body(model, lines, max_tokens, extra_body)
    rec = {"id": song["id"], "n_in": len(lines), "start": time.time(), "end": None, "wall_s": None,
           "raw_response": "", "reasoning_content": "", "thought_in_content": False, "finish_reason": None,
           "prompt_tokens": None, "completion_tokens": None, "total_tokens": None, "timings": None,
           "attempts": 0, "retries_429": 0, "retries_5xx": 0, "error": None}
    res = request_with_retries(url, body, timeout, api_key=api_key, max_retries_429=max_retries_429,
                               max_retries_5xx=max_retries_5xx, gate=gate,
                               input_tokens=estimate_input_tokens(body))
    if res["payload"] is not None:
        rec.update(parse_success(res["payload"]))
    rec["error"] = res["error"]
    rec["attempts"] = res["attempts"]
    rec["retries_429"] = res["retries_429"]
    rec["retries_5xx"] = res["retries_5xx"]
    rec["end"] = time.time()
    rec["wall_s"] = rec["end"] - rec["start"]
    return rec


def run(base_url, model, input_path, output_path, concurrency=4, limit=None, max_tokens=4096,
        timeout=600, extra_body=None, endpoint_path=DEFAULT_ENDPOINT_PATH, api_key_file=None,
        max_retries_429=8, max_retries_5xx=1, max_rpm=None, max_input_tpm=None, max_requests=None,
        stop_on_429=False, deadline=None):
    url = base_url.rstrip("/") + endpoint_path
    api_key = read_api_key(api_key_file) if api_key_file else None
    done = load_done(output_path)
    songs = []
    with open(input_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                songs.append(json.loads(line))
    pending = [s for s in songs if s["id"] not in done]
    if limit is not None:
        pending = pending[:limit]

    gate = None
    if any(v is not None for v in (max_rpm, max_input_tpm, max_requests, deadline)) or stop_on_429:
        gate = RequestGate(max_rpm=max_rpm, max_input_tpm=max_input_tpm, max_requests=max_requests,
                           stop_on_429=stop_on_429, deadline=deadline)

    lock = threading.Lock()
    counts = {"completed": 0, "ok": 0, "errors": 0, "prompt": 0, "completion": 0, "retries_429": 0,
              "retries_5xx": 0, "http_attempts": 0, "not_sent": 0, "start": None, "end": None}
    t_run = time.time()

    with open(output_path, "a", encoding="utf-8") as out:
        def work(song):
            rec = translate_one(url, song, model, max_tokens, timeout, extra_body, api_key=api_key,
                                max_retries_429=max_retries_429, max_retries_5xx=max_retries_5xx,
                                gate=gate)
            with lock:
                counts["http_attempts"] += rec["attempts"]
                if rec["attempts"] == 0:
                    counts["not_sent"] += 1
                    return
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                os.fsync(out.fileno())
                counts["completed"] += 1
                counts["retries_429"] += rec["retries_429"]
                counts["retries_5xx"] += rec["retries_5xx"]
                if rec["error"] is None:
                    counts["ok"] += 1
                    counts["prompt"] += rec["prompt_tokens"] or 0
                    counts["completion"] += rec["completion_tokens"] or 0
                else:
                    counts["errors"] += 1
                counts["start"] = rec["start"] if counts["start"] is None else min(counts["start"], rec["start"])
                counts["end"] = rec["end"] if counts["end"] is None else max(counts["end"], rec["end"])
                if counts["completed"] % PROGRESS_EVERY == 0:
                    print(f"progress completed={counts['completed']} ok={counts['ok']} "
                          f"errors={counts['errors']} elapsed_s={time.time() - t_run:.0f}",
                          flush=True)

        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            list(pool.map(work, pending))

    summary = {
        "attempted": len(pending),
        "ok": counts["ok"],
        "errors": counts["errors"],
        "total_wall_s": round((counts["end"] - counts["start"]), 1) if counts["start"] is not None else 0.0,
        "prompt_tokens": counts["prompt"],
        "completion_tokens": counts["completion"],
        "retries_429": counts["retries_429"],
        "retries_5xx": counts["retries_5xx"],
        "http_attempts": counts["http_attempts"],
        "not_sent": counts["not_sent"],
        "stopped": gate.stopped if gate is not None else None,
    }
    print(json.dumps(summary), flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Pilot translation client (stdlib only).")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=4096)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--extra-body", default=None, help="JSON object merged into the request body")
    parser.add_argument("--endpoint-path", default=DEFAULT_ENDPOINT_PATH,
                        help="path appended to --base-url (default: /v1/chat/completions)")
    parser.add_argument("--api-key-file", default=None,
                        help="file holding an API key, sent as a Bearer token (never printed or logged)")
    parser.add_argument("--max-retries-429", type=int, default=8,
                        help="retries per song on HTTP 429 (default: 8)")
    parser.add_argument("--max-retries-5xx", type=int, default=1,
                        help="retries per song on HTTP 5xx with exponential back-off (default: 1)")
    parser.add_argument("--max-rpm", type=float, default=None,
                        help="max HTTP attempts per 60 s, counting failed attempts and retries (default: off)")
    parser.add_argument("--max-input-tpm", type=int, default=None,
                        help="max estimated input tokens per 60 s over HTTP attempts (default: off)")
    parser.add_argument("--max-requests", type=int, default=None,
                        help="stop after this many HTTP attempts in total (default: off)")
    parser.add_argument("--stop-on-429", action="store_true",
                        help="stop the run at the first HTTP 429 and exit with status 3")
    parser.add_argument("--deadline-epoch", type=float, default=None,
                        help="admit no HTTP attempt at or after this epoch second (default: off)")
    args = parser.parse_args(argv)
    if args.max_rpm is not None and args.max_rpm <= 0:
        parser.error("--max-rpm must be positive")
    if args.max_input_tpm is not None and args.max_input_tpm <= 0:
        parser.error("--max-input-tpm must be positive")
    if args.max_requests is not None and args.max_requests < 0:
        parser.error("--max-requests must not be negative")
    extra = json.loads(args.extra_body) if args.extra_body else None
    if extra is not None and not isinstance(extra, dict):
        parser.error("--extra-body must be a JSON object")
    summary = run(args.base_url, args.model, args.input, args.output, concurrency=args.concurrency,
                  limit=args.limit, max_tokens=args.max_tokens, timeout=args.timeout, extra_body=extra,
                  endpoint_path=args.endpoint_path, api_key_file=args.api_key_file,
                  max_retries_429=args.max_retries_429, max_retries_5xx=args.max_retries_5xx,
                  max_rpm=args.max_rpm, max_input_tpm=args.max_input_tpm,
                  max_requests=args.max_requests, stop_on_429=args.stop_on_429,
                  deadline=args.deadline_epoch)
    return 3 if summary["stopped"] == "429" else 0


if __name__ == "__main__":
    sys.exit(main())
