"""Dependency-free translation client for the pilot (Python 3.10+, standard library only).

Sends each song to an OpenAI-style /v1/chat/completions endpoint using the fixed
prompt in teacher_research/tools/prompt.py, and appends one JSON record per song
to the output file. Resumable: songs already present with error == null are skipped.
"""

import argparse
import json
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "teacher_research" / "tools"))

from prompt import build_messages  # noqa: E402

RETRY_DELAY_S = 5.0
ERROR_BODY_CHARS = 500
PROGRESS_EVERY = 25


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


class HttpStatusError(Exception):
    def __init__(self, code, text):
        super().__init__(f"HTTP {code}: {text[:ERROR_BODY_CHARS]}")
        self.code = code


def post_once(url, body, timeout):
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        text = exc.read().decode("utf-8", errors="replace")
        raise HttpStatusError(exc.code, text)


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
    return {
        "raw_response": message.get("content") or "",
        "reasoning_content": message.get("reasoning_content") or "",
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "timings": payload.get("timings"),
    }


def translate_one(url, song, model, max_tokens, timeout, extra_body):
    lines = song["lines"]
    body = build_body(model, lines, max_tokens, extra_body)
    rec = {"id": song["id"], "n_in": len(lines), "start": time.time(), "end": None, "wall_s": None,
           "raw_response": "", "reasoning_content": "", "finish_reason": None,
           "prompt_tokens": None, "completion_tokens": None, "timings": None, "error": None}
    attempts = 0
    while True:
        attempts += 1
        try:
            payload = post_once(url, body, timeout)
            rec.update(parse_success(payload))
            rec["error"] = None
            break
        except Exception as exc:  # recorded, never raised
            rec["error"] = f"{type(exc).__name__}: {str(exc)[:ERROR_BODY_CHARS]}"
            if attempts == 1 and is_retryable(exc):
                time.sleep(RETRY_DELAY_S)
                continue
            break
    rec["end"] = time.time()
    rec["wall_s"] = rec["end"] - rec["start"]
    return rec


def run(base_url, model, input_path, output_path, concurrency=4, limit=None, max_tokens=4096,
        timeout=600, extra_body=None):
    url = base_url.rstrip("/") + "/v1/chat/completions"
    done = load_done(output_path)
    songs = []
    with open(input_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                songs.append(json.loads(line))
    pending = [s for s in songs if s["id"] not in done]
    if limit is not None:
        pending = pending[:limit]

    lock = threading.Lock()
    counts = {"completed": 0, "ok": 0, "errors": 0, "prompt": 0, "completion": 0,
              "start": None, "end": None}
    t_run = time.time()

    with open(output_path, "a", encoding="utf-8") as out:
        def work(song):
            rec = translate_one(url, song, model, max_tokens, timeout, extra_body)
            with lock:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                os.fsync(out.fileno())
                counts["completed"] += 1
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
    args = parser.parse_args(argv)
    extra = json.loads(args.extra_body) if args.extra_body else None
    if extra is not None and not isinstance(extra, dict):
        parser.error("--extra-body must be a JSON object")
    run(args.base_url, args.model, args.input, args.output, concurrency=args.concurrency,
        limit=args.limit, max_tokens=args.max_tokens, timeout=args.timeout, extra_body=extra)


if __name__ == "__main__":
    main()
