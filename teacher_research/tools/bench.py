#!/usr/bin/env python3
"""Throughput benchmark: local llama-server translating English song lyrics line by line.

Usage (from the repository root):
  .venv/bin/python teacher_research/tools/bench.py probe [--reasoning off]
  .venv/bin/python teacher_research/tools/bench.py run --label a --slots 1 --threads 1
  .venv/bin/python teacher_research/tools/bench.py run --label b --slots 4 --threads 4

Lyric text goes only to data/teacher_bench/ (gitignored) and to the local server.
Metrics without lyric text go to teacher_research/artefacts/teacher_bench/ (gitignored).
"""

import argparse
import datetime
import json
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import lyrics  # noqa: E402
import parse  # noqa: E402
import prompt  # noqa: E402

LYRICS_DIR = "/Users/yuki/Library/Application Support/ux-music/Lyrics"
MODEL = "/Volumes/ExtendSSD-W/LyriDiff/models/gemma-4-26B_q4_0-it.gguf"
LLAMA_SERVER = "/opt/homebrew/bin/llama-server"
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
DATA_DIR = os.path.join(REPO, "data", "teacher_bench")
ART_DIR = os.path.join(REPO, "teacher_research", "artefacts", "teacher_bench")
CTX_PER_SLOT = 8192
MAX_TOKENS = 4096
PREFERRED_PORT = 18080
REQUEST_TIMEOUT = 1800
READY_TIMEOUT = 1800
WARMUP_LINES = ["Dummy line one.", "Dummy line two.", "Dummy line three."]


def now_iso():
    return datetime.datetime.now().astimezone().isoformat(timespec="seconds")


def load_avg():
    return subprocess.run(["uptime"], capture_output=True, text=True).stdout.strip()


def top_procs(n=8):
    out = subprocess.run(["ps", "-Ao", "pcpu,pid,comm", "-r"], capture_output=True, text=True).stdout
    return [line.strip() for line in out.splitlines()[1:n + 1]]


def free_port(preferred=PREFERRED_PORT):
    for port in range(preferred, preferred + 100):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    raise RuntimeError("no free port found")


def port_is_free(port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        return s.connect_ex(("127.0.0.1", port)) != 0


class Server:
    def __init__(self, slots, port, log_path, reasoning, chat_template_kwargs=None):
        self.slots = slots
        self.port = port
        self.log_path = log_path
        self.cmd = [
            LLAMA_SERVER, "-m", MODEL,
            "--host", "127.0.0.1", "--port", str(port),
            "-ngl", "999",
            "-c", str(CTX_PER_SLOT * slots),
            "-np", str(slots),
            "--jinja",
            "--reasoning", reasoning,
        ]
        if chat_template_kwargs:
            self.cmd += ["--chat-template-kwargs", chat_template_kwargs]
        self.proc = None
        self.load_time_s = None
        self.peak_rss_kb = 0
        self.rss_samples = []
        self._stop = threading.Event()
        self._sampler = None

    def start(self):
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        log = open(self.log_path, "w")
        t0 = time.monotonic()
        self.proc = subprocess.Popen(self.cmd, stdout=log, stderr=subprocess.STDOUT)
        health = f"http://127.0.0.1:{self.port}/health"
        while True:
            if self.proc.poll() is not None:
                raise RuntimeError(f"llama-server exited during load with code {self.proc.returncode}")
            try:
                with urllib.request.urlopen(health, timeout=2) as r:
                    if r.status == 200:
                        break
            except (urllib.error.URLError, OSError):
                pass
            if time.monotonic() - t0 > READY_TIMEOUT:
                raise RuntimeError("llama-server not ready within timeout")
            time.sleep(1)
        self.load_time_s = round(time.monotonic() - t0, 2)
        self._sampler = threading.Thread(target=self._sample, daemon=True)
        self._sampler.start()

    def _sample(self):
        while not self._stop.is_set():
            try:
                out = subprocess.run(["ps", "-o", "rss=", "-p", str(self.proc.pid)],
                                     capture_output=True, text=True).stdout.strip()
                if out:
                    kb = int(out)
                    self.rss_samples.append({"t": now_iso(), "rss_kb": kb})
                    self.peak_rss_kb = max(self.peak_rss_kb, kb)
            except (ValueError, OSError):
                pass
            self._stop.wait(3)

    def stop(self):
        self._stop.set()
        exit_code = self.proc.poll()
        if exit_code is None:
            self.proc.terminate()
            try:
                exit_code = self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                exit_code = self.proc.wait()
        return {"exit_code": exit_code, "port_free_after_stop": port_is_free(self.port)}


def chat(port, lines):
    body = {
        "messages": prompt.build_messages(lines),
        "temperature": 0,
        "max_tokens": MAX_TOKENS,
        "stream": False,
    }
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/v1/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t = time.monotonic()
    with urllib.request.urlopen(req, timeout=REQUEST_TIMEOUT) as r:
        data = json.loads(r.read())
    return data, round(time.monotonic() - t, 3)


def extract(data):
    choice = data["choices"][0]
    msg = choice.get("message", {})
    usage = data.get("usage", {}) or {}
    timings = data.get("timings", {}) or {}
    details = usage.get("completion_tokens_details") or {}
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning_content") or "",
        "finish_reason": choice.get("finish_reason"),
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "reasoning_tokens": details.get("reasoning_tokens"),
        "prompt_per_s": timings.get("prompt_per_second"),
        "gen_per_s": timings.get("predicted_per_second"),
    }


class Sink:
    def __init__(self, jsonl_path):
        self.lock = threading.Lock()
        self.f = open(jsonl_path, "w", encoding="utf-8")
        self.metrics = []

    def add(self, rec, metric):
        with self.lock:
            self.f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            self.f.flush()
            self.metrics.append(metric)

    def close(self):
        self.f.close()


def process_song(port, name, lines, sink):
    start = now_iso()
    base = {"filename": name, "hashed_id": lyrics.hashed_id(name), "n_in": len(lines), "start": start}
    try:
        data, wall = chat(port, lines)
        ex = extract(data)
        pm = parse.parse_response(ex["content"], len(lines))
        error = None
    except Exception as e:  # recorded, not swallowed
        data, wall, ex, pm = None, None, {}, None
        error = f"{type(e).__name__}: {e}"
        if isinstance(e, urllib.error.HTTPError):
            try:
                error += " | body: " + e.read().decode("utf-8", errors="replace")[:300]
            except OSError:
                pass
    end = now_iso()
    rec = dict(base, input_lines=lines, end=end, raw_response=ex.get("content"),
               reasoning_content=ex.get("reasoning"), error=error)
    metric = {
        "id": base["hashed_id"], "n_in": len(lines), "start": start, "end": end,
        "wall_s": wall, "prompt_tokens": ex.get("prompt_tokens"),
        "completion_tokens": ex.get("completion_tokens"),
        "reasoning_tokens": ex.get("reasoning_tokens"),
        "reasoning_chars": len(ex.get("reasoning") or "") if data is not None else None,
        "prompt_per_s": ex.get("prompt_per_s"), "gen_per_s": ex.get("gen_per_s"),
        "finish_reason": ex.get("finish_reason"), "error": error,
    }
    if pm is not None:
        metric["parse"] = {k: v for k, v in pm.items() if k != "items"}
    else:
        metric["parse"] = None
    sink.add(dict(rec, metrics=metric), metric)
    return metric


def cmd_probe(args):
    port = free_port()
    server = Server(1, port, os.path.join(ART_DIR, "llama-server-probe.log"), args.reasoning,
                    args.chat_template_kwargs)
    server.start()
    try:
        chat(port, WARMUP_LINES)
        songs = lyrics.select_english_songs(LYRICS_DIR)
        name, lines = songs[0]
        data, wall = chat(port, lines)
        ex = extract(data)
        pm = parse.parse_response(ex["content"], len(lines))
        content = ex["content"]
        report = {
            "reasoning_flag": args.reasoning,
            "chat_template_kwargs": args.chat_template_kwargs,
            "reasoning_content_chars": len(ex["reasoning"]),
            "reasoning_tokens": ex["reasoning_tokens"],
            "completion_tokens": ex["completion_tokens"],
            "content_has_think_tag": "<think" in content or "</think" in content,
            "content_has_channel_tag": "<|channel" in content or "<channel" in content,
            "content_has_thought_word_at_start": content.lstrip()[:20].lower().startswith("thought"),
            "finish_reason": ex["finish_reason"],
            "wall_s": wall,
            "count_match": pm["count_match"],
            "n_items": pm["n_items"],
            "n_in": len(lines),
            "has_extra": pm["has_extra"],
            "refusal": pm["refusal"],
        }
        print(json.dumps(report, indent=2))
    finally:
        print(json.dumps(server.stop()))


def cmd_run(args):
    os.makedirs(DATA_DIR, exist_ok=True)
    os.makedirs(ART_DIR, exist_ok=True)
    songs = lyrics.select_english_songs(LYRICS_DIR)
    print(f"songs selected: {len(songs)}", flush=True)
    port = free_port()
    log_path = os.path.join(ART_DIR, f"llama-server-run-{args.label}.log")
    server = Server(args.slots, port, log_path, args.reasoning, args.chat_template_kwargs)
    sink = Sink(os.path.join(DATA_DIR, f"run_{args.label}.jsonl"))
    load_before = load_avg()
    procs_before = top_procs()
    warmup_error = None
    server.start()
    print(f"server ready in {server.load_time_s}s on port {port}", flush=True)
    try:
        chat(port, WARMUP_LINES)  # discarded
    except Exception as e:
        warmup_error = f"{type(e).__name__}: {e}"
        print("warm-up failed:", warmup_error, flush=True)
    run_start = now_iso()
    t0 = time.monotonic()
    try:
        with ThreadPoolExecutor(max_workers=args.threads) as ex:
            list(ex.map(lambda s: process_song(port, s[0], s[1], sink), songs))
    finally:
        total_wall = round(time.monotonic() - t0, 2)
        run_end = now_iso()
        alive = server.proc.poll() is None
        load_after = load_avg()
        procs_after = top_procs()
        stop_info = server.stop()
        sink.close()
    out = {
        "label": args.label, "slots": args.slots, "threads": args.threads,
        "port": port, "songs_selected": len(songs), "songs_run": len(sink.metrics),
        "server_load_time_s": server.load_time_s, "peak_rss_kb": server.peak_rss_kb,
        "rss_samples": server.rss_samples, "server_alive_before_stop": alive,
        "server_stop": stop_info, "warmup_error": warmup_error,
        "run_start": run_start, "run_end": run_end, "total_wall_s": total_wall,
        "load_before": load_before, "load_after": load_after,
        "top_procs_before": procs_before, "top_procs_after": procs_after,
        "server_cmd": server.cmd, "songs": sink.metrics,
    }
    with open(os.path.join(ART_DIR, f"run_{args.label}_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    errors = sum(1 for m in sink.metrics if m["error"])
    print(f"run {args.label}: songs={len(sink.metrics)} errors={errors} total_wall_s={total_wall} "
          f"peak_rss_kb={server.peak_rss_kb} load_s={server.load_time_s}", flush=True)


def build_parser():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pr = sub.add_parser("probe")
    pr.add_argument("--reasoning", default="off")
    pr.add_argument("--chat-template-kwargs", default=None)
    pr.set_defaults(fn=cmd_probe)
    pn = sub.add_parser("run")
    pn.add_argument("--label", required=True, choices=["a", "b"])
    pn.add_argument("--slots", type=int, required=True)
    pn.add_argument("--threads", type=int, required=True)
    pn.add_argument("--reasoning", default="off")
    pn.add_argument("--chat-template-kwargs", default=None)
    pn.set_defaults(fn=cmd_run)
    return p


if __name__ == "__main__":
    a = build_parser().parse_args()
    a.fn(a)
