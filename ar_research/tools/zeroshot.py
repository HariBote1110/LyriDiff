"""Zero-shot English-to-Japanese lyric translation through LM Studio (OpenAI-compatible API).

Library and CLI. Reuses the teacher prompt and response parser unchanged.
Output and logs never contain lyric text, song titles or artist names.
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request

_TEACHER_TOOLS = os.path.normpath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "teacher_research", "tools")
)
sys.path.insert(0, _TEACHER_TOOLS)

from parse import parse_response  # noqa: E402
from prompt import build_messages  # noqa: E402

THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL)
DEFAULT_BASE_URL = "http://localhost:1234/v1"
DEFAULT_MAX_TOKENS = 8192
REQUEST_TIMEOUT_S = 600
RETRIES = 2
RETRY_DELAY_S = 5


def strip_think(text):
    """Remove <think> blocks. Returns (text, had_think).

    An unterminated <think> makes the whole response empty.
    """
    had = bool(THINK_RE.search(text))
    remaining = THINK_RE.sub("", text)
    if "<think>" in remaining:
        return "", True
    return remaining, had


def _meta(parsed, had_think, completion_tokens, finish_reason):
    return {
        "n_in": parsed["n_in"],
        "n_items": parsed["n_items"],
        "count_match": parsed["count_match"],
        "has_extra": parsed["has_extra"],
        "refusal": parsed["refusal"],
        "non_item_lines": parsed["non_item_lines"],
        "had_think": had_think,
        "completion_tokens": completion_tokens,
        "finish_reason": finish_reason,
    }


NO_THINK_SUFFIX = " /no_think"


def apply_no_think_suffix(messages):
    """Return a new message list with NO_THINK_SUFFIX appended to the last user message only."""
    out = [dict(m) for m in messages]
    for i in range(len(out) - 1, -1, -1):
        if out[i].get("role") == "user":
            out[i]["content"] = out[i]["content"] + NO_THINK_SUFFIX
            break
    return out


def translate_song(lines, chat_fn, no_think_suffix=False):
    """Translate one song. chat_fn(messages) -> {"content", "completion_tokens", "finish_reason"[, "had_reasoning"]}.

    Always returns exactly len(lines) output strings.
    """
    n = len(lines)
    messages = build_messages(lines)
    if no_think_suffix:
        messages = apply_no_think_suffix(messages)
    try:
        result = chat_fn(messages)
    except Exception as e:  # noqa: BLE001 - recorded in meta, body text never kept
        status = getattr(e, "code", "")
        meta = _meta(parse_response("", n), False, None, None)
        meta["error"] = f"{type(e).__name__} {status}".strip()
        meta["no_think_suffix"] = no_think_suffix
        return {"lines": [""] * n, "meta": meta}

    text, had_tag = strip_think(result.get("content") or "")
    had_think = had_tag or bool(result.get("had_reasoning"))
    parsed = parse_response(text, n)
    out_lines = [parsed["items"].get(str(k), "") for k in range(1, n + 1)]
    meta = _meta(parsed, had_think, result.get("completion_tokens"), result.get("finish_reason"))
    meta["no_think_suffix"] = no_think_suffix
    return {"lines": out_lines, "meta": meta}


def build_request_body(model, messages, max_tokens):
    return {
        "model": model,
        "messages": messages,
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": False,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def extract_chat_result(resp):
    choice = resp["choices"][0]
    message = choice.get("message") or {}
    usage = resp.get("usage") or {}
    return {
        "content": message.get("content") or "",
        "completion_tokens": usage.get("completion_tokens"),
        "finish_reason": choice.get("finish_reason"),
        "had_reasoning": bool(message.get("reasoning_content")),
    }


def post_json(url, body, timeout=REQUEST_TIMEOUT_S):
    data = json.dumps(body, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def make_chat_fn(model, base_url, max_tokens, post=post_json, sleep=time.sleep,
                 retries=RETRIES, delay=RETRY_DELAY_S):
    url = base_url.rstrip("/") + "/chat/completions"

    def chat(messages):
        body = build_request_body(model, messages, max_tokens)
        attempt = 0
        while True:
            try:
                return extract_chat_result(post(url, body))
            except (urllib.error.URLError, OSError):
                if attempt >= retries:
                    raise
                attempt += 1
                sleep(delay)

    return chat


def _load_done_ids(out_path):
    done = set()
    if not os.path.exists(out_path):
        return done
    with open(out_path, encoding="utf-8") as f:
        for line in f:
            try:
                done.add(json.loads(line)["id"])
            except (ValueError, KeyError):
                continue
    return done


def _stderr_progress(i, total, song_id, meta, seconds):
    sys.stderr.write(
        f"song {i}/{total} id={song_id} items={meta['n_items']}/{meta['n_in']} "
        f"match={meta['count_match']} s={seconds}\n"
    )
    sys.stderr.flush()


def run_songs(songs, chat_fn, out_path, meta_path, progress=_stderr_progress, no_think_suffix=False):
    """Translate songs, appending predictions and meta. Skips ids already in out_path."""
    done = _load_done_ids(out_path)
    total = len(songs)
    with open(out_path, "a", encoding="utf-8") as fo, open(meta_path, "a", encoding="utf-8") as fm:
        for i, song in enumerate(songs, start=1):
            if song["id"] in done:
                continue
            t0 = time.monotonic()
            res = translate_song(song["lines"], chat_fn, no_think_suffix=no_think_suffix)
            seconds = round(time.monotonic() - t0, 3)
            fo.write(json.dumps({"id": song["id"], "lines": res["lines"]}, ensure_ascii=False) + "\n")
            fo.flush()
            fm.write(json.dumps({"id": song["id"], **res["meta"], "seconds": seconds}, ensure_ascii=False) + "\n")
            fm.flush()
            done.add(song["id"])
            if progress:
                progress(i, total, song["id"], res["meta"], seconds)
    return summarise(songs, meta_path)


def summarise(songs, meta_path):
    wanted = {s["id"] for s in songs}
    metas = []
    if os.path.exists(meta_path):
        with open(meta_path, encoding="utf-8") as f:
            for line in f:
                try:
                    m = json.loads(line)
                except ValueError:
                    continue
                if m.get("id") in wanted:
                    metas.append(m)
    total_seconds = sum(m.get("seconds", 0.0) for m in metas)
    return {
        "songs": len(songs),
        "count_match_songs": sum(1 for m in metas if m.get("count_match")),
        "songs_with_think": sum(1 for m in metas if m.get("had_think")),
        "errors": sum(1 for m in metas if "error" in m),
        "total_seconds": round(total_seconds, 1),
        "mean_seconds": round(total_seconds / len(metas), 2) if metas else 0.0,
    }


def read_songs(path, limit=None):
    songs = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            songs.append(json.loads(line))
            if limit is not None and len(songs) >= limit:
                break
    return songs


def meta_path_for(out_path):
    base = out_path[:-6] if out_path.endswith(".jsonl") else out_path
    return base + ".meta.jsonl"


def main(argv=None):
    p = argparse.ArgumentParser(description="Zero-shot lyric translation via LM Studio.")
    p.add_argument("--songs", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--base-url", default=DEFAULT_BASE_URL)
    p.add_argument("--max-tokens", type=int, default=DEFAULT_MAX_TOKENS)
    p.add_argument("--no-think-suffix", action="store_true",
                   help="append ' /no_think' to the last user message (Qwen3 soft switch)")
    args = p.parse_args(argv)

    songs = read_songs(args.songs, args.limit)
    chat_fn = make_chat_fn(args.model, args.base_url, args.max_tokens)
    summary = run_songs(songs, chat_fn, args.out, meta_path_for(args.out),
                        no_think_suffix=args.no_think_suffix)
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
