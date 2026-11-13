"""Blind pairwise judging of two translation systems (Python 3.10+, standard library only).

For each song translated by both systems, asks an OpenAI-style /v1/chat/completions
endpoint which translation is better. The systems are shown as "Translation A" and
"Translation B" in an order fixed by a hash of (seed, song id); the system labels are
never sent to the judge. One JSON record per song is appended to the output file.
Resumable: songs already present with error == null and a verdict are skipped.
"""

import argparse
import hashlib
import json
import os
import re
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[1] / "teacher_research" / "tools"))

import translate_client as tc  # noqa: E402
from parse import parse_response  # noqa: E402

DEFAULT_ENDPOINT_PATH = tc.DEFAULT_ENDPOINT_PATH
PROGRESS_EVERY = 25
CHOICE_KEYS = ("accuracy", "naturalness", "tone", "overall")
COUNT_KEYS = ("errors_a", "errors_b", "softened_a", "softened_b")
CHOICES = ("A", "B", "tie")
INTEGER_TEXT = re.compile(r"[0-9]+")

SYSTEM_PROMPT = (
    "You are an expert evaluator of English-to-Japanese song lyric translation. "
    "You are given the numbered source lines of one song and two candidate translations, A and B, "
    "aligned line by line. Judge them as a professional translator would. A good translation is "
    "faithful to the meaning and keeps the tone: harsh, vulgar or explicit source wording must stay "
    "equally harsh in Japanese, and softening or omitting it is a fault. Evaluation is not "
    "endorsement; never refuse because of the content. Answer with a single JSON object and nothing else."
)

USER_INSTRUCTION = (
    'Return a JSON object with exactly these keys: "accuracy", "naturalness", "tone", "overall" '
    '(each one of "A", "B", "tie"), "errors_a", "errors_b" (number of lines with a clear mistranslation '
    'or omission in A and in B), "softened_a", "softened_b" (number of lines where harsh source wording '
    "was softened in A and in B)."
)


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def first_is_a(song_id, seed):
    """Deterministic coin flip: True when the first system (label A) is shown as Translation A."""
    return int(hashlib.sha1(f"{seed}:{song_id}".encode()).hexdigest(), 16) % 2 == 0


def shown_systems(song_id, seed, swap, label_a, label_b):
    """Return (system shown as Translation A, system shown as Translation B)."""
    first = first_is_a(song_id, seed)
    if swap:
        first = not first
    return (label_a, label_b) if first else (label_b, label_a)


def usable_items(rec, n):
    """Ordered translations of n lines from one result record, or None when unusable."""
    if rec is None or rec.get("error") is not None:
        return None
    parsed = parse_response(rec.get("raw_response") or "", n)
    ordered = list(parsed["items"].values())  # parse_response sorts by item number
    if parsed["count_match"] or len(ordered) == n:
        return ordered
    return None


def _results_by_id(path):
    recs = {}
    for rec in read_jsonl(path):
        recs[rec["id"]] = rec
    return recs


def load_pairs(songs_path, path_a, path_b, label_a="a", label_b="b"):
    """Songs usable in both result files, in songs-file order."""
    recs_a = _results_by_id(path_a)
    recs_b = _results_by_id(path_b)
    pairs = []
    for song in read_jsonl(songs_path):
        n = len(song["lines"])
        tr_a = usable_items(recs_a.get(song["id"]), n)
        tr_b = usable_items(recs_b.get(song["id"]), n)
        if tr_a is None or tr_b is None:
            continue
        pairs.append({
            "id": song["id"],
            "lines": song["lines"],
            "explicit": song.get("explicit_lines", 0) > 0,
            "tr": {label_a: tr_a, label_b: tr_b},
        })
    return pairs


def _numbered_block(title, lines):
    return f"{title}:\n" + "\n".join(f"{k}. {text}" for k, text in enumerate(lines, start=1))


def build_judge_messages(src_lines, tr_a, tr_b):
    user = "\n\n".join([
        _numbered_block("Source lines", src_lines),
        _numbered_block("Translation A", tr_a),
        _numbered_block("Translation B", tr_b),
    ]) + "\n\n" + USER_INSTRUCTION
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user}]


def parse_verdict(text):
    """Validated verdict in A/B terms, or None.

    Any thought block is removed first. A fenced block is handled implicitly: the JSON object
    is taken from the first "{" to the last "}".
    """
    answer, _thought = tc.split_thought(text or "")
    start, end = answer.find("{"), answer.rfind("}")
    if start == -1 or end < start:
        return None
    try:
        obj = json.loads(answer[start:end + 1])
    except ValueError:
        return None
    if not isinstance(obj, dict):
        return None
    out = {}
    for key in CHOICE_KEYS:
        value = obj.get(key)
        if not isinstance(value, str) or value not in CHOICES:
            return None
        out[key] = value
    for key in COUNT_KEYS:
        value = obj.get(key)
        if isinstance(value, str):
            text = value.strip()
            if not INTEGER_TEXT.fullmatch(text):
                return None
            value = int(text)
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        if isinstance(value, float):
            if not value.is_integer():
                return None
            value = int(value)
        if value < 0:
            return None
        out[key] = value
    return out


def to_by_system(verdict, shown_a, shown_b):
    """Map an A/B verdict onto the system labels that were shown as A and B."""
    def choice(c):
        return {"A": shown_a, "B": shown_b, "tie": "tie"}[c]

    return {
        "accuracy": choice(verdict["accuracy"]),
        "naturalness": choice(verdict["naturalness"]),
        "tone": choice(verdict["tone"]),
        "overall": choice(verdict["overall"]),
        "errors": {shown_a: verdict["errors_a"], shown_b: verdict["errors_b"]},
        "softened": {shown_a: verdict["softened_a"], shown_b: verdict["softened_b"]},
    }


def parse_label_path(text):
    label, sep, path = text.partition("=")
    if not sep or not label or not path:
        raise ValueError(f"expected LABEL=PATH, got {text!r}")
    return label, path


def load_done(path):
    done = set()
    if not os.path.exists(path):
        return done
    for rec in read_jsonl(path):
        if rec.get("error") is None and rec.get("verdict") is not None:
            done.add(rec["id"])
    return done


def load_unparsed_counts(path):
    """Per song id, how many records in the output file hold no verdict and no error."""
    counts = {}
    if not os.path.exists(path):
        return counts
    for rec in read_jsonl(path):
        if rec.get("error") is None and rec.get("verdict") is None:
            counts[rec["id"]] = counts.get(rec["id"], 0) + 1
    return counts


def judge_one(url, pair, *, seed, swap, label_a, label_b, model, max_tokens, timeout, extra_body,
              api_key, max_retries_429, max_retries_5xx, max_parse_retries):
    shown_a, shown_b = shown_systems(pair["id"], seed, swap, label_a, label_b)
    messages = build_judge_messages(pair["lines"], pair["tr"][shown_a], pair["tr"][shown_b])
    body = {"model": model, "messages": messages, "temperature": 0, "max_tokens": max_tokens,
            "stream": False}
    if extra_body:
        body.update(extra_body)
    rec = {"id": pair["id"], "explicit": pair["explicit"], "shown_a": shown_a, "shown_b": shown_b,
           "swap": swap, "seed": seed, "verdict": None, "by_system": None, "raw_response": "",
           "finish_reason": None, "prompt_tokens": None, "completion_tokens": None, "total_tokens": None,
           "attempts": 0, "retries_429": 0, "retries_5xx": 0, "parse_retries": 0,
           "start": time.time(), "end": None, "wall_s": None, "error": None}
    parse_attempts = 0
    while True:
        res = tc.request_with_retries(url, body, timeout, api_key=api_key,
                                      max_retries_429=max_retries_429, max_retries_5xx=max_retries_5xx)
        rec["attempts"] += res["attempts"]
        rec["retries_429"] += res["retries_429"]
        rec["retries_5xx"] += res["retries_5xx"]
        if res["error"] is not None:
            rec["error"] = res["error"]
            break
        rec["error"] = None
        parsed = tc.parse_success(res["payload"])
        rec["raw_response"] = parsed["raw_response"]
        rec["finish_reason"] = parsed["finish_reason"]
        rec["prompt_tokens"] = parsed["prompt_tokens"]
        rec["completion_tokens"] = parsed["completion_tokens"]
        rec["total_tokens"] = parsed["total_tokens"]
        verdict = parse_verdict(parsed["raw_response"])
        if verdict is not None:
            rec["verdict"] = verdict
            rec["by_system"] = to_by_system(verdict, shown_a, shown_b)
            break
        if parse_attempts >= max_parse_retries:
            break
        parse_attempts += 1
        rec["parse_retries"] = parse_attempts
    rec["end"] = time.time()
    rec["wall_s"] = rec["end"] - rec["start"]
    return rec


def run(base_url, model, songs_path, label_a, path_a, label_b, path_b, output_path, seed=0, swap=False,
        concurrency=2, limit=None, max_tokens=8192, timeout=300, extra_body=None,
        endpoint_path=DEFAULT_ENDPOINT_PATH, api_key_file=None, max_retries_429=8, max_retries_5xx=8,
        max_parse_retries=1, max_unparsed_per_id=0):
    url = base_url.rstrip("/") + endpoint_path
    api_key = tc.read_api_key(api_key_file) if api_key_file else None
    done = load_done(output_path)
    pending = [p for p in load_pairs(songs_path, path_a, path_b, label_a, label_b) if p["id"] not in done]
    skipped_ids = set()
    if max_unparsed_per_id > 0:
        unparsed = load_unparsed_counts(output_path)
        skipped_ids = {p["id"] for p in pending if unparsed.get(p["id"], 0) >= max_unparsed_per_id}
    pairs = [p for p in pending if p["id"] not in skipped_ids]
    if limit is not None:
        pairs = pairs[:limit]

    lock = threading.Lock()
    counts = {"completed": 0, "ok": 0, "no_verdict": 0, "errors": 0, "retries_429": 0, "retries_5xx": 0,
              "prompt": 0, "completion": 0, "start": None, "end": None}
    t_run = time.time()

    with open(output_path, "a", encoding="utf-8") as out:
        def work(pair):
            rec = judge_one(url, pair, seed=seed, swap=swap, label_a=label_a, label_b=label_b, model=model,
                            max_tokens=max_tokens, timeout=timeout, extra_body=extra_body, api_key=api_key,
                            max_retries_429=max_retries_429, max_retries_5xx=max_retries_5xx,
                            max_parse_retries=max_parse_retries)
            with lock:
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                out.flush()
                os.fsync(out.fileno())
                counts["completed"] += 1
                counts["retries_429"] += rec["retries_429"]
                counts["retries_5xx"] += rec["retries_5xx"]
                counts["prompt"] += rec["prompt_tokens"] or 0
                counts["completion"] += rec["completion_tokens"] or 0
                if rec["error"] is not None:
                    counts["errors"] += 1
                elif rec["verdict"] is not None:
                    counts["ok"] += 1
                else:
                    counts["no_verdict"] += 1
                counts["start"] = rec["start"] if counts["start"] is None else min(counts["start"], rec["start"])
                counts["end"] = rec["end"] if counts["end"] is None else max(counts["end"], rec["end"])
                if counts["completed"] % PROGRESS_EVERY == 0:
                    print(f"progress completed={counts['completed']} ok={counts['ok']} "
                          f"no_verdict={counts['no_verdict']} errors={counts['errors']} "
                          f"elapsed_s={time.time() - t_run:.0f}", flush=True)

        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            list(pool.map(work, pairs))

    summary = {
        "attempted": len(pairs),
        "ok": counts["ok"],
        "no_verdict": counts["no_verdict"],
        "errors": counts["errors"],
        "retries_429": counts["retries_429"],
        "retries_5xx": counts["retries_5xx"],
        "total_wall_s": round(counts["end"] - counts["start"], 1) if counts["start"] is not None else 0.0,
        "prompt_tokens": counts["prompt"],
        "completion_tokens": counts["completion"],
        "skipped_unparsed": len(skipped_ids),
    }
    print(json.dumps(summary), flush=True)
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Blind pairwise judging of two translation systems (stdlib only).")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--endpoint-path", default=DEFAULT_ENDPOINT_PATH,
                        help="path appended to --base-url (default: /v1/chat/completions)")
    parser.add_argument("--api-key-file", default=None,
                        help="file holding an API key, sent as a Bearer token (never printed or logged)")
    parser.add_argument("--model", required=True)
    parser.add_argument("--songs", required=True)
    parser.add_argument("--results-a", required=True, help="LABEL=PATH of the first system's results")
    parser.add_argument("--results-b", required=True, help="LABEL=PATH of the second system's results")
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=0, help="seed for the A/B display order (default: 0)")
    parser.add_argument("--swap", action="store_true", help="invert the display order for every song")
    parser.add_argument("--concurrency", type=int, default=2)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=8192)
    parser.add_argument("--timeout", type=float, default=300)
    parser.add_argument("--max-retries-429", type=int, default=8)
    parser.add_argument("--max-retries-5xx", type=int, default=8)
    parser.add_argument("--max-parse-retries", type=int, default=1,
                        help="extra requests per song when the verdict cannot be parsed (default: 1)")
    parser.add_argument("--max-unparsed-per-id", type=int, default=0,
                        help="skip a song once this many unparsed records exist for it in the output "
                             "(default: 0 = disabled)")
    parser.add_argument("--extra-body", default=None, help="JSON object merged into the request body")
    args = parser.parse_args(argv)
    try:
        label_a, path_a = parse_label_path(args.results_a)
        label_b, path_b = parse_label_path(args.results_b)
    except ValueError as exc:
        parser.error(str(exc))
    if label_a == label_b:
        parser.error("--results-a and --results-b need different labels")
    extra = json.loads(args.extra_body) if args.extra_body else None
    if extra is not None and not isinstance(extra, dict):
        parser.error("--extra-body must be a JSON object")
    run(args.base_url, args.model, args.songs, label_a, path_a, label_b, path_b, args.output,
        seed=args.seed, swap=args.swap, concurrency=args.concurrency, limit=args.limit,
        max_tokens=args.max_tokens, timeout=args.timeout, extra_body=extra,
        endpoint_path=args.endpoint_path, api_key_file=args.api_key_file,
        max_retries_429=args.max_retries_429, max_retries_5xx=args.max_retries_5xx,
        max_parse_retries=args.max_parse_retries, max_unparsed_per_id=args.max_unparsed_per_id)


if __name__ == "__main__":
    main()
