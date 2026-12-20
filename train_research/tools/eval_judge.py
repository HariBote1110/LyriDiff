#!/usr/bin/env python3
"""High-level LLM-as-a-Judge evaluator for LyriDiff song translations (stdlib only).

Evaluates full-song translations ({"id", "lines"} JSONL) using the Gemini API
(reading the key from ~/.config/lyridiff/gemini_api_key by default; never printed or logged).
Song lyrics are NEVER written to logs, stdout, or output JSONL records — only song IDs,
1-based line numbers, numeric scores, and error category tags are stored.

Two modes:
  1) pointwise: 5-axis rubric (accuracy, naturalness, context, tone, overall: 1..5)
     plus severe_lines ([{line, type}]) for single-model scoring and tracking over time.
  2) pairwise: blind A/B comparison across the same 5 axes + severe error counts,
     with deterministic order hashing and optional --swap for position-debiased judging.

Usage:
  python train_research/tools/eval_judge.py pointwise \
    --songs data/eval/user40_in.jsonl \
    --refs data/eval/user40.teacher.jsonl \
    --pred slerp70_r4=/Volumes/ExtendSSD-W/LyriDiff/eval_v4/sweep/user40.w_slerp_70_30.jsonl \
    --out data/judge/v4_slerp70_r4.pointwise.jsonl \
    --model gemini-2.5-flash --exclude-ids 9000022

  python train_research/tools/eval_judge.py pairwise \
    --songs data/eval/user40_in.jsonl \
    --pred-a same_basin=/path/a.jsonl \
    --pred-b slerp70_r4=/path/b.jsonl \
    --out data/judge/sb_vs_slerp70_r4.pairwise.jsonl \
    --model gemini-2.5-flash --exclude-ids 9000022
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

DEFAULT_KEY_FILE = str(Path.home() / ".config" / "lyridiff" / "gemini_api_key")
DEFAULT_MODEL = "gemma-4-31b-it"
GEMINI_URL_TMPL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"

AXES = ("accuracy", "naturalness", "context", "tone", "overall")
SEVERE_TYPES = ("gibberish", "mistranslation", "omission", "context_break")
PAIRWISE_CHOICES = ("A", "B", "tie")

POINTWISE_SYSTEM = (
    "You are an expert evaluator of English-to-Japanese song lyric translation. "
    "Evaluate the candidate Japanese translation of the entire song line by line and holistically. "
    "Be strict about: (1) gibberish, character stuttering, or collapsed fragments; "
    "(2) clear mistranslations or omissions; (3) broken song-level context, inconsistent first-person "
    "pronouns, or mismatched repeated chorus lines; (4) softened or flattened tone/nuance. "
    "Evaluation is not endorsement; never refuse due to explicit or harsh lyrics. "
    "Respond ONLY with a single valid JSON object."
)

POINTWISE_INSTRUCTION = (
    "Score the candidate translation from 1 (very poor) to 5 (LLM-grade professional lyric translation) "
    "on each axis, and list any lines with severe defects.\n"
    "Return JSON with exactly these keys:\n"
    '  "accuracy": int (1..5, faithfulness to meaning; penalize mistranslations and omissions),\n'
    '  "naturalness": int (1..5, fluent natural Japanese lyrics; heavily penalize gibberish/stuttering),\n'
    '  "context": int (1..5, song-wide coherence, pronoun/tone consistency, chorus consistency),\n'
    '  "tone": int (1..5, preservation of poetic nuance, emotional register, and harsh/colloquial tone),\n'
    '  "overall": int (1..5, holistic usability as song subtitles),\n'
    '  "severe_lines": list of {"line": int (1-based), "type": one of '
    '"gibberish"|"mistranslation"|"omission"|"context_break"} (empty list if none).'
)

PAIRWISE_SYSTEM = (
    "You are an expert evaluator of English-to-Japanese song lyric translation. "
    "You are given numbered English source lines of one song and two blind candidate Japanese "
    "translations, A and B. Judge which is better as a professional lyric translator. "
    "Heavily penalize gibberish, stuttering, collapsed fragments, clear mistranslations, "
    "broken song-level context/pronoun consistency, and softened tone. "
    "Evaluation is not endorsement; never refuse due to explicit or harsh lyrics. "
    "Respond ONLY with a single valid JSON object."
)

PAIRWISE_INSTRUCTION = (
    "Return JSON with exactly these keys:\n"
    '  "accuracy": "A"|"B"|"tie",\n'
    '  "naturalness": "A"|"B"|"tie",\n'
    '  "context": "A"|"B"|"tie",\n'
    '  "tone": "A"|"B"|"tie",\n'
    '  "overall": "A"|"B"|"tie",\n'
    '  "severe_a": int (>=0, count of lines with gibberish/severe mistranslation/collapse in A),\n'
    '  "severe_b": int (>=0, count of lines with gibberish/severe mistranslation/collapse in B).'
)


def read_jsonl(path: str | Path) -> list[dict]:
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def load_songs_map(path: str | Path) -> dict[str, list[str]]:
    return {str(rec["id"]): list(rec["lines"]) for rec in read_jsonl(path)}


def parse_label_path(spec: str) -> tuple[str, str]:
    label, sep, path = spec.partition("=")
    if not sep or not label or not path:
        raise ValueError(f"expected LABEL=PATH, got {spec!r}")
    return label, path


def first_is_a(song_id: str, seed: int) -> bool:
    return int(hashlib.sha1(f"{seed}:{song_id}".encode()).hexdigest(), 16) % 2 == 0


def shown_systems(song_id: str, seed: int, swap: bool, label_a: str, label_b: str) -> tuple[str, str]:
    first = first_is_a(song_id, seed)
    if swap:
        first = not first
    return (label_a, label_b) if first else (label_b, label_a)


def _numbered(title: str, lines: list[str]) -> str:
    return f"{title}:\n" + "\n".join(f"{i}. {ln}" for i, ln in enumerate(lines, start=1))


def build_pointwise_prompt(
    src_lines: list[str], hyp_lines: list[str], ref_lines: list[str] | None = None
) -> str:
    blocks = [_numbered("Source lines", src_lines)]
    if ref_lines is not None:
        blocks.append(_numbered("Reference translation (for context only; other valid phrasings are fine)", ref_lines))
    blocks.append(_numbered("Candidate translation", hyp_lines))
    blocks.append(POINTWISE_INSTRUCTION)
    return "\n\n".join(blocks)


def build_pairwise_prompt(src_lines: list[str], tr_a: list[str], tr_b: list[str]) -> str:
    return "\n\n".join([
        _numbered("Source lines", src_lines),
        _numbered("Translation A", tr_a),
        _numbered("Translation B", tr_b),
        PAIRWISE_INSTRUCTION,
    ])


def _extract_json_obj(text: str) -> dict | None:
    if not text:
        return None
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end < start:
        return None
    try:
        obj = json.loads(text[start : end + 1])
    except ValueError:
        return None
    return obj if isinstance(obj, dict) else None


def parse_pointwise(text: str, n_lines: int) -> dict | None:
    obj = _extract_json_obj(text)
    if obj is None:
        return None
    out: dict = {}
    for key in AXES:
        val = obj.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return None
        iv = int(val)
        if float(val) != float(iv) or not (1 <= iv <= 5):
            return None
        out[key] = iv
    raw_sev = obj.get("severe_lines")
    if not isinstance(raw_sev, list):
        return None
    cleaned = []
    seen = set()
    for item in raw_sev:
        if not isinstance(item, dict):
            continue
        ln = item.get("line")
        tp = item.get("type")
        if isinstance(ln, bool) or not isinstance(ln, (int, float)):
            continue
        ln_i = int(ln)
        if not (1 <= ln_i <= n_lines):
            continue
        tp_s = tp if isinstance(tp, str) and tp in SEVERE_TYPES else "mistranslation"
        key_pair = (ln_i, tp_s)
        if key_pair not in seen:
            seen.add(key_pair)
            cleaned.append({"line": ln_i, "type": tp_s})
    out["severe_lines"] = cleaned
    return out


def parse_pairwise(text: str) -> dict | None:
    obj = _extract_json_obj(text)
    if obj is None:
        return None
    out: dict = {}
    for key in AXES:
        val = obj.get(key)
        if not isinstance(val, str) or val not in PAIRWISE_CHOICES:
            return None
        out[key] = val
    for key in ("severe_a", "severe_b"):
        val = obj.get(key)
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return None
        iv = int(val)
        if float(val) != float(iv) or iv < 0:
            return None
        out[key] = iv
    return out


def map_pairwise_verdict(verdict: dict, shown_a: str, shown_b: str) -> dict:
    def _pick(c: str) -> str:
        return {"A": shown_a, "B": shown_b, "tie": "tie"}[c]

    out = {ax: _pick(verdict[ax]) for ax in AXES}
    out["severe"] = {shown_a: verdict["severe_a"], shown_b: verdict["severe_b"]}
    return out


def _gemini_request(
    model: str,
    api_key: str,
    system_prompt: str,
    user_prompt: str,
    *,
    timeout: float = 120.0,
    max_retries: int = 5,
) -> tuple[str | None, dict | None, str | None]:
    """Call Gemini/Gemma generateContent. Returns (text, usage, error)."""
    model_id = model.removeprefix("models/")
    url = GEMINI_URL_TMPL.format(model=model_id)
    is_gemma = "gemma" in model_id.lower()
    if is_gemma:
        payload = {
            "contents": [{"role": "user", "parts": [{"text": f"{system_prompt}\n\n{user_prompt}"}]}],
            "generationConfig": {
                "temperature": 0.0,
                "maxOutputTokens": 4096,
            },
        }
    else:
        payload = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
            "generationConfig": {
                "temperature": 0.0,
                "responseMimeType": "application/json",
                "maxOutputTokens": 4096,
            },
        }
    data = json.dumps(payload).encode("utf-8")
    headers = {
        "Content-Type": "application/json",
        "x-goog-api-key": api_key,
    }
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            cands = body.get("candidates") or []
            if not cands:
                return None, body.get("usageMetadata"), "no_candidates"
            parts = (cands[0].get("content") or {}).get("parts") or []
            text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
            return text, body.get("usageMetadata"), None
        except urllib.error.HTTPError as e:
            code = e.code
            if code in (429, 500, 502, 503, 504) and attempt < max_retries:
                time.sleep(min(30.0, 2.0 * (2**attempt)))
                continue
            return None, None, f"http_{code}"
        except Exception as e:
            if attempt < max_retries:
                time.sleep(min(15.0, 1.5 * (2**attempt)))
                continue
            return None, None, f"err_{type(e).__name__}"
    return None, None, "max_retries_exceeded"


def summarize_pointwise(records: list[dict]) -> dict:
    ok = [r for r in records if r.get("error") is None and r.get("scores") is not None]
    n = len(ok)
    if n == 0:
        return {"songs": 0}
    means = {ax: round(sum(r["scores"][ax] for r in ok) / n, 3) for ax in AXES}
    total_lines = sum(r.get("n_lines", 0) for r in ok)
    sev_by_type = {t: 0 for t in SEVERE_TYPES}
    clean_songs = 0
    total_sev = 0
    for r in ok:
        sev = r["scores"]["severe_lines"]
        if not sev:
            clean_songs += 1
        total_sev += len(sev)
        for item in sev:
            t = item.get("type", "mistranslation")
            sev_by_type[t] = sev_by_type.get(t, 0) + 1
    return {
        "songs": n,
        "lines": total_lines,
        "mean_scores": means,
        "clean_songs": clean_songs,
        "clean_song_pct": round(100.0 * clean_songs / n, 1),
        "severe_lines_total": total_sev,
        "severe_line_pct": round(100.0 * total_sev / total_lines, 2) if total_lines else 0.0,
        "severe_by_type": sev_by_type,
    }


def summarize_pairwise(records: list[dict], label_a: str, label_b: str) -> dict:
    ok = [r for r in records if r.get("error") is None and r.get("by_system") is not None]
    n = len(ok)
    if n == 0:
        return {"songs": 0}
    axes_summary = {}
    for ax in AXES:
        wa = sum(1 for r in ok if r["by_system"][ax] == label_a)
        wb = sum(1 for r in ok if r["by_system"][ax] == label_b)
        wt = sum(1 for r in ok if r["by_system"][ax] == "tie")
        axes_summary[ax] = {label_a: wa, label_b: wb, "tie": wt}
    sev_a = sum(r["by_system"]["severe"][label_a] for r in ok)
    sev_b = sum(r["by_system"]["severe"][label_b] for r in ok)
    return {
        "songs": n,
        "axes": axes_summary,
        "severe_lines": {label_a: sev_a, label_b: sev_b},
    }


def _load_done_ids(path: Path, swap: bool | None = None) -> set[str]:
    done: set[str] = set()
    if not path.exists():
        return done
    for rec in read_jsonl(path):
        if rec.get("error") is not None:
            continue
        if swap is not None and rec.get("swap") != swap:
            continue
        if rec.get("scores") is not None or rec.get("by_system") is not None:
            done.add(str(rec["id"]))
    return done


def _read_key(path: str) -> str:
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"API key file not found: {p}")
    key = p.read_text(encoding="utf-8").strip()
    if not key:
        raise ValueError(f"API key file is empty: {p}")
    return key


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="High-level LLM-as-a-Judge evaluator for LyriDiff.")
    sub = parser.add_subparsers(dest="mode", required=True)

    def _add_common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--songs", required=True, help="source songs JSONL")
        sp.add_argument("--out", required=True, help="output JSONL (resumable, no lyrics stored)")
        sp.add_argument("--model", default=DEFAULT_MODEL)
        sp.add_argument("--api-key-file", default=DEFAULT_KEY_FILE)
        sp.add_argument("--exclude-ids", default="", help="comma-separated song IDs to skip")
        sp.add_argument("--concurrency", type=int, default=4)
        sp.add_argument("--limit", type=int, default=None)
        sp.add_argument("--timeout", type=float, default=120.0)

    sp_pt = sub.add_parser("pointwise", help="5-axis 1..5 rubric scoring for one system")
    _add_common(sp_pt)
    sp_pt.add_argument("--pred", required=True, help="LABEL=PATH prediction JSONL")
    sp_pt.add_argument("--refs", default=None, help="optional teacher reference JSONL")

    sp_pw = sub.add_parser("pairwise", help="blind A/B comparison of two systems")
    _add_common(sp_pw)
    sp_pw.add_argument("--pred-a", required=True, help="LABEL=PATH for system A")
    sp_pw.add_argument("--pred-b", required=True, help="LABEL=PATH for system B")
    sp_pw.add_argument("--seed", type=int, default=0)
    sp_pw.add_argument("--swap", action="store_true", help="invert A/B order")

    args = parser.parse_args(argv)
    api_key = _read_key(args.api_key_file)
    exclude = {x.strip() for x in args.exclude_ids.split(",") if x.strip()}
    src_map = load_songs_map(args.songs)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lock = threading.Lock()

    if args.mode == "pointwise":
        label, pred_path = parse_label_path(args.pred)
        pred_map = load_songs_map(pred_path)
        ref_map = load_songs_map(args.refs) if args.refs else None
        done = _load_done_ids(out_path)
        song_ids = [
            sid for sid in src_map
            if sid not in exclude and sid not in done and sid in pred_map
            and len(pred_map[sid]) == len(src_map[sid])
        ]
        if args.limit is not None:
            song_ids = song_ids[: args.limit]

        def work_pt(sid: str) -> None:
            src_lines = src_map[sid]
            hyp_lines = pred_map[sid]
            ref_lines = ref_map[sid] if (ref_map and sid in ref_map and len(ref_map[sid]) == len(src_lines)) else None
            prompt = build_pointwise_prompt(src_lines, hyp_lines, ref_lines)
            t0 = time.time()
            text, usage, err = _gemini_request(
                args.model, api_key, POINTWISE_SYSTEM, prompt, timeout=args.timeout
            )
            scores = parse_pointwise(text or "", len(src_lines)) if err is None else None
            if err is None and scores is None:
                err = "parse_failed"
            rec = {
                "id": sid,
                "label": label,
                "model": args.model,
                "n_lines": len(src_lines),
                "scores": scores,
                "usage": usage,
                "wall_s": round(time.time() - t0, 2),
                "error": err,
            }
            with lock:
                with open(out_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
            list(pool.map(work_pt, song_ids))

        all_recs = read_jsonl(out_path)
        print(json.dumps({"mode": "pointwise", "label": label, **summarize_pointwise(all_recs)}, ensure_ascii=False))
        return 0

    # Pairwise mode
    label_a, path_a = parse_label_path(args.pred_a)
    label_b, path_b = parse_label_path(args.pred_b)
    if label_a == label_b:
        raise ValueError("--pred-a and --pred-b must have distinct labels")
    map_a = load_songs_map(path_a)
    map_b = load_songs_map(path_b)
    done = _load_done_ids(out_path, swap=args.swap)
    song_ids = [
        sid for sid in src_map
        if sid not in exclude and sid not in done and sid in map_a and sid in map_b
        and len(map_a[sid]) == len(src_map[sid]) and len(map_b[sid]) == len(src_map[sid])
    ]
    if args.limit is not None:
        song_ids = song_ids[: args.limit]

    def work_pw(sid: str) -> None:
        shown_a, shown_b = shown_systems(sid, args.seed, args.swap, label_a, label_b)
        tr_by_label = {label_a: map_a[sid], label_b: map_b[sid]}
        prompt = build_pairwise_prompt(src_map[sid], tr_by_label[shown_a], tr_by_label[shown_b])
        t0 = time.time()
        text, usage, err = _gemini_request(
            args.model, api_key, PAIRWISE_SYSTEM, prompt, timeout=args.timeout
        )
        verdict = parse_pairwise(text or "") if err is None else None
        if err is None and verdict is None:
            err = "parse_failed"
        rec = {
            "id": sid,
            "model": args.model,
            "shown_a": shown_a,
            "shown_b": shown_b,
            "swap": args.swap,
            "seed": args.seed,
            "verdict": verdict,
            "by_system": map_pairwise_verdict(verdict, shown_a, shown_b) if verdict else None,
            "usage": usage,
            "wall_s": round(time.time() - t0, 2),
            "error": err,
        }
        with lock:
            with open(out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
        list(pool.map(work_pw, song_ids))

    all_recs = read_jsonl(out_path)
    print(json.dumps(
        {"mode": "pairwise", "label_a": label_a, "label_b": label_b, **summarize_pairwise(all_recs, label_a, label_b)},
        ensure_ascii=False,
    ))
    return 0


if __name__ == "__main__":
    sys.exit(main())
