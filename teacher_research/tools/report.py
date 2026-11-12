#!/usr/bin/env python3
"""Build committed numbers-only outputs from the run metrics artefacts.

Reads  teacher_research/artefacts/teacher_bench/run_{a,b}_metrics.json (no lyric text).
Writes teacher_research/notes/raw/throughput_mac.json and throughput_mac.md.
"""

import json
import os
import platform
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
ART = os.path.join(REPO, "teacher_research", "artefacts", "teacher_bench")
RAW = os.path.join(REPO, "teacher_research", "notes", "raw")
MODEL = "/Volumes/ExtendSSD-W/LyriDiff/models/gemma-4-26B_q4_0-it.gguf"
MODEL_BYTES = 14439363584
PER_SONG_KEYS = [
    "id", "n_in", "start", "end", "wall_s", "prompt_tokens", "completion_tokens",
    "reasoning_tokens", "reasoning_chars", "prompt_per_s", "gen_per_s", "finish_reason", "error",
]
PARSE_KEYS = ["n_items", "has_extra", "count_match", "refusal", "non_item_lines", "duplicate_numbers"]


def percentile(values, q):
    vals = sorted(values)
    if not vals:
        return None
    k = (len(vals) - 1) * q
    lo = int(k)
    hi = min(lo + 1, len(vals) - 1)
    return round(vals[lo] + (vals[hi] - vals[lo]) * (k - lo), 3)


def median(values):
    return percentile(values, 0.5)


def cmd_out(cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError) as e:
        return f"error: {e}"


def summarise(run):
    songs = run["songs"]
    ok = [s for s in songs if not s["error"]]
    walls = [s["wall_s"] for s in ok if s["wall_s"] is not None]
    gens = [s["gen_per_s"] for s in ok if s["gen_per_s"] is not None]
    parsed = [s for s in ok if s.get("parse")]
    n = len(songs)
    count_match = sum(1 for s in parsed if s["parse"]["count_match"])
    refusals = sum(1 for s in parsed if s["parse"]["refusal"])
    finish = {}
    for s in songs:
        key = str(s["finish_reason"])
        finish[key] = finish.get(key, 0) + 1
    total = run["total_wall_s"]
    return {
        "songs_selected": run["songs_selected"],
        "songs_run": n,
        "errors": n - len(ok),
        "wall_s": {
            "median": median(walls), "p10": percentile(walls, 0.1),
            "p90": percentile(walls, 0.9), "max": round(max(walls), 3) if walls else None,
        },
        "gen_tokens_per_s_median": median(gens),
        "prompt_tokens_per_s_median": median([s["prompt_per_s"] for s in ok if s["prompt_per_s"] is not None]),
        "total_wall_s": total,
        "songs_per_hour": round(3600 * n / total, 2) if total else None,
        "count_match": count_match,
        "count_match_rate": round(count_match / len(parsed), 4) if parsed else None,
        "refusals": refusals,
        "has_extra": sum(1 for s in parsed if s["parse"]["has_extra"]),
        "finish_reason_counts": finish,
        "server_load_time_s": run["server_load_time_s"],
        "peak_rss_kb": run["peak_rss_kb"],
        "peak_rss_gib": round(run["peak_rss_kb"] / 1048576, 2),
    }


def failure_list(run):
    out = []
    for s in run["songs"]:
        if s["error"]:
            out.append({"id": s["id"], "type": "error", "detail": s["error"][:120]})
        elif s.get("parse") and not s["parse"]["count_match"]:
            kind = "refusal" if s["parse"]["refusal"] else (
                "extra_output" if s["parse"]["has_extra"] else "count_mismatch")
            out.append({"id": s["id"], "type": kind,
                        "detail": {k: s["parse"][k] for k in PARSE_KEYS}})
    return out


def run_block(run):
    return {
        "label": run["label"], "slots": run["slots"], "threads": run["threads"],
        "port": run["port"], "warmup_error": run["warmup_error"],
        "run_start": run["run_start"], "run_end": run["run_end"],
        "server_alive_before_stop": run["server_alive_before_stop"],
        "server_stop": run["server_stop"],
        "server_cmd": " ".join(run["server_cmd"]),
        "load_before": run["load_before"], "load_after": run["load_after"],
        "top_procs_before": run["top_procs_before"], "top_procs_after": run["top_procs_after"],
        "summary": summarise(run),
        "failures": failure_list(run),
        "songs": [
            dict({k: s.get(k) for k in PER_SONG_KEYS},
                 parse={k: s["parse"][k] for k in PARSE_KEYS} if s.get("parse") else None)
            for s in run["songs"]
        ],
    }


def fmt(v):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.2f}".rstrip("0").rstrip(".") if abs(v) < 1e6 else f"{v:.0f}"
    return str(v)


def md_summary(label, s):
    rows = [
        ("songs run / selected", f"{s['songs_run']} / {s['songs_selected']}"),
        ("errors", fmt(s["errors"])),
        ("wall s/song median", fmt(s["wall_s"]["median"])),
        ("wall s/song p10", fmt(s["wall_s"]["p10"])),
        ("wall s/song p90", fmt(s["wall_s"]["p90"])),
        ("wall s/song max", fmt(s["wall_s"]["max"])),
        ("generation tok/s median (server timings)", fmt(s["gen_tokens_per_s_median"])),
        ("prompt tok/s median (server timings)", fmt(s["prompt_tokens_per_s_median"])),
        ("total wall s (all songs)", fmt(s["total_wall_s"])),
        ("songs per hour", fmt(s["songs_per_hour"])),
        ("count_match", f"{s['count_match']} / {s['songs_run'] - s['errors']}"),
        ("count_match rate", fmt(s["count_match_rate"])),
        ("refusals", fmt(s["refusals"])),
        ("has_extra", fmt(s["has_extra"])),
        ("finish_reason counts", ", ".join(f"{k}: {v}" for k, v in s["finish_reason_counts"].items())),
        ("model load time s", fmt(s["server_load_time_s"])),
        ("peak RSS GiB (server process)", fmt(s["peak_rss_gib"])),
    ]
    lines = [f"### {label}", "", "| 項目 | 値 |", "| --- | --- |"]
    lines += [f"| {k} | {v} |" for k, v in rows]
    return "\n".join(lines)


def md_songs(label, songs):
    lines = [f"### {label} 曲別", "",
             "| id | n_in | wall_s | prompt tok | completion tok | gen tok/s | finish | count_match | refusal | has_extra | error |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for s in songs:
        p = s.get("parse") or {}
        lines.append("| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
            s["id"], s["n_in"], fmt(s["wall_s"]), fmt(s["prompt_tokens"]), fmt(s["completion_tokens"]),
            fmt(s["gen_per_s"]), fmt(s["finish_reason"]), fmt(p.get("count_match")),
            fmt(p.get("refusal")), fmt(p.get("has_extra")), "yes" if s["error"] else "-"))
    return "\n".join(lines)


def main():
    runs = {}
    for label in ("a", "b"):
        with open(os.path.join(ART, f"run_{label}_metrics.json"), encoding="utf-8") as f:
            runs[label] = json.load(f)

    environment = {
        "host": "Mac mini (Apple M4, 32 GB unified memory)",
        "os": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "os_version_sw_vers": cmd_out(["sw_vers", "-productVersion"]),
        "llama_server": " ".join(subprocess.run(["/opt/homebrew/bin/llama-server", "--version"],
                                                capture_output=True, text=True).stderr.split()),
        "llama_server_path": "/opt/homebrew/bin/llama-server",
        "python": platform.python_version(),
        "model_file": "gemma-4-26B_q4_0-it.gguf",
        "model_bytes": MODEL_BYTES,
        "model_source_path_class": "external SSD (not committed)",
        "sampling": {"temperature": 0, "max_tokens": 4096, "stream": False},
        "chat_template": "model built-in via --jinja",
        "reasoning_disabled_by": "--reasoning off (llama-server flag); verified by probe: "
                                 "reasoning_content empty, no think or channel tags in content",
        "ctx_per_slot": 8192,
        "rss_sampling_interval_s": 3,
        "note": "Run B warm-up: the GGUF was already in the OS page cache from run A, so its load time is not comparable to run A's cold load.",
    }
    out = {
        "environment": environment,
        "runs": {"a": run_block(runs["a"]), "b": run_block(runs["b"])},
    }
    os.makedirs(RAW, exist_ok=True)
    with open(os.path.join(RAW, "throughput_mac.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
        f.write("\n")

    md = [
        "# 教師 Gemma 4 26B スループット計測（Mac mini）— 生成表",
        "",
        "tools/report.py が throughput_mac.json から生成。歌詞本文・訳文は含まない。曲は先頭 12 桁の sha256 で識別。",
        "",
        "## 環境",
        "",
        f"- llama-server: `{environment['llama_server']}`",
        f"- Python {environment['python']}, macOS {environment['os_version_sw_vers']}",
        f"- モデル: `{environment['model_file']}`（{MODEL_BYTES} bytes）",
        f"- 思考出力: `--reasoning off`。プローブで reasoning_content 0 文字、think/channel タグなしを確認",
        "- 注: run B は run A の後に起動したため、モデルが OS のページキャッシュに残っていた（ロード時間は非比較）",
        "",
        "## サーバ起動コマンド",
        "",
        f"- Run A: `{out['runs']['a']['server_cmd']}`",
        f"- Run B: `{out['runs']['b']['server_cmd']}`",
        "",
        "## 要約",
        "",
        md_summary("Run A（1 スロット、逐次 1 スレッド）", out["runs"]["a"]["summary"]),
        "",
        md_summary("Run B（4 スロット、4 スレッド）", out["runs"]["b"]["summary"]),
        "",
        "## 負荷（計測前後の uptime）",
        "",
        "| run | タイミング | uptime |",
        "| --- | --- | --- |",
        f"| A | 前 | {out['runs']['a']['load_before']} |",
        f"| A | 後 | {out['runs']['a']['load_after']} |",
        f"| B | 前 | {out['runs']['b']['load_before']} |",
        f"| B | 後 | {out['runs']['b']['load_after']} |",
        "",
        "## 失敗（count_match 不一致・拒否・エラー）",
        "",
    ]
    for label in ("a", "b"):
        fl = out["runs"][label]["failures"]
        md.append(f"- Run {label.upper()}: {len(fl)} 件" + ("" if not fl else
                  " — " + ", ".join(f"{x['id']}:{x['type']}" for x in fl)))
    md += ["", "## 曲別（Run A）", "", md_songs("Run A", out["runs"]["a"]["songs"]), "",
           "## 曲別（Run B）", "", md_songs("Run B", out["runs"]["b"]["songs"]), ""]
    with open(os.path.join(RAW, "throughput_mac.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md))
    print("wrote", os.path.join(RAW, "throughput_mac.json"), "and throughput_mac.md")


if __name__ == "__main__":
    sys.exit(main())
