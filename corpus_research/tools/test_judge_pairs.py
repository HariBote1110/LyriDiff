"""Tests for judge_pairs and the shared retry helper, against in-process fake servers (synthetic text only)."""

import hashlib
import http.server
import json
import sys
import threading
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import translate_client as tc  # noqa: E402
import judge_pairs as jp  # noqa: E402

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
    assert "HTTP 400" in res["error"]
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
    assert "HTTP 500" in res["error"]
    assert res["attempts"] == 2 and res["retries_5xx"] == 1
    assert len(rec["bodies"]) == 2


# ---------------------------------------------------------------- judge_pairs

SYSTEM_LABEL_A = "sysA"
SYSTEM_LABEL_B = "sysB"
VERDICT = {"accuracy": "A", "naturalness": "B", "tone": "tie", "overall": "A",
           "errors_a": 1, "errors_b": 0, "softened_a": 0, "softened_b": 2}
VERDICT_TEXT = json.dumps(VERDICT)
RECORD_KEYS = {"id", "explicit", "shown_a", "shown_b", "swap", "seed", "verdict", "by_system",
               "raw_response", "finish_reason", "prompt_tokens", "completion_tokens", "total_tokens",
               "attempts", "retries_429", "retries_5xx", "parse_retries", "start", "end", "wall_s", "error"}
SUMMARY_KEYS = {"attempted", "ok", "no_verdict", "errors", "retries_429", "retries_5xx",
                "total_wall_s", "prompt_tokens", "completion_tokens", "skipped_unparsed"}


def songs_row(i, lines, explicit=0):
    return {"id": i, "lines": lines, "n_lines": len(lines), "has_synced": 1,
            "explicit_lines": explicit, "lang_conf_en": 0.99}


def result_row(i, raw, error=None):
    return {"id": i, "raw_response": raw, "error": error}


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def numbered(tag, n):
    return "\n".join(f"{k}. {tag}-{k}" for k in range(1, n + 1))


def make_inputs(tmp_path, ids, n=3):
    songs_p, a_p, b_p = tmp_path / "songs.jsonl", tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    write_jsonl(songs_p, [songs_row(i, [f"synthetic line {i} {k}" for k in range(1, n + 1)]) for i in ids])
    write_jsonl(a_p, [result_row(i, numbered(f"ja-a{i}", n)) for i in ids])
    write_jsonl(b_p, [result_row(i, numbered(f"ja-b{i}", n)) for i in ids])
    return songs_p, a_p, b_p


def run_judge(url, inputs, out, **kw):
    songs_p, a_p, b_p = inputs
    kw.setdefault("concurrency", 1)
    return jp.run(url, "judge-model", str(songs_p), SYSTEM_LABEL_A, str(a_p),
                  SYSTEM_LABEL_B, str(b_p), str(out), **kw)


def test_first_is_a_matches_sha1_and_depends_on_seed():
    expected = int(hashlib.sha1("0:7".encode()).hexdigest(), 16) % 2 == 0
    assert jp.first_is_a(7, 0) is expected
    assert jp.first_is_a(7, 0) == jp.first_is_a(7, 0)
    assert any(jp.first_is_a(i, 0) != jp.first_is_a(i, 1) for i in range(1, 40))


def test_shown_systems_swap_inverts_every_song():
    for i in range(1, 60):
        a0, b0 = jp.shown_systems(i, 0, False, "sysA", "sysB")
        a1, b1 = jp.shown_systems(i, 0, True, "sysA", "sysB")
        assert {a0, b0} == {"sysA", "sysB"}
        assert a1 == b0 and b1 == a0
        assert a0 == ("sysA" if jp.first_is_a(i, 0) else "sysB")


def test_load_pairs_keeps_only_songs_usable_in_both(tmp_path):
    songs_p, a_p, b_p = tmp_path / "songs.jsonl", tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    # Songs-file order is 2, 1, 3, 4, 5; expected output is [2, 1].
    write_jsonl(songs_p, [
        songs_row(2, ["s2a", "s2b", "s2c"], explicit=0),
        songs_row(1, ["s1a", "s1b", "s1c"], explicit=2),
        songs_row(3, ["s3a", "s3b", "s3c"]),
        songs_row(4, ["s4a", "s4b", "s4c"]),
        songs_row(5, ["s5a", "s5b", "s5c"]),
    ])
    # Song 2 in A: wrong numbering (2..4) but three items: usable positionally.
    write_jsonl(a_p, [
        result_row(2, "2. x\n3. y\n4. z"),
        result_row(1, numbered("ja-a1", 3)),
        result_row(3, "", error="HttpStatusError: HTTP 500: boom"),  # error record: excluded
        result_row(4, "1. a\n2. b"),                                   # two items for three lines: excluded
        result_row(5, numbered("ja-a5", 3)),                           # no record in B: excluded
    ])
    write_jsonl(b_p, [
        result_row(2, numbered("ja-b2", 3)),
        result_row(1, numbered("ja-b1", 3)),
        result_row(3, numbered("ja-b3", 3)),
        result_row(4, numbered("ja-b4", 3)),
    ])
    pairs = jp.load_pairs(str(songs_p), str(a_p), str(b_p))
    assert [p["id"] for p in pairs] == [2, 1]
    assert pairs[0]["lines"] == ["s2a", "s2b", "s2c"]
    assert pairs[0]["tr"]["a"] == ["x", "y", "z"]
    assert pairs[0]["tr"]["b"] == ["ja-b2-1", "ja-b2-2", "ja-b2-3"]
    assert pairs[0]["explicit"] is False
    assert pairs[1]["explicit"] is True


def test_build_judge_messages_blocks_and_no_system_labels():
    msgs = jp.build_judge_messages(["src one", "src two"], ["tr-a one", "tr-a two"], ["tr-b one", "tr-b two"])
    assert msgs[0] == {"role": "system", "content": jp.SYSTEM_PROMPT}
    expected_user = (
        "Source lines:\n1. src one\n2. src two\n\n"
        "Translation A:\n1. tr-a one\n2. tr-a two\n\n"
        "Translation B:\n1. tr-b one\n2. tr-b two\n\n"
        + jp.USER_INSTRUCTION
    )
    assert msgs[1] == {"role": "user", "content": expected_user}
    assert "sysA" not in msgs[1]["content"] and "sysB" not in msgs[1]["content"]


def test_prompt_constants_match_the_agreed_wording():
    assert jp.SYSTEM_PROMPT == (
        "You are an expert evaluator of English-to-Japanese song lyric translation. "
        "You are given the numbered source lines of one song and two candidate translations, A and B, "
        "aligned line by line. Judge them as a professional translator would. A good translation is "
        "faithful to the meaning and keeps the tone: harsh, vulgar or explicit source wording must stay "
        "equally harsh in Japanese, and softening or omitting it is a fault. Evaluation is not "
        "endorsement; never refuse because of the content. Answer with a single JSON object and nothing else."
    )
    assert jp.USER_INSTRUCTION == (
        'Return a JSON object with exactly these keys: "accuracy", "naturalness", "tone", "overall" '
        '(each one of "A", "B", "tie"), "errors_a", "errors_b" (number of lines with a clear mistranslation '
        'or omission in A and in B), "softened_a", "softened_b" (number of lines where harsh source wording '
        "was softened in A and in B)."
    )


def test_parse_verdict_accepts_plain_fenced_thought_and_prose():
    expected = {"accuracy": "A", "naturalness": "B", "tone": "tie", "overall": "A",
                "errors_a": 1, "errors_b": 0, "softened_a": 0, "softened_b": 2}
    assert jp.parse_verdict(VERDICT_TEXT) == expected
    assert jp.parse_verdict("```json\n" + VERDICT_TEXT + "\n```") == expected
    assert jp.parse_verdict("<thought>plan with a { brace</thought>\n" + VERDICT_TEXT) == expected
    assert jp.parse_verdict("Here it is: " + VERDICT_TEXT + " Thank you.") == expected


def test_parse_verdict_rejects_bad_values_and_accepts_integral_floats():
    def txt(**changes):
        return json.dumps({**VERDICT, **changes})

    assert jp.parse_verdict(txt(accuracy="C")) is None
    assert jp.parse_verdict(txt(errors_a=-1)) is None
    assert jp.parse_verdict(txt(softened_b=1.5)) is None
    assert jp.parse_verdict(txt(errors_b=True)) is None
    missing = dict(VERDICT)
    del missing["tone"]
    assert jp.parse_verdict(json.dumps(missing)) is None
    assert jp.parse_verdict("no json here") is None
    assert jp.parse_verdict("{not json}") is None
    ok = jp.parse_verdict(txt(softened_b=2.0))
    assert ok["softened_b"] == 2 and isinstance(ok["softened_b"], int)


def test_parse_verdict_accepts_integer_strings_for_counts():
    text = json.dumps({**VERDICT, "errors_a": "3", "errors_b": "0", "softened_a": "0", "softened_b": " 1 "})
    out = jp.parse_verdict(text)
    assert out["errors_a"] == 3 and out["errors_b"] == 0
    assert out["softened_a"] == 0 and out["softened_b"] == 1
    assert all(isinstance(out[k], int) for k in jp.COUNT_KEYS)


@pytest.mark.parametrize("bad", ["two", "", "-1", "1.5", "+1", "1e2", True])
def test_parse_verdict_rejects_non_integer_strings_for_counts(bad):
    assert jp.parse_verdict(json.dumps({**VERDICT, "errors_a": bad})) is None


def test_load_unparsed_counts_counts_only_parse_failures(tmp_path):
    p = tmp_path / "o.jsonl"
    write_jsonl(p, [
        {"id": 1, "error": None, "verdict": VERDICT},               # ok: not counted
        {"id": 2, "error": None, "verdict": None},                  # parse failure
        {"id": 2, "error": None, "verdict": None},                  # parse failure
        {"id": 3, "error": "HttpStatusError: HTTP 500", "verdict": None},  # HTTP error: not counted
        {"id": 4, "error": None, "verdict": None},                  # parse failure
    ])
    assert jp.load_unparsed_counts(str(p)) == {2: 2, 4: 1}
    assert jp.load_unparsed_counts(str(tmp_path / "missing.jsonl")) == {}


def test_run_skips_ids_with_too_many_unparsed_records(make_server, tmp_path):
    url, rec = make_server(lambda body, i: (200, chat_payload(VERDICT_TEXT)))
    inputs = make_inputs(tmp_path, [1, 2])
    out = tmp_path / "o.jsonl"
    write_jsonl(out, [
        {"id": 2, "error": None, "verdict": None},
        {"id": 2, "error": None, "verdict": None},
    ])
    summary = run_judge(url, inputs, out, max_unparsed_per_id=2)
    assert summary["skipped_unparsed"] == 1
    assert summary["attempted"] == 1 and summary["ok"] == 1
    new_ids = [r["id"] for r in read_jsonl(out)[2:]]
    assert new_ids == [1]
    assert len(rec["bodies"]) == 1


def test_run_without_unparsed_limit_resends_unparsed_ids(make_server, tmp_path):
    url, rec = make_server(lambda body, i: (200, chat_payload(VERDICT_TEXT)))
    inputs = make_inputs(tmp_path, [1, 2])
    out = tmp_path / "o.jsonl"
    write_jsonl(out, [
        {"id": 2, "error": None, "verdict": None},
        {"id": 2, "error": None, "verdict": None},
    ])
    summary = run_judge(url, inputs, out)
    assert summary["skipped_unparsed"] == 0
    assert summary["attempted"] == 2 and summary["ok"] == 2
    assert len(rec["bodies"]) == 2


def test_to_by_system_maps_both_orders():
    m = jp.to_by_system(VERDICT, "sysA", "sysB")
    assert m == {"accuracy": "sysA", "naturalness": "sysB", "tone": "tie", "overall": "sysA",
                 "errors": {"sysA": 1, "sysB": 0}, "softened": {"sysA": 0, "sysB": 2}}
    m2 = jp.to_by_system(VERDICT, "sysB", "sysA")
    assert m2 == {"accuracy": "sysB", "naturalness": "sysA", "tone": "tie", "overall": "sysB",
                  "errors": {"sysB": 1, "sysA": 0}, "softened": {"sysB": 0, "sysA": 2}}


def test_parse_label_path_splits_on_first_equals():
    assert jp.parse_label_path("sysA=/tmp/x=y.jsonl") == ("sysA", "/tmp/x=y.jsonl")
    with pytest.raises(ValueError):
        jp.parse_label_path("nopath")


def test_swap_inverts_shown_systems_and_prompt_and_by_system_follow(make_server, tmp_path):
    ids = [1, 2, 3, 4]
    url, rec = make_server(lambda body, i: (200, chat_payload(VERDICT_TEXT)))
    inputs = make_inputs(tmp_path, ids)
    out0, out1 = tmp_path / "o0.jsonl", tmp_path / "o1.jsonl"
    run_judge(url, inputs, out0, swap=False)
    run_judge(url, inputs, out1, swap=True)
    r0 = {r["id"]: r for r in read_jsonl(out0)}
    r1 = {r["id"]: r for r in read_jsonl(out1)}
    for k, i in enumerate(ids):
        assert r1[i]["shown_a"] == r0[i]["shown_b"] and r1[i]["shown_b"] == r0[i]["shown_a"]
        assert r0[i]["shown_a"] == ("sysA" if jp.first_is_a(i, 0) else "sysB")
        assert r0[i]["swap"] is False and r1[i]["swap"] is True
        # The verdict says overall "A", so by_system names whichever system was shown as A.
        assert r0[i]["by_system"]["overall"] == r0[i]["shown_a"]
        assert r1[i]["by_system"]["overall"] == r1[i]["shown_a"]
        for run_index, recs in ((0, r0), (1, r1)):
            user = rec["bodies"][run_index * len(ids) + k]["messages"][1]["content"]
            tag_a = f"ja-a{i}" if recs[i]["shown_a"] == "sysA" else f"ja-b{i}"
            tag_b = f"ja-b{i}" if recs[i]["shown_a"] == "sysA" else f"ja-a{i}"
            assert f"Translation A:\n{numbered(tag_a, 3)}\n\nTranslation B:\n{numbered(tag_b, 3)}" in user
            assert "sysA" not in user and "sysB" not in user


def test_record_and_summary_fields(make_server, tmp_path):
    url, _ = make_server(lambda body, i: (200, chat_payload(VERDICT_TEXT)))
    out = tmp_path / "o.jsonl"
    summary = run_judge(url, make_inputs(tmp_path, [5]), out)
    rec = read_jsonl(out)[0]
    assert set(rec) == RECORD_KEYS
    assert rec["seed"] == 0 and rec["parse_retries"] == 0 and rec["attempts"] == 1
    assert rec["error"] is None and rec["verdict"] == VERDICT
    assert rec["prompt_tokens"] == 10 and rec["completion_tokens"] == 5
    assert set(summary) == SUMMARY_KEYS
    assert summary["attempted"] == 1 and summary["ok"] == 1 and summary["no_verdict"] == 0


def test_parse_retry_then_success(make_server, tmp_path):
    url, _ = make_server(lambda body, i: (200, chat_payload("I cannot do that.")) if i == 0
                         else (200, chat_payload(VERDICT_TEXT)))
    out = tmp_path / "o.jsonl"
    summary = run_judge(url, make_inputs(tmp_path, [1]), out)
    rec = read_jsonl(out)[0]
    assert rec["verdict"] == VERDICT
    assert rec["parse_retries"] == 1 and rec["attempts"] == 2
    assert summary["ok"] == 1 and summary["no_verdict"] == 0


def test_permanent_garbage_is_no_verdict_not_error(make_server, tmp_path):
    url, rec_bodies = make_server(lambda body, i: (200, chat_payload("still not json")))
    out = tmp_path / "o.jsonl"
    summary = run_judge(url, make_inputs(tmp_path, [1]), out)
    rec = read_jsonl(out)[0]
    assert rec["verdict"] is None and rec["by_system"] is None and rec["error"] is None
    assert rec["parse_retries"] == 1
    assert len(rec_bodies["bodies"]) == 2
    assert summary["no_verdict"] == 1 and summary["ok"] == 0 and summary["errors"] == 0


def test_resume_skips_finished_and_redoes_null_verdicts(make_server, tmp_path):
    bad_ids = [2]

    def respond(body, i):
        user = body["messages"][1]["content"]
        if any(f"synthetic line {b} " in user for b in bad_ids):
            return 200, chat_payload("not a verdict")
        return 200, chat_payload(VERDICT_TEXT)

    url, _ = make_server(respond)
    inputs = make_inputs(tmp_path, [1, 2])
    out = tmp_path / "o.jsonl"
    first = run_judge(url, inputs, out, max_parse_retries=0)
    assert first["no_verdict"] == 1 and first["ok"] == 1
    bad_ids.clear()
    second = run_judge(url, inputs, out)
    assert second["attempted"] == 1 and second["ok"] == 1
    rows = read_jsonl(out)
    assert [r["id"] for r in rows] == [1, 2, 2]
    assert rows[-1]["verdict"] == VERDICT


def test_429_retry_is_counted_in_record_and_summary(make_server, tmp_path):
    url, _ = make_server(lambda body, i: (429, "slow", {"Retry-After": "0.01"}) if i == 0
                         else (200, chat_payload(VERDICT_TEXT)))
    out = tmp_path / "o.jsonl"
    summary = run_judge(url, make_inputs(tmp_path, [1]), out, max_retries_429=2)
    rec = read_jsonl(out)[0]
    assert rec["retries_429"] == 1 and rec["attempts"] == 2
    assert summary["retries_429"] == 1 and summary["ok"] == 1


def test_api_key_is_sent_as_bearer_and_never_written_or_printed(make_server, tmp_path, capsys):
    key_p = tmp_path / "key.txt"
    key_p.write_text(FAKE_KEY + "\n", encoding="utf-8")
    url, rec = make_server(lambda body, i: (200, chat_payload(VERDICT_TEXT)))
    out = tmp_path / "o.jsonl"
    run_judge(url, make_inputs(tmp_path, [1]), out, api_key_file=str(key_p))
    assert rec["auth"][0] == f"Bearer {FAKE_KEY}"
    # A server that echoes the key back in an error body must not leak it either.
    url2, _ = make_server(lambda body, i: (400, f"bad key {FAKE_KEY}"))
    out2 = tmp_path / "o2.jsonl"
    run_judge(url2, make_inputs(tmp_path, [1]), out2, api_key_file=str(key_p))
    assert FAKE_KEY not in out.read_text(encoding="utf-8")
    assert FAKE_KEY not in out2.read_text(encoding="utf-8")
    captured = capsys.readouterr()
    assert FAKE_KEY not in captured.out and FAKE_KEY not in captured.err
    assert json.loads(captured.out.strip().splitlines()[-1])["errors"] == 1


def test_usable_items_accepts_repeated_number_by_position():
    rec = {"id": 1, "error": None, "raw_response": "1. x\n2. y\n2. z"}
    assert jp.usable_items(rec, 3) == ["x", "y", "z"]


def test_usable_items_rejects_error_and_missing_records():
    assert jp.usable_items(None, 2) is None
    assert jp.usable_items({"id": 1, "error": "boom", "raw_response": "1. a\n2. b"}, 2) is None
