"""Tests for judge_analyse with small hand-built fixtures (synthetic records, no lyric text)."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import judge_analyse as ja  # noqa: E402

CRITERIA = ("accuracy", "naturalness", "tone", "overall")


def make_rec(i, shown_a, explicit, raw=None, errors=(0, 0), softened=(0, 0), error=None):
    """A judge_pairs-style record. raw is the A/B verdict; None means no verdict."""
    shown_b = "sysB" if shown_a == "sysA" else "sysA"
    if raw is None:
        return {"id": i, "explicit": explicit, "shown_a": shown_a, "shown_b": shown_b,
                "verdict": None, "by_system": None, "error": error}
    lab = {"A": shown_a, "B": shown_b, "tie": "tie"}
    verdict = dict(raw, errors_a=errors[0], errors_b=errors[1], softened_a=softened[0], softened_b=softened[1])
    by = {k: lab[raw[k]] for k in CRITERIA}
    by["errors"] = {shown_a: errors[0], shown_b: errors[1]}
    by["softened"] = {shown_a: softened[0], shown_b: softened[1]}
    return {"id": i, "explicit": explicit, "shown_a": shown_a, "shown_b": shown_b,
            "verdict": verdict, "by_system": by, "error": None}


# Pass 1: 8 songs. Ids 1-6 carry a verdict, id 7 is an error, id 8 has no verdict and no error.
# Display position: ids 1, 2, 3, 7 show sysA as A; ids 4, 5, 6, 8 show sysB as A.
PASS1 = [
    make_rec(1, "sysA", True, dict(accuracy="A", naturalness="A", tone="A", overall="A"),
             errors=(1, 0), softened=(0, 2)),
    make_rec(2, "sysA", False, dict(accuracy="A", naturalness="B", tone="tie", overall="A"), errors=(0, 1)),
    make_rec(3, "sysA", False, dict(accuracy="tie", naturalness="tie", tone="B", overall="B"),
             errors=(2, 0), softened=(1, 0)),
    make_rec(4, "sysB", True, dict(accuracy="A", naturalness="B", tone="A", overall="tie"), softened=(0, 3)),
    make_rec(5, "sysB", False, dict(accuracy="B", naturalness="A", tone="tie", overall="B"), errors=(1, 1)),
    make_rec(6, "sysB", False, dict(accuracy="A", naturalness="A", tone="B", overall="A")),
    make_rec(7, "sysA", False, error="HttpStatusError: HTTP 500: boom"),
    make_rec(8, "sysA", False),
]

# Pass 2: display order swapped for ids 1-5. Id 6 errors, id 7 has a verdict but no pass-1 verdict.
PASS2 = [
    make_rec(1, "sysB", True, dict(accuracy="tie", naturalness="tie", tone="tie", overall="B"),
             errors=(0, 1), softened=(1, 0)),
    make_rec(2, "sysB", False, dict(accuracy="tie", naturalness="tie", tone="tie", overall="A")),
    make_rec(3, "sysB", False, dict(accuracy="tie", naturalness="tie", tone="tie", overall="A"),
             softened=(0, 2)),
    make_rec(4, "sysA", True, dict(accuracy="tie", naturalness="tie", tone="tie", overall="A"),
             softened=(0, 1)),
    make_rec(5, "sysA", False, dict(accuracy="tie", naturalness="tie", tone="tie", overall="A"),
             errors=(2, 0)),
    make_rec(6, "sysA", False, error="HttpStatusError: HTTP 500: x"),
    make_rec(7, "sysA", False, dict(accuracy="tie", naturalness="tie", tone="tie", overall="A"),
             softened=(5, 0)),
]


def test_sign_test_p_values():
    assert ja.sign_test_p(0, 5) == pytest.approx(0.0625)   # 2 * C(5,0) / 2^5
    assert ja.sign_test_p(5, 10) == 1.0                    # 2 * 638 / 1024 > 1, capped at 1
    assert ja.sign_test_p(3, 4) == pytest.approx(0.625)    # 2 * (C(4,0) + C(4,1)) / 16
    assert ja.sign_test_p(2, 2) == pytest.approx(0.5)      # 2 * C(2,0) / 4
    assert ja.sign_test_p(0, 0) == 1.0


def test_pass1_counts_shares_sums_and_means():
    res = ja.analyse(PASS1, None, "sysA", "sysB")
    assert "pass2" not in res and "combined" not in res
    p1 = res["pass1"]
    assert p1["songs"] == 8
    assert p1["with_verdict"] == 6
    assert p1["no_verdict"] == [8]
    assert p1["errors"] == 1
    # accuracy: sysA on ids 1, 2, 5; sysB on ids 4, 6; tie on id 3.
    assert p1["criteria"]["accuracy"] == {"sysA": 3, "sysB": 2, "tie": 1}
    # naturalness: sysA on ids 1, 4; sysB on ids 2, 5, 6; tie on id 3.
    assert p1["criteria"]["naturalness"] == {"sysA": 2, "sysB": 3, "tie": 1}
    # tone: sysA on ids 1, 6; sysB on ids 3, 4; tie on ids 2, 5.
    assert p1["criteria"]["tone"] == {"sysA": 2, "sysB": 2, "tie": 2}
    # overall: sysA on ids 1, 2, 5; sysB on ids 3, 6; tie on id 4.
    assert p1["criteria"]["overall"] == {"sysA": 3, "sysB": 2, "tie": 1}
    # Non-tie raw overall choices: ids 1, 2, 3, 5, 6 (five). Raw "A" on 1, 2, 6: 3/5.
    assert p1["shown_a_picked_share"] == pytest.approx(0.6)
    # errors: sysA 1 (id 1) + 2 (id 3) + 1 (id 5) = 4; sysB 1 (id 2) + 1 (id 5) = 2.
    assert p1["errors_sum"] == {"sysA": 4, "sysB": 2}
    assert p1["errors_mean"]["sysA"] == pytest.approx(4 / 6)
    assert p1["errors_mean"]["sysB"] == pytest.approx(2 / 6)
    # softened: sysB 2 (id 1); sysA 1 (id 3) + 3 (id 4) = 4.
    assert p1["softened_sum"] == {"sysA": 4, "sysB": 2}
    assert p1["softened_mean"]["sysA"] == pytest.approx(4 / 6)


def test_pass1_explicit_and_clean_split():
    p1 = ja.analyse(PASS1, None, "sysA", "sysB")["pass1"]
    ex = p1["explicit"]["true"]
    assert ex["songs"] == 2                       # ids 1, 4
    assert ex["criteria"]["accuracy"] == {"sysA": 1, "sysB": 1, "tie": 0}
    assert ex["criteria"]["overall"] == {"sysA": 1, "sysB": 0, "tie": 1}
    assert ex["errors_sum"] == {"sysA": 1, "sysB": 0}
    assert ex["softened_sum"] == {"sysA": 3, "sysB": 2}
    clean = p1["explicit"]["false"]
    assert clean["songs"] == 4                    # ids 2, 3, 5, 6
    assert clean["criteria"]["overall"] == {"sysA": 2, "sysB": 2, "tie": 0}
    assert clean["errors_sum"] == {"sysA": 3, "sysB": 2}
    assert clean["softened_sum"] == {"sysA": 1, "sysB": 0}


def test_pass2_share_and_no_verdict_listing():
    p2 = ja.analyse(PASS1, PASS2, "sysA", "sysB")["pass2"]
    assert p2["songs"] == 7
    assert p2["with_verdict"] == 6                # ids 1-5 and 7
    assert p2["no_verdict"] == []
    assert p2["errors"] == 1                      # id 6
    # Non-tie raw overall choices: ids 1, 2, 3, 4, 5, 7 minus none tie -> six; raw "A" on 2, 3, 4, 5, 7 = five.
    assert p2["shown_a_picked_share"] == pytest.approx(5 / 6)


def test_combined_consistency_sign_tests_and_sums():
    res = ja.analyse(PASS1, PASS2, "sysA", "sysB")
    c = res["combined"]
    # Songs with a verdict in both passes: ids 1-5.
    assert c["common_songs"] == 5
    # Same pass-2 overall as pass 1: id 1 (sysA), id 3 (sysB), id 5 (sysA). Ids 2 and 4 differ.
    assert c["overall_consistent"] == 3
    assert c["overall_consistent_share"] == pytest.approx(0.6)
    # Among the consistent songs, pass-1 criteria: overall sysA 2, sysB 1, tie 0; sign test n=3, k=2.
    assert c["consistent_criteria"]["overall"] == {"sysA": 2, "sysB": 1, "tie": 0,
                                                   "sign_test_p": pytest.approx(1.0)}
    # accuracy on consistent songs 1, 3, 5: sysA, tie, sysA. Sign test n=2, k=2.
    assert c["consistent_criteria"]["accuracy"] == {"sysA": 2, "sysB": 0, "tie": 1,
                                                    "sign_test_p": pytest.approx(0.5)}
    assert c["consistent_overall_split"]["explicit"] == {"sysA": 1, "sysB": 0, "tie": 0}   # id 1
    assert c["consistent_overall_split"]["clean"] == {"sysA": 1, "sysB": 1, "tie": 0}      # ids 3, 5
    # Sums over both passes (every record with a verdict in each pass).
    # errors: pass 1 sysA 4, sysB 2; pass 2 sysA 1 (id 1) + 2 (id 5) = 3, sysB 0.
    assert c["errors_sum_both"] == {"sysA": 7, "sysB": 2}
    # softened: pass 1 sysA 4, sysB 2; pass 2 sysA 2 (id 3) + 5 (id 7) = 7, sysB 1 (id 1) + 1 (id 4) = 2.
    assert c["softened_sum_both"] == {"sysA": 11, "sysB": 4}
    # explicit songs (ids 1, 4 in each pass): errors pass 1 sysA 1; pass 2 sysA 1 (id 1).
    assert c["explicit_errors_sum_both"] == {"sysA": 2, "sysB": 0}
    # explicit softened: pass 1 sysA 3, sysB 2; pass 2 sysB 1 (id 1) + 1 (id 4) = 2.
    assert c["explicit_softened_sum_both"] == {"sysA": 3, "sysB": 4}
    # |3 - 4| / max(3, 4) = 0.25
    assert c["softened_explicit_rel_diff"] == pytest.approx(0.25)


def test_rel_diff_is_zero_when_both_sides_are_zero():
    recs = [make_rec(1, "sysA", True, dict(accuracy="A", naturalness="A", tone="A", overall="A"))]
    c = ja.analyse(recs, recs, "sysA", "sysB")["combined"]
    assert c["explicit_softened_sum_both"] == {"sysA": 0, "sysB": 0}
    assert c["softened_explicit_rel_diff"] == 0.0


def test_empty_overlap_gives_neutral_values():
    other = [make_rec(9, "sysA", False, error="HttpStatusError: HTTP 500: x")]
    c = ja.analyse(PASS1, other, "sysA", "sysB")["combined"]
    assert c["common_songs"] == 0
    assert c["overall_consistent"] == 0
    assert c["overall_consistent_share"] is None
    assert c["consistent_criteria"]["overall"]["sign_test_p"] == 1.0


def test_cli_writes_json_and_markdown_without_numbers_from_lyrics(tmp_path):
    p1, p2 = tmp_path / "p1.jsonl", tmp_path / "p2.jsonl"
    p1.write_text("\n".join(json.dumps(r) for r in PASS1) + "\n", encoding="utf-8")
    p2.write_text("\n".join(json.dumps(r) for r in PASS2) + "\n", encoding="utf-8")
    out_json, out_md = tmp_path / "res.json", tmp_path / "res.md"
    ja.main(["--pass1", str(p1), "--pass2", str(p2), "--label-a", "sysA", "--label-b", "sysB",
             "--out-json", str(out_json), "--out-md", str(out_md)])
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["combined"]["common_songs"] == 5
    md = out_md.read_text(encoding="utf-8")
    assert "# " in md and "- with_verdict: 6" in md and "- common_songs: 5" in md
    assert "HTTP 500" not in md


def test_cli_without_pass2_has_no_combined_section(tmp_path):
    p1 = tmp_path / "p1.jsonl"
    p1.write_text("\n".join(json.dumps(r) for r in PASS1) + "\n", encoding="utf-8")
    out_json, out_md = tmp_path / "res.json", tmp_path / "res.md"
    ja.main(["--pass1", str(p1), "--label-a", "sysA", "--label-b", "sysB",
             "--out-json", str(out_json), "--out-md", str(out_md)])
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert "combined" not in data and "pass2" not in data
    assert data["pass1"]["songs"] == 8
