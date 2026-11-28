"""Tests for run_api.sh (argument and path handling) and the Pacific quota window helper.

No network: the runner's key file is missing on purpose, so translate_client stops before any request.
"""

import subprocess
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pytest

import translate_client as tc

REPO = Path(__file__).resolve().parents[2]
RUNNER = REPO / "corpus_research" / "tools" / "run_api.sh"
PT = ZoneInfo("America/Los_Angeles")


def pt_epoch(*args):
    return datetime(*args, tzinfo=PT).timestamp()


def test_quota_window_midday_gives_today_and_midnight_minus_margin():
    now = pt_epoch(2026, 11, 28, 12, 0, 0)
    day, deadline = tc.quota_window(now)
    assert day == "2026-11-28"
    assert deadline == pytest.approx(pt_epoch(2026, 11, 29, 0, 0, 0) - tc.QUOTA_MARGIN_S)
    assert deadline > now


def test_quota_window_just_before_midnight_is_closed():
    now = pt_epoch(2026, 11, 28, 23, 59, 30)
    day, deadline = tc.quota_window(now)
    assert day == "2026-11-28"
    assert deadline <= now


def test_quota_window_just_after_midnight_belongs_to_the_next_day():
    now = pt_epoch(2026, 11, 29, 0, 0, 10)
    day, deadline = tc.quota_window(now)
    assert day == "2026-11-29"
    assert deadline > now


def test_runner_refuses_a_missing_shard(tmp_path):
    result = subprocess.run(["bash", str(RUNNER), str(tmp_path), "0", str(tmp_path / "no-key")],
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 9
    assert "missing" in result.stdout


def test_runner_keeps_every_path_under_data_dir(tmp_path):
    shards = tmp_path / "shards"
    shards.mkdir()
    (shards / "k0.jsonl").write_text('{"id": 1, "lines": ["synthetic line"]}\n', encoding="utf-8")
    result = subprocess.run(["bash", str(RUNNER), str(tmp_path), "0", str(tmp_path / "no-key")],
                            capture_output=True, text=True, timeout=120)
    # the client fails reading the missing key file before any request: the runner reports unexpected output
    assert result.returncode == 4
    assert (tmp_path / "results" / "k0.log").exists()
    assert not (tmp_path / "results" / "k0.usage").exists()


def test_runner_script_names_no_fixed_data_path():
    text = RUNNER.read_text(encoding="utf-8")
    assert "data/v1" not in text
    assert "data/v2" not in text
