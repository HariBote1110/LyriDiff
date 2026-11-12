"""実験行列を 1 つずつ順番に実行する: export → parity → bench（構成ごと）→ collect。

使い方（バックグラウンド推奨、ログは artefacts/logs/ に保存）:
  .venv/bin/python ane_export_research/tools/run_matrix.py
"""

import os
import subprocess
import sys

from common import ARTEFACT_ROOT, CONFIGS, artefact_dir, config_name

TOOLS = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
LOG_DIR = os.path.join(ARTEFACT_ROOT, "logs")
EXPORT_TIMEOUT_S = 4 * 3600


def run(step, cmd, timeout=None):
    print(f"== {step}: {' '.join(cmd)}", flush=True)
    os.makedirs(LOG_DIR, exist_ok=True)
    log_path = os.path.join(LOG_DIR, f"{step}.log")
    with open(log_path, "w") as log:
        try:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, timeout=timeout).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    print(f"   -> rc={rc} log={log_path}", flush=True)
    return rc


def main():
    for size, style, output in CONFIGS:
        name = config_name(size, style, output)
        d = artefact_dir(size, style, output)
        run(f"{name}_export",
            [PY, os.path.join(TOOLS, "export.py"), "--size", size, "--style", style, "--output", output],
            timeout=EXPORT_TIMEOUT_S)
        run(f"{name}_parity", [PY, os.path.join(TOOLS, "parity.py"), "--path", d])
        run(f"{name}_bench", [PY, os.path.join(TOOLS, "bench.py"), "sweep", "--path", d])
    run("collect", [PY, os.path.join(TOOLS, "collect.py")])
    print("MATRIX DONE", flush=True)


if __name__ == "__main__":
    main()
