"""Run the whole of Lab 7 in order (roughly 30-40 minutes on a laptop CPU). From the repo root, venv active:

    python lab07/src/run_all.py

versions -> step 1 baseline -> step 2 unstructured + structured pruning -> step 3 latency/size ->
step 4 distillation -> step 5 pillar summary -> plots -> report.md
Set LAB07_QUICK=1 for a 2-minute smoke test (writes to results_quick/ and models_quick/).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from common import QUICK, RESULTS_DIR  # noqa: E402

STEPS = ["baseline.py", "prune_unstructured.py", "prune_structured.py", "latency_size.py", "distill.py",
         "summary.py", "plots.py", "make_report.py"]


def run(script: str, stdout_file: Path | None = None) -> None:
    print(f"\n=== {script} ===", flush=True)
    cmd = [sys.executable, str(SRC / script)]
    if stdout_file is None:
        subprocess.run(cmd, check=True, cwd=SRC)
    else:
        out = subprocess.run(cmd, check=True, cwd=SRC, capture_output=True, text=True).stdout
        stdout_file.write_text(out, encoding="utf-8")
        print(out)


def main() -> None:
    run("print_versions.py", RESULTS_DIR / "versions.txt")
    for s in STEPS:
        run(s)
    print("\nDone." + (" (quick smoke test)" if QUICK else " Review lab07/report.md, then commit."))


if __name__ == "__main__":
    main()
