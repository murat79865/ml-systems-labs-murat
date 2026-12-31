"""Run the whole of Lab 9 in order (about 10-15 minutes). Close other applications and plug in the laptop
(protocol.md). From the repo root, venv active:

    python lab09/src/run_all.py

versions -> step 2 latency + cold start (records conditions) -> steps 3-4 batch/thread scaling -> step 5 roofline ->
step 6 CodeCarbon energy -> step 7 PyTorch vs ONNX Runtime -> report.md.  LAB09_QUICK=1: smoke test.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from common import QUICK, RESULTS_DIR  # noqa: E402

STEPS = ["latency.py", "scaling.py", "roofline.py", "energy.py", "compare.py", "make_report.py"]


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
    print("\nDone." + (" (quick smoke test)" if QUICK else " Review lab09/report.md, then commit."))


if __name__ == "__main__":
    main()
