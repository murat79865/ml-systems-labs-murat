"""Run the whole of Lab 8 in order (about 10 minutes, plus the project milestone: GTSRB download and training,
about 10-15 minutes). From the repo root, venv active:

    python lab08/src/run_all.py

Needs the Lab 7 models (lab07/models). versions -> step 1 manual quantization -> steps 2-3 dynamic/static PTQ ->
step 4 ONNX -> step 5 variants -> step 6 project milestone (reads project/results) -> report.md
Set LAB08_QUICK=1 for a smoke test (uses lab07/models_quick).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC))
from common import QUICK, REPO_DIR, RESULTS_DIR, write_json  # noqa: E402

STEPS = ["manual_quant.py", "ptq.py", "onnx_export.py", "variants.py"]


def run(script: Path, stdout_file: Path | None = None) -> None:
    print(f"\n=== {script.name} ===", flush=True)
    cmd = [sys.executable, str(script)]
    if stdout_file is None:
        subprocess.run(cmd, check=True, cwd=script.parent)
    else:
        out = subprocess.run(cmd, check=True, cwd=script.parent, capture_output=True, text=True).stdout
        stdout_file.write_text(out, encoding="utf-8")
        print(out)


def main() -> None:
    run(SRC / "print_versions.py", RESULTS_DIR / "versions.txt")
    for s in STEPS:
        run(SRC / s)
    # Step 6: the individual project lives in project/ (its own pipeline, committed separately); Lab 8 reports it
    status = {"ran": False, "existing_project": (REPO_DIR / "project" / "results" / "baseline_test_metrics.json").exists()}
    write_json(RESULTS_DIR / "project_status.json", status)
    run(SRC / "make_report.py")
    print("\nDone." + (" (quick smoke test)" if QUICK else " Review lab08/report.md, then commit."))


if __name__ == "__main__":
    main()
