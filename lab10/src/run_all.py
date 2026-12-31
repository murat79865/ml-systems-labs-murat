"""Run Lab 10 (about 5 minutes). From the repo root, venv active:

    python lab10/src/run_all.py

versions -> step 1 prepare (model artifact, fixed test set, drift reference) -> step 3 pytest -> step 4 Locust load
test -> step 6 monitoring / drift demo -> project prototype (ONNX export + FastAPI check + docs) -> report.md
Step 5 (GitHub Actions) runs on GitHub after the push; `python lab10/src/ci_evidence.py` then records the runs and
`python lab10/src/make_report.py` adds them to the report.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
LAB_DIR = SRC.parent
REPO = LAB_DIR.parent
RESULTS = LAB_DIR / "results"


def run(cmd: list[str], cwd: Path, out_file: Path | None = None, check: bool = True) -> int:
    print(f"\n=== {' '.join(Path(c).name if i == 1 else c for i, c in enumerate(cmd))} ===", flush=True)
    if out_file is None:
        return subprocess.run(cmd, cwd=cwd, check=check).returncode
    p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    out_file.write_text(p.stdout + p.stderr, encoding="utf-8")
    print(p.stdout[-3000:])
    if check and p.returncode != 0:
        raise SystemExit(f"command failed: {cmd}")
    return p.returncode


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    py = sys.executable
    run([py, str(SRC / "print_versions.py")], SRC, RESULTS / "versions.txt")
    run([py, str(SRC / "prepare.py")], SRC)
    run([py, "-m", "pytest", "lab10/tests", "-v", "-rP", "-p", "no:cacheprovider",
         f"--junitxml={RESULTS / 'pytest_junit.xml'}"], REPO, RESULTS / "pytest_output.txt")
    run([py, str(SRC / "loadtest.py")], SRC)
    run([py, str(SRC / "drift_demo.py")], SRC)
    proj = REPO / "project" / "src"
    if (REPO / "project" / "models" / "baseline.pt").exists():      # project milestone: deployed prototype
        run([py, str(proj / "export_onnx.py")], proj)
        run([py, str(proj / "check_prototype.py")], proj)
        run([py, str(proj / "make_docs.py")], proj)
    else:
        print("project baseline missing (Lab 8 project step did not run) - prototype skipped")
    run([py, str(SRC / "make_report.py")], SRC)
    print("\nDone. Commit and push; then run ci_evidence.py and make_report.py again.")


if __name__ == "__main__":
    main()
