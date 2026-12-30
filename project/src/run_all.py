"""Run the whole project in order (about 30-60 minutes on a laptop CPU, plus the one-time GTSRB download).
From the repo root, with the virtual environment active:

    python project/src/run_all.py

versions -> step 1 data download/cache/validation -> step 2 baseline training -> step 3 test evaluation ->
step 4 INT8 quantization + structured pruning -> step 5 report (README.md, model_card.md, data_card.md)
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parent
RESULTS = SRC.parent / "results"


def run(*args: str, stdout_file: Path | None = None) -> None:
    print(f"\n=== {' '.join(args)} ===", flush=True)
    cmd = [sys.executable, str(SRC / args[0]), *args[1:]]
    if stdout_file is None:
        subprocess.run(cmd, check=True, cwd=SRC)
    else:
        out = subprocess.run(cmd, check=True, cwd=SRC, capture_output=True, text=True).stdout
        stdout_file.write_text(out, encoding="utf-8")
        print(out)


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    run("print_versions.py", stdout_file=RESULTS / "versions.txt")
    run("validate_data.py")
    run("train.py")
    run("evaluate.py")
    run("optimize.py")
    run("make_report.py")
    print("\nProject finished: see project/README.md")


if __name__ == "__main__":
    main()
