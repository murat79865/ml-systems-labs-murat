"""Step 5 evidence: read the GitHub Actions runs of the lab10-ci workflow from the public GitHub API and save the
latest passing and failing runs (run number, commit, conclusion, URL, per-step results).

Usage: python lab10/src/ci_evidence.py [owner/repo]      (default: the origin remote of this repository)
Outputs: results/ci_runs.json
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import time
from pathlib import Path

import requests

LAB_DIR = Path(__file__).resolve().parents[1]
API = "https://api.github.com"


def repo_slug() -> str:
    if len(sys.argv) > 1:
        return sys.argv[1]
    url = subprocess.run(["git", "remote", "get-url", "origin"], capture_output=True, text=True, cwd=LAB_DIR).stdout.strip()
    m = re.search(r"github\.com[:/](.+?)(\.git)?$", url)
    return m.group(1)


def get(url: str):
    r = requests.get(url, headers={"Accept": "application/vnd.github+json"}, timeout=30)
    r.raise_for_status()
    return r.json()


def main() -> None:
    slug = repo_slug()
    runs = []
    for _ in range(40):                      # wait (up to ~20 min) until no lab10-ci run is still in progress
        data = get(f"{API}/repos/{slug}/actions/runs?per_page=30")
        runs = [r for r in data["workflow_runs"] if r["name"] == "lab10-ci"]
        if runs and all(r["status"] == "completed" for r in runs[:5]):
            break
        time.sleep(30)
    out = []
    for r in runs[:10]:
        jobs = get(r["jobs_url"])["jobs"]
        steps = [{"name": s["name"], "conclusion": s["conclusion"]} for j in jobs for s in j.get("steps", [])]
        out.append({"run_number": r["run_number"], "event": r["event"], "status": r["status"],
                    "conclusion": r["conclusion"], "commit": r["head_sha"][:7], "title": r["display_title"],
                    "created_at": r["created_at"], "url": r["html_url"], "steps": steps})
    passing = next((r for r in out if r["conclusion"] == "success"), None)
    failing = next((r for r in out if r["conclusion"] == "failure"), None)
    (LAB_DIR / "results").mkdir(exist_ok=True)
    (LAB_DIR / "results" / "ci_runs.json").write_text(json.dumps({"repository": slug, "workflow": "lab10-ci",
                                                                 "latest_passing": passing, "latest_failing": failing,
                                                                 "runs": out}, indent=2), encoding="utf-8")
    for r in out:
        print(f"#{r['run_number']} {r['conclusion']:<8} {r['commit']} {r['title']}")


if __name__ == "__main__":
    main()
