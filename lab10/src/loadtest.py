"""Step 4: load test with Locust at concurrency [1, 10, 50, 100] and comparison with offline latency.

The service runs as a real HTTP server (uvicorn, 1 worker, port 8010) in a separate process; request logs of the load
test go to logs_loadtest/ (not committed). For each concurrency: Locust headless, N users spawned at once, no think
time, 30 s; p50/p95/p99 and requests/s from Locust's aggregated statistics.
Offline reference (same machine): the same ONNX model called in-process with the Lab 9 protocol (10 warm-up +
100 calls), plus the Lab 9 offline numbers of the baseline (PyTorch and ONNX Runtime).

Outputs: results/loadtest.csv, results/loadtest.json, results/locust_u{N}_stats.csv, results/loadtest.png
"""

from __future__ import annotations

import csv
import json
import os
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = LAB_DIR.parent
RESULTS = LAB_DIR / "results"
QUICK = os.environ.get("LAB10_QUICK") == "1"
USERS = [1, 10, 50, 100]
DURATION = "8s" if QUICK else "30s"
PORT = 8010


def wait_ready(url: str, timeout: float = 60) -> None:
    t0 = time.time()
    while time.time() - t0 < timeout:
        try:
            with urllib.request.urlopen(url, timeout=2) as r:
                if json.loads(r.read())["model_loaded"]:
                    return
        except Exception:
            time.sleep(0.5)
    raise RuntimeError("service did not start")


def offline() -> dict:
    sys.path.insert(0, str(LAB_DIR))
    import onnxruntime as ort

    from app.preprocess import normalise

    meta = json.loads((LAB_DIR / "model" / "model_meta.json").read_text(encoding="utf-8"))
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(LAB_DIR / "model" / meta["file"]), so, providers=["CPUExecutionProvider"])
    d = np.load(LAB_DIR / "tests" / "data" / "fixed_1000.npz")
    x = normalise(d["images"][0].astype("float32") / 255.0)
    for _ in range(10):
        sess.run(None, {"input": x})
    ts = []
    for _ in range(100):
        t0 = time.perf_counter()
        sess.run(None, {"input": x})
        ts.append((time.perf_counter() - t0) * 1000)
    return {"p50_ms": float(np.percentile(ts, 50)), "p95_ms": float(np.percentile(ts, 95)),
            "p99_ms": float(np.percentile(ts, 99))}


def main() -> None:
    RESULTS.mkdir(exist_ok=True)
    env = dict(os.environ, LAB10_LOG_DIR=str(LAB_DIR / "logs_loadtest"))
    server = subprocess.Popen([sys.executable, "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", str(PORT),
                               "--workers", "1", "--log-level", "warning"], cwd=LAB_DIR, env=env)
    rows = []
    try:
        wait_ready(f"http://127.0.0.1:{PORT}/health")
        for u in USERS:
            prefix = RESULTS / f"locust_u{u}"
            cmd = [sys.executable, "-m", "locust", "-f", str(LAB_DIR / "src" / "locustfile.py"), "--headless",
                   "-u", str(u), "-r", str(u), "-t", DURATION, "--host", f"http://127.0.0.1:{PORT}",
                   "--csv", str(prefix), "--only-summary", "--loglevel", "WARNING"]
            subprocess.run(cmd, check=True, cwd=LAB_DIR)
            with open(f"{prefix}_stats.csv", encoding="utf-8") as f:
                agg = next(r for r in csv.DictReader(f) if r["Name"] == "Aggregated")
            rows.append({"users": u, "requests": int(agg["Request Count"]), "failures": int(agg["Failure Count"]),
                         "requests_per_s": round(float(agg["Requests/s"]), 1), "p50_ms": float(agg["50%"]),
                         "p95_ms": float(agg["95%"]), "p99_ms": float(agg["99%"]),
                         "mean_ms": round(float(agg["Average Response Time"]), 2)})
            print(f"{u:>3} users: {rows[-1]['requests_per_s']:7.1f} req/s  p50 {rows[-1]['p50_ms']:.0f} ms  "
                  f"p95 {rows[-1]['p95_ms']:.0f} ms  p99 {rows[-1]['p99_ms']:.0f} ms  failures {rows[-1]['failures']}")
            for extra in ("_stats_history.csv", "_failures.csv", "_exceptions.csv"):
                Path(f"{prefix}{extra}").unlink(missing_ok=True)
            time.sleep(2)
    finally:
        server.terminate()
        try:
            server.wait(timeout=10)
        except subprocess.TimeoutExpired:
            server.kill()
    off = offline()
    lab9 = {}
    p9 = REPO_DIR / "lab09" / "results" / "compare.json"
    if p9.exists():
        c = json.loads(p9.read_text(encoding="utf-8"))
        lab9 = {"baseline_pytorch_p50_ms": c["median_ms"]["PyTorch"], "baseline_ort_p50_ms": c["median_ms"]["ONNX Runtime"]}
    l9 = REPO_DIR / "lab09" / "results" / "latency.json"
    if l9.exists():
        j = json.loads(l9.read_text(encoding="utf-8"))
        lab9.update({"baseline_pytorch_p95_ms": j["p95_ms"], "baseline_pytorch_p99_ms": j["p99_ms"]})
    with open(RESULTS / "loadtest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (RESULTS / "loadtest.json").write_text(json.dumps({"duration": DURATION, "server": "uvicorn, 1 worker",
                                                      "offline_same_model": off, "lab09": lab9, "rows": rows},
                                                     indent=2), encoding="utf-8")
    plot(rows, off)


def plot(rows, off) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE, AQUA, INK, MUTED, GRID, SURFACE = "#2a78d6", "#eb6834", "#1baf7a", "#1f1f1d", "#6b6b66", "#e1e0d9", "#fcfcfb"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), facecolor=SURFACE)
    u = [r["users"] for r in rows]
    ax = axes[0]
    for key, col in (("p50_ms", BLUE), ("p95_ms", ORANGE), ("p99_ms", AQUA)):
        ax.plot(u, [r[key] for r in rows], "-o", color=col, lw=2, ms=5, label=key[:3])
    ax.axhline(off["p50_ms"], color=MUTED, ls="--", lw=1.2, label=f"offline p50 {off['p50_ms']:.2f} ms")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xticks(u, [str(x) for x in u])
    ax.set_title("Online latency vs concurrency (Locust)", fontsize=10, color=INK, loc="left")
    ax.set_xlabel("concurrent users", fontsize=9, color=MUTED)
    ax.set_ylabel("ms (log)", fontsize=9, color=MUTED)
    ax.legend(fontsize=8, frameon=False)
    ax = axes[1]
    ax.plot(u, [r["requests_per_s"] for r in rows], "-o", color=BLUE, lw=2, ms=5)
    ax.set_xscale("log")
    ax.set_xticks(u, [str(x) for x in u])
    ax.set_title("Throughput", fontsize=10, color=INK, loc="left")
    ax.set_xlabel("concurrent users", fontsize=9, color=MUTED)
    ax.set_ylabel("requests / s", fontsize=9, color=MUTED)
    for a in axes:
        a.set_facecolor(SURFACE)
        a.grid(True, which="both", color=GRID, lw=0.6)
        a.tick_params(colors=MUTED, labelsize=8)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / "loadtest.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    main()
