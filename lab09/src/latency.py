"""Step 2: single-sample latency (PyTorch, fp32 baseline) - p50/p95/p99, histogram, cold-start effects.

Steady state: protocol (10 warm-up + 100 timed calls, batch 1, fixed real test image).
Cold start: 10 fresh Python processes; each loads the model and times its first 20 calls with no warm-up,
so the cost of the first call(s) (lazy initialisation of the kernels, memory allocation, caches, clock ramp-up)
is visible and kept out of the steady-state numbers. Process start + import + model load time is recorded too.

Outputs: results/conditions.json, results/latency.json, results/latency_raw.json, results/cold_start.csv,
         results/latency_hist.png, results/cold_start.png
"""

from __future__ import annotations

import json
import subprocess
import sys
import time

T_START = time.perf_counter()

from common import (QUICK, RESULTS_DIR, REPS, WARMUP, conditions, load_baseline, pause, set_seeds, summary,  # noqa: E402
                    test_images, time_calls, write_csv, write_json)

COLD_PROCS = 3 if QUICK else 10
COLD_CALLS = 20


def cold_child() -> None:
    import torch

    t_import = time.perf_counter() - T_START
    model = load_baseline()
    x = test_images(1)
    t_ready = time.perf_counter() - T_START
    calls = []
    with torch.inference_mode():
        for _ in range(COLD_CALLS):
            t0 = time.perf_counter()
            model(x)
            calls.append((time.perf_counter() - t0) * 1000)
    print(json.dumps({"startup_s": t_ready, "import_s": t_import, "calls_ms": calls}))


def main() -> None:
    write_json(RESULTS_DIR / "conditions.json", conditions())
    set_seeds()
    model = load_baseline()
    x = test_images(1)
    ms = time_calls(lambda: model(x))
    s = summary(ms)
    write_json(RESULTS_DIR / "latency.json", {"workload": "batch 1, fp32 baseline, PyTorch eager", "warmup": WARMUP,
                                              "reps": REPS, **s})
    print(f"steady state: p50 {s['p50_ms']:.3f} ms  p95 {s['p95_ms']:.3f}  p99 {s['p99_ms']:.3f}  (n={s['n']})")
    pause()
    cold = []
    for i in range(COLD_PROCS):
        out = subprocess.run([sys.executable, __file__, "--cold"], capture_output=True, text=True, check=True).stdout
        d = json.loads(out.strip().splitlines()[-1])
        cold.append(d)
        print(f"cold process {i + 1}: start-up {d['startup_s']:.2f} s, first call {d['calls_ms'][0]:.2f} ms, "
              f"call 2 {d['calls_ms'][1]:.3f} ms, call 20 {d['calls_ms'][-1]:.3f} ms")
    rows = []
    for j in range(COLD_CALLS):
        vals = [c["calls_ms"][j] for c in cold]
        rows.append({"call": j + 1, "median_ms": round(float(np.median(vals)), 4), "min_ms": round(min(vals), 4),
                     "max_ms": round(max(vals), 4)})
    write_csv(RESULTS_DIR / "cold_start.csv", rows)
    write_json(RESULTS_DIR / "latency_raw.json", {"steady_ms": ms, "cold": cold})
    plots(ms, s, rows, cold)


def plots(ms, s, rows, cold) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE, AQUA, INK, MUTED, GRID, SURFACE = "#2a78d6", "#eb6834", "#1baf7a", "#1f1f1d", "#6b6b66", "#e1e0d9", "#fcfcfb"
    fig, ax = plt.subplots(figsize=(8, 4), facecolor=SURFACE)
    ax.hist(ms, bins=40, color=BLUE, alpha=0.9)
    for key, col in (("p50_ms", INK), ("p95_ms", ORANGE), ("p99_ms", AQUA)):
        ax.axvline(s[key], color=col, lw=1.6, ls="--", label=f"{key[:3]} = {s[key]:.3f} ms")
    ax.set_title(f"Batch-1 latency, steady state ({s['n']} calls after {WARMUP} warm-up calls)", fontsize=10,
                 color=INK, loc="left")
    ax.set_xlabel("latency (ms)", fontsize=9, color=MUTED)
    ax.set_ylabel("calls", fontsize=9, color=MUTED)
    ax.legend(fontsize=8, frameon=False)
    style(ax, GRID, MUTED, SURFACE)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "latency_hist.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4), facecolor=SURFACE)
    for c in cold:
        ax.plot(range(1, len(c["calls_ms"]) + 1), c["calls_ms"], color=MUTED, alpha=0.35, lw=1)
    ax.plot([r["call"] for r in rows], [r["median_ms"] for r in rows], "-o", color=ORANGE, lw=2, ms=4,
            label="median over fresh processes")
    ax.axhline(s["p50_ms"], color=BLUE, ls="--", lw=1.5, label=f"steady-state p50 {s['p50_ms']:.3f} ms")
    ax.set_yscale("log")
    ax.set_title("Cold start: the first calls of a fresh process", fontsize=10, color=INK, loc="left")
    ax.set_xlabel("call number in a new process (no warm-up)", fontsize=9, color=MUTED)
    ax.set_ylabel("latency (ms, log)", fontsize=9, color=MUTED)
    ax.legend(fontsize=8, frameon=False)
    style(ax, GRID, MUTED, SURFACE)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "cold_start.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def style(ax, GRID, MUTED, SURFACE):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


import numpy as np  # noqa: E402

if __name__ == "__main__":
    if "--cold" in sys.argv:
        cold_child()
    else:
        main()
