"""Steps 3 and 4: throughput against batch size, and speed-up against CPU thread count.

Step 3: batch sizes [1, 2, 4, 8, 16, 32, 64, 128]; each: 10 warm-up + 100 timed calls (50 for batch > 16);
throughput = batch / median latency. "Stops improving" = the smallest batch that reaches 95% of the best throughput.
Step 4: torch.set_num_threads(n) for n in [1, 2, 4, 8, max (logical CPUs)]; workload batch 64; speed-up =
median time with 1 thread / median time with n threads, compared with ideal linear speed-up.

Outputs: results/throughput.csv, results/threads.csv, results/scaling_raw.json, results/throughput.png,
         results/threads.png
"""

from __future__ import annotations

import os
import statistics

import torch

from common import QUICK, REPS, RESULTS_DIR, load_baseline, pause, read_json, set_seeds, test_images, time_calls, write_csv, write_json

BATCHES = [1, 2, 4, 8, 16, 32, 64, 128]
THREAD_BATCH = 64


def main() -> None:
    set_seeds()
    model = load_baseline()
    x = test_images(128)
    default_threads = torch.get_num_threads()
    raw = {"throughput": {}, "threads": {}}
    rows = []
    for bs in BATCHES:
        xb = x[:bs]
        ms = time_calls(lambda: model(xb), reps=REPS if bs <= 16 else max(10, REPS // 2))
        med = statistics.median(ms)
        raw["throughput"][bs] = ms
        rows.append({"batch": bs, "median_ms": round(med, 4), "ms_per_image": round(med / bs, 5),
                     "throughput_img_s": round(bs / (med / 1000), 1), "runs": len(ms)})
        print(f"batch {bs:>3}: {med:8.3f} ms  {bs / (med / 1000):9.0f} img/s")
        pause()
    best = max(r["throughput_img_s"] for r in rows)
    knee = next(r["batch"] for r in rows if r["throughput_img_s"] >= 0.95 * best)
    for r in rows:
        r["fraction_of_best"] = round(r["throughput_img_s"] / best, 3)
    write_csv(RESULTS_DIR / "throughput.csv", rows)

    logical = os.cpu_count() or 1
    counts = sorted({n for n in (1, 2, 4, 8, logical) if n <= logical})
    trows = []
    xb = x[:THREAD_BATCH]
    for n in counts:
        torch.set_num_threads(n)
        ms = time_calls(lambda: model(xb), reps=max(10, REPS // 2))
        raw["threads"][n] = ms
        trows.append({"threads": n, "median_ms": round(statistics.median(ms), 4)})
        print(f"threads {n:>2}: {statistics.median(ms):8.3f} ms (batch {THREAD_BATCH})")
        pause()
    torch.set_num_threads(default_threads)
    t1 = trows[0]["median_ms"]
    for r in trows:
        r["speedup"] = round(t1 / r["median_ms"], 3)
        r["ideal_speedup"] = r["threads"]
        r["parallel_efficiency"] = round(t1 / r["median_ms"] / r["threads"], 3)
    write_csv(RESULTS_DIR / "threads.csv", trows)
    write_json(RESULTS_DIR / "scaling_raw.json", {"default_threads": default_threads, "knee_batch": knee,
                                                  "best_throughput": best, **raw})
    plots(rows, trows, knee)


def plots(rows, trows, knee) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE, INK, MUTED, GRID, SURFACE = "#2a78d6", "#eb6834", "#1f1f1d", "#6b6b66", "#e1e0d9", "#fcfcfb"
    cond = read_json(RESULTS_DIR / "conditions.json") if (RESULTS_DIR / "conditions.json").exists() else {}
    fig, ax = plt.subplots(figsize=(8, 4), facecolor=SURFACE)
    ax.plot([r["batch"] for r in rows], [r["throughput_img_s"] for r in rows], "-o", color=BLUE, lw=2, ms=5)
    ax.axvline(knee, color=ORANGE, ls="--", lw=1.4, label=f"reaches 95% of best at batch {knee}")
    ax.set_xscale("log", base=2)
    ax.set_xticks([r["batch"] for r in rows], [str(r["batch"]) for r in rows])
    ax.set_title("Throughput vs batch size (fp32 baseline, PyTorch)", fontsize=10, color=INK, loc="left")
    ax.set_xlabel("batch size", fontsize=9, color=MUTED)
    ax.set_ylabel("images / second", fontsize=9, color=MUTED)
    ax.legend(fontsize=8, frameon=False)
    style(ax, GRID, MUTED, SURFACE)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "throughput.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4), facecolor=SURFACE)
    n = [r["threads"] for r in trows]
    ax.plot(n, n, "--", color=MUTED, lw=1.4, label="ideal linear speed-up")
    ax.plot(n, [r["speedup"] for r in trows], "-o", color=BLUE, lw=2, ms=5, label="measured")
    if cond.get("physical_cores"):
        ax.axvline(cond["physical_cores"], color=ORANGE, ls=":", lw=1.4, label=f"{cond['physical_cores']} physical cores")
    ax.set_title(f"Speed-up vs CPU threads (batch {THREAD_BATCH})", fontsize=10, color=INK, loc="left")
    ax.set_xlabel("threads", fontsize=9, color=MUTED)
    ax.set_ylabel("speed-up vs 1 thread", fontsize=9, color=MUTED)
    ax.set_xticks(n)
    ax.legend(fontsize=8, frameon=False)
    style(ax, GRID, MUTED, SURFACE)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "threads.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def style(ax, GRID, MUTED, SURFACE):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)


if __name__ == "__main__":
    main()
