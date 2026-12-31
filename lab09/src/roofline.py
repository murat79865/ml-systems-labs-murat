"""Step 5: roofline-style experiment.

  * Matrix multiplication C = A @ B (fp32, n x n) for n in [128, 256, 512, 1024, 2048]:
    achieved FLOP/s = 2 n^3 / t; arithmetic intensity (minimum traffic: read A, B, write C) = 2 n^3 / (3 * 4 n^2) = n/6 FLOP/byte.
  * Element-wise add c = a + b (fp32, preallocated output) for N from 2^16 to 2^26 elements:
    achieved bandwidth = 3 * 4 * N / t (read a, b; write c); arithmetic intensity = N / (12 N) = 1/12 FLOP/byte.
  * Peaks: published values for this CPU (configs/cpu_peaks.yaml, Intel ARK). Ridge point = peak FLOP/s / peak
    bandwidth. A workload whose intensity is left of the ridge is memory-bound, right of it compute-bound.
  * Also the model itself: the Lab 7 baseline at batch 1 and 128 (2 x MACs / time; minimum traffic = weights read
    once + input + every activation written and read once).
Each timing: warm-up, then median of repeated calls (repetitions scaled so each size runs long enough).

Outputs: results/roofline.csv, results/roofline.json, results/roofline.png
"""

from __future__ import annotations

import statistics
import time

import torch

from common import QUICK, RESULTS_DIR, load_baseline, pause, peak_specs, set_seeds, test_images, write_csv, write_json

MATMUL_N = [128, 256, 512, 1024, 2048]
ADD_LOG2 = [16, 18, 20, 22, 24, 26]
BASELINE_MACS = 4_782_264          # Lab 7, per image
BASELINE_WEIGHT_BYTES = 962_926 * 4
# activations of one image: conv1 (+ReLU) 2 x 25,088, pool 6,272, conv2 (+ReLU) 2 x 12,544, pool 3,136,
# fc1 (+ReLU) 2 x 300, fc2 10 floats; each is written once and read once
ACT_FLOATS = 85_282


def timed(fn, min_total_s: float) -> tuple[float, int]:
    fn()
    t0 = time.perf_counter()
    fn()
    one = max(time.perf_counter() - t0, 1e-6)
    reps = int(min(200, max(5, min_total_s / one)))
    if QUICK:
        reps = min(reps, 5)
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return statistics.median(ts), reps


def main() -> None:
    set_seeds()
    peak = peak_specs()
    peak_flops = peak["peak_gflops_base"] * 1e9
    peak_bw = peak["mem_bw_gbs"] * 1e9
    ridge = peak_flops / peak_bw
    rows = []
    with torch.inference_mode():
        for n in MATMUL_N:
            a, b = torch.randn(n, n), torch.randn(n, n)
            c = torch.empty(n, n)
            t, reps = timed(lambda: torch.matmul(a, b, out=c), 0.5 if QUICK else 2.0)
            flops = 2 * n ** 3 / t
            ai = n / 6
            rows.append({"workload": f"matmul n={n}", "kind": "matmul", "size": n, "seconds": t, "reps": reps,
                         "gflops": flops / 1e9, "gbs": 3 * 4 * n * n / t / 1e9, "intensity_flop_per_byte": ai,
                         "fraction_of_peak_flops": flops / peak_flops,
                         "bound": "compute" if ai > ridge else "memory"})
            print(f"matmul {n:>5}: {t * 1000:9.3f} ms  {flops / 1e9:8.1f} GFLOP/s  ({flops / peak_flops:.0%} of peak)")
            pause()
        for k in ADD_LOG2:
            N = 2 ** k
            a, b = torch.randn(N), torch.randn(N)
            c = torch.empty(N)
            t, reps = timed(lambda: torch.add(a, b, out=c), 0.5 if QUICK else 1.5)
            bw = 3 * 4 * N / t
            rows.append({"workload": f"add N=2^{k}", "kind": "add", "size": N, "seconds": t, "reps": reps,
                         "gflops": N / t / 1e9, "gbs": bw / 1e9, "intensity_flop_per_byte": 1 / 12,
                         "fraction_of_peak_bw": bw / peak_bw, "working_set_mb": 3 * 4 * N / 1024**2,
                         "bound": "memory" if 1 / 12 < ridge else "compute"})
            print(f"add 2^{k:<2} ({3 * 4 * N / 1024**2:8.2f} MB): {t * 1e6:10.1f} us  {bw / 1e9:7.1f} GB/s")
            pause()
        model = load_baseline()
        for bs in (1, 128):
            x = test_images(bs)
            t, reps = timed(lambda: model(x), 0.5 if QUICK else 2.0)
            flops = 2 * BASELINE_MACS * bs
            traffic = BASELINE_WEIGHT_BYTES + bs * 4 * (784 + 2 * ACT_FLOATS)   # weights once + input + activations
            ai = flops / traffic
            rows.append({"workload": f"CNN baseline batch {bs}", "kind": "model", "size": bs, "seconds": t, "reps": reps,
                         "gflops": flops / t / 1e9, "gbs": traffic / t / 1e9, "intensity_flop_per_byte": ai,
                         "fraction_of_peak_flops": flops / t / peak_flops,
                         "bound": "compute" if ai > ridge else "memory"})
            print(f"CNN batch {bs:>3}: {flops / t / 1e9:7.1f} GFLOP/s, intensity {ai:.1f} FLOP/B")
    write_csv(RESULTS_DIR / "roofline.csv", rows)
    write_json(RESULTS_DIR / "roofline.json", {"peak": peak, "ridge_flop_per_byte": ridge})
    plot(rows, peak_flops, peak_bw, ridge, peak)


def plot(rows, peak_flops, peak_bw, ridge, peak) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    BLUE, ORANGE, AQUA, INK, MUTED, GRID, SURFACE = "#2a78d6", "#eb6834", "#1baf7a", "#1f1f1d", "#6b6b66", "#e1e0d9", "#fcfcfb"
    fig, ax = plt.subplots(figsize=(8.5, 5), facecolor=SURFACE)
    ai = np.logspace(-2, 3, 200)
    ax.loglog(ai, np.minimum(peak_flops, ai * peak_bw) / 1e9, color=INK, lw=2,
              label=f"roofline: {peak_flops / 1e9:.0f} GFLOP/s, {peak_bw / 1e9:.1f} GB/s")
    ax.axvline(ridge, color=MUTED, ls=":", lw=1.2)
    ax.text(ridge * 1.1, peak_flops / 1e9 * 0.05, f"ridge {ridge:.1f} FLOP/B", color=MUTED, fontsize=8)
    for kind, col, mk, lab in (("matmul", BLUE, "o", "matmul n x n"), ("add", ORANGE, "s", "element-wise add"),
                               ("model", AQUA, "^", "CNN baseline")):
        r = [x for x in rows if x["kind"] == kind]
        ax.scatter([x["intensity_flop_per_byte"] for x in r], [x["gflops"] for x in r], color=col, marker=mk, s=45,
                   zorder=3, label=lab)
        for x in r:
            lab2 = str(x["size"]) if kind == "matmul" else (f"2^{int(np.log2(x['size']))}" if kind == "add" else f"b{x['size']}")
            ax.annotate(lab2, (x["intensity_flop_per_byte"], x["gflops"]), fontsize=7, color=MUTED, xytext=(4, 3),
                        textcoords="offset points")
    ax.set_xlabel("arithmetic intensity (FLOP / byte)", fontsize=9, color=MUTED)
    ax.set_ylabel("achieved GFLOP/s", fontsize=9, color=MUTED)
    ax.set_title(f"Roofline - {peak['cpu']}", fontsize=10, color=INK, loc="left")
    ax.set_facecolor(SURFACE)
    ax.grid(True, which="both", color=GRID, lw=0.6)
    ax.tick_params(colors=MUTED, labelsize=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "roofline.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    main()
