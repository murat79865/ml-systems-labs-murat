"""Step 7: PyTorch vs ONNX Runtime under the same protocol, with run-to-run variation.

Same model (Lab 7 baseline; ONNX export from Lab 8), same input image, batch 1, default threads of each runtime.
The full protocol (10 warm-up + 100 timed calls) is repeated 5 times per runtime, alternating the runtimes
(PT, ORT, PT, ORT, ...) so slow drifts (temperature, background load) hit both equally.

Decision: the difference is called real only if (a) the gap between the two runtimes' medians is larger than the
spread of run medians within each runtime (max - min over its 5 runs), (b) the bootstrap 95% confidence interval of
the difference of medians (10,000 resamples of the pooled calls) excludes 0, and (c) a two-sided Mann-Whitney U test
gives p < 0.01.

Outputs: results/compare.csv, results/compare.json, results/compare_raw.json, results/compare.png
"""

from __future__ import annotations

import numpy as np
import onnxruntime as ort
from scipy.stats import mannwhitneyu

from common import QUICK, RESULTS_DIR, load_baseline, ort_session, pause, set_seeds, summary, test_images, time_calls, write_csv, write_json

RUNS = 2 if QUICK else 5
BOOT = 2000 if QUICK else 10_000


def main() -> None:
    set_seeds()
    model = load_baseline()
    sess = ort_session()
    x = test_images(1)
    xn = x.numpy()
    fns = {"PyTorch": lambda: model(x), "ONNX Runtime": lambda: sess.run(None, {"input": xn})}
    raw = {k: [] for k in fns}
    rows = []
    for run in range(1, RUNS + 1):
        for name, fn in fns.items():
            ms = time_calls(fn)
            raw[name].append(ms)
            s = summary(ms)
            rows.append({"runtime": name, "run": run, **{k: round(v, 5) for k, v in s.items()}})
            print(f"run {run} {name:<13} p50 {s['p50_ms']:.4f} ms  p95 {s['p95_ms']:.4f}  p99 {s['p99_ms']:.4f}")
            pause()
    write_csv(RESULTS_DIR / "compare.csv", rows)

    pooled = {k: np.concatenate(v) for k, v in raw.items()}
    med = {k: float(np.median(v)) for k, v in pooled.items()}
    run_meds = {k: [float(np.median(r)) for r in v] for k, v in raw.items()}
    spread = {k: max(v) - min(v) for k, v in run_meds.items()}
    rng = np.random.default_rng(42)
    a, b = pooled["PyTorch"], pooled["ONNX Runtime"]
    diffs = np.array([np.median(rng.choice(a, a.size)) - np.median(rng.choice(b, b.size)) for _ in range(BOOT)])
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    u = mannwhitneyu(a, b, alternative="two-sided")
    gap = med["PyTorch"] - med["ONNX Runtime"]
    exceeds = abs(gap) > max(spread.values())
    ci_excl = not (lo <= 0 <= hi)
    res = {"runs_per_runtime": RUNS, "calls_per_run": len(raw["PyTorch"][0]), "median_ms": med,
           "run_medians_ms": run_meds, "run_to_run_spread_ms": spread,
           "cv_of_run_medians": {k: float(np.std(v, ddof=1) / np.mean(v)) if len(v) > 1 else None for k, v in run_meds.items()},
           "difference_of_medians_ms": gap, "speedup_ort_vs_pytorch": med["PyTorch"] / med["ONNX Runtime"],
           "bootstrap_ci95_ms": [float(lo), float(hi)], "mann_whitney_u": float(u.statistic), "p_value": float(u.pvalue),
           "gap_exceeds_run_to_run_spread": bool(exceeds), "ci_excludes_zero": bool(ci_excl),
           "significant": bool(exceeds and ci_excl and u.pvalue < 0.01), "onnxruntime": ort.__version__}
    write_json(RESULTS_DIR / "compare.json", res)
    write_json(RESULTS_DIR / "compare_raw.json", raw)
    print(f"median PyTorch {med['PyTorch']:.4f} ms vs ORT {med['ONNX Runtime']:.4f} ms; gap {gap:.4f} ms; "
          f"spread {spread}; CI [{lo:.4f}, {hi:.4f}]; p = {u.pvalue:.2e}; significant {res['significant']}")
    plot(raw, run_meds)


def plot(raw, run_meds) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE, INK, MUTED, GRID, SURFACE = "#2a78d6", "#eb6834", "#1f1f1d", "#6b6b66", "#e1e0d9", "#fcfcfb"
    fig, ax = plt.subplots(figsize=(9, 4.2), facecolor=SURFACE)
    pos, data, cols, labels = [], [], [], []
    for i in range(len(raw["PyTorch"])):
        for j, (name, col) in enumerate((("PyTorch", BLUE), ("ONNX Runtime", ORANGE))):
            pos.append(i * 3 + j)
            data.append(raw[name][i])
            cols.append(col)
            labels.append(f"{'PT' if name == 'PyTorch' else 'ORT'} {i + 1}")
    bp = ax.boxplot(data, positions=pos, widths=0.7, patch_artist=True, showfliers=False)
    for patch, c in zip(bp["boxes"], cols):
        patch.set_facecolor(c)
        patch.set_alpha(0.8)
    for m in bp["medians"]:
        m.set_color(INK)
    ax.set_xticks(pos, labels, fontsize=7)
    ax.set_ylabel("batch-1 latency (ms)", fontsize=9, color=MUTED)
    ax.set_title("PyTorch vs ONNX Runtime: 5 runs of 100 calls each (boxes: IQR, whiskers 1.5 IQR)", fontsize=10,
                 color=INK, loc="left")
    ax.set_facecolor(SURFACE)
    ax.grid(True, axis="y", color=GRID, lw=0.8)
    ax.tick_params(colors=MUTED, labelsize=8)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "compare.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    main()
