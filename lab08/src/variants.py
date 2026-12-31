"""Step 5: combine pruning / distillation with quantization and compare all deployment variants.

Variants: baseline (fp32), pruned (Lab 7 pruned_best, global magnitude pruning, fp32), distilled (Lab 7
student_kd, fp32), dynamic quant (baseline), static quant (baseline), pruned + static int8, distilled + static
int8, structured-pruned (50% filters) + static int8. Static quantization: FX mode, 500 random training images.
Size: the saved state_dict, raw and gzip-compressed (gzip exposes the zeros of the pruned model).
Latency: batch 1 median of 100 runs, batch 256 median of 20.

Deployment rules (applied to the measured table, see report; accuracy within 0.2 points of the best = tie):
  Cloud  - highest batch-256 throughput among the variants tied for the best accuracy (servers batch requests)
  Edge   - lowest batch-1 latency among variants within 1 accuracy point of the best (one request at a time)
  Mobile - smallest download (gzip size) among variants within 1 accuracy point of the best accuracy
  TinyML - smallest gzip size overall, must be int8 (integer arithmetic, ~256 KB flash)

Outputs: results/variants.csv, results/deployment.json, results/variants.png
"""

from __future__ import annotations

import torch

from common import (MODELS_DIR, RESULTS_DIR, calibration_set, count_params, dynamic_quantize, evaluate, latency,
                    load_data, load_lab07, read_json, set_backend, set_seeds, size_kb, static_quantize, write_csv,
                    write_json)


def main() -> None:
    set_seeds()
    engine = set_backend()
    data = load_data()
    x, y = data["x_test"], data["y_test"]
    calib = calibration_set(data["x_train"])
    base, _ = load_lab07("baseline")
    pruned, pmeta = load_lab07("pruned_best")
    student, _ = load_lab07("student_kd")
    struct, _ = load_lab07("structured_p50")
    nz = int(sum((p != 0).sum() for p in pruned.parameters()))
    variants = [
        ("baseline", "fp32", base, count_params(base)),
        (f"pruned (global {pmeta['sparsity']:.0%} sparse)", "fp32", pruned, nz),
        ("distilled student", "fp32", student, count_params(student)),
        ("dynamic quant", "int8 Linear", dynamic_quantize(base), count_params(base)),
        ("static quant", "int8", static_quantize(base, calib, engine), count_params(base)),
        ("pruned + quant", "int8", static_quantize(pruned, calib, engine), nz),
        ("distilled + quant", "int8", static_quantize(student, calib, engine), count_params(student)),
        ("structured 50% + quant", "int8", static_quantize(struct, calib, engine), count_params(struct)),
    ]
    torch.save(variants[6][2].state_dict(), MODELS_DIR / "student_kd_static_int8.pt")
    torch.save(variants[5][2].state_dict(), MODELS_DIR / "pruned_static_int8.pt")
    rows = []
    for name, prec, m, n_eff in variants:
        acc = evaluate(m, x, y)
        lat = latency(m, x)
        sz = size_kb(m)
        rows.append({"variant": name, "precision": prec, "effective_params": n_eff, "test_acc": round(acc, 4),
                     "size_kb": round(sz["size_kb"], 1), "gzip_kb": round(sz["gzip_kb"], 1),
                     "b1_median_ms": round(lat["b1_median_ms"], 4), "b256_median_ms": round(lat["b256_median_ms"], 3),
                     "throughput_img_s": round(lat["throughput_img_s"])})
        print(f"{name:<28} {prec:<12} acc {acc:.4f}  size {sz['size_kb']:7.0f} KB (gzip {sz['gzip_kb']:6.0f})  "
              f"b1 {lat['b1_median_ms']:.3f} ms  {lat['throughput_img_s']:.0f} img/s")
    write_csv(RESULTS_DIR / "variants.csv", rows)
    write_json(RESULTS_DIR / "deployment.json", choose(rows))
    plot(rows)


def choose(rows) -> dict:
    """Accuracy differences below 0.2 points are treated as ties (they are within run-to-run noise of fine-tuning)."""
    best_acc = max(r["test_acc"] for r in rows)
    near = [r for r in rows if r["test_acc"] >= best_acc - 0.002]
    within1 = [r for r in rows if r["test_acc"] >= best_acc - 0.01]
    cloud = max(near, key=lambda r: r["throughput_img_s"])
    edge = min(within1, key=lambda r: r["b1_median_ms"])
    mobile = min(within1, key=lambda r: (r["gzip_kb"], r["b1_median_ms"]))
    tiny_pool = [r for r in rows if r["precision"] == "int8"] or rows
    tiny = min(tiny_pool, key=lambda r: (r["gzip_kb"], -r["test_acc"]))
    return {"Cloud": cloud, "Edge": edge, "Mobile": mobile, "TinyML": tiny,
            "rules": {"best_accuracy": best_acc, "tie_floor": best_acc - 0.002, "one_point_floor": best_acc - 0.01}}


def plot(rows) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    INK, MUTED, GRID, SURFACE = "#1f1f1d", "#6b6b66", "#e1e0d9", "#fcfcfb"
    cols = {"fp32": "#2a78d6", "int8 Linear": "#7d5fd1", "int8": "#eb6834"}
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), facecolor=SURFACE)
    for ax, key, xl in ((axes[0], "b1_median_ms", "batch-1 latency (ms, median)"),
                        (axes[1], "gzip_kb", "size on disk, gzip (KB, log scale)")):
        for r in rows:
            ax.scatter(r[key], r["test_acc"], s=55, color=cols[r["precision"]], zorder=3)
            ax.annotate(r["variant"], (r[key], r["test_acc"]), fontsize=7, color=INK, xytext=(4, 3),
                        textcoords="offset points")
        ax.set_xlabel(xl, fontsize=9, color=MUTED)
        ax.set_ylabel("test accuracy", fontsize=9, color=MUTED)
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, lw=0.8)
        ax.tick_params(colors=MUTED, labelsize=8)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    axes[1].set_xscale("log")
    axes[0].set_title("Accuracy vs latency", fontsize=10, color=INK, loc="left")
    axes[1].set_title("Accuracy vs size (blue fp32, purple dynamic int8, orange static int8)", fontsize=10,
                      color=INK, loc="left")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "variants.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    main()
