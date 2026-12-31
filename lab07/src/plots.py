"""Figures for Lab 7: sparsity curves, latency/size, distillation curves, accuracy vs cost."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import RESULTS_DIR, read_csv, read_json

BLUE, ORANGE, AQUA, PURPLE = "#2a78d6", "#eb6834", "#1baf7a", "#7d5fd1"
INK, MUTED, GRID, AXIS, SURFACE = "#1f1f1d", "#6b6b66", "#e1e0d9", "#c3c2b7", "#fcfcfb"


def style(ax, title, xlabel, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, fontsize=10, color=INK, loc="left")
    ax.set_xlabel(xlabel, fontsize=9, color=MUTED)
    ax.set_ylabel(ylabel, fontsize=9, color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)


def sparsity_curves() -> None:
    un = read_csv(RESULTS_DIR / "unstructured.csv")
    st = read_csv(RESULTS_DIR / "structured.csv")
    base = read_json(RESULTS_DIR / "baseline.json")["test_acc"]
    fig, ax = plt.subplots(figsize=(8, 4.6), facecolor=SURFACE)
    for scope, col, lab in (("global", BLUE, "Global magnitude"), ("layer", ORANGE, "Per-layer magnitude")):
        r = [x for x in un if x["scope"] == scope]
        s = [float(x["actual_sparsity"]) for x in r]
        ax.plot(s, [float(x["acc_after_finetune"]) for x in r], "-o", color=col, lw=2, ms=5,
                label=f"{lab} (after 3-epoch fine-tune)")
        ax.plot(s, [float(x["acc_before_finetune"]) for x in r], "--", color=col, lw=1.2, alpha=0.7,
                label=f"{lab} (before fine-tune)")
    xs = [0.0] + [float(x["params_removed_fraction"]) for x in st]
    ax.plot(xs, [base] + [float(x["acc_after_finetune"]) for x in st], "-s", color=AQUA, lw=2, ms=5,
            label="Structured: filters removed by L2 norm (after fine-tune)")
    ax.plot(xs, [base] + [float(x["acc_before_finetune"]) for x in st], ":", color=AQUA, lw=1.2,
            label="Structured (before fine-tune)")
    ax.axhline(base, color=MUTED, lw=1, ls="-.")
    ax.text(0.01, base + 0.003, f"baseline {base:.4f}", color=MUTED, fontsize=8)
    lo = min(0.7, min(float(x["acc_after_finetune"]) for x in un) - 0.02)
    ax.set_ylim(max(0.0, lo), min(1.0, base + 0.03))
    style(ax, "Test accuracy vs sparsity (fraction of weights / parameters removed)", "sparsity", "test accuracy")
    ax.legend(fontsize=7.5, frameon=False, loc="lower left")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "sparsity_curves.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def latency_size() -> None:
    rows = read_csv(RESULTS_DIR / "latency_size.csv")
    names = [r["model"] for r in rows]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), facecolor=SURFACE)
    cols = [BLUE if r["kind"] == "baseline" else ORANGE if "unstructured" in r["kind"] else AQUA for r in rows]
    axes[0].barh(names, [float(r["b1_median_ms"]) for r in rows], color=cols)
    axes[0].invert_yaxis()
    style(axes[0], "Batch-1 latency (median of 100 runs)", "ms", "")
    import numpy as np

    y = np.arange(len(rows))
    h = 0.27
    axes[1].barh(y - h, [float(r["dense_kb"]) for r in rows], h, color=BLUE, label="dense fp32")
    axes[1].barh(y, [float(r["sparse_csr_kb"]) for r in rows], h, color=ORANGE, label="sparse CSR")
    axes[1].barh(y + h, [float(r["gzip_kb"]) for r in rows], h, color=PURPLE, label="dense + gzip")
    axes[1].set_yticks(y, names)
    axes[1].invert_yaxis()
    style(axes[1], "Size on disk", "KB", "")
    axes[1].legend(fontsize=8, frameon=False)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "latency_size.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def distillation() -> None:
    h = read_csv(RESULTS_DIR / "distillation_history.csv")
    d = {r["model"]: r for r in read_csv(RESULTS_DIR / "distillation.csv")}
    fig, ax = plt.subplots(figsize=(8, 4.2), facecolor=SURFACE)
    for name, col, lab in (("student_plain", ORANGE, "student, labels only"),
                           ("student_kd", BLUE, "student, distilled (T=4, alpha=0.5)")):
        r = [x for x in h if x["model"] == name]
        ax.plot([int(x["epoch"]) for x in r], [float(x["val_acc"]) for x in r], "-o", color=col, lw=2, ms=4,
                label=f"{lab}: test {float(d[name]['test_acc']):.4f}")
    t = float(d["teacher (baseline)"]["test_acc"])
    ax.axhline(t, color=MUTED, ls="-.", lw=1)
    ax.text(1, t + 0.002, f"teacher test {t:.4f}", color=MUTED, fontsize=8)
    style(ax, "Validation accuracy per epoch - plain vs distilled student (99,550 parameters)", "epoch",
          "validation accuracy")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "distillation.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


def main() -> None:
    sparsity_curves()
    latency_size()
    distillation()
    print("plots written")


if __name__ == "__main__":
    main()
