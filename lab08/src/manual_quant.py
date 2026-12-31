"""Step 1: quantize weight tensors by hand (NumPy only) and measure the reconstruction error.

Symmetric quantization, zero-point 0, b bits:  qmax = 2^(b-1) - 1   (127 for int8, 7 for 4-bit, 1 for 2-bit)
    scale s = max(|W|) / qmax        q = clip(round(W / s), -qmax, qmax)        W_hat = q * s
Per-tensor: one scale for the whole tensor. Per-channel: one scale per output channel (row of fc1, filter of
conv2). Error metrics: MSE, max |error|, SQNR = 10 log10(sum W^2 / sum (W - W_hat)^2).
Tensors: fc1.weight (300 x 3136, 97.7% of the baseline's parameters) and conv2.weight (64 x 32 x 3 x 3).
Effect on the model: every weight tensor of the baseline replaced by its de-quantized version (weights only,
activations stay fp32) and the test accuracy measured for each bit width and scaling.

Outputs: results/manual_quant.csv, results/manual_quant_accuracy.csv, results/manual_quant_example.csv,
         results/manual_quant.png
"""

from __future__ import annotations

import numpy as np
import torch

from common import RESULTS_DIR, evaluate, load_data, load_lab07, write_csv, write_json

BITS = [8, 4, 2]


def quantize(w: np.ndarray, bits: int, per_channel: bool):
    qmax = 2 ** (bits - 1) - 1
    if per_channel:
        amax = np.abs(w.reshape(w.shape[0], -1)).max(axis=1)
        scale = (amax / qmax).reshape((-1,) + (1,) * (w.ndim - 1))
    else:
        scale = np.array(np.abs(w).max() / qmax)
    scale = np.where(scale == 0, 1.0, scale)
    q = np.clip(np.round(w / scale), -qmax, qmax).astype(np.int8)
    return q, scale, q.astype(np.float32) * scale


def metrics(w, w_hat) -> dict:
    err = w - w_hat
    return {"mse": float(np.mean(err ** 2)), "max_abs_err": float(np.abs(err).max()),
            "sqnr_db": float(10 * np.log10(np.sum(w ** 2) / max(np.sum(err ** 2), 1e-30)))}


def main() -> None:
    base, _ = load_lab07("baseline")
    tensors = {"fc1.weight": base[7].weight.detach().numpy().astype(np.float32),
               "conv2.weight": base[3].weight.detach().numpy().astype(np.float32)}
    rows = []
    for tname, w in tensors.items():
        for bits in BITS:
            for pc in (False, True):
                q, scale, w_hat = quantize(w, bits, pc)
                levels = int(len(np.unique(q)))
                rows.append({"tensor": tname, "shape": "x".join(map(str, w.shape)), "bits": bits,
                             "scaling": "per-channel" if pc else "per-tensor",
                             "scale": f"{float(np.mean(scale)):.6g}" + (" (mean)" if pc else ""),
                             "levels_used": levels, "zero_fraction": round(float(np.mean(q == 0)), 4),
                             **{k: v for k, v in metrics(w, w_hat).items()}})
                print(f"{tname:<13} {bits}-bit {'per-channel' if pc else 'per-tensor ':<11} "
                      f"MSE {rows[-1]['mse']:.3e}  SQNR {rows[-1]['sqnr_db']:.1f} dB  zeros {rows[-1]['zero_fraction']:.2%}")
    write_csv(RESULTS_DIR / "manual_quant.csv", rows)

    # a worked example: first 6 weights of fc1 row 0, int8 per-tensor
    w = tensors["fc1.weight"]
    q, s, w_hat = quantize(w, 8, False)
    ex = [{"index": f"[0,{j}]", "w": f"{w[0, j]:.6f}", "w_over_s": f"{w[0, j] / float(s):.3f}", "q_int8": int(q[0, j]),
           "w_hat": f"{w_hat[0, j]:.6f}", "error": f"{w[0, j] - w_hat[0, j]:.2e}"} for j in range(6)]
    write_csv(RESULTS_DIR / "manual_quant_example.csv", ex)
    write_json(RESULTS_DIR / "manual_quant_scale.json",
               {"fc1_max_abs": float(np.abs(w).max()), "fc1_scale_int8": float(s), "qmax": 127})

    # accuracy with all weights fake-quantized
    data = load_data()
    acc_rows = [{"bits": 32, "scaling": "fp32 (no quantization)",
                 "test_acc": round(evaluate(base, data["x_test"], data["y_test"]), 4)}]
    for bits in BITS:
        for pc in (False, True):
            m, _ = load_lab07("baseline")
            with torch.no_grad():
                for layer in (m[0], m[3], m[7], m[9]):
                    _, _, wh = quantize(layer.weight.detach().numpy().astype(np.float32), bits, pc)
                    layer.weight.copy_(torch.from_numpy(wh.astype(np.float32)))
            acc_rows.append({"bits": bits, "scaling": "per-channel" if pc else "per-tensor",
                             "test_acc": round(evaluate(m, data["x_test"], data["y_test"]), 4)})
            print(f"all weights {bits}-bit {acc_rows[-1]['scaling']}: test acc {acc_rows[-1]['test_acc']:.4f}")
    write_csv(RESULTS_DIR / "manual_quant_accuracy.csv", acc_rows)
    plot(rows, tensors["fc1.weight"])


def plot(rows, w) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE, INK, MUTED, GRID, SURFACE = "#2a78d6", "#eb6834", "#1f1f1d", "#6b6b66", "#e1e0d9", "#fcfcfb"
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), facecolor=SURFACE)
    ax = axes[0]
    for tname, mk in (("fc1.weight", "o"), ("conv2.weight", "s")):
        for sc, col in (("per-tensor", ORANGE), ("per-channel", BLUE)):
            r = [x for x in rows if x["tensor"] == tname and x["scaling"] == sc]
            ax.semilogy([x["bits"] for x in r], [x["mse"] for x in r], marker=mk, color=col, lw=1.8,
                        ls="-" if tname == "fc1.weight" else "--", label=f"{tname}, {sc}")
    ax.set_xticks(BITS)
    ax.set_xlabel("bits", color=MUTED, fontsize=9)
    ax.set_ylabel("MSE (log scale)", color=MUTED, fontsize=9)
    ax.set_title("Reconstruction error of symmetric quantization", fontsize=10, color=INK, loc="left")
    ax.legend(fontsize=7.5, frameon=False)
    ax = axes[1]
    ax.hist(w.flatten(), bins=200, color=BLUE, alpha=0.85)
    s4 = np.abs(w).max() / 7
    for k in range(-7, 8):
        ax.axvline(k * s4, color=ORANGE, lw=0.7, alpha=0.8)
    ax.set_yscale("log")
    ax.set_title("fc1 weights and the 15 levels of 4-bit per-tensor quantization", fontsize=10, color=INK, loc="left")
    ax.set_xlabel("weight value", color=MUTED, fontsize=9)
    for a in axes:
        a.set_facecolor(SURFACE)
        a.grid(True, color=GRID, lw=0.8)
        a.tick_params(colors=MUTED, labelsize=8)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "manual_quant.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    main()
