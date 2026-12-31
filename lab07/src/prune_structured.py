"""Step 2b: structured pruning - remove whole convolution filters ranked by L2 norm.

For a fraction p in [10%, 25%, 50%] of the filters of conv1 and of conv2:
  * conv1: keep the (1-p) filters with the largest L2 norm; the matching input channels of conv2 go too,
  * conv2: rank its (already input-trimmed) filters by L2 norm, keep the largest (1-p); the 49 fc1 input
    features fed by every removed conv2 filter are removed from fc1,
  * a physically smaller dense network is built and the surviving weights are copied into it,
  * evaluate, fine-tune 3 epochs (Adam lr 3e-4), evaluate again.
Unlike masking, the result is a smaller dense model, so it is also faster on ordinary dense kernels.

Outputs: results/structured.csv, models/structured_p10.pt, structured_p25.pt, structured_p50.pt
"""

from __future__ import annotations

import torch

from common import (FILTER_FRACTIONS, FINETUNE_EPOCHS, FINETUNE_LR, RESULTS_DIR, count_params, evaluate, load_data,
                    load_model, make_cnn, measure_energy, save_model, train, write_csv, write_json)


def keep_by_l2(weight: torch.Tensor, keep: int) -> torch.Tensor:
    norms = weight.flatten(1).norm(p=2, dim=1)
    return torch.sort(torch.topk(norms, keep).indices).values


def shrink(base, p: float):
    c1, c2, hidden = base[0].out_channels, base[3].out_channels, base[7].out_features
    k1 = keep_by_l2(base[0].weight.detach(), max(1, int(round(c1 * (1 - p)))))
    w2 = base[3].weight.detach()[:, k1]
    k2 = keep_by_l2(w2, max(1, int(round(c2 * (1 - p)))))
    small = make_cnn(len(k1), len(k2), hidden)
    with torch.no_grad():
        small[0].weight.copy_(base[0].weight[k1])
        small[0].bias.copy_(base[0].bias[k1])
        small[3].weight.copy_(w2[k2])
        small[3].bias.copy_(base[3].bias[k2])
        cols = (k2.unsqueeze(1) * 49 + torch.arange(49).unsqueeze(0)).flatten()   # flatten order: channel-major
        small[7].weight.copy_(base[7].weight[:, cols])
        small[7].bias.copy_(base[7].bias)
        small[9].weight.copy_(base[9].weight)
        small[9].bias.copy_(base[9].bias)
    return small, len(k1), len(k2)


def main() -> None:
    data = load_data()
    base, _ = load_model("baseline")
    base_params = count_params(base)
    base_acc = evaluate(base, data["x_test"], data["y_test"])["acc"]
    rows, energies = [], {}
    for p in FILTER_FRACTIONS:
        model, n1, n2 = shrink(base, p)
        before = evaluate(model, data["x_test"], data["y_test"])["acc"]
        box = {}
        e = measure_energy(lambda: box.setdefault("h", train(model, data, FINETUNE_EPOCHS, lr=FINETUNE_LR,
                                                              label=f"structured p={p:.2f}")), f"finetune-structured-{p}")
        hist = box["h"]
        energies[str(p)] = e
        after = evaluate(model, data["x_test"], data["y_test"])["acc"]
        params = count_params(model)
        rows.append({"filters_removed": p, "conv1_filters": n1, "conv2_filters": n2, "params": params,
                     "params_removed_fraction": round(1 - params / base_params, 4),
                     "acc_before_finetune": round(before, 4), "acc_after_finetune": round(after, 4),
                     "drop_vs_baseline": round(base_acc - after, 4),
                     "finetune_seconds": round(sum(h["seconds"] for h in hist), 1)})
        save_model(model, f"structured_p{int(round(p * 100))}",
                   {"kind": "structured", "filters_removed": p, "test_acc": after})
        print(f"structured p={p}: conv1 {n1}, conv2 {n2}, {params:,} params, acc {before:.4f} -> {after:.4f}")
    write_csv(RESULTS_DIR / "structured.csv", rows)
    write_json(RESULTS_DIR / "structured_summary.json", {"baseline_acc": base_acc, "finetune_energy": energies})


if __name__ == "__main__":
    main()
