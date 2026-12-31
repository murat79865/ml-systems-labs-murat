"""Step 2a: magnitude (unstructured) pruning of the baseline, global and per layer.

For every target sparsity s in [0, 0.25, 0.5, 0.75, 0.9, 0.95]:
  1. rank the weights of conv1, conv2, fc1, fc2 by |w| (biases are not pruned),
  2. global: ONE threshold over all four weight tensors together - the s fraction with the smallest |w|
     in the whole network is masked; per layer: every tensor loses the same fraction s,
  3. evaluate right after masking (no fine-tuning),
  4. fine-tune 3 epochs (Adam lr 3e-4) with the mask fixed - masked weights are zeroed after every step,
  5. evaluate again; record the sparsity actually reached in every layer.
s = 0 is the control: the same 3 fine-tuning epochs without pruning.

Outputs: results/unstructured.csv, results/unstructured_layers.csv,
         models/global_s50.pt, global_s90.pt, global_s95.pt and pruned_best.pt (highest global sparsity whose
         fine-tuned accuracy is within 1 point of the baseline; used in Lab 8)
"""

from __future__ import annotations

import copy

import torch

from common import (FINETUNE_EPOCHS, FINETUNE_LR, PRUNABLE, RESULTS_DIR, SPARSITIES, count_nonzero, count_params,
                    evaluate, load_data, load_model, measure_energy, read_json, save_model, train, write_csv,
                    write_json)

SAVE = {0.5: "global_s50", 0.9: "global_s90", 0.95: "global_s95"}


def magnitude_masks(model, sparsity: float, scope: str) -> dict:
    params = dict(model.named_parameters())
    ws = {name: params[key].detach() for name, key in PRUNABLE.items()}
    masks = {}
    if scope == "global":
        allw = torch.cat([w.abs().flatten() for w in ws.values()])
        k = int(round(sparsity * allw.numel()))
        thr = torch.kthvalue(allw, k).values if k > 0 else None
        for name, w in ws.items():
            masks[PRUNABLE[name]] = (w.abs() > thr).float() if thr is not None else torch.ones_like(w)
    else:
        for name, w in ws.items():
            k = int(round(sparsity * w.numel()))
            thr = torch.kthvalue(w.abs().flatten(), k).values if k > 0 else None
            masks[PRUNABLE[name]] = (w.abs() > thr).float() if thr is not None else torch.ones_like(w)
    return masks


def main() -> None:
    data = load_data()
    base, _ = load_model("baseline")
    base_acc = evaluate(base, data["x_test"], data["y_test"])["acc"]
    n_prunable = sum(dict(base.named_parameters())[k].numel() for k in PRUNABLE.values())
    rows, layer_rows, models_by_s = [], [], {}
    energy = None
    for scope in ("global", "layer"):
        for s in SPARSITIES:
            model = copy.deepcopy(base)
            masks = magnitude_masks(model, s, scope)
            with torch.no_grad():
                for key, m in masks.items():
                    dict(model.named_parameters())[key].mul_(m)
            before = evaluate(model, data["x_test"], data["y_test"])["acc"]
            label = f"{scope} s={s:.2f}"

            def run():
                return train(model, data, FINETUNE_EPOCHS, lr=FINETUNE_LR, masks=masks, label=label)

            if scope == "global" and s == 0.9:
                box = {}
                energy = measure_energy(lambda: box.setdefault("h", run()), "finetune-global-0.9")
                hist = box["h"]
            else:
                hist = run()
            after = evaluate(model, data["x_test"], data["y_test"])["acc"]
            params = dict(model.named_parameters())
            zeros = sum(int((params[k] == 0).sum()) for k in PRUNABLE.values())
            rows.append({"scope": scope, "target_sparsity": s, "actual_sparsity": round(zeros / n_prunable, 4),
                         "nonzero_params": count_nonzero(model), "total_params": count_params(model),
                         "acc_before_finetune": round(before, 4), "acc_after_finetune": round(after, 4),
                         "drop_vs_baseline": round(base_acc - after, 4),
                         "finetune_seconds": round(sum(h["seconds"] for h in hist), 1)})
            for name, key in PRUNABLE.items():
                w = params[key]
                layer_rows.append({"scope": scope, "target_sparsity": s, "layer": name, "weights": w.numel(),
                                   "sparsity": round(float((w == 0).float().mean()), 4)})
            print(f"{label}: actual {zeros / n_prunable:.3f}  acc before {before:.4f}  after {after:.4f}", flush=True)
            if scope == "global":
                models_by_s[s] = (model, after)
                if s in SAVE:
                    save_model(model, SAVE[s], {"kind": "unstructured-global", "sparsity": s, "test_acc": after})
    # Lab 8 candidate: the highest global sparsity that keeps accuracy within 1 point of the baseline
    ok = [s for s, (_, acc) in models_by_s.items() if s > 0 and acc >= base_acc - 0.01]
    best_s = max(ok) if ok else min(s for s in models_by_s if s > 0)
    save_model(models_by_s[best_s][0], "pruned_best",
               {"kind": "unstructured-global", "sparsity": best_s, "test_acc": models_by_s[best_s][1]})
    write_csv(RESULTS_DIR / "unstructured.csv", rows)
    write_csv(RESULTS_DIR / "unstructured_layers.csv", layer_rows)
    write_json(RESULTS_DIR / "unstructured_summary.json",
               {"baseline_acc": base_acc, "pruned_best_sparsity": best_s, "finetune_energy_global_0.9": energy})
    print(f"pruned_best = global s={best_s}")


if __name__ == "__main__":
    main()
