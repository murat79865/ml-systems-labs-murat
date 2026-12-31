"""Step 5: one table organised by the Chapter 9 efficiency pillars - data, model, compute, energy.

Models compared: baseline, best globally pruned (unstructured), 50% structured pruned, plain student,
distilled student. Inference energy: CodeCarbon estimate for classifying the 10,000 test images repeatedly
(batch 256) for a fixed number of passes, reported per 1,000 images. Training energy comes from steps 1, 2, 4.

Outputs: results/pillars.csv, results/inference_energy.csv
"""

from __future__ import annotations

import torch

from common import (BASELINE_EPOCHS, FINETUNE_EPOCHS, N_TRAIN, QUICK, RESULTS_DIR, STUDENT_EPOCHS, count_nonzero,
                    count_params, evaluate, latency, load_data, load_model, macs, measure_energy, read_csv, read_json,
                    sizes, write_csv)

MODELS = ["baseline", "pruned_best", "structured_p50", "student_plain", "student_kd"]
PASSES = 1 if QUICK else 10


def main() -> None:
    data = load_data()
    base = read_json(RESULTS_DIR / "baseline.json")
    unsum = read_json(RESULTS_DIR / "unstructured_summary.json")
    dist = {r["model"]: r for r in read_csv(RESULTS_DIR / "distillation.csv")}
    n_train = len(data["x_train"])
    x = data["x_test"]
    energy_rows, rows = [], []
    for name in MODELS:
        model, meta = load_model(name)

        def infer():
            with torch.inference_mode():
                for _ in range(PASSES):
                    for i in range(0, len(x), 256):
                        model(x[i:i + 256])

        infer()  # warm-up
        e = measure_energy(infer, f"infer-{name}")
        n_img = PASSES * len(x)
        energy_rows.append({"model": name, "images": n_img, "seconds": round(e["seconds"], 2),
                            "energy_wh": e["energy_kwh"] * 1000, "j_per_1000_images": e["energy_kwh"] * 3.6e6 / n_img * 1000,
                            "cpu_power_w": e["cpu_power_w"], "method": e["method"]})
        m = macs(model)
        lat = latency(model, x)
        sz = sizes(model)
        if name == "baseline":
            data_used = f"{n_train:,} labelled images x {BASELINE_EPOCHS} epochs"
            train_wh = base["train_energy"]["energy_kwh"] * 1000
        elif name == "pruned_best":
            data_used = f"baseline + {n_train:,} x {FINETUNE_EPOCHS} fine-tuning epochs"
            ft = unsum.get("finetune_energy_global_0.9") or {}
            train_wh = base["train_energy"]["energy_kwh"] * 1000 + ft.get("energy_kwh", 0) * 1000
        elif name == "structured_p50":
            data_used = f"baseline + {n_train:,} x {FINETUNE_EPOCHS} fine-tuning epochs"
            ft = read_json(RESULTS_DIR / "structured_summary.json")["finetune_energy"].get("0.5") or {}
            train_wh = base["train_energy"]["energy_kwh"] * 1000 + ft.get("energy_kwh", 0) * 1000
        elif name == "student_plain":
            data_used = f"{n_train:,} labelled images x {STUDENT_EPOCHS} epochs"
            train_wh = float(dist["student_plain"]["train_energy_wh"])
        else:
            data_used = (f"{n_train:,} images x {STUDENT_EPOCHS} epochs + teacher soft labels "
                         f"(needs the trained teacher)")
            train_wh = float(dist["student_kd"]["train_energy_wh"]) + base["train_energy"]["energy_kwh"] * 1000
        rows.append({"model": name, "kind": meta["kind"], "test_acc": round(evaluate(model, x, data["y_test"])["acc"], 4),
                     "data": data_used,
                     "params": count_params(model), "nonzero_params": count_nonzero(model),
                     "dense_kb": round(sz["dense_kb"], 1), "gzip_kb": round(sz["gzip_kb"], 1),
                     "macs_dense": m["dense"], "macs_effective": m["effective"],
                     "b1_median_ms": round(lat["b1_median_ms"], 4), "throughput_img_s": round(lat["throughput_img_s"]),
                     "train_energy_wh_total": round(train_wh, 4),
                     "infer_j_per_1000": round(energy_rows[-1]["j_per_1000_images"], 4)})
        print(f"{name:<15} acc {rows[-1]['test_acc']:.4f}  infer {rows[-1]['infer_j_per_1000']:.3f} J/1000 img")
    write_csv(RESULTS_DIR / "inference_energy.csv", energy_rows)
    write_csv(RESULTS_DIR / "pillars.csv", rows)


if __name__ == "__main__":
    main()
