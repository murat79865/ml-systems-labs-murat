"""Step 1: train the oversized baseline CNN (962,926 parameters, ~1M) on Fashion-MNIST.

conv(1->32)-pool, conv(32->64)-pool, linear(3136->300), linear(300->10); Adam lr 1e-3, batch 128,
8 epochs, seed 42, same 55k/5k/10k split as Labs 3 and 6. Records accuracy, parameters, size, latency,
compute (MACs) and the training energy estimate (CodeCarbon).

Outputs: results/baseline.json, results/baseline_history.csv, models/baseline.pt
"""

from __future__ import annotations

from common import (BASELINE_EPOCHS, BASELINE_SHAPE, RESULTS_DIR, count_params, evaluate, latency, load_data,
                    macs, make_cnn, measure_energy, save_model, set_seeds, sizes, train, write_csv, write_json)


def main() -> None:
    data = load_data()
    set_seeds()
    model = make_cnn(*BASELINE_SHAPE)
    hist = {}
    energy = measure_energy(lambda: hist.setdefault("h", train(model, data, BASELINE_EPOCHS, label="baseline")),
                            "train-baseline")
    test = evaluate(model, data["x_test"], data["y_test"])
    res = {"shape": BASELINE_SHAPE, "params": count_params(model), "test_acc": test["acc"],
           "test_loss": test["loss"], "epochs": BASELINE_EPOCHS, "macs": macs(model)["dense"],
           **sizes(model), **latency(model, data["x_test"]), "train_energy": energy,
           "train_seconds": sum(h["seconds"] for h in hist["h"])}
    write_json(RESULTS_DIR / "baseline.json", res)
    write_csv(RESULTS_DIR / "baseline_history.csv", hist["h"])
    save_model(model, "baseline", {"kind": "baseline", "test_acc": test["acc"], "sparsity": 0.0})
    print(f"baseline: {res['params']:,} params, test acc {test['acc']:.4f}, {res['dense_kb']:.0f} KB, "
          f"b1 {res['b1_median_ms']:.3f} ms, energy {energy['energy_kwh'] * 1000:.3f} Wh ({energy['method']})")


if __name__ == "__main__":
    main()
