"""Step 3: latency and on-disk size, dense vs sparse.

  * End-to-end latency (batch 1: median of 100 runs after 10 warm-up runs; batch 256: median of 20) and
    weight size for the baseline, the globally pruned models (50/90/95% sparse - still stored and executed
    as dense tensors), the structurally pruned (physically smaller) models.
  * On-disk size of the same weights as dense fp32, gzip-compressed dense, and sparse CSR.
  * Kernel experiment on the largest layer (fc1, 3136 -> 300): the pruned weight matrix executed with the
    dense kernel (F.linear) and with a sparse CSR kernel (torch.sparse.mm), batch 1 and 256.

Outputs: results/latency_size.csv, results/sparse_kernel.csv
"""

from __future__ import annotations

import statistics

import torch
import torch.nn.functional as F

from common import (LAT_REPS, MODELS_DIR, RESULTS_DIR, count_nonzero, count_params, evaluate, latency, load_data,
                    load_model, macs, read_json, sizes, time_ms, write_csv)

ORDER = ["baseline", "global_s50", "global_s90", "global_s95", "structured_p10", "structured_p25", "structured_p50"]


def main() -> None:
    data = load_data()
    manifest = read_json(MODELS_DIR / "manifest.json")
    rows = []
    for name in ORDER:
        model, meta = load_model(name)
        m = macs(model)
        lat = latency(model, data["x_test"])
        sz = sizes(model)
        rows.append({"model": name, "kind": meta["kind"], "params": count_params(model),
                     "nonzero_params": count_nonzero(model),
                     "test_acc": round(evaluate(model, data["x_test"], data["y_test"])["acc"], 4),
                     "macs_dense": m["dense"], "macs_effective": m["effective"],
                     "b1_median_ms": round(lat["b1_median_ms"], 4), "b1_p95_ms": round(lat["b1_p95_ms"], 4),
                     "b256_median_ms": round(lat["b256_median_ms"], 3),
                     "throughput_img_s": round(lat["throughput_img_s"]),
                     "dense_kb": round(sz["dense_kb"], 1), "gzip_kb": round(sz["gzip_kb"], 1),
                     "sparse_csr_kb": round(sz["sparse_csr_kb"], 1)})
        print(f"{name:<16} b1 {lat['b1_median_ms']:.3f} ms  b256 {lat['b256_median_ms']:.2f} ms  "
              f"dense {sz['dense_kb']:.0f} KB  gzip {sz['gzip_kb']:.0f} KB  csr {sz['sparse_csr_kb']:.0f} KB")
    write_csv(RESULTS_DIR / "latency_size.csv", rows)

    # kernel experiment: fc1 executed dense vs sparse CSR
    krows = []
    base, _ = load_model("baseline")
    with torch.inference_mode():   # real fc1 inputs: flattened conv features of test images
        feats = {bs: base[:7](data["x_test"][:bs]).contiguous() for bs in (1, 256)}
    for name in ("baseline", "global_s50", "global_s90", "global_s95"):
        model, _ = load_model(name)
        w = model[7].weight.detach().contiguous()
        b = model[7].bias.detach()
        w_csr = w.to_sparse_csr()
        density = float((w != 0).float().mean())
        for bs in (1, 256):
            x = feats[bs]
            reps = LAT_REPS if bs == 1 else max(20, LAT_REPS // 2)
            with torch.inference_mode():
                ref = F.linear(x, w, b)
                out = torch.sparse.mm(w_csr, x.t()).t() + b
                err = float((ref - out).abs().max())
            t_dense = statistics.median(time_ms(lambda: F.linear(x, w, b), reps=reps))
            t_sparse = statistics.median(time_ms(lambda: torch.sparse.mm(w_csr, x.t()).t() + b, reps=reps))
            krows.append({"model": name, "fc1_density": round(density, 4), "batch": bs,
                          "dense_kernel_ms": round(t_dense, 5), "sparse_csr_kernel_ms": round(t_sparse, 5),
                          "sparse_speedup": round(t_dense / t_sparse, 3), "max_abs_diff": f"{err:.2e}"})
            print(f"fc1 {name:<11} density {density:.3f} batch {bs:>3}: dense {t_dense:.4f} ms, "
                  f"csr {t_sparse:.4f} ms (x{t_dense / t_sparse:.2f})")
    write_csv(RESULTS_DIR / "sparse_kernel.csv", krows)


if __name__ == "__main__":
    main()
