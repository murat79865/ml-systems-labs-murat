"""Steps 2 and 3: post-training dynamic and static quantization of the Lab 7 baseline.

Backend: fbgemm on Intel/AMD, qnnpack on Apple Silicon (chosen from platform.machine(), recorded).
  * Dynamic: torch.ao.quantization.quantize_dynamic on nn.Linear (int8 weights, activations quantized per batch
    at run time); the convolutions stay fp32.
  * Static (FX graph mode): fused conv/linear + ReLU, calibrated on 500 random training images (seed 42), then
    converted to int8 kernels for every layer.
  * Calibration study (why the calibration subset must represent real data): the same static quantization
    calibrated on (a) 500 random training images, (b) 500 images of a single class (T-shirt/top),
    (c) 500 images of random noise with the same mean/std as the data, (d) only 10 random images, (e) the 500 random
    images at a quarter of their brightness (wrong intensity range), (f) 500 all-black images.
Accuracy, size on disk and latency (batch 1 median of 100, batch 256 median of 20) for fp32, dynamic, static.

Outputs: results/ptq.csv, results/calibration_study.csv, results/backend.json,
         models/baseline_dynamic_int8.pt, models/baseline_static_int8.pt
"""

from __future__ import annotations

import torch

from common import (CALIB_N, MODELS_DIR, RESULTS_DIR, calibration_set, dynamic_quantize, evaluate, hardware_info,
                    latency, load_data, load_lab07, set_backend, set_seeds, size_kb, static_quantize, write_csv,
                    write_json)


def main() -> None:
    set_seeds()
    engine = set_backend()
    write_json(RESULTS_DIR / "backend.json", {"engine": engine, **hardware_info()})
    data = load_data()
    x, y = data["x_test"], data["y_test"]
    base, _ = load_lab07("baseline")
    calib = calibration_set(data["x_train"])

    variants = {"fp32 baseline": base, "dynamic int8 (Linear only)": dynamic_quantize(base),
                "static int8 (all layers)": static_quantize(base, calib, engine)}
    torch.save(variants["dynamic int8 (Linear only)"].state_dict(), MODELS_DIR / "baseline_dynamic_int8.pt")
    torch.save(variants["static int8 (all layers)"].state_dict(), MODELS_DIR / "baseline_static_int8.pt")
    rows = []
    for name, m in variants.items():
        acc = evaluate(m, x, y)
        lat = latency(m, x)
        sz = size_kb(m)
        rows.append({"variant": name, "backend": engine if name != "fp32 baseline" else "-", "test_acc": round(acc, 4),
                     "size_kb": round(sz["size_kb"], 1), "b1_median_ms": round(lat["b1_median_ms"], 4),
                     "b1_p95_ms": round(lat["b1_p95_ms"], 4), "b256_median_ms": round(lat["b256_median_ms"], 3),
                     "throughput_img_s": round(lat["throughput_img_s"])})
        print(f"{name:<28} acc {acc:.4f}  size {sz['size_kb']:.0f} KB  b1 {lat['b1_median_ms']:.3f} ms  "
              f"b256 {lat['b256_median_ms']:.2f} ms")
    write_csv(RESULTS_DIR / "ptq.csv", rows)

    # calibration study
    g = torch.Generator().manual_seed(42)
    tshirt = data["x_train"][data["y_train"] == 0][:CALIB_N]
    noise = torch.randn(CALIB_N, 1, 28, 28, generator=g)      # data are normalised to mean 0, std 1
    sets = {"500 random training images (representative)": calib,
            "500 images of one class (T-shirt/top)": tshirt,
            "500 random-noise images (same mean/std)": noise,
            "10 random training images": calib[:10],
            "500 training images at a quarter of their intensity (too dark)": (calib * 0.3530 + 0.2860) * 0.25 / 0.3530 - 0.2860 / 0.3530,
            "500 all-black images": torch.full((CALIB_N, 1, 28, 28), -0.2860 / 0.3530)}
    crow = []
    for name, cx in sets.items():
        q = static_quantize(base, cx, engine)
        acc = evaluate(q, x, y)
        crow.append({"calibration_set": name, "images": len(cx), "test_acc": round(acc, 4)})
        print(f"calibration {name:<46} acc {acc:.4f}")
    write_csv(RESULTS_DIR / "calibration_study.csv", crow)


if __name__ == "__main__":
    main()
