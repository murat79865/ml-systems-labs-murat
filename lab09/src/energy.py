"""Step 6: energy and carbon of one training run and one inference run, estimated with CodeCarbon 2.4.2.

  * Training run: the Lab 7 student architecture (99,550 parameters) trained from scratch for 3 epochs on the
    55,000 training images (Adam, batch 128, seed 42).
  * Inference run: the fp32 baseline classifying the 10,000 test images one at a time (batch 1) - the
    single-sample workload of this lab - and, for comparison, in batches of 256.
CodeCarbon runs offline with the Turkish grid carbon intensity (country_iso_code="TUR"), measuring every second.

Outputs: results/energy.csv, results/energy.json
"""

from __future__ import annotations

import time

import torch
import torch.nn.functional as F

from common import QUICK, RESULTS_DIR, load_baseline, make_cnn, set_seeds, test_images, train_data, write_csv, write_json


def tracked(fn, label: str) -> dict:
    try:
        from codecarbon import OfflineEmissionsTracker

        tr = OfflineEmissionsTracker(country_iso_code="TUR", measure_power_secs=1, save_to_file=False, log_level="error",
                                     project_name=f"lab09-{label[:20]}")
        tr.start()
    except Exception as e:      # CodeCarbon unusable: time x 45 W TDP (documented in the output)
        t0 = time.perf_counter()
        fn()
        secs = time.perf_counter() - t0
        kwh = secs * 45.0 / 3.6e6
        return {"run": label, "seconds": round(secs, 2), "energy_kwh": kwh, "cpu_energy_kwh": kwh, "ram_energy_kwh": 0.0,
                "cpu_power_w": 45.0, "ram_power_w": 0.0, "emissions_kg_co2eq": kwh * 0.44,
                "grid_intensity_g_per_kwh": 440.0, "country": "Turkey (assumed)", "codecarbon_version": None,
                "cpu_model": None, "tracking_mode": f"fallback ({type(e).__name__})"}
    t0 = time.perf_counter()
    try:
        fn()
    finally:
        secs = time.perf_counter() - t0
        kg = tr.stop()
    d = tr.final_emissions_data
    return {"run": label, "seconds": round(secs, 2), "energy_kwh": float(d.energy_consumed),
            "cpu_energy_kwh": float(d.cpu_energy), "ram_energy_kwh": float(d.ram_energy),
            "cpu_power_w": float(d.cpu_power), "ram_power_w": float(d.ram_power), "emissions_kg_co2eq": float(kg or 0.0),
            "grid_intensity_g_per_kwh": (float(kg) / float(d.energy_consumed) * 1000) if d.energy_consumed else None,
            "country": d.country_name, "codecarbon_version": d.codecarbon_version, "cpu_model": d.cpu_model,
            "tracking_mode": d.tracking_mode}


def main() -> None:
    set_seeds()
    x, y = train_data()
    if QUICK:
        x, y = x[:2000], y[:2000]
    epochs = 1 if QUICK else 3

    def train_run():
        set_seeds()
        m = make_cnn(16, 32, 60)
        opt = torch.optim.Adam(m.parameters(), lr=1e-3)
        g = torch.Generator().manual_seed(42)
        for _ in range(epochs):
            perm = torch.randperm(len(x), generator=g)
            for i in range(0, len(x), 128):
                idx = perm[i:i + 128]
                loss = F.cross_entropy(m(x[idx]), y[idx])
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()

    model = load_baseline()
    xt = test_images(1000 if QUICK else 10_000)

    def infer_b1():
        with torch.inference_mode():
            for i in range(len(xt)):
                model(xt[i:i + 1])

    def infer_b256():
        with torch.inference_mode():
            for i in range(0, len(xt), 256):
                model(xt[i:i + 256])

    with torch.inference_mode():
        model(xt[:1])
    rows = [tracked(train_run, f"training: student CNN, {epochs} epochs x {len(x):,} images"),
            tracked(infer_b1, f"inference: baseline, {len(xt):,} images at batch 1"),
            tracked(infer_b256, f"inference: baseline, {len(xt):,} images at batch 256")]
    n = len(xt)
    rows[1]["energy_per_image_j"] = rows[1]["energy_kwh"] * 3.6e6 / n
    rows[2]["energy_per_image_j"] = rows[2]["energy_kwh"] * 3.6e6 / n
    for r in rows:
        print(f"{r['run']:<52} {r['seconds']:7.1f} s  {r['energy_kwh'] * 1000:8.4f} Wh  "
              f"{r['emissions_kg_co2eq'] * 1000:8.4f} g CO2eq  (CPU {r['cpu_power_w']:.1f} W)")
    write_csv(RESULTS_DIR / "energy.csv", rows)
    write_json(RESULTS_DIR / "energy.json", {"rows": rows, "images_inferred": n})


if __name__ == "__main__":
    main()
