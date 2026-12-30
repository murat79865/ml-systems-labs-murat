"""Step 4 - the planned optimisation: post-training INT8 quantization, compared with structured pruning.

Variants (all evaluated on the same official test set, same protocol):
  fp32           the trained baseline
  int8_dynamic   dynamic INT8 quantization of the Linear layers (weights INT8, activations quantized on the fly)
  int8_static    static INT8 quantization of the whole network: Conv+BN+ReLU and Linear+ReLU fused, observers
                 calibrated on training images (no test data), per-channel weights (fbgemm on x86)
  pruned_fp32    structured pruning: the conv filters with the smallest L2 norm are removed (prune_ratio),
                 a genuinely smaller network is rebuilt and fine-tuned for a few epochs
  pruned_int8    the pruned network after the same static INT8 quantization

For each variant: accuracy, macro F1, agreement with the fp32 predictions, size on disk, and single-image
latency (median of 100 timed runs after 10 warm-up runs) with the default thread count and with 1 thread
(a low-cost dashcam CPU has few cores).

Outputs: results/variants.csv, results/per_class_f1_variants.csv, results/latency_raw.json,
         results/pruning_finetune_log.csv, results/hardware.json, results/models/*.pt
"""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch import nn

from common import (CLASS_NAMES, MODELS_DIR, NUM_CLASSES, RESULTS_DIR, build_model, file_size_mb, get_data,
                    hardware_info, latency_ms, load_config, loader, n_params, predict, scores, set_seeds,
                    write_csv, write_json)
from train import train_epochs

CONVS = ["conv1", "conv2", "conv3", "conv4", "conv5"]
BNS = ["bn1", "bn2", "bn3", "bn4", "bn5"]


# ---------------------------------------------------------------------------------------------- quantization
def pick_engine() -> str:
    engines = torch.backends.quantized.supported_engines
    for e in ("x86", "fbgemm", "qnnpack"):
        if e in engines:
            return e
    raise RuntimeError(f"no quantized engine available: {engines}")


def quantize_dynamic(model):
    return torch.ao.quantization.quantize_dynamic(copy.deepcopy(model).eval(), {nn.Linear}, dtype=torch.qint8)


def quantize_static(model, calib_ds, n_images: int, engine: str):
    from torch.ao.quantization import convert, fuse_modules, get_default_qconfig, prepare

    torch.backends.quantized.engine = engine
    m = copy.deepcopy(model).eval()
    fuse_modules(m, m.fuse_groups(), inplace=True)
    m.qconfig = get_default_qconfig(engine)
    prepare(m, inplace=True)
    seen = 0
    with torch.no_grad():
        for x, _ in loader(calib_ds, 256):
            m(x)
            seen += len(x)
            if seen >= n_images:
                break
    convert(m, inplace=True)
    return m


# ---------------------------------------------------------------------------------------------- pruning
def prune_structured(model, cfg: dict, ratio: float):
    """Build a smaller TrafficCNN that keeps, in every conv layer, the filters with the largest L2 norm."""
    size = cfg["data"]["image_size"]
    spatial = (size // 8) ** 2
    keep, prev = {}, torch.arange(3)
    sd = model.state_dict()
    for conv in CONVS:
        w = sd[f"{conv}.weight"]
        k = max(1, int(round(w.shape[0] * (1 - ratio))))
        norms = w.flatten(1).norm(dim=1)
        keep[conv] = torch.sort(torch.topk(norms, k).indices).values
    new_channels = [len(keep[c]) for c in CONVS]
    small = build_model(cfg, channels=new_channels, hidden=model.hidden)
    new = small.state_dict()
    for conv, bn in zip(CONVS, BNS):
        idx = keep[conv]
        new[f"{conv}.weight"] = sd[f"{conv}.weight"][idx][:, prev].clone()
        for name in ("weight", "bias", "running_mean", "running_var"):
            new[f"{bn}.{name}"] = sd[f"{bn}.{name}"][idx].clone()
        new[f"{bn}.num_batches_tracked"] = sd[f"{bn}.num_batches_tracked"].clone()
        prev = idx
    # fc1 input is the flattened (channel, 4, 4) map: keep the columns of the kept channels, in order
    cols = (prev.view(-1, 1) * spatial + torch.arange(spatial).view(1, -1)).flatten()
    new["fc1.weight"] = sd["fc1.weight"][:, cols].clone()
    for name in ("fc1.bias", "fc2.weight", "fc2.bias"):
        new[name] = sd[name].clone()
    small.load_state_dict(new)
    return small, new_channels


# ---------------------------------------------------------------------------------------------- measuring
def measure(name: str, model, data: dict, cfg: dict, ref_pred, x1, raw: dict) -> tuple[dict, np.ndarray]:
    y, p = predict(model, data["test"])
    s = scores(y, p)
    size = file_size_mb(model, MODELS_DIR / f"{name}.pt")
    b = cfg["benchmark"]
    default_threads = torch.get_num_threads()
    lat = latency_ms(model, x1, b["warmup"], b["runs"])
    torch.set_num_threads(1)
    lat1 = latency_ms(model, x1, b["warmup"], b["runs"])
    torch.set_num_threads(default_threads)
    raw[name] = {"default_threads": lat.pop("raw_ms"), "one_thread": lat1.pop("raw_ms")}
    c = cfg["constraints"]
    row = {
        "variant": name,
        "params": "" if "int8" in name else n_params(model),  # packed INT8 weights are not nn.Parameters
        "accuracy": round(s["accuracy"], 5),
        "macro_f1": round(s["macro_f1"], 5),
        "agreement_with_fp32": round(float((p == ref_pred).mean()), 5) if ref_pred is not None else 1.0,
        "size_mb": round(size, 4),
        "latency_ms_p50": round(lat["median_ms"], 4),
        "latency_ms_p95": round(lat["p95_ms"], 4),
        "latency_ms_p50_1thread": round(lat1["median_ms"], 4),
        "threads": default_threads,
        "meets_f1": s["macro_f1"] >= c["macro_f1"],
        "meets_accuracy": s["accuracy"] >= c["accuracy"],
        "meets_latency": lat["median_ms"] <= c["latency_ms"] and lat1["median_ms"] <= c["latency_ms"],
        "meets_size": size <= c["size_mb"],
    }
    row["meets_all"] = all(row[k] for k in ("meets_f1", "meets_accuracy", "meets_latency", "meets_size"))
    print(f"{name:<13} acc {row['accuracy']:.4f}  macro F1 {row['macro_f1']:.4f}  size {row['size_mb']:.3f} MB  "
          f"latency {row['latency_ms_p50']:.3f} ms ({row['latency_ms_p50_1thread']:.3f} ms on 1 thread)  "
          f"meets all: {row['meets_all']}", flush=True)
    return row, p


def per_class_f1(y, preds: dict) -> list[dict]:
    from sklearn.metrics import f1_score

    labels = list(range(NUM_CLASSES))
    f1s = {n: f1_score(y, p, labels=labels, average=None, zero_division=0) for n, p in preds.items()}
    return [{"class_id": k, "name": CLASS_NAMES[k], **{n: round(float(f1s[n][k]), 4) for n in preds}}
            for k in labels]


def main() -> None:
    cfg = load_config()
    set_seeds(cfg["seed"])
    data = get_data(cfg)
    o = cfg["optimization"]
    engine = pick_engine()
    write_json(RESULTS_DIR / "hardware.json", {**hardware_info(), "quantized_engine": engine})

    base = build_model(cfg)
    base.load_state_dict(torch.load(MODELS_DIR / "baseline_fp32.pt", map_location="cpu"))
    base.eval()
    x1 = data["test"][0][0].unsqueeze(0)
    y_test = data["y_test"].numpy()

    rows, preds, raw = [], {}, {}
    r, p_fp32 = measure("fp32", base, data, cfg, None, x1, raw)
    rows.append(r)
    preds["fp32"] = p_fp32

    r, preds["int8_dynamic"] = measure("int8_dynamic", quantize_dynamic(base), data, cfg, p_fp32, x1, raw)
    rows.append(r)

    t0 = time.perf_counter()
    q = quantize_static(base, data["train_plain"], o["calibration_images"], engine)
    print(f"static INT8 calibration + conversion: {time.perf_counter() - t0:.1f} s ({engine})", flush=True)
    r, preds["int8_static"] = measure("int8_static", q, data, cfg, p_fp32, x1, raw)
    rows.append(r)

    pruned, new_ch = prune_structured(base, cfg, o["prune_ratio"])
    y0, p0 = predict(pruned, data["test"])
    before_ft = scores(y0, p0)
    print(f"pruned to channels {new_ch}: test macro F1 before fine-tuning {before_ft['macro_f1']:.4f}", flush=True)
    set_seeds(cfg["seed"])
    ft_log = train_epochs(pruned, data, cfg, o["finetune_epochs"], o["finetune_lr"], log_prefix="fine-tune ")
    write_csv(RESULTS_DIR / "pruning_finetune_log.csv", ft_log)
    r, preds["pruned_fp32"] = measure("pruned_fp32", pruned, data, cfg, p_fp32, x1, raw)
    r["channels"] = "-".join(map(str, new_ch))
    rows.append(r)

    qp = quantize_static(pruned, data["train_plain"], o["calibration_images"], engine)
    r, preds["pruned_int8"] = measure("pruned_int8", qp, data, cfg, p_fp32, x1, raw)
    r["channels"] = "-".join(map(str, new_ch))
    rows.append(r)

    base_ch = "-".join(map(str, cfg["model"]["channels"]))
    for row in rows:
        row.setdefault("channels", base_ch)
    write_csv(RESULTS_DIR / "variants.csv", rows)
    write_csv(RESULTS_DIR / "per_class_f1_variants.csv", per_class_f1(y_test, preds))
    write_json(RESULTS_DIR / "latency_raw.json", {"unit": "ms", "input": "one normalised 3x32x32 test image",
                                                  "runs": raw})
    write_json(RESULTS_DIR / "pruning_summary.json", {
        "prune_ratio": o["prune_ratio"], "channels_before": cfg["model"]["channels"], "channels_after": new_ch,
        "params_before": n_params(base), "params_after": n_params(pruned),
        "test_macro_f1_before_finetune": before_ft["macro_f1"], "test_accuracy_before_finetune": before_ft["accuracy"],
        "finetune_epochs": o["finetune_epochs"]})


if __name__ == "__main__":
    main()
