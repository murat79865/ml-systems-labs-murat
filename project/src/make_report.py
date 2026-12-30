"""Write project/README.md (the project report), project/model_card.md and project/data_card.md from the
measured results, and draw the figures. Every number in the documents comes from results/ - nothing is
typed in by hand, so the report always matches the last run.

Usage (from the repo root): python project/src/make_report.py
"""

from __future__ import annotations

from datetime import date

from common import (PROJECT_DIR, RESULTS_DIR, load_config, read_csv, read_json)

VARIANT_LABEL = {
    "fp32": "Baseline, float32",
    "int8_dynamic": "INT8 dynamic (Linear layers)",
    "int8_static": "INT8 static (whole network)",
    "pruned_fp32": "Structured pruning, float32",
    "pruned_int8": "Structured pruning + INT8 static",
}


def f(x, n=4):
    return f"{float(x):.{n}f}"


def pct(x, n=2):
    return f"{100 * float(x):.{n}f}%"


def yes(v) -> str:
    return "yes" if str(v) == "True" else "**no**"


def choose(variants: list[dict]) -> dict:
    """Recommended model: among variants meeting every constraint, the smallest one whose macro F1 is within
    0.5 points of the best such variant. If none meets every constraint, the variant with the best macro F1."""
    ok = [v for v in variants if v["meets_all"] == "True"]
    if not ok:
        return max(variants, key=lambda v: float(v["macro_f1"]))
    best = max(float(v["macro_f1"]) for v in ok)
    close = [v for v in ok if float(v["macro_f1"]) >= best - 0.005]
    return min(close, key=lambda v: float(v["size_mb"]))


def plots(cfg: dict, log: list[dict], variants: list[dict]) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ep = [int(r["epoch"]) for r in log]
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(ep, [float(r["train_loss"]) for r in log], marker="o")
    ax[0].set_title("Training loss (class-weighted CE)")
    ax[0].set_xlabel("epoch")
    ax[1].plot(ep, [float(r["train_acc"]) for r in log], marker="o", label="train accuracy")
    ax[1].plot(ep, [float(r["val_acc"]) for r in log], marker="o", label="val accuracy")
    ax[1].plot(ep, [float(r["val_macro_f1"]) for r in log], marker="o", label="val macro F1")
    ax[1].set_xlabel("epoch")
    ax[1].set_title("Training curves")
    ax[1].legend()
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "training_curves.png", dpi=130)
    plt.close(fig)

    c = cfg["constraints"]
    fig, ax = plt.subplots(1, 2, figsize=(10.5, 4))
    for v in variants:
        ax[0].scatter(float(v["size_mb"]), float(v["macro_f1"]), s=60)
        ax[0].annotate(v["variant"], (float(v["size_mb"]), float(v["macro_f1"])), textcoords="offset points",
                       xytext=(5, 4), fontsize=8)
        ax[1].scatter(float(v["latency_ms_p50_1thread"]), float(v["macro_f1"]), s=60)
        ax[1].annotate(v["variant"], (float(v["latency_ms_p50_1thread"]), float(v["macro_f1"])),
                       textcoords="offset points", xytext=(5, 4), fontsize=8)
    ax[0].axhline(c["macro_f1"], color="red", ls="--", lw=1, label=f"target macro F1 {c['macro_f1']}")
    ax[0].set_xlabel("size on disk (MB)")
    ax[0].set_ylabel("test macro F1")
    ax[0].set_title(f"Macro F1 vs size (limit {c['size_mb']} MB)")
    ax[0].legend(fontsize=8)
    ax[1].axhline(c["macro_f1"], color="red", ls="--", lw=1)
    ax[1].set_xlabel("single-image latency, 1 thread (ms, median)")
    ax[1].set_title(f"Macro F1 vs latency (limit {c['latency_ms']} ms)")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "tradeoff.png", dpi=130)
    plt.close(fig)


def main() -> None:
    cfg = load_config()
    c = cfg["constraints"]
    dv = read_json(RESULTS_DIR / "data_validation.json")
    ts = read_json(RESULTS_DIR / "train_summary.json")
    bt = read_json(RESULTS_DIR / "baseline_test_metrics.json")
    hw = read_json(RESULTS_DIR / "hardware.json")
    ps = read_json(RESULTS_DIR / "pruning_summary.json")
    log = read_csv(RESULTS_DIR / "training_log.csv")
    variants = read_csv(RESULTS_DIR / "variants.csv")
    per_class = read_csv(RESULTS_DIR / "per_class_f1_variants.csv")
    v = {r["variant"]: r for r in variants}
    plots(cfg, log, variants)

    base, st = v["fp32"], v["int8_static"]
    rec = choose(variants)
    size_ratio = float(base["size_mb"]) / float(st["size_mb"])
    speedup1 = float(base["latency_ms_p50_1thread"]) / float(st["latency_ms_p50_1thread"])
    f1_drop = (float(base["macro_f1"]) - float(st["macro_f1"])) * 100
    worst_q = sorted(per_class, key=lambda r: float(r["int8_static"]) - float(r["fp32"]))[:3]
    tr = dv["train"]

    L = []
    add = L.append
    add("# Project: real-time traffic-sign recognition for a low-cost dashcam\n")
    add("**Murat Açıkgöz, 79865** · Machine Learning (CYI5SE039CY), Group 11 · Individual project  ")
    add(f"Proposal: [`proposal.md`](proposal.md) · Data card: [`data_card.md`](data_card.md) · "
        f"Model card: [`model_card.md`](model_card.md) · Report generated {date.today().isoformat()}\n")

    add("## 1. Goal\n")
    add("Recognise the traffic sign in a cropped dashcam image (43 GTSRB classes) on the device's CPU, with no GPU "
        "and no cloud. The model is a success only if it meets **all** targets from the proposal at the same time:\n")
    add("| Target | Limit |\n|---|---|")
    add(f"| Macro F1 on the official test set | ≥ {c['macro_f1']} |")
    add(f"| Top-1 accuracy on the official test set | ≥ {pct(c['accuracy'], 0)} |")
    add(f"| Single-image latency (CPU, batch 1, median of {cfg['benchmark']['runs']} runs) | ≤ {c['latency_ms']} ms |")
    add(f"| Model size on disk | ≤ {c['size_mb']} MB |\n")

    add("## 2. Result in one table\n")
    add("| Variant | Test accuracy | Test macro F1 | Size (MB) | Latency p50 (ms) | Latency p50, 1 thread (ms) | "
        "Same prediction as fp32 | Meets all targets |")
    add("|---|---:|---:|---:|---:|---:|---:|:---:|")
    for r in variants:
        add(f"| {VARIANT_LABEL.get(r['variant'], r['variant'])} | {pct(r['accuracy'])} | {f(r['macro_f1'])} | "
            f"{f(r['size_mb'], 3)} | {f(r['latency_ms_p50'], 3)} | {f(r['latency_ms_p50_1thread'], 3)} | "
            f"{pct(r['agreement_with_fp32'])} | {yes(r['meets_all'])} |")
    add("")
    add(f"**Chosen model: {VARIANT_LABEL.get(rec['variant'], rec['variant'])}** - "
        + ("it meets every target and is the smallest variant within 0.5 macro-F1 points of the best one."
           if rec["meets_all"] == "True" else
           "no variant meets every target; this is the variant with the best macro F1 (see section 6)."))
    add("\n![Trade-off](results/tradeoff.png)\n")

    add("## 3. Data\n")
    add(f"GTSRB via `torchvision.datasets.GTSRB`: {dv['official_train_rows']:,} official training images and "
        f"{dv['official_test_rows']:,} official test images, 43 classes, resized once to "
        f"{cfg['data']['image_size']} × {cfg['data']['image_size']} RGB and cached. A stratified "
        f"{int(cfg['data']['val_fraction'] * 100)}% validation split (seed {cfg['seed']}) is taken from the training "
        f"images, giving **{tr['rows']:,} train / {dv['val']['rows']:,} validation / {dv['test']['rows']:,} test** "
        f"images. The test set is used only for the final numbers.\n")
    add(f"Validation checks: image shape and labels valid in every split, no missing class, "
        f"{dv['test_images_identical_to_a_training_image']} test images identical to a training image; all checks "
        f"passed: **{dv['all_checks_passed']}**. The classes are imbalanced: the training part has between "
        f"{tr['min_class_count']} and {tr['max_class_count']} images per class (**{tr['imbalance_ratio']}×**), "
        f"so macro F1 is the main metric and the loss is class-weighted. Normalisation statistics are computed on the "
        f"training part only (mean {dv['normalisation']['mean_rgb']}, std {dv['normalisation']['std_rgb']}).\n")
    add("![Class distribution](results/class_distribution.png)\n")

    add("## 4. Baseline\n")
    add(f"**Model.** TrafficCNN: three conv blocks (channels {cfg['model']['channels']}, 3 × 3 kernels, BatchNorm, "
        f"ReLU, max-pooling) and a {cfg['model']['hidden']}-unit head with dropout {cfg['model']['dropout']}: "
        f"**{ts['params']:,} parameters**. `QuantStub`/`DeQuantStub` are part of the model so the same class can be "
        f"quantized.\n")
    add(f"**Training.** Same config-driven pipeline as Lab 6 (`configs/base.yaml`, seed {cfg['seed']}): Adam "
        f"(lr {cfg['optimizer']['lr']}, weight decay {cfg['optimizer']['weight_decay']}), cosine schedule, batch "
        f"{cfg['data']['batch_size']}, {cfg['epochs']} epochs, inverse-frequency class weights, augmentation with "
        f"small rotations (±10°), shifts, scaling and brightness/contrast jitter. Horizontal flips are **not** used "
        f"because they change the meaning of signs such as *Keep left* / *Keep right*. The epoch with the best "
        f"validation macro F1 is kept (epoch {ts['best_epoch']}: val accuracy {pct(ts['best_val_acc'])}, val macro F1 "
        f"{f(ts['best_val_macro_f1'])}). Training took {float(ts['train_time_s']) / 60:.1f} min on the CPU below."
        + (f" MLflow run `{ts['mlflow_run_id']}`." if ts.get("mlflow_run_id") else "") + "\n")
    add("![Training curves](results/training_curves.png)\n")
    add(f"**Test result.** Accuracy **{pct(bt['accuracy'])}**, macro F1 **{f(bt['macro_f1'])}** "
        f"({bt['errors']} errors out of {bt['test_images']:,}). Validation is higher than test because the training "
        f"images come in tracks of near-identical frames of the same physical sign, so the random validation split "
        f"shares tracks with the training split; the official test set does not, which is why only test numbers "
        f"are reported as results.\n")
    add("Weakest classes (test F1):\n")
    add("| Class | Support | Precision | Recall | F1 |\n|---|---:|---:|---:|---:|")
    for w in bt["worst_classes"]:
        add(f"| {w['name']} | {w['support']} | {f(w['precision'], 3)} | {f(w['recall'], 3)} | {f(w['f1'], 3)} |")
    if bt["most_confused_pairs"]:
        add("\nMost frequent confusions: " + "; ".join(
            f"*{p['true']}* → *{p['predicted']}* ({p['count']})" for p in bt["most_confused_pairs"][:4]) + ".\n")
    add("![Confusion matrix](results/confusion_matrix.png)\n")

    add("## 5. Optimisation\n")
    add(f"**Planned optimisation - post-training INT8 quantization** (PyTorch eager mode, `{hw['quantized_engine']}` "
        f"backend). *Dynamic* quantization converts only the Linear layers. *Static* quantization fuses "
        f"Conv+BN+ReLU and Linear+ReLU, calibrates the activation ranges on {cfg['optimization']['calibration_images']} "
        f"training images (never test images) and quantizes the whole network with per-channel weights.\n")
    add(f"**Comparison - structured pruning.** In every conv layer the {int(ps['prune_ratio'] * 100)}% of filters "
        f"with the smallest L2 norm are removed and a genuinely smaller network is rebuilt (channels "
        f"{ps['channels_before']} → {ps['channels_after']}, {ps['params_before']:,} → {ps['params_after']:,} "
        f"parameters). Right after pruning the test macro F1 is {f(ps['test_macro_f1_before_finetune'])}; after "
        f"{ps['finetune_epochs']} fine-tuning epochs it is {f(v['pruned_fp32']['macro_f1'])}. The pruned network is "
        f"then also quantized with the same static INT8 procedure.\n")
    add(f"**Effect of INT8 static quantization on the baseline:** size {f(base['size_mb'], 3)} → "
        f"{f(st['size_mb'], 3)} MB (**{size_ratio:.1f}× smaller**), single-thread latency "
        f"{f(base['latency_ms_p50_1thread'], 3)} → {f(st['latency_ms_p50_1thread'], 3)} ms (**{speedup1:.2f}×**), "
        f"macro F1 change **{-f1_drop:+.2f} points**, and {pct(st['agreement_with_fp32'])} of test images get the same "
        f"prediction as the float32 model.\n")
    add("Classes that lost the most F1 through static INT8 quantization:\n")
    add("| Class | F1 fp32 | F1 INT8 static | F1 pruned + INT8 |\n|---|---:|---:|---:|")
    for r in worst_q:
        add(f"| {r['name']} | {f(r['fp32'], 3)} | {f(r['int8_static'], 3)} | {f(r['pruned_int8'], 3)} |")
    add("")
    add(f"Latency protocol: one normalised test image, `model.eval()` and `torch.no_grad()`, "
        f"{cfg['benchmark']['warmup']} warm-up calls discarded, {cfg['benchmark']['runs']} timed calls with "
        f"`time.perf_counter()`, median reported (p95 in `results/variants.csv`, every call in "
        f"`results/latency_raw.json`). Measured with the default {hw['torch_threads']} PyTorch threads and with 1 "
        f"thread, because a low-cost dashcam CPU has few cores; a variant meets the latency target only if both "
        f"medians are ≤ {c['latency_ms']} ms.\n")

    add("## 6. Discussion\n")
    meets = [VARIANT_LABEL.get(r["variant"], r["variant"]) for r in variants if r["meets_all"] == "True"]
    fails = []
    for r in variants:
        miss = [n for n, k in (("macro F1", "meets_f1"), ("accuracy", "meets_accuracy"),
                               ("latency", "meets_latency"), ("size", "meets_size")) if r[k] != "True"]
        if miss:
            fails.append(f"{VARIANT_LABEL.get(r['variant'], r['variant'])} misses {', '.join(miss)}")
    if len(meets) == len(variants):
        add(f"1. **Which variants are a success.** All {len(variants)} variants meet every target, so the choice "
            "between them is made on size, speed and accuracy together, not on the limits alone.\n")
    else:
        add("1. **Which variants are a success.** "
            + (f"{'; '.join(meets)} meet every target." if meets else "No variant meets every target.")
            + (f" {'; '.join(fails)}." if fails else "") + "\n")
    add(f"2. **Size is the constraint INT8 changes most.** Float32 weights take 4 bytes and INT8 weights 1 byte, so "
        f"static quantization makes the file {size_ratio:.1f}× smaller"
        + (" (scales, zero-points and the file format keep it a little below an exact 4×)" if size_ratio < 4 else "")
        + ". Structured pruning removes "
        f"{100 * (1 - ps['params_after'] / ps['params_before']):.0f}% of the parameters, and the two methods stack: "
        f"pruned + INT8 is {f(v['pruned_int8']['size_mb'], 3)} MB.\n")
    if base["meets_latency"] == "True":
        add(f"3. **Latency was not the binding constraint.** Even the float32 baseline needs only "
            f"{f(base['latency_ms_p50_1thread'], 3)} ms per image on one thread, below {c['latency_ms']} ms, so the "
            f"INT8 speed-up ({speedup1:.2f}× on one thread) buys headroom for a sign detector, tracking or a slower "
            f"dashcam CPU rather than being required here.\n")
    else:
        add(f"3. **Latency.** The float32 baseline needs {f(base['latency_ms_p50_1thread'], 3)} ms per image on one "
            f"thread, above the {c['latency_ms']} ms limit; INT8 static runs at "
            f"{f(st['latency_ms_p50_1thread'], 3)} ms ({speedup1:.2f}×).\n")
    add(f"4. **Accuracy cost.** Static INT8 changed macro F1 by {-f1_drop:+.2f} points; the per-class table shows "
        f"whether the loss is spread evenly or concentrated in a few classes, which the average alone would hide. "
        f"Pruning costs accuracy at first (macro F1 {f(ps['test_macro_f1_before_finetune'])} before fine-tuning) and "
        f"fine-tuning recovers most of it.\n")
    dyn = v["int8_dynamic"]
    if float(dyn["latency_ms_p50"]) > float(base["latency_ms_p50"]):
        add(f"5. **Dynamic INT8 is smaller but not faster.** It quantizes only the Linear layers "
            f"({f(base['size_mb'], 3)} → {f(dyn['size_mb'], 3)} MB, because most weights are in fc1), but the "
            f"convolutions, where almost all the computation happens, stay in float32, and every Linear call adds a "
            f"quantize/dequantize step for the activations. Its latency is therefore slightly worse than float32 "
            f"({f(dyn['latency_ms_p50'], 3)} vs {f(base['latency_ms_p50'], 3)} ms). Only static quantization, which "
            f"keeps the whole network in INT8, gives the speed-up.\n")
    else:
        add(f"5. **Dynamic vs static INT8.** Dynamic quantization of the Linear layers gives "
            f"{f(dyn['size_mb'], 3)} MB and {f(dyn['latency_ms_p50'], 3)} ms; static quantization of the whole "
            f"network gives {f(st['size_mb'], 3)} MB and {f(st['latency_ms_p50'], 3)} ms.\n")
    pf = v["pruned_fp32"]
    pr_drop = (float(base["macro_f1"]) - float(pf["macro_f1"])) * 100
    ft_log = read_csv(RESULTS_DIR / "pruning_finetune_log.csv")
    add(f"6. **Quantization beats pruning for this model.** Pruning half of the filters left "
        f"{100 * ps['params_after'] / ps['params_before']:.0f}% of the parameters and cut the single-thread latency "
        f"to {f(pf['latency_ms_p50_1thread'], 3)} ms, but even after fine-tuning it lost {pr_drop:.1f} macro-F1 "
        f"points and is still larger ({f(pf['size_mb'], 3)} MB) than the static INT8 model "
        f"({f(st['size_mb'], 3)} MB), which lost {f1_drop:.2f} points. Pruning + INT8 is the smallest model "
        f"({f(v['pruned_int8']['size_mb'], 3)} MB) but carries the pruning accuracy loss. The planned optimisation "
        f"from the proposal - post-training INT8 quantization - is therefore the right choice here.\n")
    add(f"7. **Why the pruned network collapses before fine-tuning.** Removing half of the filters in every layer "
        f"at once changes the input of every following layer, so the BatchNorm statistics and the learned features "
        f"no longer match: test accuracy falls to {pct(ps['test_accuracy_before_finetune'])}, below the "
        f"{100 / 43:.1f}% of random guessing. The kept filters still carry what was learned: after one "
        f"fine-tuning epoch the validation macro F1 is {f(ft_log[0]['val_macro_f1'])}, while training from scratch "
        f"reached only {f(log[0]['val_macro_f1'])} after its first epoch. Gradual pruning (smaller steps with "
        f"fine-tuning in between) would avoid the collapse.\n")
    add("8. **Limitations.** GTSRB contains pre-cropped signs from German roads only; a real dashcam also needs a "
        "detector to find the sign, and other countries, night scenes, rain and motion blur are under-represented. "
        "The latency was measured on a laptop CPU, not on dashcam hardware; the 1-thread number is the closer "
        "estimate.\n")

    add("## 7. Conclusions\n")
    add(f"1. The float32 baseline reaches {pct(base['accuracy'])} test accuracy and macro F1 {f(base['macro_f1'])} "
        f"with {ts['params']:,} parameters ({f(base['size_mb'], 2)} MB).")
    add(f"2. Post-training static INT8 quantization makes the model {size_ratio:.1f}× smaller and "
        f"{speedup1:.2f}× faster on one thread at a macro-F1 change of {-f1_drop:+.2f} points.")
    add(f"3. Recommended for the dashcam: **{VARIANT_LABEL.get(rec['variant'], rec['variant'])}** - "
        f"accuracy {pct(rec['accuracy'])}, macro F1 {f(rec['macro_f1'])}, {f(rec['size_mb'], 3)} MB, "
        f"{f(rec['latency_ms_p50_1thread'], 3)} ms per image on one thread.\n")

    add("## 8. Reproducibility\n")
    add(f"Hardware: {hw['cpu']}, {hw['logical_cpus']} logical CPUs, {hw['os']}; Python {hw['python']}, "
        f"PyTorch {hw['torch']}. Package versions: `results/versions.txt` (it compares against the full course "
        f"`requirements.txt`; only the packages the project imports were installed, so the others are listed as "
        f"not installed).\n")
    add("```bash\npython project/src/run_all.py     # data -> train -> evaluate -> optimise -> this report\n```\n")
    add("| Step | Script | Main outputs |\n|---|---|---|")
    add("| 1 Data download, cache, validation | `src/validate_data.py` | `data_validation.json`, `class_counts.csv` |")
    add("| 2 Baseline training | `src/train.py` | `models/baseline_fp32.pt`, `training_log.csv` |")
    add("| 3 Test evaluation | `src/evaluate.py` | `baseline_test_metrics.json`, `per_class_baseline.csv` |")
    add("| 4 INT8 quantization and pruning | `src/optimize.py` | `variants.csv`, `per_class_f1_variants.csv` |")
    add("| 5 Report | `src/make_report.py` | `README.md`, `model_card.md`, `data_card.md`, figures |")
    (PROJECT_DIR / "README.md").write_text("\n".join(L) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------------------------------ model card
    M = []
    M.append("# Model card - TrafficCNN for dashcam traffic-sign recognition\n")
    M.append("**Author:** Murat Açıkgöz (79865) · Machine Learning (CYI5SE039CY) individual project\n")
    M.append("## Model details")
    M.append(f"- Convolutional network, 3 conv blocks {cfg['model']['channels']} + {cfg['model']['hidden']}-unit "
             f"head, {ts['params']:,} parameters, input 3 × 32 × 32 RGB, output 43 class scores.")
    M.append(f"- Released variant: **{VARIANT_LABEL.get(rec['variant'], rec['variant'])}** "
             f"(`results/models/{rec['variant']}.pt`, {f(rec['size_mb'], 3)} MB). The float32 baseline is "
             f"`results/models/fp32.pt`.")
    M.append(f"- Trained with PyTorch {hw['torch']} on CPU, seed {cfg['seed']}; config `configs/base.yaml`.\n")
    M.append("## Intended use")
    M.append("- Classifying an already cropped image of a traffic sign into one of the 43 GTSRB classes, as one part "
             "of a driver-assistance prototype that warns the driver.")
    M.append("- **Not** intended for controlling a vehicle or as a safety-certified component: the driver stays "
             "responsible, and a wrong warning must never trigger an action by itself.\n")
    M.append("## Training and evaluation data")
    M.append(f"- GTSRB, {tr['rows']:,} training / {dv['val']['rows']:,} validation images (stratified split of the "
             f"official training set) and the official {dv['test']['rows']:,}-image test set. See "
             f"[`data_card.md`](data_card.md).\n")
    M.append("## Metrics (official test set)")
    M.append("| Variant | Accuracy | Macro F1 | Size (MB) | Latency p50, 1 thread (ms) |\n|---|---:|---:|---:|---:|")
    for r in variants:
        M.append(f"| {VARIANT_LABEL.get(r['variant'], r['variant'])} | {pct(r['accuracy'])} | {f(r['macro_f1'])} | "
                 f"{f(r['size_mb'], 3)} | {f(r['latency_ms_p50_1thread'], 3)} |")
    M.append(f"\nLatency measured on {hw['cpu']} ({hw['os']}).\n")
    M.append("## Limitations and risks")
    M.append("- Trained only on German signs, mostly in daylight; other countries' signs, night, rain, snow, heavy "
             "motion blur and partly covered signs are under-represented, so accuracy there is unknown and likely lower.")
    M.append("- Works on crops: it needs a separate sign detector in a real dashcam, and a crop that contains no sign "
             "is still forced into one of the 43 classes (there is no 'no sign' class).")
    weakest = ", ".join(w["name"] for w in bt["worst_classes"][:3])
    conf = "; ".join(f"{p['true']} → {p['predicted']} ({p['count']})" for p in bt["most_confused_pairs"][:3])
    M.append(f"- Weakest classes on the test set: {weakest}. Most frequent confusions: {conf}. Confusing a priority "
             f"or warning sign with another sign can give the driver a wrong warning, so these classes need more data.")
    M.append("- Quantization can hurt some classes more than the average shows; check "
             "`results/per_class_f1_variants.csv` before replacing the model.\n")
    M.append("## Recommendations")
    M.append("- Show a warning only when the prediction is stable over several consecutive frames, and evaluate on "
             "local road data before any real use.")
    (PROJECT_DIR / "model_card.md").write_text("\n".join(M) + "\n", encoding="utf-8")

    # ------------------------------------------------------------------------------------------ data card
    D = []
    D.append("# Data card - GTSRB (German Traffic Sign Recognition Benchmark), as used in the project\n")
    D.append("## Source")
    D.append("- **Dataset:** German Traffic Sign Recognition Benchmark, created by the Institut für Neuroinformatik, "
             "Ruhr-Universität Bochum, for the IJCNN 2011 competition.")
    D.append("- **Accessed via:** `torchvision.datasets.GTSRB(split='train' | 'test', download=True)`.")
    D.append("- **Citation:** J. Stallkamp, M. Schlipsing, J. Salmen, C. Igel. *The German Traffic Sign Recognition "
             "Benchmark: A multi-class classification competition.* IJCNN 2011, pp. 1453-1460.")
    D.append("- **Website:** https://benchmark.ini.rub.de/gtsrb_dataset.html\n")
    D.append("## License and access")
    D.append("- Publicly available and free to download for research and teaching. The images are photos of public "
             "roads taken from a moving car.\n")
    D.append("## Size and splits")
    D.append(f"- Official training split (torchvision): **{dv['official_train_rows']:,}** images; official test set: "
             f"**{dv['official_test_rows']:,}** images; 43 classes. (The full original benchmark lists about 39,000 "
             f"training images; the torchvision training archive contains {dv['official_train_rows']:,}.)")
    D.append(f"- Project split: **{tr['rows']:,} train / {dv['val']['rows']:,} validation** (stratified, "
             f"{int(cfg['data']['val_fraction'] * 100)}%, seed {cfg['seed']}) and the untouched **{dv['test']['rows']:,} test** "
             f"images.")
    D.append(f"- Original image sizes vary from about 15 × 15 to 250 × 250 pixels; all are resized to "
             f"{cfg['data']['image_size']} × {cfg['data']['image_size']} RGB (uint8) and cached in `data/` (git-ignored).")
    D.append(f"- SHA256 of the cached tensors: train `{tr['sha256'][:16]}…`, validation "
             f"`{dv['val']['sha256'][:16]}…`, test `{dv['test']['sha256'][:16]}…` (full hashes in "
             f"`results/data_validation.json`).\n")
    D.append("## Fields")
    D.append("| Field | Type | Description |\n|---|---|---|")
    D.append("| image | uint8 tensor 3 × 32 × 32 | RGB crop of one traffic sign with a small border |")
    D.append("| label | int 0-42 | ClassId of the sign (names in `results/class_counts.csv`) |\n")
    D.append("## Quality checks (results/data_validation.json)")
    D.append(f"- Shapes and labels valid in every split, no missing class: **{dv['all_checks_passed']}**.")
    D.append(f"- Test images identical to a training image: {dv['test_images_identical_to_a_training_image']}.")
    D.append(f"- Class balance (train part): {tr['min_class_count']} to {tr['max_class_count']} images per class, "
             f"**{tr['imbalance_ratio']}×** imbalance - handled with class-weighted loss and macro F1.\n")
    D.append("## Known biases and limitations")
    D.append("- **Geography:** German signs only; signs in other countries (e.g. Turkey, Poland) differ in shape, "
             "colour and fonts.")
    D.append("- **Conditions:** mostly daylight; night, rain, snow and glare are rare.")
    D.append("- **Tracks:** training images come in tracks of about 30 frames of the same physical sign, so a random "
             "validation split contains near-duplicates of training images and over-estimates accuracy; the official "
             "test set is independent and is the only source of reported results.")
    D.append("- **Imbalance:** frequent signs (speed limits, priority road, yield) have about 10× more images than "
             "rare ones (e.g. *Speed limit 20*, *Dangerous curve left*).\n")
    D.append("## Privacy")
    D.append("- Crops contain only traffic signs; no faces or licence plates are expected in the 32 × 32 crops. No "
             "personal data is used.\n")
    D.append("## Processing in this project")
    D.append("- Resize to 32 × 32, per-channel normalisation with statistics from the training part only, training-time "
             "augmentation (rotation ±10°, shift ±10%, scale 0.9-1.1, brightness/contrast ±30%), no flips.")
    (PROJECT_DIR / "data_card.md").write_text("\n".join(D) + "\n", encoding="utf-8")
    print("Wrote project/README.md, project/model_card.md, project/data_card.md")


if __name__ == "__main__":
    main()
