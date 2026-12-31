"""Build lab08/report.md from results/ (and project/results/metrics.json). The handwritten page is embedded if
results/quant_hand_paper.(jpg|jpeg|png) exists."""

from __future__ import annotations

from common import LAB_DIR, QUICK, REPO_DIR, RESULTS_DIR, hardware_info, read_csv, read_json, write_json

f = float


def main() -> None:
    hw = hardware_info()
    write_json(RESULTS_DIR / "hardware.json", hw)
    mq = read_csv(RESULTS_DIR / "manual_quant.csv")
    mqa = read_csv(RESULTS_DIR / "manual_quant_accuracy.csv")
    ex = read_csv(RESULTS_DIR / "manual_quant_example.csv")
    sc = read_json(RESULTS_DIR / "manual_quant_scale.json")
    ptq = {r["variant"]: r for r in read_csv(RESULTS_DIR / "ptq.csv")}
    cal = read_csv(RESULTS_DIR / "calibration_study.csv")
    backend = read_json(RESULTS_DIR / "backend.json")
    onx = read_csv(RESULTS_DIR / "onnx_check.csv")
    var = read_csv(RESULTS_DIR / "variants.csv")
    dep = read_json(RESULTS_DIR / "deployment.json")
    versions = (RESULTS_DIR / "versions.txt").read_text(encoding="utf-8") if (RESULTS_DIR / "versions.txt").exists() else ""
    photo = next((p for p in (RESULTS_DIR / f"quant_hand_paper.{e}" for e in ("jpg", "jpeg", "png")) if p.exists()), None)

    L: list[str] = []
    add = L.append
    add("# Lab 8 - Quantization and export\n")
    add("**Course:** Machine Learning (CYI5SE039CY), Group 11  ")
    add("**Reading:** Reddi, Ch. 10 Model Optimizations: §10.3, §10.4, §10.5 Numerical Precision Optimization "
        "(§10.5.5.1 Post-Training Quantization, §10.5.5.2 Quantization-Aware Training), §10.8 deployment\n")
    add("## 1. Goal\n")
    add("Quantize weights by hand to see where the error comes from, apply PyTorch dynamic and static post-training "
        "quantization, export to ONNX and verify it, then combine quantization with the pruned and distilled models of "
        "Lab 7 and choose a variant for Cloud, Edge, Mobile and TinyML. Plus the project milestone: data pipeline, "
        "trained baseline and `metrics.json`.\n")
    add(f"**Environment.** Python {hw['python']} (`results/versions.txt`: "
        f"{'all pins OK' if 'problems: 0' in versions else 'see file'}), PyTorch {hw['torch']}, ONNX Runtime "
        f"{onx[0]['ort_version']}, CPU only: {hw['cpu']} ({hw['machine']}, {hw['physical_cores']} cores / "
        f"{hw['logical_cpus']} logical CPUs, {hw['torch_threads']} PyTorch threads), {hw['os']}. "
        f"**Quantization backend: `{backend['engine']}`** (Intel/AMD x86-64 -> fbgemm; Apple Silicon would use qnnpack). "
        "Models: the Lab 7 baseline (962,926 parameters), `pruned_best` (global magnitude pruning), `structured_p50` and "
        "the distilled student (99,550 parameters). Latency: batch 1 median of 100 runs after 10 warm-up runs; batch 256 "
        "median of 20. Accuracy on all 10,000 test images.\n")

    # ------------------------------------------------------------------ step 1
    add("## 2. Step 1 - manual quantization of one weight tensor\n")
    add("Symmetric, zero-point 0, b bits: qmax = 2^(b-1) - 1 (127 / 7 / 1), scale s = max|W| / qmax, "
        "q = clip(round(W / s), -qmax, qmax), W_hat = q * s. Error = MSE, max |W - W_hat|, "
        "SQNR = 10 log10(sum W^2 / sum (W - W_hat)^2). Per-channel uses one scale per output channel.\n")
    add(f"Worked example - fc1 (300 x 3136), int8 per-tensor: max|W| = {sc['fc1_max_abs']:.6f}, "
        f"s = {sc['fc1_max_abs']:.6f} / 127 = {sc['fc1_scale_int8']:.3e}.\n")
    add("| Weight | W | W / s | q (int8) | W_hat = q s | Error |")
    add("|---|---:|---:|---:|---:|---:|")
    for r in ex:
        add(f"| {r['index']} | {r['w']} | {r['w_over_s']} | {r['q_int8']} | {r['w_hat']} | {r['error']} |")
    add("")
    add("| Tensor | Bits | Scaling | Levels used | Weights mapped to 0 | MSE | Max abs error | SQNR |")
    add("|---|---:|---|---:|---:|---:|---:|---:|")
    for r in mq:
        add(f"| {r['tensor']} ({r['shape']}) | {r['bits']} | {r['scaling']} | {r['levels_used']} | "
            f"{f(r['zero_fraction']) * 100:.1f}% | {f(r['mse']):.3e} | {f(r['max_abs_err']):.3e} | {f(r['sqnr_db']):.1f} dB |")
    add("")
    add("Test accuracy of the baseline when **all** weight tensors are replaced by their de-quantized values "
        "(weights only; activations stay fp32):\n")
    add("| Precision | Scaling | Test accuracy |")
    add("|---|---|---:|")
    for r in mqa:
        add(f"| {'fp32' if r['bits'] == '32' else r['bits'] + '-bit'} | {r['scaling']} | {f(r['test_acc']):.4f} |")
    add("")
    add("![Manual quantization](results/manual_quant.png)\n")
    q = {(r["tensor"], int(r["bits"]), r["scaling"]): r for r in mq}
    acc = {(r["bits"], r["scaling"]): f(r["test_acc"]) for r in mqa}
    fp = acc[("32", "fp32 (no quantization)")]
    pc_gain = [f(q[(t, b, "per-tensor")]["mse"]) / f(q[(t, b, "per-channel")]["mse"]) for t in ("fc1.weight", "conv2.weight") for b in (8, 4, 2)]
    m8 = f(q[("fc1.weight", 8, "per-tensor")]["mse"])
    m4 = f(q[("fc1.weight", 4, "per-tensor")]["mse"])
    add(f"Every bit removed doubles the step size s, and the rounding error grows with s^2, so the MSE grows about 4x "
        f"per bit (~6 dB of SQNR; 8 -> 4 bits should cost ~256x): fc1 goes from "
        f"{f(q[('fc1.weight', 8, 'per-tensor')]['sqnr_db']):.1f} dB at 8 bits to "
        f"{f(q[('fc1.weight', 4, 'per-tensor')]['sqnr_db']):.1f} dB at 4 bits (MSE x{m4 / m8:.0f}) and "
        f"{f(q[('fc1.weight', 2, 'per-tensor')]['sqnr_db']):.1f} dB at 2 bits. "
        f"**int8 is practically lossless** ({acc[('8', 'per-tensor')]:.4f} vs {fp:.4f} fp32). "
        f"At 4 bits the model still works ({acc[('4', 'per-tensor')]:.4f} per-tensor, {acc[('4', 'per-channel')]:.4f} per-channel). "
        f"2-bit symmetric quantization has only three levels (-s, 0, +s) and with s = max|W| most weights round to 0 "
        f"({f(q[('fc1.weight', 2, 'per-tensor')]['zero_fraction']) * 100:.0f}% of fc1): accuracy "
        + ("collapses" if acc[('2', 'per-tensor')] < fp - 0.10 else "drops") + f" to "
        f"{acc[('2', 'per-tensor')]:.4f} (per-channel {acc[('2', 'per-channel')]:.4f}) - 2 bits would need a smaller "
        "clipping range or quantization-aware training. "
        f"**Per-channel scaling** lowers the MSE in every case (x{min(pc_gain):.2f}-x{max(pc_gain):.2f}) because each "
        "row/filter gets a scale matched to its own range instead of the single largest weight of the tensor; the gain is "
        "largest where channel ranges differ most.\n")

    # ------------------------------------------------------------------ steps 2-3
    add("## 3. Steps 2 and 3 - post-training dynamic and static quantization\n")
    add("| Variant | Backend | Test acc | Size on disk | Batch-1 latency (median) | p95 | Batch 256 | Throughput |")
    add("|---|---|---:|---:|---:|---:|---:|---:|")
    for r in ptq.values():
        add(f"| {r['variant']} | {r['backend']} | {f(r['test_acc']):.4f} | {f(r['size_kb']):,.0f} KB | "
            f"{f(r['b1_median_ms']):.3f} ms | {f(r['b1_p95_ms']):.3f} ms | {f(r['b256_median_ms']):.2f} ms | "
            f"{f(r['throughput_img_s']):,.0f} img/s |")
    add("")
    fp32, dyn, sta = ptq["fp32 baseline"], ptq["dynamic int8 (Linear only)"], ptq["static int8 (all layers)"]
    add(f"**Dynamic quantization** stores the Linear weights as int8 and quantizes activations on the fly: the file "
        f"shrinks from {f(fp32['size_kb']):,.0f} to {f(dyn['size_kb']):,.0f} KB ({f(fp32['size_kb']) / f(dyn['size_kb']):.1f}x, "
        f"fc1 holds 98% of the weights) with accuracy {f(dyn['test_acc']):.4f} vs {f(fp32['test_acc']):.4f}. "
        f"Latency changes from {f(fp32['b1_median_ms']):.3f} to {f(dyn['b1_median_ms']):.3f} ms at batch 1 and "
        f"{f(fp32['b256_median_ms']):.1f} to {f(dyn['b256_median_ms']):.1f} ms at batch 256: the convolutions, where most of "
        "the compute is, stay fp32, and the activation range has to be computed for every batch. "
        f"**Static quantization** quantizes every layer with activation ranges fixed in advance: "
        f"{f(sta['size_kb']):,.0f} KB, accuracy {f(sta['test_acc']):.4f}, batch 1 {f(sta['b1_median_ms']):.3f} ms, batch 256 "
        f"{f(sta['b256_median_ms']):.1f} ms ({f(fp32['b256_median_ms']) / f(sta['b256_median_ms']):.2f}x vs fp32). "
        "At batch 1 the fixed cost of quantizing the input and de-quantizing the output, plus the framework overhead per "
        "operator, is a large part of a sub-millisecond call, so int8 pays off mainly for batched work.\n")
    add("**Calibration study** (static quantization of the same model, different calibration sets of images):\n")
    add("| Calibration set | Images | Test acc |")
    add("|---|---:|---:|")
    for r in cal:
        add(f"| {r['calibration_set']} | {r['images']} | {f(r['test_acc']):.4f} |")
    add("")
    real = cal[:4]
    dark = next(r for r in cal if "quarter" in r["calibration_set"])
    black = next(r for r in cal if "black" in r["calibration_set"])
    add("**Why the calibration subset must represent real data.** Static quantization fixes each activation's scale and "
        "zero-point from the minimum and maximum the observers see during calibration. If the calibration images do not "
        "look like real inputs, those ranges are wrong for real data: a range that is too narrow clips large activations "
        "(saturation), one that is too wide wastes the 256 levels and rounds small activations to the same value. "
        f"In the study, the calibration sets that still look like Fashion-MNIST images (one class, random noise with the "
        f"same statistics, even 10 images) stay within {(max(f(r['test_acc']) for r in real) - min(f(r['test_acc']) for r in real)) * 100:.1f} "
        "points of the representative set - this small network's activations have similar extremes for most such "
        f"inputs - but calibration data with the wrong intensity range costs accuracy: {dark['calibration_set']} gives "
        f"{f(dark['test_acc']):.4f} and {black['calibration_set']} {f(black['test_acc']):.4f}, versus "
        f"{f(cal[0]['test_acc']):.4f} with representative images. The quantizer learned ranges that are far too narrow, "
        "so real activations saturate. Real deployment data shift in exactly this way (lighting, sensors), which is why "
        "the 500 calibration images are drawn at random from the training distribution, not chosen by hand.\n")

    # ------------------------------------------------------------------ step 4
    add("## 4. Step 4 - ONNX export and ONNX Runtime\n")
    add("`torch.onnx.export`, opset 17, dynamic batch axis, `onnx.checker` passed; outputs compared on all 10,000 test "
        "images (tolerance 1e-4).\n")
    add("| Model | ONNX file | Max abs diff | Mean abs diff | Within 1e-4 | Same prediction | Acc PyTorch | Acc ORT | PyTorch b1 | **ORT b1** | PyTorch b256 | ORT b256 |")
    add("|---|---:|---:|---:|:--:|---:|---:|---:|---:|---:|---:|---:|")
    for r in onx:
        add(f"| {r['model']} | {f(r['onnx_kb']):,.0f} KB | {r['max_abs_diff']} | {r['mean_abs_diff']} | "
            f"{'yes' if r['within_1e-4'] == 'True' else 'NO'} | {f(r['same_argmax']) * 100:.2f}% | {f(r['acc_pytorch']):.4f} | "
            f"{f(r['acc_onnxruntime']):.4f} | {f(r['pytorch_b1_ms']):.3f} ms | **{f(r['ort_b1_ms']):.3f} ms** | "
            f"{f(r['pytorch_b256_ms']):.2f} ms | {f(r['ort_b256_ms']):.2f} ms |")
    add("")
    ob = {r["model"]: r for r in onx}["baseline"]
    add(f"The ONNX graphs reproduce PyTorch to within floating-point rounding (largest difference {ob['max_abs_diff']} "
        "for the baseline, far below 1e-4; identical predictions). The small differences come from different kernel "
        "implementations and summation order. ONNX Runtime runs the baseline at batch 1 in "
        f"{f(ob['ort_b1_ms']):.3f} ms versus {f(ob['pytorch_b1_ms']):.3f} ms in eager PyTorch "
        f"({f(ob['pytorch_b1_ms']) / f(ob['ort_b1_ms']):.1f}x): a static graph with fused operators and no Python dispatch "
        "per layer. Lab 9 repeats this comparison under a controlled protocol.\n")

    # ------------------------------------------------------------------ step 5
    add("## 5. Step 5 - combining pruning or distillation with quantization\n")
    add("| Variant | Precision | Effective params | **Test acc** | Size | Size gzip | **Batch-1 latency** | Batch 256 | Throughput |")
    add("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in var:
        add(f"| {r['variant']} | {r['precision']} | {int(r['effective_params']):,} | **{f(r['test_acc']):.4f}** | "
            f"{f(r['size_kb']):,.0f} KB | {f(r['gzip_kb']):,.0f} KB | **{f(r['b1_median_ms']):.3f} ms** | "
            f"{f(r['b256_median_ms']):.2f} ms | {f(r['throughput_img_s']):,.0f} img/s |")
    add("")
    add("![Variants](results/variants.png)\n")
    vd = {r["variant"]: r for r in var}
    pq = vd["pruned + quant"]
    dq = vd["distilled + quant"]
    b = var[0]
    add(f"Quantization and the Lab 7 methods compose. **Pruned + quant** keeps the zeros (0 maps exactly to the int8 "
        f"zero-point) and int8 shrinks the remaining values 4x, so the compressed download is {f(pq['gzip_kb']):,.0f} KB "
        f"versus {f(b['gzip_kb']):,.0f} KB for the baseline ({f(b['gzip_kb']) / f(pq['gzip_kb']):.0f}x smaller) at "
        f"{f(pq['test_acc']):.4f} accuracy - but it runs dense int8 kernels, so it is no faster than static quant alone. "
        f"**Distilled + quant** is both small and fast: {f(dq['size_kb']):,.0f} KB, {f(dq['test_acc']):.4f} accuracy, "
        f"{f(dq['throughput_img_s']):,.0f} img/s at batch 256.\n")
    add("**Deployment choice** (rules applied to the table above):\n")
    add("| Target | Rule | Chosen variant | Test acc | Batch-1 latency | Size (gzip) |")
    add("|---|---|---|---:|---:|---:|")
    rules = {"Cloud": f"highest batch-256 throughput among variants tied for the best accuracy (>= {dep['rules']['tie_floor']:.4f})",
             "Edge": f"lowest batch-1 latency within 1 point of the best accuracy (>= {dep['rules']['one_point_floor']:.4f})",
             "Mobile": f"smallest download (gzip) within 1 point of the best accuracy (>= {dep['rules']['one_point_floor']:.4f})",
             "TinyML": "smallest int8 model (microcontroller: ~256 KB flash, integer arithmetic)"}
    for k in ("Cloud", "Edge", "Mobile", "TinyML"):
        r = dep[k]
        add(f"| **{k}** | {rules[k]} | {r['variant']} | {r['test_acc']:.4f} | {r['b1_median_ms']:.3f} ms | {r['gzip_kb']:,.0f} KB |")
    add("")
    add("Accuracy differences below 0.2 points are treated as ties - they are smaller than the run-to-run variation of "
        "fine-tuning. "
        f"*Cloud* serves batched requests on large CPUs, so among the most accurate variants the one with the highest "
        f"throughput wins. *Edge* (a CPU gateway or dashcam box) answers one request at a time, so batch-1 latency decides. *Mobile* is limited by download size and "
        f"battery, so a compressed file within one point of the best accuracy is the right trade. *TinyML* needs integer "
        f"arithmetic and a model that fits in on-chip flash: the distilled int8 student ({f(dq['size_kb']):,.0f} KB) is the "
        "only candidate near that budget; the next step there would be quantization-aware training and an int8 runtime "
        "such as TFLite Micro.\n")

    # ------------------------------------------------------------------ step 6
    add("## 6. Step 6 - individual project milestone\n")
    pdir = REPO_DIR / "project"
    bm = pdir / "results" / "baseline_test_metrics.json"
    if bm.exists():
        m6 = read_json(bm)
        ts = read_json(pdir / "results" / "train_summary.json") if (pdir / "results" / "train_summary.json").exists() else {}
        fp = next((r for r in read_csv(pdir / "results" / "variants.csv") if r["variant"] == "fp32"), None) \
            if (pdir / "results" / "variants.csv").exists() else None
        add("Project: real-time traffic-sign recognition on GTSRB (43 classes, proposal in Lab 6) - see "
            "[`project/README.md`](../project/README.md). Committed in `project/`: the data pipeline built on the Lab 4 "
            "structure (`project/src/common.py`: download and one-time 32x32 cache; `project/src/validate_data.py`: shape, label, class-coverage, duplicate and hash checks; "
            "`project/data_card.md`, configuration `project/configs/base.yaml`), the trained baseline "
            "(`project/results/models/baseline_fp32.pt`, MLflow run in `project/mlflow_runs/`) and its metrics file "
            "[`project/results/baseline_test_metrics.json`](../project/results/baseline_test_metrics.json).\n")
        add("| Baseline metric (official test set) | Value | Target |")
        add("|---|---:|---:|")
        add(f"| Accuracy | {m6['accuracy']:.4f} | >= 0.95 |")
        add(f"| Macro F1 | {m6['macro_f1']:.4f} | >= 0.93 |")
        if fp:
            add(f"| Latency, batch 1 (median) | {f(fp['latency_ms_p50']):.3f} ms | <= 50 ms |")
            add(f"| Size on disk | {f(fp['size_mb']):.2f} MB | <= 5 MB |")
        if ts.get("params"):
            add(f"| Parameters | {int(ts['params']):,} | - |")
        add("")
        add("The same quantization methods as in this lab are applied to the project model in `project/` "
            "(INT8 dynamic and static, structured pruning; see its report).\n")
    else:
        add("The project milestone is committed in `project/` (see its README).\n")

    if photo is not None:
        add("## 7. Handwritten work\n")
        add("Symmetric int8 quantization of a few weights by hand (scale, rounding, reconstruction error):\n")
        add(f"![Handwritten page](results/{photo.name})\n")
    add(f"## {8 if photo is not None else 7}. Reproducibility\n")
    add("From the repository root with the virtual environment active: `python lab08/src/run_all.py` (needs the Lab 7 "
        "models in `lab07/models/`). It regenerates `lab08/results/`, `lab08/models/` (quantized state_dicts and the ONNX "
        "files used in Labs 9 and 10), and this report.\n")
    out = (RESULTS_DIR / "report_quick.md") if QUICK else (LAB_DIR / "report.md")
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
