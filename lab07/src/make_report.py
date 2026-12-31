"""Build lab07/report.md from the files in results/ (no numbers are typed by hand). The handwritten page is
embedded if results/kd_hand_calc_paper.(jpg|jpeg|png) exists."""

from __future__ import annotations

from common import LAB_DIR, QUICK, RESULTS_DIR, hardware_info, read_csv, read_json, write_json

f = float


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def main() -> None:
    hw = hardware_info()
    write_json(RESULTS_DIR / "hardware.json", hw)
    base = read_json(RESULTS_DIR / "baseline.json")
    un = read_csv(RESULTS_DIR / "unstructured.csv")
    lay = read_csv(RESULTS_DIR / "unstructured_layers.csv")
    unsum = read_json(RESULTS_DIR / "unstructured_summary.json")
    st = read_csv(RESULTS_DIR / "structured.csv")
    ls = read_csv(RESULTS_DIR / "latency_size.csv")
    sk = read_csv(RESULTS_DIR / "sparse_kernel.csv")
    dist = {r["model"]: r for r in read_csv(RESULTS_DIR / "distillation.csv")}
    pil = read_csv(RESULTS_DIR / "pillars.csv")
    versions = (RESULTS_DIR / "versions.txt").read_text(encoding="utf-8") if (RESULTS_DIR / "versions.txt").exists() else ""
    pins_ok = "problems: 0" in versions
    photo = next((p for p in (RESULTS_DIR / f"kd_hand_calc_paper.{e}" for e in ("jpg", "jpeg", "png")) if p.exists()), None)

    L: list[str] = []
    add = L.append
    b_acc = base["test_acc"]

    add("# Lab 7 - Compression: pruning and distillation\n")
    add("**Course:** Machine Learning (CYI5SE039CY), Group 11  ")
    add("**Reading:** Reddi, Ch. 9 Efficient AI (efficiency principles, system trade-offs); Ch. 10 Model "
        "Optimizations, §10.3 Model Optimization Dimensions and §10.4 Model Compression (pruning, knowledge "
        "distillation)\n")
    add("## 1. Goal\n")
    add("Train a deliberately oversized CNN on Fashion-MNIST, compress it with magnitude pruning (global, per layer, "
        "structured) and with knowledge distillation into a 10x smaller student, and compare all variants on "
        "accuracy, size, latency, compute and energy - separating storage savings from real speed-ups.\n")
    add(f"**Environment.** Python {hw['python']} in the pinned `.venv` "
        f"({'all pins OK' if pins_ok else 'see versions.txt'}, `results/versions.txt`); PyTorch {hw['torch']}, CPU only "
        f"({hw['cpu']}, {hw['physical_cores']} cores / {hw['logical_cpus']} logical CPUs, {hw['torch_threads']} PyTorch "
        f"threads, {hw['total_ram_gb']} GB RAM, {hw['os']}). Seed 42 everywhere; same 55k/5k/10k split as Labs 3 and 6. "
        "Data are held in memory as normalised tensors, so data loading does not distort the timings (Lab 6 showed it "
        "can take 64% of an epoch with a DataLoader). Latency: batch 1 = median of 100 runs after 10 warm-up runs, "
        "batch 256 = median of 20 runs.\n")

    # ------------------------------------------------------------------ step 1
    add("## 2. Step 1 - oversized baseline\n")
    add("Architecture: conv 3x3 (1->32) - ReLU - max-pool - conv 3x3 (32->64) - ReLU - max-pool - linear (3136->300) - "
        f"ReLU - linear (300->10). Adam lr 1e-3, batch 128, {base['epochs']} epochs.\n")
    add("| Parameters | Test accuracy | Size (fp32) | MACs / image | Latency batch 1 (median) | Batch 256 | Throughput | Training time | Training energy (est.) |")
    add("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    add(f"| {base['params']:,} | **{b_acc:.4f}** | {base['dense_kb'] / 1024:.2f} MB | {base['macs'] / 1e6:.2f} M | "
        f"{base['b1_median_ms']:.3f} ms | {base['b256_median_ms']:.1f} ms | {base['throughput_img_s']:,.0f} img/s | "
        f"{base['train_seconds']:.0f} s | {base['train_energy']['energy_kwh'] * 1000:.2f} Wh |\n")
    p_fc1 = 3136 * 300 + 300
    add(f"{pct(p_fc1 / base['params'])} of the parameters sit in fc1, but most of the compute is in conv2 "
        "(it is applied at every one of the 14x14 positions). This split matters below: pruning removes parameters "
        "where they are, while latency depends on where the work is.\n")

    # ------------------------------------------------------------------ step 2
    add("## 3. Step 2 - magnitude pruning\n")
    add("**Unstructured.** Weights of conv1, conv2, fc1 and fc2 ranked by |w| (biases kept). *Global*: one threshold "
        "over all weights of the network; *per layer*: every layer loses the same fraction. Masked weights are set to "
        "zero, the network is evaluated, then fine-tuned for 3 epochs (Adam lr 3e-4) with the mask fixed (masked "
        "weights are re-zeroed after every optimizer step). Sparsity 0 is the control (3 extra epochs, no pruning).\n")
    add("| Target sparsity | Global: actual | Global: acc before FT | **Global: after FT** | Per layer: acc before FT | **Per layer: after FT** |")
    add("|---:|---:|---:|---:|---:|---:|")
    g = {f(r["target_sparsity"]): r for r in un if r["scope"] == "global"}
    pl = {f(r["target_sparsity"]): r for r in un if r["scope"] == "layer"}
    for s in sorted(g):
        add(f"| {s:.2f} | {f(g[s]['actual_sparsity']):.3f} | {f(g[s]['acc_before_finetune']):.4f} | "
            f"**{f(g[s]['acc_after_finetune']):.4f}** | {f(pl[s]['acc_before_finetune']):.4f} | "
            f"**{f(pl[s]['acc_after_finetune']):.4f}** |")
    add("")
    add("Sparsity reached in each layer by **global** pruning (one threshold for the whole network):\n")
    add("| Target | conv1 (288 w) | conv2 (18,432 w) | fc1 (940,800 w) | fc2 (3,000 w) |")
    add("|---:|---:|---:|---:|---:|")
    for s in sorted(g):
        if s == 0:
            continue
        r = {x["layer"]: f(x["sparsity"]) for x in lay if x["scope"] == "global" and f(x["target_sparsity"]) == s}
        add(f"| {s:.2f} | {pct(r['conv1'])} | {pct(r['conv2'])} | {pct(r['fc1'])} | {pct(r['fc2'])} |")
    add("")
    add("**Structured.** Whole filters removed by L2 norm from conv1 and conv2 (the matching conv2 input channels and "
        "fc1 input features are removed with them), giving a physically smaller dense network, then 3 fine-tuning "
        "epochs.\n")
    add("| Filters removed | conv1 / conv2 filters | Parameters | Parameters removed | Acc before FT | **Acc after FT** |")
    add("|---:|---:|---:|---:|---:|---:|")
    for r in st:
        add(f"| {pct(f(r['filters_removed']))} | {r['conv1_filters']} / {r['conv2_filters']} | {int(r['params']):,} | "
            f"{pct(f(r['params_removed_fraction']))} | {f(r['acc_before_finetune']):.4f} | **{f(r['acc_after_finetune']):.4f}** |")
    add("")
    add("![Sparsity curves](results/sparsity_curves.png)\n")

    tol = 0.01
    g_ok = [s for s in g if s > 0 and f(g[s]["acc_after_finetune"]) >= b_acc - tol]
    l_ok = [s for s in pl if s > 0 and f(pl[s]["acc_after_finetune"]) >= b_acc - tol]
    g_max = max(g_ok) if g_ok else None
    l_max = max(l_ok) if l_ok else None
    top = max(g)
    gap = f(g[top]["acc_after_finetune"]) - f(pl[top]["acc_after_finetune"])
    biggest_recovery = max((f(g[s]["acc_after_finetune"]) - f(g[s]["acc_before_finetune"]), s) for s in g)
    st_last = st[-1]
    txt = []
    txt.append(f"With global pruning the network keeps its accuracy within 1 point of the baseline ({b_acc:.4f}) up to "
               f"**{pct(g_max) if g_max is not None else 'no tested'} sparsity**"
               + (f"; per-layer pruning up to {pct(l_max)}." if l_max is not None else "; per-layer pruning at none of the tested levels."))
    if abs(gap) >= 0.002:
        txt.append(f" At {pct(top)} sparsity global pruning is {'ahead' if gap > 0 else 'behind'} by {abs(gap) * 100:.1f} "
                   f"points ({f(g[top]['acc_after_finetune']):.4f} vs {f(pl[top]['acc_after_finetune']):.4f}). ")
    else:
        txt.append(f" At {pct(top)} sparsity both scopes end within 0.2 points of each other. ")
    r95 = {x["layer"]: f(x["sparsity"]) for x in lay if x["scope"] == "global" and f(x["target_sparsity"]) == top}
    txt.append(f"The reason is visible in the layer table: the global threshold takes most of its zeros from the "
               f"redundant fc1 ({pct(r95['fc1'])} sparse at the {pct(top)} target) and spares the small, information-dense "
               f"conv1 ({pct(r95['conv1'])}), while per-layer pruning forces conv1 to lose {pct(top)} of its 288 weights too. ")
    txt.append(f"Fine-tuning with the mask fixed recovers most of the damage: the largest recovery is "
               f"{biggest_recovery[0] * 100:.1f} points at {pct(biggest_recovery[1])} sparsity. ")
    g50 = f(g[0.5]["acc_after_finetune"]) if 0.5 in g else None
    st_drop = b_acc - f(st_last["acc_after_finetune"])
    txt.append(f"Structured pruning cannot reach such high sparsity - it removes whole filters, so every removed filter "
               f"also deletes all its connections - but at moderate levels it is competitive: removing "
               f"{pct(f(st_last['filters_removed']))} of the filters takes away {pct(f(st_last['params_removed_fraction']))} "
               f"of the parameters and ends at {f(st_last['acc_after_finetune']):.4f} "
               + (f"(a drop of {st_drop * 100:.1f} points" if st_drop > 0.0005 else "(no measurable drop")
               + (f"; global unstructured pruning at 50% ends at {g50:.4f})" if g50 is not None else ")")
               + ". Its real advantage is speed, shown next.\n")
    add("".join(txt))

    # ------------------------------------------------------------------ step 3
    add("## 4. Step 3 - latency and size: storage reduction is not speed\n")
    add("| Model | Non-zero / total params | Test acc | MACs dense / effective | **Batch-1 latency** | Batch 256 | Dense fp32 | Sparse CSR | Dense + gzip |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in ls:
        add(f"| {r['model']} | {int(r['nonzero_params']):,} / {int(r['params']):,} | {f(r['test_acc']):.4f} | "
            f"{int(r['macs_dense']) / 1e6:.2f} M / {int(r['macs_effective']) / 1e6:.2f} M | **{f(r['b1_median_ms']):.3f} ms** | "
            f"{f(r['b256_median_ms']):.1f} ms | {f(r['dense_kb']):,.0f} KB | {f(r['sparse_csr_kb']):,.0f} KB | {f(r['gzip_kb']):,.0f} KB |")
    add("")
    add("![Latency and size](results/latency_size.png)\n")
    add("Sparse vs dense kernel for the largest layer (fc1, 300 x 3136), real fc1 inputs from test images:\n")
    add("| Model | fc1 density | Batch | Dense kernel (F.linear) | Sparse CSR kernel (torch.sparse.mm) | Sparse speed-up |")
    add("|---|---:|---:|---:|---:|---:|")
    for r in sk:
        add(f"| {r['model']} | {pct(f(r['fc1_density']))} | {r['batch']} | {f(r['dense_kernel_ms']):.4f} ms | "
            f"{f(r['sparse_csr_kernel_ms']):.4f} ms | x{f(r['sparse_speedup']):.2f} |")
    add("")
    lsd = {r["model"]: r for r in ls}
    b1 = f(lsd["baseline"]["b1_median_ms"])
    g_lat = [f(lsd[k]["b1_median_ms"]) for k in ("global_s50", "global_s90", "global_s95")]
    s50 = f(lsd["structured_p50"]["b1_median_ms"])
    s50_256 = f(lsd["structured_p50"]["b256_median_ms"])
    b_256 = f(lsd["baseline"]["b256_median_ms"])
    best_sparse = max(sk, key=lambda r: f(r["sparse_speedup"]))
    s50k = next(f(r["sparse_speedup"]) for r in sk if r["model"] == "global_s50" and r["batch"] == "1")
    s50k256 = next(f(r["sparse_speedup"]) for r in sk if r["model"] == "global_s50" and r["batch"] == "256")
    same = max(g_lat) <= 1.25 * b1 and min(g_lat) >= 0.8 * b1
    add(f"**Unstructured pruning saves storage but not time.** The globally pruned models run at "
        f"{min(g_lat):.3f}-{max(g_lat):.3f} ms per image versus {b1:.3f} ms for the dense baseline - "
        + ("essentially the same (differences are run-to-run noise)" if same else "no systematic speed-up")
        + " - although at 95% sparsity they would need only "
        f"{int(lsd['global_s95']['macs_effective']) / 1e6:.2f} M of the {int(lsd['global_s95']['macs_dense']) / 1e6:.2f} M "
        "multiply-accumulates. The zeros are still stored in dense tensors and multiplied like any other number. "
        f"On disk the picture is different: the 95%-sparse weights shrink from {f(lsd['global_s95']['dense_kb']):,.0f} KB "
        f"to {f(lsd['global_s95']['sparse_csr_kb']):,.0f} KB in CSR and {f(lsd['global_s95']['gzip_kb']):,.0f} KB with gzip. "
        f"CSR stores a value and an int64 column index for every non-zero, so it only pays off at high sparsity: the dense "
        f"baseline in CSR is {f(lsd['baseline']['sparse_csr_kb']) / f(lsd['baseline']['dense_kb']):.1f}x larger than dense, "
        f"and at 50% sparsity CSR ({f(lsd['global_s50']['sparse_csr_kb']):,.0f} KB) is still larger than the dense file.\n")
    add(f"**Why unstructured sparsity rarely speeds up dense CPU kernels.** (1) Dense GEMM/convolution kernels (oneDNN/MKL) "
        "are tuned for contiguous blocks that fill SIMD registers and caches; a zero costs the same as any other value. "
        "(2) A sparse kernel must read an index for every non-zero and gather the matching inputs with irregular memory "
        "access, so each useful multiply costs several times more than in the dense kernel and the arithmetic intensity "
        "drops - it only wins when almost all work disappears. In the kernel experiment the best sparse case is "
        f"x{f(best_sparse['sparse_speedup']):.2f} ({best_sparse['model']}, batch {best_sparse['batch']}), while at about 50% "
        f"density the sparse kernel reaches only x{s50k:.2f} of the dense speed (batch 1) and x{s50k256:.2f} (batch 256); "
        "and even a faster fc1 would save little end to end. (3) Pruning removed mostly fc1 weights, while most of the "
        "time is spent in the convolutions. Real speed-ups need structure the hardware can exploit: "
        f"**structured pruning** produced a genuinely smaller dense network - removing 50% of the filters cuts batch-1 latency "
        f"from {b1:.3f} to {s50:.3f} ms ({b1 / s50:.2f}x) and batch-256 time from {b_256:.1f} to {s50_256:.1f} ms "
        f"({b_256 / s50_256:.2f}x) - or hardware with sparse support (e.g. 2:4 sparse tensor cores).\n")

    # ------------------------------------------------------------------ step 4
    add("## 5. Step 4 - knowledge distillation\n")
    add("Teacher = the oversized baseline. Student = conv 1->16, conv 16->32, linear 1568->60, linear 60->10 "
        "(99,550 parameters, 9.7x fewer). Both students start from the same initial weights and see the same data order "
        "for 10 epochs. Distillation loss: alpha * CE(student, labels) + (1 - alpha) * T^2 * KL between the softened "
        "teacher and student distributions, T = 4, alpha = 0.5; teacher logits computed once for the training set. "
        "(Implemented with `F.kl_div(log_softmax(s/T), softmax(t/T))`, i.e. the teacher distribution is the target - the "
        "standard Hinton formulation; T^2 keeps the gradient scale of the soft term comparable to the CE term.)\n")
    add("| Model | Parameters | **Test acc** | Agreement with teacher | MACs / image | Batch-1 latency | Throughput (batch 256) | Size fp32 | Training time | Training energy (est.) |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name in ("teacher (baseline)", "student_plain", "student_kd"):
        r = dist[name]
        agree = f"{f(r['agreement_with_teacher']):.4f}" if r.get("agreement_with_teacher") else "-"
        add(f"| {name} | {int(r['params']):,} | **{f(r['test_acc']):.4f}** | {agree} | {int(r['macs']) / 1e6:.2f} M | "
            f"{f(r['b1_median_ms']):.3f} ms | {f(r['throughput_img_s']):,.0f} img/s | {f(r['dense_kb']):,.0f} KB | "
            f"{f(r['train_seconds']):.0f} s | {f(r['train_energy_wh']):.2f} Wh |")
    add("")
    add("![Distillation](results/distillation.png)\n")
    kd, plain, teach = f(dist["student_kd"]["test_acc"]), f(dist["student_plain"]["test_acc"]), f(dist["teacher (baseline)"]["test_acc"])
    diff = kd - plain
    if diff >= 0.002:
        verdict = (f"**Distillation helps: the distilled student reaches {kd:.4f}, {diff * 100:.1f} points above the "
                   f"same student trained on labels only ({plain:.4f})**, and closes "
                   f"{(kd - plain) / max(teach - plain, 1e-9) * 100:.0f}% of the gap to the teacher ({teach:.4f}). ")
    elif diff <= -0.002:
        verdict = (f"**Here distillation did not help: the distilled student reaches {kd:.4f}, {abs(diff) * 100:.1f} "
                   f"points below the plain student ({plain:.4f}).** ")
    else:
        verdict = (f"**Distillation and plain training end at the same accuracy ({kd:.4f} vs {plain:.4f}).** ")
    if diff >= 0.002:
        why = ("The soft targets carry the teacher's knowledge of which classes look alike (shirt / T-shirt / pullover / "
               "coat), information a one-hot label does not contain, and act as a regulariser. ")
    else:
        why = (f"The teacher is only {(teach - plain) * 100:.1f} points better than the plain student, so there is little "
               "extra knowledge to transfer: on Fashion-MNIST a 100k-parameter CNN already learns most of what the labels "
               "allow in 10 epochs, and T = 4 / alpha = 0.5 were taken from the lab sheet, not tuned. The soft targets do "
               f"change *what* the student learns - it agrees with the teacher on "
               f"{f(dist['student_kd']['agreement_with_teacher']) * 100:.1f}% of test images versus "
               f"{f(dist['student_plain']['agreement_with_teacher']) * 100:.1f}% for the plain student - but that does not "
               "translate into higher accuracy here. Distillation typically pays off when the capacity gap and the "
               "teacher's advantage are larger, or with more epochs. ")
    add(verdict + why +
        f"Both students are {int(dist['teacher (baseline)']['params']) / int(dist['student_kd']['params']):.1f}x smaller "
        f"and need {int(dist['teacher (baseline)']['macs']) / int(dist['student_kd']['macs']):.1f}x fewer MACs than the "
        f"teacher; their latency is {f(dist['teacher (baseline)']['b1_median_ms']) / f(dist['student_kd']['b1_median_ms']):.1f}x "
        "lower at batch 1. Distillation costs nothing at inference time; its price is paid in training - it needs a "
        "trained teacher and one teacher forward pass over the training set.\n")

    # ------------------------------------------------------------------ step 5
    add("## 6. Step 5 - summary by the Chapter 9 efficiency pillars\n")
    add("| Model | Test acc | **Data** (training data used) | **Model** (params: total / non-zero; size fp32 / gzip) | **Compute** (MACs dense / effective; batch-1 latency; throughput) | **Energy** (training total, est.; inference per 1,000 images, est.) |")
    add("|---|---:|---|---|---|---|")
    for r in pil:
        add(f"| {r['model']} | {f(r['test_acc']):.4f} | {r['data']} | {int(r['params']):,} / {int(r['nonzero_params']):,}; "
            f"{f(r['dense_kb']):,.0f} / {f(r['gzip_kb']):,.0f} KB | {int(r['macs_dense']) / 1e6:.2f} / "
            f"{int(r['macs_effective']) / 1e6:.2f} M; {f(r['b1_median_ms']):.3f} ms; {f(r['throughput_img_s']):,.0f} img/s | "
            f"{f(r['train_energy_wh_total']):.2f} Wh; {f(r['infer_j_per_1000']):.2f} J |")
    add("")
    add("Energy figures are CodeCarbon estimates (offline mode, Turkish grid intensity): without a hardware power "
        "counter on this laptop CodeCarbon derives CPU power from the processor's TDP, so they scale with run time "
        "rather than measure the real draw; they are useful for comparing variants on the same machine, not as absolute "
        "values. Training totals include the cost of the models they depend on (pruned and distilled models need the "
        "trained baseline).\n")
    pd_ = {r["model"]: r for r in pil}
    cands = [r for r in pil if r["model"] != "baseline" and f(r["b1_median_ms"]) <= 0.75 * f(pd_["baseline"]["b1_median_ms"])]
    pick = max(cands, key=lambda r: (f(r["test_acc"]), -int(r["params"]))) if cands else pd_["student_kd"]
    low_e = sorted(pil, key=lambda r: f(r["infer_j_per_1000"]))[:2]
    add("**Conclusion.** "
        f"(1) *Model pillar:* unstructured global pruning is the most parameter-efficient compression - "
        f"{int(pd_['pruned_best']['nonzero_params']):,} non-zero weights (sparsity {pct(unsum['pruned_best_sparsity'])}) at "
        f"{f(pd_['pruned_best']['test_acc']):.4f} accuracy - but it only pays off on disk (gzip/sparse storage). "
        f"(2) *Compute pillar:* only methods that change the dense shape save time on a CPU: structured pruning "
        f"({f(pd_['structured_p50']['b1_median_ms']):.3f} ms) and the distilled student "
        f"({f(pd_['student_kd']['b1_median_ms']):.3f} ms) versus {f(pd_['baseline']['b1_median_ms']):.3f} ms for the baseline. "
        f"(3) *Energy pillar:* inference energy follows the executed dense compute - the lowest energy per image comes from "
        f"{low_e[0]['model']} ({f(low_e[0]['infer_j_per_1000']):.2f} J / 1,000 images) and {low_e[1]['model']} "
        f"({f(low_e[1]['infer_j_per_1000']):.2f} J), while unstructured pruning saves none "
        f"({f(pd_['pruned_best']['infer_j_per_1000']):.2f} J vs {f(pd_['baseline']['infer_j_per_1000']):.2f} J for the baseline). "
        "(4) *Data pillar:* distillation reuses the same labelled data plus soft labels from a teacher that must be trained "
        "first; pruning needs extra fine-tuning passes over the data. "
        f"**For CPU deployment the best trade-off measured here is {pick['model']}**: {f(pick['test_acc']):.4f} accuracy "
        f"(baseline {f(pd_['baseline']['test_acc']):.4f}) at {f(pick['b1_median_ms']):.3f} ms per image "
        f"({f(pd_['baseline']['b1_median_ms']) / f(pick['b1_median_ms']):.1f}x faster) with "
        f"{int(pd_['baseline']['params']) / int(pick['params']):.1f}x fewer parameters"
        + ("" if pick["model"] == "student_kd" else
           f"; the distilled student is the choice when size matters most ({f(pd_['student_kd']['dense_kb']):,.0f} KB, "
           f"{f(pd_['student_kd']['test_acc']):.4f})")
        + ". Lab 8 adds quantization on top of these variants.\n")

    # ------------------------------------------------------------------ paper + repro
    if photo is not None:
        add("## 7. Handwritten work\n")
        add("Distillation loss computed by hand for one example (T = 4, alpha = 0.5) and the reason unstructured "
            "sparsity does not speed up dense kernels:\n")
        add(f"![Handwritten page](results/{photo.name})\n")
    add(f"## {8 if photo is not None else 7}. Reproducibility\n")
    add("From the repository root with the virtual environment active: `python lab07/src/run_all.py` (about 30-40 "
        "minutes on a laptop CPU). It regenerates every file in `lab07/results/`, the models in `lab07/models/` "
        "(`manifest.json` lists them; Lab 8 loads them from there) and this report. Smoke test: set `LAB07_QUICK=1`.\n")
    out = (RESULTS_DIR / "report_quick.md") if QUICK else (LAB_DIR / "report.md")
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
