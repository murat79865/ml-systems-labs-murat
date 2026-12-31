"""Build lab09/report.md from results/. The handwritten protocol page is embedded if
results/protocol_paper.(jpg|jpeg|png) exists."""

from __future__ import annotations

from common import LAB_DIR, QUICK, RESULTS_DIR, read_csv, read_json

f = float


def main() -> None:
    cond = read_json(RESULTS_DIR / "conditions.json")
    lat = read_json(RESULTS_DIR / "latency.json")
    cold = read_csv(RESULTS_DIR / "cold_start.csv")
    craw = read_json(RESULTS_DIR / "latency_raw.json")["cold"]
    thr = read_csv(RESULTS_DIR / "throughput.csv")
    th = read_csv(RESULTS_DIR / "threads.csv")
    sraw = read_json(RESULTS_DIR / "scaling_raw.json")
    roof = read_csv(RESULTS_DIR / "roofline.csv")
    rj = read_json(RESULTS_DIR / "roofline.json")
    en = read_json(RESULTS_DIR / "energy.json")["rows"]
    cmp_ = read_json(RESULTS_DIR / "compare.json")
    crow = read_csv(RESULTS_DIR / "compare.csv")
    versions = (RESULTS_DIR / "versions.txt").read_text(encoding="utf-8") if (RESULTS_DIR / "versions.txt").exists() else ""
    photo = next((p for p in (RESULTS_DIR / f"protocol_paper.{e}" for e in ("jpg", "jpeg", "png")) if p.exists()), None)
    pk = rj["peak"]
    L: list[str] = []
    add = L.append

    add("# Lab 9 - Benchmarking and acceleration concepts\n")
    add("**Course:** Machine Learning (CYI5SE039CY), Group 11  ")
    add("**Reading:** Reddi, Ch. 11 AI Acceleration (§11.3 compute primitives, §11.4 memory systems, model-to-hardware "
        "mapping); Ch. 12 Benchmarking AI (§§12.4-12.8, §12.9 challenges and limitations); Ch. 18 Sustainable AI "
        "(§18.3 carbon footprint, §18.3.4 training vs inference)\n")
    add("## 1. Step 1 - benchmark protocol (written before measuring)\n")
    add("The protocol was written first and is committed as [`protocol.md`](protocol.md): workload = single-sample "
        "inference of the Fashion-MNIST CNN (Lab 7 baseline, fp32); metrics = latency percentiles and throughput; "
        "warm-up 10, repetitions 100, seed 42; cold start measured separately in fresh processes; run-to-run variation "
        "measured by repeating the protocol; controlled conditions from the Ch. 12.4 checklist; no outlier removal.\n")
    add("**Recorded conditions** (`results/conditions.json`):\n")
    add("| Item | Value |")
    add("|---|---|")
    ac = cond.get("on_ac_power")
    add(f"| CPU | {cond['cpu']} - {cond['physical_cores']} cores / {cond['logical_cpus']} logical CPUs |")
    add(f"| RAM / OS | {cond['ram_gb']} GB / {cond['os']} |")
    add(f"| Software | Python {cond['python']} (`results/versions.txt`: {'all pins OK' if 'problems: 0' in versions else 'see file'}), "
        f"PyTorch {cond['torch']}, ONNX Runtime {cmp_['onnxruntime']} |")
    add(f"| PyTorch threads (default) | {cond['torch_threads_default']} |")
    add(f"| AC power | {'plugged in' if ac else ('on battery' if ac is False else 'not reported (no battery sensor)')}"
        + (f", battery {cond['battery_percent']:.0f}%" if cond.get("battery_percent") is not None else "") + " |")
    add(f"| Background load | CPU {cond['cpu_load_percent_5s_before']:.0f}% in the 5 s before the run, "
        f"{cond['running_processes']} processes |")
    add(f"| CPU clock | {cond['cpu_freq_mhz_current']:.0f} MHz now, {cond['cpu_freq_mhz_max']:.0f} MHz max (as reported by the OS) |"
        if cond.get("cpu_freq_mhz_current") else "| CPU clock | not reported |")
    add(f"| Time | {cond['time']} |\n")

    # ------------------------------------------------------------------ step 2
    add("## 2. Step 2 - single-sample latency\n")
    add("| Calls | p50 | p95 | p99 | Mean | Std | Min | Max |")
    add("|---:|---:|---:|---:|---:|---:|---:|---:|")
    add(f"| {lat['n']} (after {lat['warmup']} warm-up) | **{lat['p50_ms']:.3f} ms** | **{lat['p95_ms']:.3f} ms** | "
        f"**{lat['p99_ms']:.3f} ms** | {lat['mean_ms']:.3f} ms | {lat['std_ms']:.3f} ms | {lat['min_ms']:.3f} ms | "
        f"{lat['max_ms']:.3f} ms |\n")
    add("![Latency histogram](results/latency_hist.png)\n")
    first = [c["calls_ms"][0] for c in craw]
    second = [c["calls_ms"][1] for c in craw]
    startup = [c["startup_s"] for c in craw]
    import statistics as st

    add(f"**Cold start** ({len(craw)} fresh processes, first {len(cold)} calls each, no warm-up):\n")
    add("| Call in new process | Median | Min | Max | vs steady p50 |")
    add("|---:|---:|---:|---:|---:|")
    for r in cold:
        if int(r["call"]) in (1, 2, 3, 5, 10, 20):
            add(f"| {r['call']} | {f(r['median_ms']):.3f} ms | {f(r['min_ms']):.3f} ms | {f(r['max_ms']):.3f} ms | "
                f"{f(r['median_ms']) / lat['p50_ms']:.1f}x |")
    add("")
    add("![Cold start](results/cold_start.png)\n")
    settle = next((int(r["call"]) for r in cold if f(r["median_ms"]) <= 1.5 * lat["p50_ms"]), None)
    add(f"The steady-state distribution is narrow around the median (p50 {lat['p50_ms']:.3f} ms) with a right tail "
        f"(p99 {lat['p99_ms']:.3f} ms = {lat['p99_ms'] / lat['p50_ms']:.1f}x p50): occasional interruptions by the "
        "operating system, other threads or cache misses. **Cold-start effect:** the first call of a new process takes "
        f"{st.median(first):.2f} ms (median), {st.median(first) / lat['p50_ms']:.0f}x the steady state - PyTorch selects "
        "and initialises kernels, allocates the activation buffers and the thread pool, and the weights and code are not "
        f"yet in the CPU caches; the second call already takes {st.median(second):.3f} ms"
        + (f" and calls settle within 1.5x of steady state from call {settle}" if settle else "")
        + f". Before that, starting the process, importing PyTorch and loading the model took {st.median(startup):.2f} s. "
        "This is why the protocol discards 10 warm-up calls, and why a service must load and warm the model at start-up, "
        "not on the first user request.\n")

    # ------------------------------------------------------------------ step 3
    add("## 3. Step 3 - throughput vs batch size\n")
    add("| Batch | Median latency | Latency per image | Throughput | Fraction of best |")
    add("|---:|---:|---:|---:|---:|")
    for r in thr:
        add(f"| {r['batch']} | {f(r['median_ms']):.3f} ms | {f(r['ms_per_image']):.4f} ms | {f(r['throughput_img_s']):,.0f} img/s | "
            f"{f(r['fraction_of_best']) * 100:.0f}% |")
    add("")
    add("![Throughput](results/throughput.png)\n")
    t1 = f(thr[0]["throughput_img_s"])
    add(f"Throughput rises from {t1:,.0f} img/s at batch 1 to {sraw['best_throughput']:,.0f} img/s at the best batch "
        f"({sraw['best_throughput'] / t1:.1f}x) and **stops improving at batch {sraw['knee_batch']}** (first batch within 5% "
        "of the best). Small batches are dominated by fixed per-call costs (Python and framework dispatch, one kernel "
        "launch per layer, thread synchronisation) and by reading all 3.7 MB of weights for just a few images; larger "
        "batches reuse each weight for many images, so the arithmetic units are busier. Once the matrix multiplications "
        "are large enough to keep all cores busy, extra images only add proportional work and the curve flattens - while "
        "the latency of each request keeps growing.\n")

    # ------------------------------------------------------------------ step 4
    add("## 4. Step 4 - CPU thread scaling\n")
    add("| Threads | Median latency (batch 64) | Speed-up | Ideal | Parallel efficiency |")
    add("|---:|---:|---:|---:|---:|")
    for r in th:
        add(f"| {r['threads']} | {f(r['median_ms']):.3f} ms | {f(r['speedup']):.2f}x | {r['ideal_speedup']}x | "
            f"{f(r['parallel_efficiency']) * 100:.0f}% |")
    add("")
    add("![Threads](results/threads.png)\n")
    best_t = max(th, key=lambda r: f(r["speedup"]))
    add(f"The best speed-up is {f(best_t['speedup']):.2f}x with {best_t['threads']} threads, below the ideal {best_t['threads']}x. "
        "Reasons: (1) Amdahl's law - Python dispatch, pooling, ReLU and the small fc2 layer run partly serially or are too "
        "small to split; (2) synchronisation - every layer ends with a barrier where threads wait for the slowest one; "
        f"(3) the CPU has {cond['physical_cores']} physical cores - threads beyond that are hyper-threads sharing the same "
        "FMA units, so compute-bound kernels gain little or lose; (4) the all-core turbo clock is lower than the "
        "single-core clock, so each core runs slower when all are busy; (5) memory bandwidth is shared by all cores.\n")

    # ------------------------------------------------------------------ step 5
    add("## 5. Step 5 - roofline: compute-bound or memory-bound?\n")
    src = pk["source"]
    add(f"**Published peak** ({pk['cpu']}{'' if pk['estimated'] else ', ' + pk['matched']}): {pk['cores']} cores x "
        f"{pk['base_ghz']} GHz base x {pk['flop_per_cycle']} FP32 FLOP/cycle (2 FMA x 8 lanes x 2) = "
        f"**{pk['peak_gflops_base']:.0f} GFLOP/s**"
        + (f" ({pk['peak_gflops_turbo']:.0f} at the {pk['turbo_ghz']} GHz max turbo)" if pk.get("peak_gflops_turbo") else "")
        + f"; memory DDR4-3200 dual channel = **{pk['mem_bw_gbs']} GB/s**. Source: {src}. Ridge point = "
        f"{pk['peak_gflops_base']:.0f} / {pk['mem_bw_gbs']} = **{rj['ridge_flop_per_byte']:.1f} FLOP/byte**.\n")
    add("| Workload | Time (median) | Achieved | Arithmetic intensity | Fraction of peak | Classification |")
    add("|---|---:|---:|---:|---:|---|")
    for r in roof:
        if r["kind"] == "add":
            ach = f"{f(r['gbs']):.1f} GB/s"
            frac = f"{f(r['fraction_of_peak_bw']) * 100:.0f}% of bandwidth"
        else:
            ach = f"{f(r['gflops']):.1f} GFLOP/s"
            frac = f"{f(r['fraction_of_peak_flops']) * 100:.0f}% of FLOP/s"
        t = f(r["seconds"])
        tt = f"{t * 1000:.3f} ms" if t >= 1e-3 else f"{t * 1e6:.1f} us"
        add(f"| {r['workload']} | {tt} | {ach} | {f(r['intensity_flop_per_byte']):.3g} FLOP/B | {frac} | **{r['bound']}-bound** |")
    add("")
    add("![Roofline](results/roofline.png)\n")
    mm = [r for r in roof if r["kind"] == "matmul"]
    ad = [r for r in roof if r["kind"] == "add"]
    mmx = max(mm, key=lambda r: f(r["gflops"]))
    cnn = {int(r["size"]): r for r in roof if r["kind"] == "model"}
    big_add = max(ad, key=lambda r: f(r["size"]))
    small_peak = max(ad, key=lambda r: f(r["gbs"]))
    add(f"**Matrix multiplication** has intensity n/6 FLOP/byte, right of the ridge for every n >= 128 "
        f"({f(mm[0]['intensity_flop_per_byte']):.0f}-{f(mm[-1]['intensity_flop_per_byte']):.0f} FLOP/B): it is "
        f"compute-bound. Achieved throughput is {f(mm[0]['gflops']):.0f} GFLOP/s at n = {mm[0]['size']} and "
        f"{f(mm[-1]['gflops']):.0f} GFLOP/s at n = {mm[-1]['size']} (best {f(mmx['gflops']):.0f} GFLOP/s at n = {mmx['size']}, "
        f"{f(mmx['fraction_of_peak_flops']) * 100:.0f}% of the base-clock peak"
        + (f"; above 100% because the cores run in turbo above the {pk['base_ghz']} GHz base clock - relative to the "
           f"max-turbo peak of {pk['peak_gflops_turbo']:.0f} GFLOP/s it is {f(mmx['gflops']) / pk['peak_gflops_turbo'] * 100:.0f}%"
           if f(mmx['fraction_of_peak_flops']) > 1 and pk.get('peak_gflops_turbo') else
           ("; above 100% because the cores run in turbo above the base clock" if f(mmx['fraction_of_peak_flops']) > 1 else ""))
        + "): small matrices pay relatively more for packing and thread start-up, very large ones spill out of the caches "
        "between blocks, and real BLAS never reaches the theoretical peak (instruction mix, lower clock under all-core "
        "load). **Element-wise add** does one FLOP per 12 bytes (1/12 FLOP/B), far left of the "
        f"ridge: it is memory-bound. With arrays far larger than the caches (2^{int(f(big_add['size'])).bit_length() - 1}, "
        f"{f(big_add['working_set_mb']):.0f} MB) it reaches {f(big_add['gbs']):.1f} GB/s, "
        f"{f(big_add['fraction_of_peak_bw']) * 100:.0f}% of the theoretical DRAM bandwidth; small arrays that fit in the "
        f"caches run faster (best {f(small_peak['gbs']):.1f} GB/s at {f(small_peak['working_set_mb']):.1f} MB), which is the "
        "memory hierarchy at work. The add uses a tiny fraction of the FLOP/s peak - more cores or wider SIMD would not "
        "help it, only more bandwidth would. **The CNN** sits in between: at batch 1 its 3.7 MB of weights are read for a "
        f"single image (intensity {f(cnn[1]['intensity_flop_per_byte']):.1f} FLOP/B, {cnn[1]['bound']}-bound, plus per-call "
        f"overhead), at batch 128 each weight is reused 128 times and the intensity rises to "
        f"{f(cnn[128]['intensity_flop_per_byte']):.1f} FLOP/B ({cnn[128]['bound']}-bound) - the hardware explanation of the "
        "throughput curve in Step 3. Its achieved FLOP/s stay far below the matmul numbers because the convolutions are "
        "small, ReLU/pooling are memory-bound and each layer synchronises the threads.\n")

    # ------------------------------------------------------------------ step 6
    add("## 6. Step 6 - energy and carbon (estimates)\n")
    add("| Run | Time | Energy | CPU / RAM power (CodeCarbon) | CO2-eq | Per image |")
    add("|---|---:|---:|---:|---:|---:|")
    for r in en:
        per = f"{f(r['energy_per_image_j']) * 1000:.3f} mJ" if r.get("energy_per_image_j") is not None else "-"
        add(f"| {r['run']} | {f(r['seconds']):.1f} s | {f(r['energy_kwh']) * 1000:.4f} Wh | {f(r['cpu_power_w']):.1f} W / "
            f"{f(r['ram_power_w']):.1f} W | {f(r['emissions_kg_co2eq']) * 1000:.4f} g | {per} |")
    add("")
    gi = en[0].get("grid_intensity_g_per_kwh")
    add("**Why these are estimates.** CodeCarbon does not measure the wall plug. On this Windows laptop there is no "
        f"supported hardware power interface, so it assumes a constant CPU power ({f(en[0]['cpu_power_w']):.1f} W, derived "
        "from the processor's TDP) and a RAM power proportional to the installed memory, and multiplies by the run time; "
        "real power varies with load, clock and temperature, and the GPU, display, SSD and power-supply losses are not "
        "counted. The carbon figure multiplies the energy by an average grid intensity for Turkey"
        + (f" ({gi:.0f} g CO2-eq/kWh)" if gi else "") + ", not the actual hourly mix. Use the numbers to compare runs on "
        "the same machine, not as absolute footprints.\n")
    tr, b1, b256 = en[0], en[1], en[2]
    add(f"**Training vs inference (§18.3.4).** One short training run used {f(tr['energy_kwh']) * 1000:.3f} Wh. Classifying "
        f"one image at batch 1 costs {f(b1['energy_per_image_j']) * 1000:.2f} mJ, at batch 256 "
        f"{f(b256['energy_per_image_j']) * 1000:.3f} mJ ({f(b1['energy_per_image_j']) / f(b256['energy_per_image_j']):.0f}x "
        f"less). At batch 1 the training run's energy equals about "
        f"{f(tr['energy_kwh']) * 3.6e6 / f(b1['energy_per_image_j']):,.0f} single-image predictions: a deployed model that "
        "serves many requests quickly spends more energy in inference than it cost to train, which is why inference "
        "efficiency (batching, smaller models, int8) matters for the total footprint.\n")

    # ------------------------------------------------------------------ step 7
    add("## 7. Step 7 - PyTorch vs ONNX Runtime under the same protocol\n")
    add("| Run | PyTorch p50 | PyTorch p95 | PyTorch p99 | ORT p50 | ORT p95 | ORT p99 |")
    add("|---:|---:|---:|---:|---:|---:|---:|")
    runs = sorted({int(r["run"]) for r in crow})
    by = {(r["runtime"], int(r["run"])): r for r in crow}
    for i in runs:
        p, o = by[("PyTorch", i)], by[("ONNX Runtime", i)]
        add(f"| {i} | {f(p['p50_ms']):.4f} ms | {f(p['p95_ms']):.4f} ms | {f(p['p99_ms']):.4f} ms | {f(o['p50_ms']):.4f} ms | "
            f"{f(o['p95_ms']):.4f} ms | {f(o['p99_ms']):.4f} ms |")
    add("")
    add("![Comparison](results/compare.png)\n")
    m = cmp_["median_ms"]
    sp = cmp_["run_to_run_spread_ms"]
    lo, hi = cmp_["bootstrap_ci95_ms"]
    verdict = ("**the difference exceeds the run-to-run variation and is statistically significant**" if cmp_["significant"]
               else "**the difference does not clearly exceed the run-to-run variation**")
    add(f"Pooled medians: PyTorch {m['PyTorch']:.4f} ms, ONNX Runtime {m['ONNX Runtime']:.4f} ms - a gap of "
        f"{cmp_['difference_of_medians_ms']:.4f} ms ({cmp_['speedup_ort_vs_pytorch']:.2f}x). Run-to-run spread of the run "
        f"medians: PyTorch {sp['PyTorch']:.4f} ms, ONNX Runtime {sp['ONNX Runtime']:.4f} ms. Bootstrap 95% CI of the "
        f"difference of medians: [{lo:.4f}, {hi:.4f}] ms; Mann-Whitney U p = {cmp_['p_value']:.1e}. Under the decision rule "
        f"of the protocol (gap > spread, CI excludes 0, p < 0.01) {verdict}. ONNX Runtime executes a static, pre-optimised "
        "graph (constant folding, fused operators, one C++ call for the whole model), while eager PyTorch dispatches every "
        "layer from Python - at batch 1, where each layer does little work, that per-call overhead is a large share of the "
        "time.\n")
    add("## 8. Conclusions\n")
    add(f"1. A benchmark is only meaningful with its protocol: warm-up removes a {st.median(first) / lat['p50_ms']:.0f}x "
        "cold-start penalty, percentiles expose a tail the mean hides, and repeated runs give the variation needed to call "
        "a difference real.")
    add(f"2. Batch size and threads move the CPU along the roofline: batch 1 is overhead- and memory-bound, batching to "
        f"{sraw['knee_batch']} raises throughput {sraw['best_throughput'] / t1:.0f}x; thread scaling saturates well below linear.")
    add(f"3. Matrix multiplication is compute-bound and reaches up to {f(mmx['fraction_of_peak_flops']) * 100:.0f}% of peak; "
        "element-wise operations are memory-bound - optimisation must target the actual bottleneck.")
    add(f"4. ONNX Runtime is {cmp_['speedup_ort_vs_pytorch']:.1f}x faster than eager PyTorch for this model at batch 1"
        + (" and the gap is far outside the run-to-run noise." if cmp_["significant"] else ", but the gap is not clearly outside the noise."))
    add("5. Energy estimates are tool-dependent; inference at scale, not training, dominates the footprint of a deployed model.\n")
    if photo is not None:
        add("## 9. Handwritten protocol page\n")
        add(f"![Handwritten protocol](results/{photo.name})\n")
    add(f"## {10 if photo is not None else 9}. Reproducibility\n")
    add("Close other applications, plug in the laptop, then from the repository root with the virtual environment active: "
        "`python lab09/src/run_all.py` (about 10-15 minutes; needs `lab07/models/` and `lab08/models/baseline.onnx`). It "
        "regenerates `lab09/results/` (raw timings included) and this report.\n")
    out = (RESULTS_DIR / "report_quick.md") if QUICK else (LAB_DIR / "report.md")
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
