# Lab 9 - Benchmark protocol (written before any measurement)

Following the benchmark components of Reddi Ch. 12.4 (problem definition, dataset, model, metrics, system under
test, run rules, reporting). Every script in `src/` implements exactly this protocol; deviations would be listed in
the report.

## 1. Problem and workload
- **Task:** single-sample inference (batch 1) of the Fashion-MNIST CNN - the oversized baseline trained in Lab 7
  (962,926 parameters, conv 1->32, conv 32->64, linear 3136->300, linear 300->10), fp32.
- **Input:** real normalised test images (not random tensors), the same fixed images for every run.
- **Software under test:** PyTorch (eager, `torch.inference_mode()`) and ONNX Runtime (CPUExecutionProvider, the
  ONNX export validated in Lab 8: max |diff| < 1e-4).

## 2. Metrics
- **Latency** per call in milliseconds, wall clock (`time.perf_counter`): p50, p95, p99, mean, standard deviation.
- **Throughput** in images per second for batch sizes 1, 2, 4, 8, 16, 32, 64, 128 (= batch / median latency).
- **Thread scaling:** speed-up = time(1 thread) / time(n threads) for n = 1, 2, 4, 8, max, against ideal linear.
- **Roofline:** achieved FLOP/s of matrix multiplication (2 n^3 / t) and achieved memory bandwidth of element-wise
  add (3 x 4 x N bytes / t), compared with the CPU's published peaks.
- **Energy / carbon:** CodeCarbon estimates for one training run and one inference run (kWh, kg CO2-eq).

## 3. Run rules
- **Seed:** 42 for `random`, NumPy and PyTorch (fixed inputs, fixed model).
- **Warm-up:** 10 calls discarded before timing (lazy initialisation, memory allocation, caches, CPU clock ramp-up).
- **Repetitions:** 100 timed calls per measurement (per batch size for throughput: 100 for batch <= 16, 50 above).
- **Cold start:** measured separately, never mixed into the steady state: 10 fresh processes, each timing its very
  first 20 calls without warm-up.
- **Run-to-run variation:** the PyTorch vs ONNX Runtime comparison repeats the whole 10 + 100 protocol 5 times per
  runtime, alternating the runtimes, so the spread between runs is measured, not assumed.
- **Threads:** default PyTorch thread count unless the step varies it; the value is recorded.
- **Outliers:** no sample is removed; tails are reported through p95/p99 instead.

## 4. Controlled conditions (Ch. 12.4 checklist)
- [x] Laptop on AC power (recorded with `psutil.sensors_battery()`), Windows power plan unchanged during the run.
- [x] Other applications closed; number of running processes and CPU load in the 5 s before the run recorded.
- [x] No other benchmark or training job running at the same time; steps run one after another.
- [x] Same machine, same Python 3.11.8 virtual environment with all package versions pinned (`results/versions.txt`).
- [x] Hardware recorded: CPU model, physical/logical cores, RAM, OS, PyTorch threads (`results/conditions.json`).
- [x] Short pause (2 s) between measurement blocks so one block's heat does not carry into the next.

## 5. Reporting
- Every raw timing is saved (`results/*_raw.json`), plots show distributions not just one number.
- Comparisons state whether a difference exceeds the run-to-run variation (5 runs each, plus a Mann-Whitney U test
  and a bootstrap 95% confidence interval of the difference of medians).
- Energy and carbon are labelled as estimates and their assumptions are stated.
