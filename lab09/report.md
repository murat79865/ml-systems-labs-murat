# Lab 9 - Benchmarking and acceleration concepts

**Course:** Machine Learning (CYI5SE039CY), Group 11  
**Reading:** Reddi, Ch. 11 AI Acceleration (§11.3 compute primitives, §11.4 memory systems, model-to-hardware mapping); Ch. 12 Benchmarking AI (§§12.4-12.8, §12.9 challenges and limitations); Ch. 18 Sustainable AI (§18.3 carbon footprint, §18.3.4 training vs inference)

## 1. Step 1 - benchmark protocol (written before measuring)

The protocol was written first and is committed as [`protocol.md`](protocol.md): workload = single-sample inference of the Fashion-MNIST CNN (Lab 7 baseline, fp32); metrics = latency percentiles and throughput; warm-up 10, repetitions 100, seed 42; cold start measured separately in fresh processes; run-to-run variation measured by repeating the protocol; controlled conditions from the Ch. 12.4 checklist; no outlier removal.

**Recorded conditions** (`results/conditions.json`):

| Item | Value |
|---|---|
| CPU | 11th Gen Intel(R) Core(TM) i5-11260H @ 2.60GHz - 6 cores / 12 logical CPUs |
| RAM / OS | 15.73 GB / Windows 10 |
| Software | Python 3.11.8 (`results/versions.txt`: all pins OK), PyTorch 2.3.1+cpu, ONNX Runtime 1.18.0 |
| PyTorch threads (default) | 6 |
| AC power | plugged in, battery 0% |
| Background load | CPU 0% in the 5 s before the run, 256 processes |
| CPU clock | 2611 MHz now, 2611 MHz max (as reported by the OS) |
| Time | 2026-12-31 03:55:01 |

## 2. Step 2 - single-sample latency

| Calls | p50 | p95 | p99 | Mean | Std | Min | Max |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 (after 10 warm-up) | **0.296 ms** | **0.308 ms** | **0.339 ms** | 0.297 ms | 0.013 ms | 0.285 ms | 0.404 ms |

![Latency histogram](results/latency_hist.png)

**Cold start** (10 fresh processes, first 20 calls each, no warm-up):

| Call in new process | Median | Min | Max | vs steady p50 |
|---:|---:|---:|---:|---:|
| 1 | 2.831 ms | 2.648 ms | 2.991 ms | 9.6x |
| 2 | 0.408 ms | 0.398 ms | 0.416 ms | 1.4x |
| 3 | 0.312 ms | 0.306 ms | 0.340 ms | 1.1x |
| 5 | 0.298 ms | 0.293 ms | 0.315 ms | 1.0x |
| 10 | 0.296 ms | 0.289 ms | 0.409 ms | 1.0x |
| 20 | 0.297 ms | 0.287 ms | 0.311 ms | 1.0x |

![Cold start](results/cold_start.png)

The steady-state distribution is narrow around the median (p50 0.296 ms) with a right tail (p99 0.339 ms = 1.1x p50): occasional interruptions by the operating system, other threads or cache misses. **Cold-start effect:** the first call of a new process takes 2.83 ms (median), 10x the steady state - PyTorch selects and initialises kernels, allocates the activation buffers and the thread pool, and the weights and code are not yet in the CPU caches; the second call already takes 0.408 ms and calls settle within 1.5x of steady state from call 2. Before that, starting the process, importing PyTorch and loading the model took 2.54 s. This is why the protocol discards 10 warm-up calls, and why a service must load and warm the model at start-up, not on the first user request.

## 3. Step 3 - throughput vs batch size

| Batch | Median latency | Latency per image | Throughput | Fraction of best |
|---:|---:|---:|---:|---:|
| 1 | 0.288 ms | 0.2880 ms | 3,472 img/s | 41% |
| 2 | 0.579 ms | 0.2894 ms | 3,455 img/s | 40% |
| 4 | 0.795 ms | 0.1988 ms | 5,030 img/s | 59% |
| 8 | 1.192 ms | 0.1490 ms | 6,711 img/s | 78% |
| 16 | 1.989 ms | 0.1243 ms | 8,044 img/s | 94% |
| 32 | 3.823 ms | 0.1195 ms | 8,370 img/s | 98% |
| 64 | 7.487 ms | 0.1170 ms | 8,548 img/s | 100% |
| 128 | 15.984 ms | 0.1249 ms | 8,008 img/s | 94% |

![Throughput](results/throughput.png)

Throughput rises from 3,472 img/s at batch 1 to 8,548 img/s at the best batch (2.5x) and **stops improving at batch 32** (first batch within 5% of the best). Small batches are dominated by fixed per-call costs (Python and framework dispatch, one kernel launch per layer, thread synchronisation) and by reading all 3.7 MB of weights for just a few images; larger batches reuse each weight for many images, so the arithmetic units are busier. Once the matrix multiplications are large enough to keep all cores busy, extra images only add proportional work and the curve flattens - while the latency of each request keeps growing.

## 4. Step 4 - CPU thread scaling

| Threads | Median latency (batch 64) | Speed-up | Ideal | Parallel efficiency |
|---:|---:|---:|---:|---:|
| 1 | 22.152 ms | 1.00x | 1x | 100% |
| 2 | 12.099 ms | 1.83x | 2x | 92% |
| 4 | 8.349 ms | 2.65x | 4x | 66% |
| 8 | 6.503 ms | 3.41x | 8x | 43% |
| 12 | 7.586 ms | 2.92x | 12x | 24% |

![Threads](results/threads.png)

The best speed-up is 3.41x with 8 threads, below the ideal 8x. Reasons: (1) Amdahl's law - Python dispatch, pooling, ReLU and the small fc2 layer run partly serially or are too small to split; (2) synchronisation - every layer ends with a barrier where threads wait for the slowest one; (3) the CPU has 6 physical cores - threads beyond that are hyper-threads sharing the same FMA units, so compute-bound kernels gain little or lose; (4) the all-core turbo clock is lower than the single-core clock, so each core runs slower when all are busy; (5) memory bandwidth is shared by all cores.

## 5. Step 5 - roofline: compute-bound or memory-bound?

**Published peak** (11th Gen Intel(R) Core(TM) i5-11260H @ 2.60GHz, i5-11260H): 6 cores x 2.6 GHz base x 32 FP32 FLOP/cycle (2 FMA x 8 lanes x 2) = **499 GFLOP/s** (845 at the 4.4 GHz max turbo); memory DDR4-3200 dual channel = **51.2 GB/s**. Source: ark.intel.com (i5-11260H). Ridge point = 499 / 51.2 = **9.8 FLOP/byte**.

| Workload | Time (median) | Achieved | Arithmetic intensity | Fraction of peak | Classification |
|---|---:|---:|---:|---:|---|
| matmul n=128 | 9.9 us | 423.7 GFLOP/s | 21.3 FLOP/B | 85% of FLOP/s | **compute-bound** |
| matmul n=256 | 56.1 us | 598.1 GFLOP/s | 42.7 FLOP/B | 120% of FLOP/s | **compute-bound** |
| matmul n=512 | 743.9 us | 360.9 GFLOP/s | 85.3 FLOP/B | 72% of FLOP/s | **compute-bound** |
| matmul n=1024 | 6.591 ms | 325.8 GFLOP/s | 171 FLOP/B | 65% of FLOP/s | **compute-bound** |
| matmul n=2048 | 53.437 ms | 321.5 GFLOP/s | 341 FLOP/B | 64% of FLOP/s | **compute-bound** |
| add N=2^16 | 5.4 us | 145.6 GB/s | 0.0833 FLOP/B | 284% of bandwidth | **memory-bound** |
| add N=2^18 | 8.7 us | 361.6 GB/s | 0.0833 FLOP/B | 706% of bandwidth | **memory-bound** |
| add N=2^20 | 54.6 us | 230.5 GB/s | 0.0833 FLOP/B | 450% of bandwidth | **memory-bound** |
| add N=2^22 | 2.462 ms | 20.4 GB/s | 0.0833 FLOP/B | 40% of bandwidth | **memory-bound** |
| add N=2^24 | 11.404 ms | 17.7 GB/s | 0.0833 FLOP/B | 34% of bandwidth | **memory-bound** |
| add N=2^26 | 46.522 ms | 17.3 GB/s | 0.0833 FLOP/B | 34% of bandwidth | **memory-bound** |
| CNN baseline batch 1 | 280.0 us | 34.2 GFLOP/s | 2.11 FLOP/B | 7% of FLOP/s | **memory-bound** |
| CNN baseline batch 128 | 16.375 ms | 74.8 GFLOP/s | 13.4 FLOP/B | 15% of FLOP/s | **compute-bound** |

![Roofline](results/roofline.png)

**Matrix multiplication** has intensity n/6 FLOP/byte, right of the ridge for every n >= 128 (21-341 FLOP/B): it is compute-bound. Achieved throughput is 424 GFLOP/s at n = 128 and 321 GFLOP/s at n = 2048 (best 598 GFLOP/s at n = 256, 120% of the base-clock peak; above 100% because the cores run in turbo above the 2.6 GHz base clock - relative to the max-turbo peak of 845 GFLOP/s it is 71%): small matrices pay relatively more for packing and thread start-up, very large ones spill out of the caches between blocks, and real BLAS never reaches the theoretical peak (instruction mix, lower clock under all-core load). **Element-wise add** does one FLOP per 12 bytes (1/12 FLOP/B), far left of the ridge: it is memory-bound. With arrays far larger than the caches (2^26, 768 MB) it reaches 17.3 GB/s, 34% of the theoretical DRAM bandwidth; small arrays that fit in the caches run faster (best 361.6 GB/s at 3.0 MB), which is the memory hierarchy at work. The add uses a tiny fraction of the FLOP/s peak - more cores or wider SIMD would not help it, only more bandwidth would. **The CNN** sits in between: at batch 1 its 3.7 MB of weights are read for a single image (intensity 2.1 FLOP/B, memory-bound, plus per-call overhead), at batch 128 each weight is reused 128 times and the intensity rises to 13.4 FLOP/B (compute-bound) - the hardware explanation of the throughput curve in Step 3. Its achieved FLOP/s stay far below the matmul numbers because the convolutions are small, ReLU/pooling are memory-bound and each layer synchronises the threads.

## 6. Step 6 - energy and carbon (estimates)

| Run | Time | Energy | CPU / RAM power (CodeCarbon) | CO2-eq | Per image |
|---|---:|---:|---:|---:|---:|
| training: student CNN, 3 epochs x 55,000 images | 20.1 s | 0.2145 Wh | 22.5 W / 5.9 W | 0.0887 g | - |
| inference: baseline, 10,000 images at batch 1 | 3.3 s | 0.0351 Wh | 22.5 W / 5.9 W | 0.0145 g | 12.646 mJ |
| inference: baseline, 10,000 images at batch 256 | 1.3 s | 0.0144 Wh | 22.5 W / 5.9 W | 0.0060 g | 5.182 mJ |

**Why these are estimates.** CodeCarbon does not measure the wall plug. On this Windows laptop there is no supported hardware power interface, so it assumes a constant CPU power (22.5 W, derived from the processor's TDP) and a RAM power proportional to the installed memory, and multiplies by the run time; real power varies with load, clock and temperature, and the GPU, display, SSD and power-supply losses are not counted. The carbon figure multiplies the energy by an average grid intensity for Turkey (414 g CO2-eq/kWh), not the actual hourly mix. Use the numbers to compare runs on the same machine, not as absolute footprints.

**Training vs inference (§18.3.4).** One short training run used 0.215 Wh. Classifying one image at batch 1 costs 12.65 mJ, at batch 256 5.182 mJ (2x less). At batch 1 the training run's energy equals about 61,073 single-image predictions: a deployed model that serves many requests quickly spends more energy in inference than it cost to train, which is why inference efficiency (batching, smaller models, int8) matters for the total footprint.

## 7. Step 7 - PyTorch vs ONNX Runtime under the same protocol

| Run | PyTorch p50 | PyTorch p95 | PyTorch p99 | ORT p50 | ORT p95 | ORT p99 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.2968 ms | 0.3106 ms | 0.3340 ms | 0.0584 ms | 0.1693 ms | 0.2260 ms |
| 2 | 0.2853 ms | 0.2925 ms | 0.3419 ms | 0.0584 ms | 0.2428 ms | 0.2452 ms |
| 3 | 0.2942 ms | 0.3078 ms | 0.3965 ms | 0.0777 ms | 0.0918 ms | 0.0961 ms |
| 4 | 0.2994 ms | 0.3129 ms | 0.3700 ms | 0.0590 ms | 0.2414 ms | 0.2477 ms |
| 5 | 0.2812 ms | 0.3069 ms | 0.3432 ms | 0.0587 ms | 0.2356 ms | 0.2456 ms |

![Comparison](results/compare.png)

Pooled medians: PyTorch 0.2875 ms, ONNX Runtime 0.0589 ms - a gap of 0.2286 ms (4.88x). Run-to-run spread of the run medians: PyTorch 0.0182 ms, ONNX Runtime 0.0193 ms. Bootstrap 95% CI of the difference of medians: [0.2275, 0.2317] ms; Mann-Whitney U p = 5.7e-165. Under the decision rule of the protocol (gap > spread, CI excludes 0, p < 0.01) **the difference exceeds the run-to-run variation and is statistically significant**. ONNX Runtime executes a static, pre-optimised graph (constant folding, fused operators, one C++ call for the whole model), while eager PyTorch dispatches every layer from Python - at batch 1, where each layer does little work, that per-call overhead is a large share of the time.

## 8. Conclusions

1. A benchmark is only meaningful with its protocol: warm-up removes a 10x cold-start penalty, percentiles expose a tail the mean hides, and repeated runs give the variation needed to call a difference real.
2. Batch size and threads move the CPU along the roofline: batch 1 is overhead- and memory-bound, batching to 32 raises throughput 2x; thread scaling saturates well below linear.
3. Matrix multiplication is compute-bound and reaches up to 120% of peak; element-wise operations are memory-bound - optimisation must target the actual bottleneck.
4. ONNX Runtime is 4.9x faster than eager PyTorch for this model at batch 1 and the gap is far outside the run-to-run noise.
5. Energy estimates are tool-dependent; inference at scale, not training, dominates the footprint of a deployed model.

## 9. Reproducibility

Close other applications, plug in the laptop, then from the repository root with the virtual environment active: `python lab09/src/run_all.py` (about 10-15 minutes; needs `lab07/models/` and `lab08/models/baseline.onnx`). It regenerates `lab09/results/` (raw timings included) and this report.
