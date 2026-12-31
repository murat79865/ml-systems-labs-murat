# Lab 7 - Compression: pruning and distillation

**Course:** Machine Learning (CYI5SE039CY), Group 11  
**Reading:** Reddi, Ch. 9 Efficient AI (efficiency principles, system trade-offs); Ch. 10 Model Optimizations, §10.3 Model Optimization Dimensions and §10.4 Model Compression (pruning, knowledge distillation)

## 1. Goal

Train a deliberately oversized CNN on Fashion-MNIST, compress it with magnitude pruning (global, per layer, structured) and with knowledge distillation into a 10x smaller student, and compare all variants on accuracy, size, latency, compute and energy - separating storage savings from real speed-ups.

**Environment.** Python 3.11.8 in the pinned `.venv` (all pins OK, `results/versions.txt`); PyTorch 2.3.1+cpu, CPU only (11th Gen Intel(R) Core(TM) i5-11260H @ 2.60GHz, 6 cores / 12 logical CPUs, 6 PyTorch threads, 15.73 GB RAM, Windows 10). Seed 42 everywhere; same 55k/5k/10k split as Labs 3 and 6. Data are held in memory as normalised tensors, so data loading does not distort the timings (Lab 6 showed it can take 64% of an epoch with a DataLoader). Latency: batch 1 = median of 100 runs after 10 warm-up runs, batch 256 = median of 20 runs.

## 2. Step 1 - oversized baseline

Architecture: conv 3x3 (1->32) - ReLU - max-pool - conv 3x3 (32->64) - ReLU - max-pool - linear (3136->300) - ReLU - linear (300->10). Adam lr 1e-3, batch 128, 8 epochs.

| Parameters | Test accuracy | Size (fp32) | MACs / image | Latency batch 1 (median) | Batch 256 | Throughput | Training time | Training energy (est.) |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 962,926 | **0.9218** | 3.68 MB | 4.78 M | 0.291 ms | 35.4 ms | 7,226 img/s | 147 s | 1.63 Wh |

97.7% of the parameters sit in fc1, but most of the compute is in conv2 (it is applied at every one of the 14x14 positions). This split matters below: pruning removes parameters where they are, while latency depends on where the work is.

## 3. Step 2 - magnitude pruning

**Unstructured.** Weights of conv1, conv2, fc1 and fc2 ranked by |w| (biases kept). *Global*: one threshold over all weights of the network; *per layer*: every layer loses the same fraction. Masked weights are set to zero, the network is evaluated, then fine-tuned for 3 epochs (Adam lr 3e-4) with the mask fixed (masked weights are re-zeroed after every optimizer step). Sparsity 0 is the control (3 extra epochs, no pruning).

| Target sparsity | Global: actual | Global: acc before FT | **Global: after FT** | Per layer: acc before FT | **Per layer: after FT** |
|---:|---:|---:|---:|---:|---:|
| 0.00 | 0.000 | 0.9218 | **0.9271** | 0.9218 | **0.9271** |
| 0.25 | 0.250 | 0.9216 | **0.9260** | 0.9137 | **0.9261** |
| 0.50 | 0.500 | 0.9215 | **0.9270** | 0.8727 | **0.9256** |
| 0.75 | 0.750 | 0.9199 | **0.9284** | 0.3338 | **0.9152** |
| 0.90 | 0.900 | 0.8464 | **0.9246** | 0.1732 | **0.8789** |
| 0.95 | 0.950 | 0.7073 | **0.9178** | 0.1551 | **0.8297** |

Sparsity reached in each layer by **global** pruning (one threshold for the whole network):

| Target | conv1 (288 w) | conv2 (18,432 w) | fc1 (940,800 w) | fc2 (3,000 w) |
|---:|---:|---:|---:|---:|
| 0.25 | 2.1% | 8.2% | 25.4% | 8.4% |
| 0.50 | 3.1% | 17.4% | 50.7% | 19.7% |
| 0.75 | 5.6% | 37.4% | 75.8% | 45.2% |
| 0.90 | 13.9% | 64.0% | 90.6% | 74.1% |
| 0.95 | 19.4% | 77.1% | 95.4% | 82.8% |

**Structured.** Whole filters removed by L2 norm from conv1 and conv2 (the matching conv2 input channels and fc1 input features are removed with them), giving a physically smaller dense network, then 3 fine-tuning epochs.

| Filters removed | conv1 / conv2 filters | Parameters | Parameters removed | Acc before FT | **Acc after FT** |
|---:|---:|---:|---:|---:|---:|
| 10.0% | 29 / 58 | 871,396 | 9.5% | 0.9174 | **0.9265** |
| 25.0% | 24 / 48 | 719,566 | 25.3% | 0.9004 | **0.9233** |
| 50.0% | 16 / 32 | 478,510 | 50.3% | 0.8282 | **0.9192** |

![Sparsity curves](results/sparsity_curves.png)

With global pruning the network keeps its accuracy within 1 point of the baseline (0.9218) up to **95.0% sparsity**; per-layer pruning up to 75.0%. At 95.0% sparsity global pruning is ahead by 8.8 points (0.9178 vs 0.8297). The reason is visible in the layer table: the global threshold takes most of its zeros from the redundant fc1 (95.4% sparse at the 95.0% target) and spares the small, information-dense conv1 (19.4%), while per-layer pruning forces conv1 to lose 95.0% of its 288 weights too. Fine-tuning with the mask fixed recovers most of the damage: the largest recovery is 21.0 points at 95.0% sparsity. Structured pruning cannot reach such high sparsity - it removes whole filters, so every removed filter also deletes all its connections - but at moderate levels it is competitive: removing 50.0% of the filters takes away 50.3% of the parameters and ends at 0.9192 (a drop of 0.3 points; global unstructured pruning at 50% ends at 0.9270). Its real advantage is speed, shown next.

## 4. Step 3 - latency and size: storage reduction is not speed

| Model | Non-zero / total params | Test acc | MACs dense / effective | **Batch-1 latency** | Batch 256 | Dense fp32 | Sparse CSR | Dense + gzip |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 962,926 / 962,926 | 0.9218 | 4.78 M / 4.78 M | **0.255 ms** | 35.1 ms | 3,764 KB | 11,289 KB | 3,496 KB |
| global_s50 | 481,666 / 962,926 | 0.9270 | 4.78 M / 3.67 M | **0.287 ms** | 35.2 ms | 3,764 KB | 5,649 KB | 2,061 KB |
| global_s90 | 96,658 / 962,926 | 0.9246 | 4.78 M / 1.59 M | **0.299 ms** | 35.6 ms | 3,764 KB | 1,137 KB | 630 KB |
| global_s95 | 48,532 / 962,926 | 0.9178 | 4.78 M / 1.05 M | **0.295 ms** | 35.7 ms | 3,764 KB | 573 KB | 420 KB |
| structured_p10 | 871,396 / 871,396 | 0.9265 | 4.03 M / 4.03 M | **0.293 ms** | 32.1 ms | 3,407 KB | 10,216 KB | 3,165 KB |
| structured_p25 | 719,566 / 719,566 | 0.9233 | 2.91 M / 2.91 M | **0.240 ms** | 27.1 ms | 2,813 KB | 8,437 KB | 2,615 KB |
| structured_p50 | 478,510 / 478,510 | 0.9192 | 1.49 M / 1.49 M | **0.199 ms** | 16.0 ms | 1,872 KB | 5,612 KB | 1,742 KB |

![Latency and size](results/latency_size.png)

Sparse vs dense kernel for the largest layer (fc1, 300 x 3136), real fc1 inputs from test images:

| Model | fc1 density | Batch | Dense kernel (F.linear) | Sparse CSR kernel (torch.sparse.mm) | Sparse speed-up |
|---|---:|---:|---:|---:|---:|
| baseline | 100.0% | 1 | 0.0314 ms | 0.4916 ms | x0.06 |
| baseline | 100.0% | 256 | 1.7873 ms | 10.1173 ms | x0.18 |
| global_s50 | 49.2% | 1 | 0.0268 ms | 0.2465 ms | x0.11 |
| global_s50 | 49.2% | 256 | 1.7861 ms | 6.0031 ms | x0.30 |
| global_s90 | 9.4% | 1 | 0.0273 ms | 0.0717 ms | x0.38 |
| global_s90 | 9.4% | 256 | 1.7310 ms | 1.9988 ms | x0.87 |
| global_s95 | 4.6% | 1 | 0.0318 ms | 0.0545 ms | x0.58 |
| global_s95 | 4.6% | 256 | 0.9630 ms | 1.5899 ms | x0.61 |

**Unstructured pruning saves storage but not time.** The globally pruned models run at 0.287-0.299 ms per image versus 0.255 ms for the dense baseline - essentially the same (differences are run-to-run noise) - although at 95% sparsity they would need only 1.05 M of the 4.78 M multiply-accumulates. The zeros are still stored in dense tensors and multiplied like any other number. On disk the picture is different: the 95%-sparse weights shrink from 3,764 KB to 573 KB in CSR and 420 KB with gzip. CSR stores a value and an int64 column index for every non-zero, so it only pays off at high sparsity: the dense baseline in CSR is 3.0x larger than dense, and at 50% sparsity CSR (5,649 KB) is still larger than the dense file.

**Why unstructured sparsity rarely speeds up dense CPU kernels.** (1) Dense GEMM/convolution kernels (oneDNN/MKL) are tuned for contiguous blocks that fill SIMD registers and caches; a zero costs the same as any other value. (2) A sparse kernel must read an index for every non-zero and gather the matching inputs with irregular memory access, so each useful multiply costs several times more than in the dense kernel and the arithmetic intensity drops - it only wins when almost all work disappears. In the kernel experiment the best sparse case is x0.87 (global_s90, batch 256), while at about 50% density the sparse kernel reaches only x0.11 of the dense speed (batch 1) and x0.30 (batch 256); and even a faster fc1 would save little end to end. (3) Pruning removed mostly fc1 weights, while most of the time is spent in the convolutions. Real speed-ups need structure the hardware can exploit: **structured pruning** produced a genuinely smaller dense network - removing 50% of the filters cuts batch-1 latency from 0.255 to 0.199 ms (1.28x) and batch-256 time from 35.1 to 16.0 ms (2.20x) - or hardware with sparse support (e.g. 2:4 sparse tensor cores).

## 5. Step 4 - knowledge distillation

Teacher = the oversized baseline. Student = conv 1->16, conv 16->32, linear 1568->60, linear 60->10 (99,550 parameters, 9.7x fewer). Both students start from the same initial weights and see the same data order for 10 epochs. Distillation loss: alpha * CE(student, labels) + (1 - alpha) * T^2 * KL between the softened teacher and student distributions, T = 4, alpha = 0.5; teacher logits computed once for the training set. (Implemented with `F.kl_div(log_softmax(s/T), softmax(t/T))`, i.e. the teacher distribution is the target - the standard Hinton formulation; T^2 keeps the gradient scale of the soft term comparable to the CE term.)

| Model | Parameters | **Test acc** | Agreement with teacher | MACs / image | Batch-1 latency | Throughput (batch 256) | Size fp32 | Training time | Training energy (est.) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| teacher (baseline) | 962,926 | **0.9218** | - | 4.78 M | 0.308 ms | 7,289 img/s | 3,764 KB | 147 s | 1.63 Wh |
| student_plain | 99,550 | **0.9105** | 0.9389 | 1.11 M | 0.209 ms | 16,190 img/s | 391 KB | 74 s | 0.84 Wh |
| student_kd | 99,550 | **0.9063** | 0.9463 | 1.11 M | 0.207 ms | 16,183 img/s | 391 KB | 78 s | 0.87 Wh |

![Distillation](results/distillation.png)

**Here distillation did not help: the distilled student reaches 0.9063, 0.4 points below the plain student (0.9105).** The teacher is only 1.1 points better than the plain student, so there is little extra knowledge to transfer: on Fashion-MNIST a 100k-parameter CNN already learns most of what the labels allow in 10 epochs, and T = 4 / alpha = 0.5 were taken from the lab sheet, not tuned. The soft targets do change *what* the student learns - it agrees with the teacher on 94.6% of test images versus 93.9% for the plain student - but that does not translate into higher accuracy here. Distillation typically pays off when the capacity gap and the teacher's advantage are larger, or with more epochs. Both students are 9.7x smaller and need 4.3x fewer MACs than the teacher; their latency is 1.5x lower at batch 1. Distillation costs nothing at inference time; its price is paid in training - it needs a trained teacher and one teacher forward pass over the training set.

## 6. Step 5 - summary by the Chapter 9 efficiency pillars

| Model | Test acc | **Data** (training data used) | **Model** (params: total / non-zero; size fp32 / gzip) | **Compute** (MACs dense / effective; batch-1 latency; throughput) | **Energy** (training total, est.; inference per 1,000 images, est.) |
|---|---:|---|---|---|---|
| baseline | 0.9218 | 55,000 labelled images x 8 epochs | 962,926 / 962,926; 3,764 / 3,496 KB | 4.78 / 4.78 M; 0.346 ms; 6,924 img/s | 1.63 Wh; 5.40 J |
| pruned_best | 0.9178 | baseline + 55,000 x 3 fine-tuning epochs | 962,926 / 48,532; 3,764 / 420 KB | 4.78 / 1.05 M; 0.323 ms; 6,797 img/s | 2.30 Wh; 5.63 J |
| structured_p50 | 0.9192 | baseline + 55,000 x 3 fine-tuning epochs | 478,510 / 478,510; 1,872 / 1,742 KB | 1.49 / 1.49 M; 0.217 ms; 14,943 img/s | 1.93 Wh; 2.50 J |
| student_plain | 0.9105 | 55,000 labelled images x 10 epochs | 99,550 / 99,550; 391 / 364 KB | 1.11 / 1.11 M; 0.204 ms; 16,406 img/s | 0.84 Wh; 2.27 J |
| student_kd | 0.9063 | 55,000 images x 10 epochs + teacher soft labels (needs the trained teacher) | 99,550 / 99,550; 391 / 363 KB | 1.11 / 1.11 M; 0.163 ms; 16,777 img/s | 2.50 Wh; 2.31 J |

Energy figures are CodeCarbon estimates (offline mode, Turkish grid intensity): without a hardware power counter on this laptop CodeCarbon derives CPU power from the processor's TDP, so they scale with run time rather than measure the real draw; they are useful for comparing variants on the same machine, not as absolute values. Training totals include the cost of the models they depend on (pruned and distilled models need the trained baseline).

**Conclusion.** (1) *Model pillar:* unstructured global pruning is the most parameter-efficient compression - 48,532 non-zero weights (sparsity 95.0%) at 0.9178 accuracy - but it only pays off on disk (gzip/sparse storage). (2) *Compute pillar:* only methods that change the dense shape save time on a CPU: structured pruning (0.217 ms) and the distilled student (0.163 ms) versus 0.346 ms for the baseline. (3) *Energy pillar:* inference energy follows the executed dense compute - the lowest energy per image comes from student_plain (2.27 J / 1,000 images) and student_kd (2.31 J), while unstructured pruning saves none (5.63 J vs 5.40 J for the baseline). (4) *Data pillar:* distillation reuses the same labelled data plus soft labels from a teacher that must be trained first; pruning needs extra fine-tuning passes over the data. **For CPU deployment the best trade-off measured here is structured_p50**: 0.9192 accuracy (baseline 0.9218) at 0.217 ms per image (1.6x faster) with 2.0x fewer parameters; the distilled student is the choice when size matters most (391 KB, 0.9063). Lab 8 adds quantization on top of these variants.

## 7. Reproducibility

From the repository root with the virtual environment active: `python lab07/src/run_all.py` (about 30-40 minutes on a laptop CPU). It regenerates every file in `lab07/results/`, the models in `lab07/models/` (`manifest.json` lists them; Lab 8 loads them from there) and this report. Smoke test: set `LAB07_QUICK=1`.
