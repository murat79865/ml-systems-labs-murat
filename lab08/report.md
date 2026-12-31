# Lab 8 - Quantization and export

**Course:** Machine Learning (CYI5SE039CY), Group 11  
**Reading:** Reddi, Ch. 10 Model Optimizations: §10.3, §10.4, §10.5 Numerical Precision Optimization (§10.5.5.1 Post-Training Quantization, §10.5.5.2 Quantization-Aware Training), §10.8 deployment

## 1. Goal

Quantize weights by hand to see where the error comes from, apply PyTorch dynamic and static post-training quantization, export to ONNX and verify it, then combine quantization with the pruned and distilled models of Lab 7 and choose a variant for Cloud, Edge, Mobile and TinyML. Plus the project milestone: data pipeline, trained baseline and `metrics.json`.

**Environment.** Python 3.11.8 (`results/versions.txt`: all pins OK), PyTorch 2.3.1+cpu, ONNX Runtime 1.18.0, CPU only: 11th Gen Intel(R) Core(TM) i5-11260H @ 2.60GHz (AMD64, 6 cores / 12 logical CPUs, 6 PyTorch threads), Windows 10. **Quantization backend: `fbgemm`** (Intel/AMD x86-64 -> fbgemm; Apple Silicon would use qnnpack). Models: the Lab 7 baseline (962,926 parameters), `pruned_best` (global magnitude pruning), `structured_p50` and the distilled student (99,550 parameters). Latency: batch 1 median of 100 runs after 10 warm-up runs; batch 256 median of 20. Accuracy on all 10,000 test images.

## 2. Step 1 - manual quantization of one weight tensor

Symmetric, zero-point 0, b bits: qmax = 2^(b-1) - 1 (127 / 7 / 1), scale s = max|W| / qmax, q = clip(round(W / s), -qmax, qmax), W_hat = q * s. Error = MSE, max |W - W_hat|, SQNR = 10 log10(sum W^2 / sum (W - W_hat)^2). Per-channel uses one scale per output channel.

Worked example - fc1 (300 x 3136), int8 per-tensor: max|W| = 0.381837, s = 0.381837 / 127 = 3.007e-03.

| Weight | W | W / s | q (int8) | W_hat = q s | Error |
|---|---:|---:|---:|---:|---:|
| [0,0] | 0.008430 | 2.804 | 3 | 0.009020 | -5.89e-04 |
| [0,1] | 0.008479 | 2.820 | 3 | 0.009020 | -5.41e-04 |
| [0,2] | -0.012431 | -4.135 | -4 | -0.012026 | -4.05e-04 |
| [0,3] | -0.009396 | -3.125 | -3 | -0.009020 | -3.76e-04 |
| [0,4] | -0.013538 | -4.503 | -5 | -0.015033 | 1.49e-03 |
| [0,5] | 0.004953 | 1.647 | 2 | 0.006013 | -1.06e-03 |

| Tensor | Bits | Scaling | Levels used | Weights mapped to 0 | MSE | Max abs error | SQNR |
|---|---:|---|---:|---:|---:|---:|---:|
| fc1.weight (300x3136) | 8 | per-tensor | 231 | 5.1% | 7.556e-07 | 1.503e-03 | 33.2 dB |
| fc1.weight (300x3136) | 8 | per-channel | 255 | 1.5% | 2.140e-07 | 1.503e-03 | 38.7 dB |
| fc1.weight (300x3136) | 4 | per-tensor | 14 | 68.5% | 2.038e-04 | 2.727e-02 | 8.9 dB |
| fc1.weight (300x3136) | 4 | per-channel | 15 | 25.4% | 7.021e-05 | 2.726e-02 | 13.6 dB |
| fc1.weight (300x3136) | 2 | per-tensor | 3 | 99.8% | 1.552e-03 | 1.909e-01 | 0.1 dB |
| fc1.weight (300x3136) | 2 | per-channel | 3 | 87.1% | 1.359e-03 | 1.903e-01 | 0.7 dB |
| conv2.weight (64x32x3x3) | 8 | per-tensor | 178 | 2.1% | 1.356e-06 | 2.012e-03 | 36.9 dB |
| conv2.weight (64x32x3x3) | 8 | per-channel | 249 | 1.2% | 4.560e-07 | 2.002e-03 | 41.6 dB |
| conv2.weight (64x32x3x3) | 4 | per-tensor | 13 | 37.4% | 4.465e-04 | 3.649e-02 | 11.7 dB |
| conv2.weight (64x32x3x3) | 4 | per-channel | 15 | 21.3% | 1.527e-04 | 3.642e-02 | 16.4 dB |
| conv2.weight (64x32x3x3) | 2 | per-tensor | 3 | 99.3% | 6.275e-03 | 2.552e-01 | 0.3 dB |
| conv2.weight (64x32x3x3) | 2 | per-channel | 3 | 91.2% | 4.717e-03 | 2.546e-01 | 1.5 dB |

Test accuracy of the baseline when **all** weight tensors are replaced by their de-quantized values (weights only; activations stay fp32):

| Precision | Scaling | Test accuracy |
|---|---|---:|
| fp32 | fp32 (no quantization) | 0.9218 |
| 8-bit | per-tensor | 0.9225 |
| 8-bit | per-channel | 0.9221 |
| 4-bit | per-tensor | 0.9169 |
| 4-bit | per-channel | 0.9200 |
| 2-bit | per-tensor | 0.1672 |
| 2-bit | per-channel | 0.1590 |

![Manual quantization](results/manual_quant.png)

Every bit removed doubles the step size s, and the rounding error grows with s^2, so the MSE grows about 4x per bit (~6 dB of SQNR; 8 -> 4 bits should cost ~256x): fc1 goes from 33.2 dB at 8 bits to 8.9 dB at 4 bits (MSE x270) and 0.1 dB at 2 bits. **int8 is practically lossless** (0.9225 vs 0.9218 fp32). At 4 bits the model still works (0.9169 per-tensor, 0.9200 per-channel). 2-bit symmetric quantization has only three levels (-s, 0, +s) and with s = max|W| most weights round to 0 (100% of fc1): accuracy collapses to 0.1672 (per-channel 0.1590) - 2 bits would need a smaller clipping range or quantization-aware training. **Per-channel scaling** lowers the MSE in every case (x1.14-x3.53) because each row/filter gets a scale matched to its own range instead of the single largest weight of the tensor; the gain is largest where channel ranges differ most.

## 3. Steps 2 and 3 - post-training dynamic and static quantization

| Variant | Backend | Test acc | Size on disk | Batch-1 latency (median) | p95 | Batch 256 | Throughput |
|---|---|---:|---:|---:|---:|---:|---:|
| fp32 baseline | - | 0.9218 | 3,764 KB | 0.305 ms | 0.412 ms | 34.95 ms | 7,326 img/s |
| dynamic int8 (Linear only) | fbgemm | 0.9227 | 1,000 KB | 0.431 ms | 0.459 ms | 34.08 ms | 7,511 img/s |
| static int8 (all layers) | fbgemm | 0.9218 | 956 KB | 0.306 ms | 0.364 ms | 9.32 ms | 27,468 img/s |

**Dynamic quantization** stores the Linear weights as int8 and quantizes activations on the fly: the file shrinks from 3,764 to 1,000 KB (3.8x, fc1 holds 98% of the weights) with accuracy 0.9227 vs 0.9218. Latency changes from 0.305 to 0.431 ms at batch 1 and 34.9 to 34.1 ms at batch 256: the convolutions, where most of the compute is, stay fp32, and the activation range has to be computed for every batch. **Static quantization** quantizes every layer with activation ranges fixed in advance: 956 KB, accuracy 0.9218, batch 1 0.306 ms, batch 256 9.3 ms (3.75x vs fp32). At batch 1 the fixed cost of quantizing the input and de-quantizing the output, plus the framework overhead per operator, is a large part of a sub-millisecond call, so int8 pays off mainly for batched work.

**Calibration study** (static quantization of the same model, different calibration sets of images):

| Calibration set | Images | Test acc |
|---|---:|---:|
| 500 random training images (representative) | 500 | 0.9218 |
| 500 images of one class (T-shirt/top) | 500 | 0.9230 |
| 500 random-noise images (same mean/std) | 500 | 0.9219 |
| 10 random training images | 10 | 0.9229 |
| 500 training images at a quarter of their intensity (too dark) | 500 | 0.8788 |
| 500 all-black images | 500 | 0.8728 |

**Why the calibration subset must represent real data.** Static quantization fixes each activation's scale and zero-point from the minimum and maximum the observers see during calibration. If the calibration images do not look like real inputs, those ranges are wrong for real data: a range that is too narrow clips large activations (saturation), one that is too wide wastes the 256 levels and rounds small activations to the same value. In the study, the calibration sets that still look like Fashion-MNIST images (one class, random noise with the same statistics, even 10 images) stay within 0.1 points of the representative set - this small network's activations have similar extremes for most such inputs - but calibration data with the wrong intensity range costs accuracy: 500 training images at a quarter of their intensity (too dark) gives 0.8788 and 500 all-black images 0.8728, versus 0.9218 with representative images. The quantizer learned ranges that are far too narrow, so real activations saturate. Real deployment data shift in exactly this way (lighting, sensors), which is why the 500 calibration images are drawn at random from the training distribution, not chosen by hand.

## 4. Step 4 - ONNX export and ONNX Runtime

`torch.onnx.export`, opset 17, dynamic batch axis, `onnx.checker` passed; outputs compared on all 10,000 test images (tolerance 1e-4).

| Model | ONNX file | Max abs diff | Mean abs diff | Within 1e-4 | Same prediction | Acc PyTorch | Acc ORT | PyTorch b1 | **ORT b1** | PyTorch b256 | ORT b256 |
|---|---:|---:|---:|:--:|---:|---:|---:|---:|---:|---:|---:|
| baseline | 3,763 KB | 1.14e-05 | 7.34e-07 | yes | 100.00% | 0.9218 | 0.9218 | 0.370 ms | **0.107 ms** | 35.10 ms | 9.96 ms |
| student_kd | 390 KB | 1.14e-05 | 8.33e-07 | yes | 100.00% | 0.9063 | 0.9063 | 0.231 ms | **0.051 ms** | 15.34 ms | 2.40 ms |
| structured_p50 | 1,870 KB | 1.14e-05 | 8.76e-07 | yes | 100.00% | 0.9192 | 0.9192 | 0.262 ms | **0.062 ms** | 15.83 ms | 3.32 ms |

The ONNX graphs reproduce PyTorch to within floating-point rounding (largest difference 1.14e-05 for the baseline, far below 1e-4; identical predictions). The small differences come from different kernel implementations and summation order. ONNX Runtime runs the baseline at batch 1 in 0.107 ms versus 0.370 ms in eager PyTorch (3.5x): a static graph with fused operators and no Python dispatch per layer. Lab 9 repeats this comparison under a controlled protocol.

## 5. Step 5 - combining pruning or distillation with quantization

| Variant | Precision | Effective params | **Test acc** | Size | Size gzip | **Batch-1 latency** | Batch 256 | Throughput |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | fp32 | 962,926 | **0.9218** | 3,764 KB | 3,497 KB | **0.298 ms** | 34.39 ms | 7,445 img/s |
| pruned (global 95% sparse) | fp32 | 48,532 | **0.9178** | 3,764 KB | 420 KB | **0.320 ms** | 34.83 ms | 7,349 img/s |
| distilled student | fp32 | 99,550 | **0.9063** | 392 KB | 363 KB | **0.197 ms** | 15.23 ms | 16,808 img/s |
| dynamic quant | int8 Linear | 962,926 | **0.9227** | 1,000 KB | 742 KB | **0.404 ms** | 32.45 ms | 7,890 img/s |
| static quant | int8 | 962,926 | **0.9218** | 956 KB | 867 KB | **0.308 ms** | 9.28 ms | 27,579 img/s |
| pruned + quant | int8 | 48,532 | **0.9201** | 956 KB | 103 KB | **0.395 ms** | 9.41 ms | 27,198 img/s |
| distilled + quant | int8 | 99,550 | **0.9062** | 107 KB | 92 KB | **0.284 ms** | 6.36 ms | 40,253 img/s |
| structured 50% + quant | int8 | 478,510 | **0.9194** | 482 KB | 439 KB | **0.299 ms** | 6.83 ms | 37,506 img/s |

![Variants](results/variants.png)

Quantization and the Lab 7 methods compose. **Pruned + quant** keeps the zeros (0 maps exactly to the int8 zero-point) and int8 shrinks the remaining values 4x, so the compressed download is 103 KB versus 3,497 KB for the baseline (34x smaller) at 0.9201 accuracy - but it runs dense int8 kernels, so it is no faster than static quant alone. **Distilled + quant** is both small and fast: 107 KB, 0.9062 accuracy, 40,253 img/s at batch 256.

**Deployment choice** (rules applied to the table above):

| Target | Rule | Chosen variant | Test acc | Batch-1 latency | Size (gzip) |
|---|---|---|---:|---:|---:|
| **Cloud** | highest batch-256 throughput among variants tied for the best accuracy (>= 0.9207) | static quant | 0.9218 | 0.308 ms | 867 KB |
| **Edge** | lowest batch-1 latency within 1 point of the best accuracy (>= 0.9127) | baseline | 0.9218 | 0.298 ms | 3,497 KB |
| **Mobile** | smallest download (gzip) within 1 point of the best accuracy (>= 0.9127) | pruned + quant | 0.9201 | 0.395 ms | 103 KB |
| **TinyML** | smallest int8 model (microcontroller: ~256 KB flash, integer arithmetic) | distilled + quant | 0.9062 | 0.284 ms | 92 KB |

Accuracy differences below 0.2 points are treated as ties - they are smaller than the run-to-run variation of fine-tuning. *Cloud* serves batched requests on large CPUs, so among the most accurate variants the one with the highest throughput wins. *Edge* (a CPU gateway or dashcam box) answers one request at a time, so batch-1 latency decides. *Mobile* is limited by download size and battery, so a compressed file within one point of the best accuracy is the right trade. *TinyML* needs integer arithmetic and a model that fits in on-chip flash: the distilled int8 student (107 KB) is the only candidate near that budget; the next step there would be quantization-aware training and an int8 runtime such as TFLite Micro.

## 6. Step 6 - individual project milestone

Project: real-time traffic-sign recognition on GTSRB (43 classes, proposal in Lab 6) - see [`project/README.md`](../project/README.md). Committed in `project/`: the data pipeline built on the Lab 4 structure (`project/src/common.py`: download and one-time 32x32 cache; `project/src/validate_data.py`: shape, label, class-coverage, duplicate and hash checks; `project/data_card.md`, configuration `project/configs/base.yaml`), the trained baseline (`project/results/models/baseline_fp32.pt`, MLflow run in `project/mlflow_runs/`) and its metrics file [`project/results/baseline_test_metrics.json`](../project/results/baseline_test_metrics.json).

| Baseline metric (official test set) | Value | Target |
|---|---:|---:|
| Accuracy | 0.9775 | >= 0.95 |
| Macro F1 | 0.9693 | >= 0.93 |
| Latency, batch 1 (median) | 1.155 ms | <= 50 ms |
| Size on disk | 2.71 MB | <= 5 MB |
| Parameters | 675,339 | - |

The same quantization methods as in this lab are applied to the project model in `project/` (INT8 dynamic and static, structured pruning; see its report).

## 7. Reproducibility

From the repository root with the virtual environment active: `python lab08/src/run_all.py` (needs the Lab 7 models in `lab07/models/`). It regenerates `lab08/results/`, `lab08/models/` (quantized state_dicts and the ONNX files used in Labs 9 and 10), and this report.
