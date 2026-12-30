# Project: real-time traffic-sign recognition for a low-cost dashcam

**Murat Açıkgöz, 79865** · Machine Learning (CYI5SE039CY), Group 11 · Individual project  
Proposal: [`proposal.md`](proposal.md) · Data card: [`data_card.md`](data_card.md) · Model card: [`model_card.md`](model_card.md) · Report generated 2026-12-31

## 1. Goal

Recognise the traffic sign in a cropped dashcam image (43 GTSRB classes) on the device's CPU, with no GPU and no cloud. The model is a success only if it meets **all** targets from the proposal at the same time:

| Target | Limit |
|---|---|
| Macro F1 on the official test set | ≥ 0.93 |
| Top-1 accuracy on the official test set | ≥ 95% |
| Single-image latency (CPU, batch 1, median of 100 runs) | ≤ 50 ms |
| Model size on disk | ≤ 5 MB |

## 2. Result in one table

| Variant | Test accuracy | Test macro F1 | Size (MB) | Latency p50 (ms) | Latency p50, 1 thread (ms) | Same prediction as fp32 | Meets all targets |
|---|---:|---:|---:|---:|---:|---:|:---:|
| Baseline, float32 | 97.75% | 0.9693 | 2.713 | 1.155 | 1.974 | 100.00% | yes |
| INT8 dynamic (Linear layers) | 97.73% | 0.9689 | 1.110 | 1.281 | 2.096 | 99.94% | yes |
| INT8 static (whole network) | 97.78% | 0.9690 | 0.700 | 0.655 | 1.108 | 99.60% | yes |
| Structured pruning, float32 | 96.36% | 0.9477 | 1.247 | 0.725 | 1.142 | 96.53% | yes |
| Structured pruning + INT8 static | 96.27% | 0.9470 | 0.331 | 0.787 | 0.868 | 96.42% | yes |

**Chosen model: INT8 static (whole network)** - it meets every target and is the smallest variant within 0.5 macro-F1 points of the best one.

![Trade-off](results/tradeoff.png)

## 3. Data

GTSRB via `torchvision.datasets.GTSRB`: 26,640 official training images and 12,630 official test images, 43 classes, resized once to 32 × 32 RGB and cached. A stratified 10% validation split (seed 42) is taken from the training images, giving **23,976 train / 2,664 validation / 12,630 test** images. The test set is used only for the final numbers.

Validation checks: image shape and labels valid in every split, no missing class, 0 test images identical to a training image; all checks passed: **True**. The classes are imbalanced: the training part has between 135 and 1350 images per class (**10.0×**), so macro F1 is the main metric and the loss is class-weighted. Normalisation statistics are computed on the training part only (mean [0.342, 0.3129, 0.3219], std [0.274, 0.2609, 0.2664]).

![Class distribution](results/class_distribution.png)

## 4. Baseline

**Model.** TrafficCNN: three conv blocks (channels [32, 32, 64, 64, 128], 3 × 3 kernels, BatchNorm, ReLU, max-pooling) and a 256-unit head with dropout 0.3: **675,339 parameters**. `QuantStub`/`DeQuantStub` are part of the model so the same class can be quantized.

**Training.** Same config-driven pipeline as Lab 6 (`configs/base.yaml`, seed 42): Adam (lr 0.001, weight decay 0.0001), cosine schedule, batch 128, 15 epochs, inverse-frequency class weights, augmentation with small rotations (±10°), shifts, scaling and brightness/contrast jitter. Horizontal flips are **not** used because they change the meaning of signs such as *Keep left* / *Keep right*. The epoch with the best validation macro F1 is kept (epoch 11: val accuracy 99.92%, val macro F1 0.9997). Training took 13.1 min on the CPU below. MLflow run `83d0dae85a064f6890138f03ff7440f7`.

![Training curves](results/training_curves.png)

**Test result.** Accuracy **97.75%**, macro F1 **0.9693** (284 errors out of 12,630). Validation is higher than test because the training images come in tracks of near-identical frames of the same physical sign, so the random validation split shares tracks with the training split; the official test set does not, which is why only test numbers are reported as results.

Weakest classes (test F1):

| Class | Support | Precision | Recall | F1 |
|---|---:|---:|---:|---:|
| Double curve | 90 | 0.902 | 0.822 | 0.861 |
| Roundabout mandatory | 90 | 0.868 | 0.878 | 0.873 |
| Pedestrians | 60 | 0.779 | 1.000 | 0.876 |
| General caution | 390 | 0.974 | 0.856 | 0.911 |
| Dangerous curve right | 90 | 0.841 | 1.000 | 0.914 |

Most frequent confusions: *Priority road* → *Yield* (20); *General caution* → *Pedestrians* (15); *General caution* → *Road work* (15); *Double curve* → *Wild animals crossing* (14).

![Confusion matrix](results/confusion_matrix.png)

## 5. Optimisation

**Planned optimisation - post-training INT8 quantization** (PyTorch eager mode, `x86` backend). *Dynamic* quantization converts only the Linear layers. *Static* quantization fuses Conv+BN+ReLU and Linear+ReLU, calibrates the activation ranges on 1024 training images (never test images) and quantizes the whole network with per-channel weights.

**Comparison - structured pruning.** In every conv layer the 50% of filters with the smallest L2 norm are removed and a genuinely smaller network is rebuilt (channels [32, 32, 64, 64, 128] → [16, 16, 32, 32, 64], 675,339 → 308,763 parameters). Right after pruning the test macro F1 is 0.0049; after 3 fine-tuning epochs it is 0.9477. The pruned network is then also quantized with the same static INT8 procedure.

**Effect of INT8 static quantization on the baseline:** size 2.713 → 0.700 MB (**3.9× smaller**), single-thread latency 1.974 → 1.108 ms (**1.78×**), macro F1 change **-0.02 points**, and 99.60% of test images get the same prediction as the float32 model.

Classes that lost the most F1 through static INT8 quantization:

| Class | F1 fp32 | F1 INT8 static | F1 pruned + INT8 |
|---|---:|---:|---:|
| Dangerous curve left | 0.952 | 0.923 | 0.857 |
| Dangerous curve right | 0.914 | 0.895 | 0.930 |
| Slippery road | 0.984 | 0.973 | 0.967 |

Latency protocol: one normalised test image, `model.eval()` and `torch.no_grad()`, 10 warm-up calls discarded, 100 timed calls with `time.perf_counter()`, median reported (p95 in `results/variants.csv`, every call in `results/latency_raw.json`). Measured with the default 6 PyTorch threads and with 1 thread, because a low-cost dashcam CPU has few cores; a variant meets the latency target only if both medians are ≤ 50 ms.

## 6. Discussion

1. **Which variants are a success.** All 5 variants meet every target, so the choice between them is made on size, speed and accuracy together, not on the limits alone.

2. **Size is the constraint INT8 changes most.** Float32 weights take 4 bytes and INT8 weights 1 byte, so static quantization makes the file 3.9× smaller (scales, zero-points and the file format keep it a little below an exact 4×). Structured pruning removes 54% of the parameters, and the two methods stack: pruned + INT8 is 0.331 MB.

3. **Latency was not the binding constraint.** Even the float32 baseline needs only 1.974 ms per image on one thread, below 50 ms, so the INT8 speed-up (1.78× on one thread) buys headroom for a sign detector, tracking or a slower dashcam CPU rather than being required here.

4. **Accuracy cost.** Static INT8 changed macro F1 by -0.02 points; the per-class table shows whether the loss is spread evenly or concentrated in a few classes, which the average alone would hide. Pruning costs accuracy at first (macro F1 0.0049 before fine-tuning) and fine-tuning recovers most of it.

5. **Dynamic INT8 is smaller but not faster.** It quantizes only the Linear layers (2.713 → 1.110 MB, because most weights are in fc1), but the convolutions, where almost all the computation happens, stay in float32, and every Linear call adds a quantize/dequantize step for the activations. Its latency is therefore slightly worse than float32 (1.281 vs 1.155 ms). Only static quantization, which keeps the whole network in INT8, gives the speed-up.

6. **Quantization beats pruning for this model.** Pruning half of the filters left 46% of the parameters and cut the single-thread latency to 1.142 ms, but even after fine-tuning it lost 2.2 macro-F1 points and is still larger (1.247 MB) than the static INT8 model (0.700 MB), which lost 0.02 points. Pruning + INT8 is the smallest model (0.331 MB) but carries the pruning accuracy loss. The planned optimisation from the proposal - post-training INT8 quantization - is therefore the right choice here.

7. **Why the pruned network collapses before fine-tuning.** Removing half of the filters in every layer at once changes the input of every following layer, so the BatchNorm statistics and the learned features no longer match: test accuracy falls to 0.72%, below the 2.3% of random guessing. The kept filters still carry what was learned: after one fine-tuning epoch the validation macro F1 is 0.9868, while training from scratch reached only 0.5773 after its first epoch. Gradual pruning (smaller steps with fine-tuning in between) would avoid the collapse.

8. **Limitations.** GTSRB contains pre-cropped signs from German roads only; a real dashcam also needs a detector to find the sign, and other countries, night scenes, rain and motion blur are under-represented. The latency was measured on a laptop CPU, not on dashcam hardware; the 1-thread number is the closer estimate.

## 7. Conclusions

1. The float32 baseline reaches 97.75% test accuracy and macro F1 0.9693 with 675,339 parameters (2.71 MB).
2. Post-training static INT8 quantization makes the model 3.9× smaller and 1.78× faster on one thread at a macro-F1 change of -0.02 points.
3. Recommended for the dashcam: **INT8 static (whole network)** - accuracy 97.78%, macro F1 0.9690, 0.700 MB, 1.108 ms per image on one thread.

## 8. Reproducibility

Hardware: Intel64 Family 6 Model 141 Stepping 1, GenuineIntel, 12 logical CPUs, Windows 10; Python 3.11.8, PyTorch 2.3.1+cpu. Package versions: `results/versions.txt` (it compares against the full course `requirements.txt`; only the packages the project imports were installed, so the others are listed as not installed).

```bash
python project/src/run_all.py     # data -> train -> evaluate -> optimise -> this report
```

| Step | Script | Main outputs |
|---|---|---|
| 1 Data download, cache, validation | `src/validate_data.py` | `data_validation.json`, `class_counts.csv` |
| 2 Baseline training | `src/train.py` | `models/baseline_fp32.pt`, `training_log.csv` |
| 3 Test evaluation | `src/evaluate.py` | `baseline_test_metrics.json`, `per_class_baseline.csv` |
| 4 INT8 quantization and pruning | `src/optimize.py` | `variants.csv`, `per_class_f1_variants.csv` |
| 5 Report | `src/make_report.py` | `README.md`, `model_card.md`, `data_card.md`, figures |
