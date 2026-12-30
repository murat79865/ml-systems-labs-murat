# Model card - TrafficCNN for dashcam traffic-sign recognition

**Author:** Murat Açıkgöz (79865) · Machine Learning (CYI5SE039CY) individual project

## Model details
- Convolutional network, 3 conv blocks [32, 32, 64, 64, 128] + 256-unit head, 675,339 parameters, input 3 × 32 × 32 RGB, output 43 class scores.
- Released variant: **INT8 static (whole network)** (`results/models/int8_static.pt`, 0.700 MB). The float32 baseline is `results/models/fp32.pt`.
- Trained with PyTorch 2.3.1+cpu on CPU, seed 42; config `configs/base.yaml`.

## Intended use
- Classifying an already cropped image of a traffic sign into one of the 43 GTSRB classes, as one part of a driver-assistance prototype that warns the driver.
- **Not** intended for controlling a vehicle or as a safety-certified component: the driver stays responsible, and a wrong warning must never trigger an action by itself.

## Training and evaluation data
- GTSRB, 23,976 training / 2,664 validation images (stratified split of the official training set) and the official 12,630-image test set. See [`data_card.md`](data_card.md).

## Metrics (official test set)
| Variant | Accuracy | Macro F1 | Size (MB) | Latency p50, 1 thread (ms) |
|---|---:|---:|---:|---:|
| Baseline, float32 | 97.75% | 0.9693 | 2.713 | 1.974 |
| INT8 dynamic (Linear layers) | 97.73% | 0.9689 | 1.110 | 2.096 |
| INT8 static (whole network) | 97.78% | 0.9690 | 0.700 | 1.108 |
| Structured pruning, float32 | 96.36% | 0.9477 | 1.247 | 1.142 |
| Structured pruning + INT8 static | 96.27% | 0.9470 | 0.331 | 0.868 |

Latency measured on Intel64 Family 6 Model 141 Stepping 1, GenuineIntel (Windows 10).

## Limitations and risks
- Trained only on German signs, mostly in daylight; other countries' signs, night, rain, snow, heavy motion blur and partly covered signs are under-represented, so accuracy there is unknown and likely lower.
- Works on crops: it needs a separate sign detector in a real dashcam, and a crop that contains no sign is still forced into one of the 43 classes (there is no 'no sign' class).
- Weakest classes on the test set: Double curve, Roundabout mandatory, Pedestrians. Most frequent confusions: Priority road → Yield (20); General caution → Pedestrians (15); General caution → Road work (15). Confusing a priority or warning sign with another sign can give the driver a wrong warning, so these classes need more data.
- Quantization can hurt some classes more than the average shows; check `results/per_class_f1_variants.csv` before replacing the model.

## Recommendations
- Show a warning only when the prediction is stable over several consecutive frames, and evaluate on local road data before any real use.
