# Data card - GTSRB (German Traffic Sign Recognition Benchmark), as used in the project

## Source
- **Dataset:** German Traffic Sign Recognition Benchmark, created by the Institut für Neuroinformatik, Ruhr-Universität Bochum, for the IJCNN 2011 competition.
- **Accessed via:** `torchvision.datasets.GTSRB(split='train' | 'test', download=True)`.
- **Citation:** J. Stallkamp, M. Schlipsing, J. Salmen, C. Igel. *The German Traffic Sign Recognition Benchmark: A multi-class classification competition.* IJCNN 2011, pp. 1453-1460.
- **Website:** https://benchmark.ini.rub.de/gtsrb_dataset.html

## License and access
- Publicly available and free to download for research and teaching. The images are photos of public roads taken from a moving car.

## Size and splits
- Official training split (torchvision): **26,640** images; official test set: **12,630** images; 43 classes. (The full original benchmark lists about 39,000 training images; the torchvision training archive contains 26,640.)
- Project split: **23,976 train / 2,664 validation** (stratified, 10%, seed 42) and the untouched **12,630 test** images.
- Original image sizes vary from about 15 × 15 to 250 × 250 pixels; all are resized to 32 × 32 RGB (uint8) and cached in `data/` (git-ignored).
- SHA256 of the cached tensors: train `ba503d4450cca6fc…`, validation `ce123788ded1b47e…`, test `72a4fc040e71aa0a…` (full hashes in `results/data_validation.json`).

## Fields
| Field | Type | Description |
|---|---|---|
| image | uint8 tensor 3 × 32 × 32 | RGB crop of one traffic sign with a small border |
| label | int 0-42 | ClassId of the sign (names in `results/class_counts.csv`) |

## Quality checks (results/data_validation.json)
- Shapes and labels valid in every split, no missing class: **True**.
- Test images identical to a training image: 0.
- Class balance (train part): 135 to 1350 images per class, **10.0×** imbalance - handled with class-weighted loss and macro F1.

## Known biases and limitations
- **Geography:** German signs only; signs in other countries (e.g. Turkey, Poland) differ in shape, colour and fonts.
- **Conditions:** mostly daylight; night, rain, snow and glare are rare.
- **Tracks:** training images come in tracks of about 30 frames of the same physical sign, so a random validation split contains near-duplicates of training images and over-estimates accuracy; the official test set is independent and is the only source of reported results.
- **Imbalance:** frequent signs (speed limits, priority road, yield) have about 10× more images than rare ones (e.g. *Speed limit 20*, *Dangerous curve left*).

## Privacy
- Crops contain only traffic signs; no faces or licence plates are expected in the 32 × 32 crops. No personal data is used.

## Processing in this project
- Resize to 32 × 32, per-channel normalisation with statistics from the training part only, training-time augmentation (rotation ±10°, shift ±10%, scale 0.9-1.1, brightness/contrast ±30%), no flips.
