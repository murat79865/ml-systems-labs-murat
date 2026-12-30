"""Step 1 - download, cache and validate GTSRB before any training.

Checks: image shape and dtype, label range, missing classes, class counts per split, imbalance ratio,
exact-duplicate images between the test set and the training split (after resizing), and SHA256 hashes
of the cached tensors so a later run can prove it used the same data. Also stores the normalisation
statistics computed on the training part only (no information from validation or test).

Outputs: results/data_validation.json, results/class_counts.csv, results/class_distribution.png
"""

from __future__ import annotations

import hashlib

import numpy as np

from common import (CLASS_NAMES, NUM_CLASSES, RESULTS_DIR, load_cache, load_config, channel_stats,
                    split_indices, write_csv, write_json)


def sha256_tensor(t) -> str:
    return hashlib.sha256(t.contiguous().numpy().tobytes()).hexdigest()


def image_hashes(x) -> list[str]:
    arr = x.numpy()
    return [hashlib.sha1(arr[i].tobytes()).hexdigest() for i in range(arr.shape[0])]


def check_split(name: str, x, y, size: int) -> dict:
    counts = np.bincount(y.numpy(), minlength=NUM_CLASSES)
    return {
        "rows": int(len(y)),
        "shape_ok": bool(tuple(x.shape[1:]) == (3, size, size)),
        "dtype": str(x.dtype),
        "labels_ok": bool(int(y.min()) >= 0 and int(y.max()) < NUM_CLASSES),
        "missing_classes": [int(c) for c in np.where(counts == 0)[0]],
        "min_class_count": int(counts.min()),
        "max_class_count": int(counts.max()),
        "imbalance_ratio": round(float(counts.max() / max(counts.min(), 1)), 2),
        "class_counts": counts.tolist(),
        "sha256": sha256_tensor(x),
    }


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cfg = load_config()
    size = cfg["data"]["image_size"]
    c = load_cache(cfg)
    tr, va = split_indices(c["y_train"], cfg)

    report = {
        "source": "torchvision.datasets.GTSRB (German Traffic Sign Recognition Benchmark)",
        "image_size": f"{size}x{size} RGB, uint8",
        "official_train_rows": int(len(c["y_train"])),
        "official_test_rows": int(len(c["y_test"])),
        "train": check_split("train", c["x_train"][tr], c["y_train"][tr], size),
        "val": check_split("val", c["x_train"][va], c["y_train"][va], size),
        "test": check_split("test", c["x_test"], c["y_test"], size),
    }

    train_hashes = set(image_hashes(c["x_train"]))
    test_h = image_hashes(c["x_test"])
    report["test_images_identical_to_a_training_image"] = int(sum(h in train_hashes for h in test_h))
    tr_h = image_hashes(c["x_train"][tr])
    va_h = image_hashes(c["x_train"][va])
    report["val_images_identical_to_a_train_image"] = int(len(set(va_h) & set(tr_h)))

    mean, std = channel_stats(c["x_train"][tr])
    report["normalisation"] = {"mean_rgb": mean, "std_rgb": std, "computed_on": "train part only"}
    report["all_checks_passed"] = bool(all(report[s]["shape_ok"] and report[s]["labels_ok"]
                                           and not report[s]["missing_classes"] for s in ("train", "val", "test")))
    write_json(RESULTS_DIR / "data_validation.json", report)

    rows = [{"class_id": k, "name": CLASS_NAMES[k], "train": report["train"]["class_counts"][k],
             "val": report["val"]["class_counts"][k], "test": report["test"]["class_counts"][k]}
            for k in range(NUM_CLASSES)]
    write_csv(RESULTS_DIR / "class_counts.csv", rows)

    fig, ax = plt.subplots(figsize=(11, 3.6))
    ax.bar(range(NUM_CLASSES), report["train"]["class_counts"], color="#2f6db5")
    ax.set_xlabel("class id")
    ax.set_ylabel("training images")
    ax.set_title(f"GTSRB training split: class counts (max/min = {report['train']['imbalance_ratio']}x)")
    ax.set_xticks(range(0, NUM_CLASSES, 2))
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "class_distribution.png", dpi=130)
    plt.close(fig)

    print(f"train {report['train']['rows']} / val {report['val']['rows']} / test {report['test']['rows']}; "
          f"imbalance {report['train']['imbalance_ratio']}x; checks passed: {report['all_checks_passed']}")


if __name__ == "__main__":
    main()
