"""Step 3 - evaluate the float32 baseline on the official GTSRB test set (12,630 images).

Reports accuracy and macro F1 (the main metric, because rare signs count as much as frequent ones), the
precision / recall / F1 of every class, the confusion matrix and the class pairs that are confused most.

Outputs: results/baseline_test_metrics.json, results/per_class_baseline.csv, results/confusion_matrix.png
"""

from __future__ import annotations

import numpy as np
import torch

from common import (CLASS_NAMES, MODELS_DIR, NUM_CLASSES, RESULTS_DIR, build_model, get_data, load_config,
                    predict, scores, set_seeds, write_csv, write_json)


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix, precision_recall_fscore_support

    cfg = load_config()
    set_seeds(cfg["seed"])
    data = get_data(cfg)
    model = build_model(cfg)
    model.load_state_dict(torch.load(MODELS_DIR / "baseline_fp32.pt", map_location="cpu"))
    y, p = predict(model, data["test"])
    s = scores(y, p)

    labels = list(range(NUM_CLASSES))
    prec, rec, f1, sup = precision_recall_fscore_support(y, p, labels=labels, zero_division=0)
    rows = [{"class_id": k, "name": CLASS_NAMES[k], "support": int(sup[k]), "precision": round(float(prec[k]), 4),
             "recall": round(float(rec[k]), 4), "f1": round(float(f1[k]), 4)} for k in labels]
    write_csv(RESULTS_DIR / "per_class_baseline.csv", rows)

    cm = confusion_matrix(y, p, labels=labels)
    off = cm.copy()
    np.fill_diagonal(off, 0)
    pairs = []
    for flat in np.argsort(off, axis=None)[::-1][:8]:
        i, j = divmod(int(flat), NUM_CLASSES)
        if off[i, j] == 0:
            break
        pairs.append({"true": CLASS_NAMES[i], "predicted": CLASS_NAMES[j], "count": int(off[i, j])})

    worst = sorted(rows, key=lambda r: r["f1"])[:5]
    write_json(RESULTS_DIR / "baseline_test_metrics.json", {
        "test_images": int(len(y)), "accuracy": s["accuracy"], "macro_f1": s["macro_f1"],
        "errors": int((y != p).sum()), "worst_classes": worst, "most_confused_pairs": pairs})

    fig, ax = plt.subplots(figsize=(8.5, 7.5))
    norm = cm / cm.sum(axis=1, keepdims=True).clip(min=1)
    im = ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
    ax.set_xlabel("predicted class id")
    ax.set_ylabel("true class id")
    ax.set_title(f"Baseline confusion matrix (row-normalised), test accuracy {s['accuracy']:.4f}")
    ax.set_xticks(range(0, NUM_CLASSES, 3))
    ax.set_yticks(range(0, NUM_CLASSES, 3))
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(RESULTS_DIR / "confusion_matrix.png", dpi=130)
    plt.close(fig)
    print(f"baseline test: accuracy {s['accuracy']:.4f}, macro F1 {s['macro_f1']:.4f}, "
          f"{int((y != p).sum())} errors out of {len(y)}")


if __name__ == "__main__":
    main()
