"""Step 1: select the final model artifact and prepare everything the service and the tests need.

Final artifact: the distilled student from Lab 7 (99,550 parameters), exported to ONNX and validated in Lab 8
(max |diff| vs PyTorch < 1e-4). Chosen because it is ~10x smaller and several times faster than the baseline at a
small accuracy cost, and ONNX Runtime serves it without PyTorch (light service and CI image).

  * model/model.onnx + model/model_meta.json (name, version, sha256, input/output schema, Lab 8 accuracy,
    regression threshold = Lab 8 accuracy - 0.02, normalisation constants, class names)
  * tests/data/fixed_1000.npz - 1,000 fixed test images (seed 42) as uint8 + labels, for the regression test
  * model/reference_means.npy - mean pixel intensity of every training image: the drift-detection reference

Outputs: results/model_selection.json
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = LAB_DIR.parent
sys.path.insert(0, str(LAB_DIR))
from app.preprocess import CLASSES, MEAN, STD  # noqa: E402

LAB08 = REPO_DIR / "lab08"
Q = "_quick" if __import__("os").environ.get("LAB10_QUICK") == "1" else ""
SEED = 42


def main() -> None:
    import torch
    from torchvision import datasets

    onnx_src = LAB08 / f"models{Q}" / "student_kd.onnx"
    check = {}
    import csv

    with open(LAB08 / f"results{Q}" / "onnx_check.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            check[r["model"]] = r
    acc = float(check["student_kd"]["acc_onnxruntime"])
    threshold = round(acc - 0.02, 4)
    (LAB_DIR / "model").mkdir(exist_ok=True)
    dst = LAB_DIR / "model" / "model.onnx"
    shutil.copyfile(onnx_src, dst)
    sha = hashlib.sha256(dst.read_bytes()).hexdigest()
    meta = {"name": "fashion-mnist-student-kd", "version": f"1.0-{sha[:8]}", "file": "model.onnx", "sha256": sha,
            "source": "lab07 student_kd (distilled, 99,550 params) -> lab08 ONNX export (opset 17)",
            "input_schema": {"name": "image", "shape": [28, 28], "dtype": "float32", "range": [0.0, 1.0],
                             "meaning": "grayscale pixel / 255; the service normalises with mean/std below"},
            "output_schema": {"name": "probabilities", "shape": [10], "dtype": "float32", "sums_to": 1.0,
                              "classes": CLASSES},
            "normalisation": {"mean": MEAN, "std": STD},
            "lab08_test_accuracy": acc, "regression_threshold": threshold,
            "regression_rule": "accuracy on tests/data/fixed_1000.npz >= Lab 8 accuracy - 0.02",
            "baseline_onnx_ms_lab08": float(check["student_kd"]["ort_b1_ms"])}
    (LAB_DIR / "model" / "model_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    te = datasets.FashionMNIST(root=str(REPO_DIR / "data"), train=False, download=True)
    idx = torch.randperm(len(te.data), generator=torch.Generator().manual_seed(SEED))[:1000]
    (LAB_DIR / "tests" / "data").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(LAB_DIR / "tests" / "data" / "fixed_1000.npz", images=te.data[idx].numpy().astype(np.uint8),
                        labels=te.targets[idx].numpy().astype(np.int64), indices=idx.numpy())
    tr = datasets.FashionMNIST(root=str(REPO_DIR / "data"), train=True, download=True)
    perm = torch.randperm(len(tr.data), generator=torch.Generator().manual_seed(SEED))[:55_000]
    means = tr.data[perm].float().div(255.0).mean(dim=(1, 2)).numpy().astype(np.float32)
    np.save(LAB_DIR / "model" / "reference_means.npy", means)
    (LAB_DIR / "results").mkdir(exist_ok=True)
    sel = {"selected": "student_kd (ONNX)", "lab08_accuracy": acc, "regression_threshold": threshold,
           "alternatives": {k: {"acc": float(v["acc_onnxruntime"]), "ort_b1_ms": float(v["ort_b1_ms"]),
                                "onnx_kb": float(v["onnx_kb"])} for k, v in check.items()},
           "reference_means": {"n": int(len(means)), "mean": float(means.mean()), "std": float(means.std())}}
    (LAB_DIR / "results" / "model_selection.json").write_text(json.dumps(sel, indent=2), encoding="utf-8")
    print(f"model.onnx copied (sha256 {sha[:12]}), Lab 8 accuracy {acc:.4f}, regression threshold {threshold:.4f}")


if __name__ == "__main__":
    main()
