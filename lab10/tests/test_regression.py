"""Regression test: accuracy of the served model on 1,000 fixed test images must stay >= threshold
(threshold = Lab 8 accuracy of this model - 0.02, stored in model/model_meta.json)."""

import json
from pathlib import Path

import numpy as np

META = json.loads((Path(__file__).resolve().parents[1] / "model" / "model_meta.json").read_text(encoding="utf-8"))


def test_accuracy_on_fixed_1000_images(client, fixed):
    images, labels = fixed
    correct = 0
    for img, y in zip(images, labels):
        r = client.post("/predict", json={"image": img.tolist()})
        assert r.status_code == 200
        correct += int(r.json()["predicted_class"] == int(y))
    acc = correct / len(labels)
    print(f"accuracy on fixed 1000 = {acc:.4f}, threshold = {META['regression_threshold']:.4f}")
    assert acc >= META["regression_threshold"], (
        f"accuracy {acc:.4f} fell below the regression threshold {META['regression_threshold']:.4f}")


def test_model_file_matches_recorded_hash():
    import hashlib

    model = Path(__file__).resolve().parents[1] / "model" / META["file"]
    assert hashlib.sha256(model.read_bytes()).hexdigest() == META["sha256"]
