"""Locust user for the load test: every simulated user repeatedly POSTs a real test image to /predict
(no think time, so concurrency = number of users with an outstanding request)."""

from pathlib import Path

import numpy as np
from locust import HttpUser, constant, task

_D = np.load(Path(__file__).resolve().parents[1] / "tests" / "data" / "fixed_1000.npz")
_PAYLOADS = [{"image": (img.astype("float32") / 255.0).tolist()} for img in _D["images"][:200]]


class PredictUser(HttpUser):
    wait_time = constant(0)

    def on_start(self):
        self.i = 0

    @task
    def predict(self):
        self.client.post("/predict", json=_PAYLOADS[self.i % len(_PAYLOADS)], name="/predict")
        self.i += 1
