"""Monitoring: request logging, drift detection (KS test and PSI), alerting, retraining policy."""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
from scipy.stats import ks_2samp

KS_P_ALERT = 0.01      # alert if the KS test rejects "same distribution" at p < 0.01
PSI_ALERT = 0.2        # or if the population stability index exceeds 0.2
RETRAIN_DRIFT_DAYS = 3        # drift alert on 3 consecutive days ...
RETRAIN_ACC_DROP = 0.05       # ... or accuracy more than 5 percentage points below the deployed model's accuracy


class RequestLogger:
    """Appends one JSON line per request to <log_dir>/requests.jsonl (thread-safe)."""

    def __init__(self, log_dir: Path):
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.log_dir / "requests.jsonl"
        self._lock = threading.Lock()

    def log(self, record: dict) -> None:
        line = json.dumps(record, separators=(",", ":"))
        with self._lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(line + "\n")


def read_jsonl(path: Path) -> list[dict]:
    path = Path(path)
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10) -> float:
    """Population stability index with bins at the reference deciles: sum (c - r) * ln(c / r)."""
    edges = np.quantile(reference, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(reference, edges)[0] / len(reference)
    c = np.histogram(current, edges)[0] / max(len(current), 1)
    r = np.clip(r, 1e-6, None)
    c = np.clip(c, 1e-6, None)
    return float(np.sum((c - r) * np.log(c / r)))


def drift_check(reference: np.ndarray, current: np.ndarray) -> dict:
    """Compare a window of recent inputs with the training reference (feature: mean pixel intensity per image)."""
    ks = ks_2samp(reference, current)
    p = psi(reference, current)
    alert = bool(ks.pvalue < KS_P_ALERT or p > PSI_ALERT)
    return {"n_current": int(len(current)), "ks_statistic": float(ks.statistic), "ks_p_value": float(ks.pvalue),
            "psi": p, "alert": alert,
            "reason": ("KS p < 0.01" if ks.pvalue < KS_P_ALERT else "") + (" PSI > 0.2" if p > PSI_ALERT else "")}


def write_alert(log_dir: Path, record: dict) -> None:
    Path(log_dir).mkdir(parents=True, exist_ok=True)
    with open(Path(log_dir) / "alerts.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), **record}) + "\n")


def should_retrain(daily: list[dict], deployed_accuracy: float) -> dict:
    """Retraining trigger policy.
    daily: chronological list of {"day": ..., "drift_alert": bool, "accuracy": float | None} (accuracy only on days
    with labelled feedback). Retrain if the drift alert fired on RETRAIN_DRIFT_DAYS consecutive days, or if any labelled
    accuracy is more than RETRAIN_ACC_DROP below the accuracy of the deployed model."""
    streak = 0
    for d in daily:
        streak = streak + 1 if d.get("drift_alert") else 0
        if streak >= RETRAIN_DRIFT_DAYS:
            return {"retrain": True, "reason": f"drift alert on {RETRAIN_DRIFT_DAYS} consecutive days", "day": d["day"]}
        acc = d.get("accuracy")
        if acc is not None and acc < deployed_accuracy - RETRAIN_ACC_DROP:
            return {"retrain": True, "reason": f"accuracy {acc:.4f} more than {RETRAIN_ACC_DROP:.0%} below "
                                               f"{deployed_accuracy:.4f}", "day": d["day"]}
    return {"retrain": False, "reason": "no trigger", "day": None}
