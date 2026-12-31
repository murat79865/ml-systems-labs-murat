"""Drift detection and retraining policy."""

import numpy as np

from app.monitoring import drift_check, psi, should_retrain


def test_no_drift_on_same_distribution():
    rng = np.random.default_rng(0)
    ref = rng.normal(0.29, 0.1, 20000)
    cur = rng.normal(0.29, 0.1, 500)
    r = drift_check(ref, cur)
    assert r["alert"] is False and r["psi"] < 0.1


def test_drift_detected_on_shift():
    rng = np.random.default_rng(1)
    ref = rng.normal(0.29, 0.1, 20000)
    cur = rng.normal(0.45, 0.1, 500)
    r = drift_check(ref, cur)
    assert r["alert"] is True and r["ks_p_value"] < 0.01 and r["psi"] > 0.2


def test_psi_zero_for_identical():
    x = np.linspace(0, 1, 1000)
    assert psi(x, x) < 1e-9


def test_retrain_after_three_consecutive_drift_days():
    days = [{"day": i, "drift_alert": a, "accuracy": None} for i, a in enumerate([True, True, False, True, True, True])]
    r = should_retrain(days, 0.90)
    assert r["retrain"] and r["day"] == 5


def test_no_retrain_for_two_drift_days():
    days = [{"day": i, "drift_alert": a, "accuracy": None} for i, a in enumerate([True, True, False, True, True])]
    assert should_retrain(days, 0.90)["retrain"] is False


def test_retrain_on_accuracy_drop():
    days = [{"day": 0, "drift_alert": False, "accuracy": 0.89}, {"day": 1, "drift_alert": False, "accuracy": 0.84}]
    r = should_retrain(days, 0.90)
    assert r["retrain"] and r["day"] == 1 and "accuracy" in r["reason"]
