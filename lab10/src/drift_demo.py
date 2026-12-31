"""Step 6: monitoring demonstration - request logging, drift detection, alerting, retraining policy.

Five simulated days of traffic are sent through the real service (FastAPI TestClient, so every request goes through
validation, the model and the request logger -> logs/requests.jsonl):
  day 1-2: 200 normal test images per day
  day 3-5: 200 test images per day with a brightness shift (x -> min(1, 0.7 x + 0.25)) - e.g. a new camera
After each day the drift check compares that day's input distribution (mean pixel intensity of every logged request)
with the training reference (55,000 training images) using the KS test (scipy.stats.ks_2samp) and PSI.
Alert if p < 0.01 or PSI > 0.2 -> appended to logs/alerts.jsonl. Daily accuracy is computed from the known labels
(standing in for delayed ground-truth feedback). The retraining policy is then applied to the daily history.

Outputs: logs/requests.jsonl, logs/alerts.jsonl, results/drift_days.csv, results/drift_report.json, results/drift.png
"""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path

import numpy as np

LAB_DIR = Path(__file__).resolve().parents[1]
LOG_DIR = LAB_DIR / "logs"
RESULTS = LAB_DIR / "results"
os.environ["LAB10_LOG_DIR"] = str(LOG_DIR)
sys.path.insert(0, str(LAB_DIR))

PER_DAY = 200
DAYS = [("day 1", False), ("day 2", False), ("day 3", True), ("day 4", True), ("day 5", True)]


def shift(img: np.ndarray) -> np.ndarray:
    return np.minimum(1.0, 0.7 * img + 0.25).astype(np.float32)


def main() -> None:
    from fastapi.testclient import TestClient

    from app.main import app
    from app.monitoring import drift_check, read_jsonl, should_retrain, write_alert

    RESULTS.mkdir(exist_ok=True)
    for name in ("requests.jsonl", "alerts.jsonl"):
        (LOG_DIR / name).unlink(missing_ok=True)
    meta = json.loads((LAB_DIR / "model" / "model_meta.json").read_text(encoding="utf-8"))
    ref = np.load(LAB_DIR / "model" / "reference_means.npy")
    d = np.load(LAB_DIR / "tests" / "data" / "fixed_1000.npz")
    images = d["images"].astype(np.float32) / 255.0
    labels = d["labels"]
    rng = np.random.default_rng(42)
    daily, rows = [], []
    with TestClient(app) as client:
        for day, drifted in DAYS:
            idx = rng.choice(len(images), PER_DAY, replace=False)
            n_before = len(read_jsonl(LOG_DIR / "requests.jsonl"))
            correct = 0
            for i in idx:
                img = shift(images[i]) if drifted else images[i]
                r = client.post("/predict", json={"image": img.tolist()})
                correct += int(r.json()["predicted_class"] == int(labels[i]))
            recs = read_jsonl(LOG_DIR / "requests.jsonl")[n_before:]
            cur = np.array([x["input_mean"] for x in recs])
            res = drift_check(ref, cur)
            acc = correct / PER_DAY
            conf = float(np.mean([x["confidence"] for x in recs]))
            if res["alert"]:
                write_alert(LOG_DIR, {"type": "drift", "day": day, "feature": "mean pixel intensity",
                                      "ks_statistic": round(res["ks_statistic"], 4), "ks_p_value": res["ks_p_value"],
                                      "psi": round(res["psi"], 4), "reason": res["reason"].strip(),
                                      "window_requests": len(recs)})
            daily.append({"day": day, "drift_alert": res["alert"], "accuracy": acc})
            rows.append({"day": day, "simulated_shift": drifted, "requests": len(recs),
                         "mean_input_intensity": round(float(cur.mean()), 4),
                         "ks_statistic": round(res["ks_statistic"], 4), "ks_p_value": f"{res['ks_p_value']:.3e}",
                         "psi": round(res["psi"], 4), "alert": res["alert"], "accuracy": round(acc, 4),
                         "mean_confidence": round(conf, 4)})
            print(f"{day}: shift={drifted!s:<5} KS p={res['ks_p_value']:.2e} PSI={res['psi']:.3f} "
                  f"ALERT={res['alert']}  accuracy {acc:.3f}  confidence {conf:.3f}")
    policy = should_retrain(daily, meta["lab08_test_accuracy"])
    policy_drift_only = should_retrain([{**x, "accuracy": None} for x in daily], meta["lab08_test_accuracy"])
    if policy["retrain"]:
        write_alert(LOG_DIR, {"type": "retrain", "day": policy["day"], "reason": policy["reason"]})
    print(f"retraining policy: {policy}; without labels (drift only): {policy_drift_only}")
    with open(RESULTS / "drift_days.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)
    (RESULTS / "drift_report.json").write_text(json.dumps(
        {"reference": {"n": int(len(ref)), "mean": float(ref.mean()), "std": float(ref.std())},
         "rules": {"ks_p_alert": 0.01, "psi_alert": 0.2, "retrain_drift_days": 3, "retrain_accuracy_drop": 0.05},
         "days": rows, "policy": policy, "policy_without_labels": policy_drift_only, "deployed_accuracy": meta["lab08_test_accuracy"],
         "logged_requests": len(read_jsonl(LOG_DIR / "requests.jsonl")),
         "alerts": read_jsonl(LOG_DIR / "alerts.jsonl")}, indent=2), encoding="utf-8")
    plot(ref, rows)


def plot(ref, rows) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from app.monitoring import read_jsonl

    BLUE, ORANGE, INK, MUTED, GRID, SURFACE = "#2a78d6", "#eb6834", "#1f1f1d", "#6b6b66", "#e1e0d9", "#fcfcfb"
    recs = read_jsonl(LOG_DIR / "requests.jsonl")
    m = np.array([r["input_mean"] for r in recs])
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), facecolor=SURFACE)
    ax = axes[0]
    ax.hist(ref, bins=60, density=True, color=MUTED, alpha=0.5, label="training reference")
    ax.hist(m[: 2 * PER_DAY], bins=40, density=True, histtype="step", lw=2, color=BLUE, label="days 1-2 (normal)")
    ax.hist(m[2 * PER_DAY:], bins=40, density=True, histtype="step", lw=2, color=ORANGE, label="days 3-5 (shifted)")
    ax.set_title("Mean pixel intensity of logged requests", fontsize=10, color=INK, loc="left")
    ax.set_xlabel("mean intensity per image", fontsize=9, color=MUTED)
    ax.legend(fontsize=8, frameon=False)
    ax = axes[1]
    x = range(len(rows))
    ax.bar(x, [r["psi"] for r in rows], color=[ORANGE if r["alert"] else BLUE for r in rows])
    ax.axhline(0.2, color=INK, ls="--", lw=1.2, label="PSI alert threshold 0.2")
    ax.set_xticks(list(x), [r["day"] for r in rows])
    ax.set_title("Daily drift check (orange = alert)", fontsize=10, color=INK, loc="left")
    ax.set_ylabel("PSI", fontsize=9, color=MUTED)
    ax.legend(fontsize=8, frameon=False)
    for a in axes:
        a.set_facecolor(SURFACE)
        a.grid(True, color=GRID, lw=0.6)
        a.tick_params(colors=MUTED, labelsize=8)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(RESULTS / "drift.png", dpi=150, facecolor=SURFACE)
    plt.close(fig)


if __name__ == "__main__":
    main()
