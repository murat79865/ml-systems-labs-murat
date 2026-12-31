"""Build lab10/report.md from results/, logs/ and the model metadata. The handwritten page is embedded if
results/service_design_paper.(jpg|jpeg|png) exists."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path

LAB_DIR = Path(__file__).resolve().parents[1]
REPO = LAB_DIR.parent
RES = LAB_DIR / "results"


def rj(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def rc(p: Path):
    with open(p, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main() -> None:
    meta = rj(LAB_DIR / "model" / "model_meta.json")
    sel = rj(RES / "model_selection.json")
    lt = rj(RES / "loadtest.json")
    dr = rj(RES / "drift_report.json")
    ci = rj(RES / "ci_runs.json")
    proto = rj(REPO / "project" / "results" / "prototype_check.json")
    pyt = (RES / "pytest_output.txt").read_text(encoding="utf-8") if (RES / "pytest_output.txt").exists() else ""
    versions = (RES / "versions.txt").read_text(encoding="utf-8") if (RES / "versions.txt").exists() else ""
    photo = next((p for p in (RES / f"service_design_paper.{e}" for e in ("jpg", "jpeg", "png")) if p.exists()), None)
    m = re.search(r"=+ (\d+) passed(?:, (\d+) failed)?.* in ([\d.]+)s", pyt)
    passed, failed, secs = (int(m.group(1)), int(m.group(2) or 0), float(m.group(3))) if m else (None, None, None)
    tests = re.findall(r"(tests/\S+::\S+) (PASSED|FAILED)", pyt)
    reg = re.search(r"accuracy on fixed 1000 = ([\d.]+), threshold = ([\d.]+)", pyt)

    L: list[str] = []
    add = L.append
    add("# Lab 10 - Deployment and MLOps\n")
    add("**Course:** Machine Learning (CYI5SE039CY), Group 11  ")
    add("**Reading:** Reddi, Ch. 13 ML Operations - the MLOps lifecycle and §13.3 MLOps Key Components (CI/CD pipelines, "
        "monitoring systems), serving, testing, observability, drift detection, retraining policy, technical debt\n")
    add("## 1. Goal\n")
    add("Turn a trained model into a validated web service, test it automatically in continuous integration, measure it "
        "under load and monitor it in production (logging, drift detection, alerting, a retraining policy).\n")
    add(f"**Environment.** Python 3.11.8 virtual environment (`results/versions.txt`: "
        f"{'all pins OK' if 'problems: 0' in versions else 'see file'}); service: FastAPI 0.111.0 + uvicorn 0.30.1 + ONNX "
        "Runtime 1.18.0; tests: pytest 8.2.2 + httpx (TestClient); load test: Locust 2.28.0; drift: SciPy 1.13.1.\n")
    add("```text\nlab10/\n  app/        main.py (FastAPI), preprocess.py (schema, validation, normalisation), monitoring.py (logging, drift, policy)\n"
        "  model/      model.onnx, model_meta.json (schemas, version, sha256, threshold), reference_means.npy (drift reference)\n"
        "  tests/      test_preprocess.py, test_api.py, test_regression.py, test_monitoring.py, data/fixed_1000.npz\n"
        "  src/        prepare.py, loadtest.py + locustfile.py, drift_demo.py, ci_evidence.py, make_report.py, run_all.py\n"
        "  logs/       requests.jsonl, alerts.jsonl (monitoring demonstration)\n"
        "  Dockerfile, requirements-ci.txt          ../.github/workflows/lab10-ci.yml\n```\n")

    # ------------------------------------------------------------------ step 1
    add("## 2. Step 1 - final model artifact and schemas\n")
    alts = sel["alternatives"]
    add("| Candidate (Lab 8 ONNX export) | Test accuracy | ONNX Runtime batch-1 latency | ONNX file |")
    add("|---|---:|---:|---:|")
    for k, v in alts.items():
        add(f"| {k}{' **(selected)**' if k == 'student_kd' else ''} | {v['acc']:.4f} | {v['ort_b1_ms']:.3f} ms | {v['onnx_kb']:,.0f} KB |")
    add("")
    add(f"**Selected: the distilled student** (Lab 7, 99,550 parameters) as ONNX, version `{meta['version']}`, sha256 "
        f"`{meta['sha256'][:16]}...` recorded in `model/model_meta.json` and checked by a test. It is the smallest and "
        "fastest candidate with an accuracy close to the large models, and ONNX Runtime serves it without PyTorch, so "
        "the service and its CI environment stay light.\n")
    add("| Schema | Definition |")
    add("|---|---|")
    add("| Input | JSON `{\"image\": [[...28 floats...], ... 28 rows]}` - one 28x28 grayscale image, float32, values in "
        "[0, 1] (raw pixel / 255); the service normalises it with the training mean 0.2860 and std 0.3530 |")
    add("| Output | `probabilities`: 10 floats (softmax), sum = 1, order = Fashion-MNIST classes; plus `predicted_class`, "
        "`label`, `confidence`, `model_version`, `latency_ms` |")
    add("| Errors | HTTP 400 with a message for: wrong shape, values outside [0, 1], NaN/inf, non-numeric or ragged arrays, "
        "missing field, body that is not JSON |\n")

    # ------------------------------------------------------------------ step 2
    add("## 3. Step 2 - REST service (FastAPI)\n")
    add("- **Model loaded once at start-up** in FastAPI's lifespan handler (ONNX Runtime session with full graph "
        "optimisation) and warmed up with 10 dummy calls, so the cold start measured in Lab 9 is paid before the first "
        "request, never by a user.")
    add("- `GET /health` -> `{status, model_loaded, model, model_version, uptime_s}`.")
    add("- `POST /predict` -> validation (`app/preprocess.py`), normalisation, inference, softmax, response, and one log "
        "line per request.")
    add("- Validation errors (Pydantic and our own checks) are converted to **HTTP 400** with a clear `detail` message "
        "(FastAPI's default would be 422).")
    add("- `/predict` is a plain (synchronous) function, so FastAPI runs it in its thread pool and concurrent requests do "
        "not block the event loop.\n")

    # ------------------------------------------------------------------ step 3
    add("## 4. Step 3 - tests (pytest)\n")
    if passed is not None:
        add(f"Local run: **{passed} passed, {failed} failed** in {secs:.1f} s (`results/pytest_output.txt`, "
            "`results/pytest_junit.xml`).\n")
    groups = {"test_preprocess.py": "Unit tests - preprocessing and validation",
              "test_api.py": "API tests - FastAPI TestClient",
              "test_regression.py": "Regression test",
              "test_monitoring.py": "Monitoring - drift detection and retraining policy"}
    add("| File | Kind | Tests | What is checked |")
    add("|---|---|---:|---|")
    what = {"test_preprocess.py": "valid image accepted; wrong shapes, out-of-range, NaN, non-numeric, ragged rejected; "
                                  "normalisation identical to training; softmax; input hash",
            "test_api.py": "/health; valid prediction (10 probabilities summing to 1); 400 for wrong shape, range, missing "
                           "field, non-JSON; every prediction logged with time, hash, prediction, confidence, latency",
            "test_regression.py": "accuracy on 1,000 fixed test images >= threshold; model file matches its recorded hash",
            "test_monitoring.py": "no alert on same distribution, alert on a shift (KS and PSI), PSI = 0 for identical "
                                  "data, policy: 3 consecutive drift days, not 2; accuracy drop > 5 points"}
    for fname, kind in groups.items():
        n = sum(1 for t, _ in tests if fname in t)
        add(f"| `tests/{fname}` | {kind} | {n} | {what[fname]} |")
    add("")
    acc_txt = f"{float(reg.group(1)):.4f}" if reg else "see pytest output"
    add(f"**Regression threshold** = Lab 8 accuracy of this model ({meta['lab08_test_accuracy']:.4f}) - 0.02 = "
        f"**{meta['regression_threshold']:.4f}**; accuracy of the served model on the 1,000 fixed images: **{acc_txt}**. "
        "The test sends every image through the real HTTP endpoint, so it also catches preprocessing changes (training/"
        "serving skew), not just a changed model file.\n")

    # ------------------------------------------------------------------ step 4
    add("## 5. Step 4 - load test (Locust)\n")
    add(f"uvicorn with 1 worker on localhost; Locust headless, users spawned at once, no think time, "
        f"{lt['duration']} per level; every user posts real test images.\n")
    add("| Concurrent users | Requests | Failures | Requests/s | p50 | p95 | p99 |")
    add("|---:|---:|---:|---:|---:|---:|---:|")
    for r in lt["rows"]:
        add(f"| {r['users']} | {r['requests']:,} | {r['failures']} | {r['requests_per_s']:.1f} | {r['p50_ms']:.0f} ms | "
            f"{r['p95_ms']:.0f} ms | {r['p99_ms']:.0f} ms |")
    add("")
    add("![Load test](results/loadtest.png)\n")
    off = lt["offline_same_model"]
    l9 = lt.get("lab09") or {}
    add("| Offline reference (no HTTP, batch 1) | p50 | p95 | p99 |")
    add("|---|---:|---:|---:|")
    add(f"| Served model (student, ONNX Runtime), in-process, Lab 9 protocol | {off['p50_ms']:.3f} ms | {off['p95_ms']:.3f} ms | {off['p99_ms']:.3f} ms |")
    if l9:
        add(f"| Lab 9: baseline, ONNX Runtime | {l9['baseline_ort_p50_ms']:.3f} ms | - | - |")
        add(f"| Lab 9: baseline, PyTorch | {l9['baseline_pytorch_p50_ms']:.3f} ms | "
            f"{l9.get('baseline_pytorch_p95_ms', float('nan')):.3f} ms | {l9.get('baseline_pytorch_p99_ms', float('nan')):.3f} ms |")
    add("")
    r1, rN = lt["rows"][0], lt["rows"][-1]
    sat = max(lt["rows"], key=lambda r: r["requests_per_s"])
    add(f"**Online vs offline.** With one user a request takes {r1['p50_ms']:.0f} ms at the median, while the model itself "
        f"needs {off['p50_ms']:.3f} ms offline: nearly all of the online time is HTTP, JSON parsing of 784 numbers, "
        "validation, logging and the Python web stack - the model is a small part of the request. Throughput rises to "
        f"{sat['requests_per_s']:.0f} requests/s at {sat['users']} users and then stops growing: a single uvicorn worker "
        "process is saturated (Python's GIL serialises the request handling). Beyond that point extra users only wait in "
        f"the queue, so latency grows with concurrency (p50 {rN['p50_ms']:.0f} ms, p99 {rN['p99_ms']:.0f} ms at "
        f"{rN['users']} users) - Little's law: latency ~ concurrency / throughput. Offline benchmarks (Lab 9) measure the "
        "model; online latency is dominated by serving overhead and queueing. Remedies: more uvicorn workers (one per "
        "core), binary inputs instead of JSON lists, server-side micro-batching.\n")

    # ------------------------------------------------------------------ step 5
    add("## 6. Step 5 - continuous integration (GitHub Actions)\n")
    if not (REPO / ".github" / "workflows" / "lab10-ci.yml").exists():
        add("*The workflow file is added in a separate commit together with the CI demonstration.*\n")
    add("Workflow [`.github/workflows/lab10-ci.yml`](../.github/workflows/lab10-ci.yml), triggered on **every push** (and "
        "manually): check out -> Python from `.python-version` (3.11.8) with pip cache -> `pip install -r "
        "lab10/requirements-ci.txt` (no PyTorch needed) -> `pytest lab10/tests -v` -> upload the JUnit report.\n")
    if ci and (ci.get("latest_passing") or ci.get("latest_failing")):
        add("| Run | Commit | Conclusion | Purpose | Link |")
        add("|---:|---|---|---|---|")
        for r in ci["runs"]:
            purpose = ("deliberately failing: regression threshold raised above the model's accuracy"
                       if "deliberately failing" in r["title"].lower() else r["title"])
            icon = "passed" if r["conclusion"] == "success" else ("**failed**" if r["conclusion"] == "failure" else r["conclusion"])
            add(f"| #{r['run_number']} | `{r['commit']}` | {icon} | {purpose} | [run]({r['url']}) |")
        add("")
        f_ = ci.get("latest_failing")
        if f_:
            bad = [s["name"] for s in f_["steps"] if s["conclusion"] == "failure"]
            add(f"The failing run (#{f_['run_number']}) was produced on purpose: the regression threshold in "
                "`model/model_meta.json` was raised to 0.99, above the model's real accuracy, so `test_regression.py` fails "
                f"and the pipeline stops at the step {', '.join(f'`{b}`' for b in bad) or 'Run tests'} - exactly what CI must do "
                "when a change makes the model worse. The next commit restored the threshold and CI passed again.\n")
    else:
        add("*The CI runs are recorded in `results/ci_runs.json` after the push (`python lab10/src/ci_evidence.py`).*\n")

    # ------------------------------------------------------------------ step 6
    add("## 7. Step 6 - monitoring\n")
    add("**Request log.** Every prediction appends one JSON line to `logs/requests.jsonl`: time (UTC), input hash "
        "(sha256 of the float32 pixels, first 16 hex digits - identifies repeated inputs without storing images), "
        "prediction, label, confidence, latency, and the image's mean/std intensity (the drift feature) and model "
        f"version. The demonstration below wrote {dr['logged_requests']:,} lines. Example:\n")
    first = (LAB_DIR / "logs" / "requests.jsonl").read_text(encoding="utf-8").splitlines()[0]
    add(f"```json\n{first}\n```\n")
    ref = dr["reference"]
    add(f"**Drift detection.** Reference = mean pixel intensity of the 55,000 training images (mean {ref['mean']:.4f}, "
        f"std {ref['std']:.4f}). Each day's logged requests are compared with it by the two-sample Kolmogorov-Smirnov test "
        "(`scipy.stats.ks_2samp`) and the population stability index (10 bins at the reference deciles). **Alert if "
        "p < 0.01 or PSI > 0.2** -> a line in `logs/alerts.jsonl`. Simulation: days 1-2 normal test images, days 3-5 the "
        "same kind of images with a brightness shift (x -> min(1, 0.7x + 0.25), e.g. a new camera or lighting).\n")
    add("| Day | Shift | Requests | Mean intensity | KS statistic | KS p-value | PSI | **Alert** | Accuracy | Mean confidence |")
    add("|---|:--:|---:|---:|---:|---:|---:|:--:|---:|---:|")
    for r in dr["days"]:
        add(f"| {r['day']} | {'yes' if r['simulated_shift'] else 'no'} | {r['requests']} | {r['mean_input_intensity']:.4f} | "
            f"{r['ks_statistic']:.4f} | {float(r['ks_p_value']):.2e} | {r['psi']:.3f} | **{'ALERT' if r['alert'] else 'ok'}** | "
            f"{r['accuracy']:.3f} | {r['mean_confidence']:.3f} |")
    add("")
    add("![Drift](results/drift.png)\n")
    add("Alerts written by the service's monitoring (`logs/alerts.jsonl`):\n")
    add("```json\n" + "\n".join(json.dumps(a) for a in dr["alerts"]) + "\n```\n")
    pol, pol2 = dr["policy"], dr.get("policy_without_labels", {})
    add("**Retraining trigger policy** (`app/monitoring.py::should_retrain`, unit-tested):\n")
    add(f"1. Retrain when the drift alert fires on **3 consecutive days** (one noisy day is not enough; a persistent "
        "change in the inputs is), or")
    add(f"2. when the accuracy measured on labelled feedback drops **more than 5 percentage points** below the deployed "
        f"model's accuracy ({dr['deployed_accuracy']:.4f}).")
    add("3. Retraining uses the new data (relabelled), must pass the same CI tests and regression threshold, and the "
        "drift reference is recomputed from the new training set.\n")
    add(f"In the simulation the policy fires on **{pol['day']}** ({pol['reason']})"
        + (f"; without labelled feedback the drift rule alone would fire on **{pol2['day']}** ({pol2['reason']})." if pol2.get("retrain") else ".")
        + " The drift alert itself appears on the first shifted day, before any label is available - which is the point "
        "of monitoring the inputs.\n")
    add("**Two sources of hidden technical debt in this system** (Sculley et al., Ch. 13):\n")
    add("1. **Training/serving skew through duplicated preprocessing (glue code).** Training normalised images with "
        "torchvision transforms, the service re-implements the same normalisation in NumPy (`app/preprocess.py`) with "
        "the constants 0.2860/0.3530 copied by hand. If one side changes (a new mean, a resize, a different input scale) "
        "the other silently disagrees and accuracy drops without any error. Mitigations here: the constants are stored "
        "in `model_meta.json`, a unit test checks the transform, and the regression test pushes real images through the "
        "HTTP path. A cleaner design exports the preprocessing inside the ONNX graph.")
    add("2. **Unstable data dependencies and configuration debt.** The service depends on artefacts produced by earlier "
        "pipelines - the ONNX file from Lab 8, the reference distribution from the training split, thresholds (0.01, "
        "0.2, 3 days, 5 points) and the regression threshold - that are copied rather than versioned together. Retraining "
        "the model without regenerating `reference_means.npy` and the threshold would make the monitor compare against "
        "the wrong baseline. The single drift feature (mean intensity) also cannot see every change (e.g. rotated or "
        "mirrored inputs keep the same mean). Mitigations: hash and version in `model_meta.json`, one `prepare.py` that "
        "regenerates all artefacts together, and monitoring of prediction confidence as a second signal.\n")

    # ------------------------------------------------------------------ step 7
    add("## 8. Step 7 - commit, Docker, project milestone\n")
    add("Everything above is committed; `lab10/Dockerfile` (optional) packages the service with only the CI "
        "dependencies (`docker build -t fashion-mnist-api lab10 && docker run -p 8000:8000 fashion-mnist-api`).\n")
    if proto:
        add(f"**Project milestone - deployed prototype:** the GTSRB traffic-sign model is exported to ONNX "
            f"(`project/models/baseline.onnx`) and served by `project/src/serve.py` (FastAPI, model loaded once, "
            f"`/health`, `/predict` with a 32x32x3 image, HTTP 400 on bad input). End-to-end check with TestClient on "
            f"{proto['requests']} real test images: accuracy {proto['accuracy']:.4f}, median request "
            f"{proto['median_request_ms']:.2f} ms, {proto['bad_requests_rejected']}/{proto['bad_requests_sent']} invalid "
            "requests rejected (`project/results/prototype_check.json`, [`project/README.md`](../project/README.md)).\n")
    if photo is not None:
        add("## 9. Handwritten page\n")
        add(f"![Handwritten page](results/{photo.name})\n")
    add(f"## {10 if photo is not None else 9}. Reproducibility\n")
    add("From the repository root with the virtual environment active: `python lab10/src/run_all.py` (needs "
        "`lab08/models/student_kd.onnx`). Start the service yourself with `cd lab10 && uvicorn app.main:app --port 8000`; "
        "tests: `pytest lab10/tests -v`.\n")
    (LAB_DIR / "report.md").write_text("\n".join(L), encoding="utf-8")
    print(f"Wrote {LAB_DIR / 'report.md'}")


if __name__ == "__main__":
    main()
