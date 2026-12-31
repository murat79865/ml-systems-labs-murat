# Lab 10 - Deployment and MLOps

**Course:** Machine Learning (CYI5SE039CY), Group 11  
**Reading:** Reddi, Ch. 13 ML Operations - the MLOps lifecycle and §13.3 MLOps Key Components (CI/CD pipelines, monitoring systems), serving, testing, observability, drift detection, retraining policy, technical debt

## 1. Goal

Turn a trained model into a validated web service, test it automatically in continuous integration, measure it under load and monitor it in production (logging, drift detection, alerting, a retraining policy).

**Environment.** Python 3.11.8 virtual environment (`results/versions.txt`: all pins OK); service: FastAPI 0.111.0 + uvicorn 0.30.1 + ONNX Runtime 1.18.0; tests: pytest 8.2.2 + httpx (TestClient); load test: Locust 2.28.0; drift: SciPy 1.13.1.

```text
lab10/
  app/        main.py (FastAPI), preprocess.py (schema, validation, normalisation), monitoring.py (logging, drift, policy)
  model/      model.onnx, model_meta.json (schemas, version, sha256, threshold), reference_means.npy (drift reference)
  tests/      test_preprocess.py, test_api.py, test_regression.py, test_monitoring.py, data/fixed_1000.npz
  src/        prepare.py, loadtest.py + locustfile.py, drift_demo.py, ci_evidence.py, make_report.py, run_all.py
  logs/       requests.jsonl, alerts.jsonl (monitoring demonstration)
  Dockerfile, requirements-ci.txt          ../.github/workflows/lab10-ci.yml
```

## 2. Step 1 - final model artifact and schemas

| Candidate (Lab 8 ONNX export) | Test accuracy | ONNX Runtime batch-1 latency | ONNX file |
|---|---:|---:|---:|
| baseline | 0.9218 | 0.107 ms | 3,763 KB |
| student_kd **(selected)** | 0.9063 | 0.051 ms | 390 KB |
| structured_p50 | 0.9192 | 0.062 ms | 1,870 KB |

**Selected: the distilled student** (Lab 7, 99,550 parameters) as ONNX, version `1.0-722272e0`, sha256 `722272e0465121d2...` recorded in `model/model_meta.json` and checked by a test. It is the smallest and fastest candidate with an accuracy close to the large models, and ONNX Runtime serves it without PyTorch, so the service and its CI environment stay light.

| Schema | Definition |
|---|---|
| Input | JSON `{"image": [[...28 floats...], ... 28 rows]}` - one 28x28 grayscale image, float32, values in [0, 1] (raw pixel / 255); the service normalises it with the training mean 0.2860 and std 0.3530 |
| Output | `probabilities`: 10 floats (softmax), sum = 1, order = Fashion-MNIST classes; plus `predicted_class`, `label`, `confidence`, `model_version`, `latency_ms` |
| Errors | HTTP 400 with a message for: wrong shape, values outside [0, 1], NaN/inf, non-numeric or ragged arrays, missing field, body that is not JSON |

## 3. Step 2 - REST service (FastAPI)

- **Model loaded once at start-up** in FastAPI's lifespan handler (ONNX Runtime session with full graph optimisation) and warmed up with 10 dummy calls, so the cold start measured in Lab 9 is paid before the first request, never by a user.
- `GET /health` -> `{status, model_loaded, model, model_version, uptime_s}`.
- `POST /predict` -> validation (`app/preprocess.py`), normalisation, inference, softmax, response, and one log line per request.
- Validation errors (Pydantic and our own checks) are converted to **HTTP 400** with a clear `detail` message (FastAPI's default would be 422).
- `/predict` is a plain (synchronous) function, so FastAPI runs it in its thread pool and concurrent requests do not block the event loop.

## 4. Step 3 - tests (pytest)

Local run: **30 passed, 0 failed** in 3.2 s (`results/pytest_output.txt`, `results/pytest_junit.xml`).

| File | Kind | Tests | What is checked |
|---|---|---:|---|
| `tests/test_preprocess.py` | Unit tests - preprocessing and validation | 15 | valid image accepted; wrong shapes, out-of-range, NaN, non-numeric, ragged rejected; normalisation identical to training; softmax; input hash |
| `tests/test_api.py` | API tests - FastAPI TestClient | 7 | /health; valid prediction (10 probabilities summing to 1); 400 for wrong shape, range, missing field, non-JSON; every prediction logged with time, hash, prediction, confidence, latency |
| `tests/test_regression.py` | Regression test | 2 | accuracy on 1,000 fixed test images >= threshold; model file matches its recorded hash |
| `tests/test_monitoring.py` | Monitoring - drift detection and retraining policy | 6 | no alert on same distribution, alert on a shift (KS and PSI), PSI = 0 for identical data, policy: 3 consecutive drift days, not 2; accuracy drop > 5 points |

**Regression threshold** = Lab 8 accuracy of this model (0.9063) - 0.02 = **0.8863**; accuracy of the served model on the 1,000 fixed images: **0.8970**. The test sends every image through the real HTTP endpoint, so it also catches preprocessing changes (training/serving skew), not just a changed model file.

## 5. Step 4 - load test (Locust)

uvicorn with 1 worker on localhost; Locust headless, users spawned at once, no think time, 30s per level; every user posts real test images.

| Concurrent users | Requests | Failures | Requests/s | p50 | p95 | p99 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 12,812 | 0 | 441.6 | 2 ms | 3 ms | 3 ms |
| 10 | 22,336 | 0 | 769.4 | 13 ms | 15 ms | 17 ms |
| 50 | 21,013 | 0 | 724.1 | 68 ms | 74 ms | 89 ms |
| 100 | 20,754 | 0 | 714.0 | 140 ms | 150 ms | 170 ms |

![Load test](results/loadtest.png)

| Offline reference (no HTTP, batch 1) | p50 | p95 | p99 |
|---|---:|---:|---:|
| Served model (student, ONNX Runtime), in-process, Lab 9 protocol | 0.037 ms | 0.039 ms | 0.041 ms |
| Lab 9: baseline, ONNX Runtime | 0.059 ms | - | - |
| Lab 9: baseline, PyTorch | 0.287 ms | 0.308 ms | 0.339 ms |

**Online vs offline.** With one user a request takes 2 ms at the median, while the model itself needs 0.037 ms offline: nearly all of the online time is HTTP, JSON parsing of 784 numbers, validation, logging and the Python web stack - the model is a small part of the request. Throughput rises to 769 requests/s at 10 users and then stops growing: a single uvicorn worker process is saturated (Python's GIL serialises the request handling). Beyond that point extra users only wait in the queue, so latency grows with concurrency (p50 140 ms, p99 170 ms at 100 users) - Little's law: latency ~ concurrency / throughput. Offline benchmarks (Lab 9) measure the model; online latency is dominated by serving overhead and queueing. Remedies: more uvicorn workers (one per core), binary inputs instead of JSON lists, server-side micro-batching.

## 6. Step 5 - continuous integration (GitHub Actions)

*The workflow file is added in a separate commit together with the CI demonstration.*

Workflow [`.github/workflows/lab10-ci.yml`](../.github/workflows/lab10-ci.yml), triggered on **every push** (and manually): check out -> Python from `.python-version` (3.11.8) with pip cache -> `pip install -r lab10/requirements-ci.txt` (no PyTorch needed) -> `pytest lab10/tests -v` -> upload the JUnit report.

*The CI runs are recorded in `results/ci_runs.json` after the push (`python lab10/src/ci_evidence.py`).*

## 7. Step 6 - monitoring

**Request log.** Every prediction appends one JSON line to `logs/requests.jsonl`: time (UTC), input hash (sha256 of the float32 pixels, first 16 hex digits - identifies repeated inputs without storing images), prediction, label, confidence, latency, and the image's mean/std intensity (the drift feature) and model version. The demonstration below wrote 1,000 lines. Example:

```json
{"time":"2026-12-31T01:00:25.810+00:00","input_hash":"b6fcd2c3b59c8c53","prediction":2,"label":"Pullover","confidence":0.9999,"latency_ms":0.3189,"input_mean":0.56857,"input_std":0.41015,"model_version":"1.0-722272e0"}
```

**Drift detection.** Reference = mean pixel intensity of the 55,000 training images (mean 0.2856, std 0.1260). Each day's logged requests are compared with it by the two-sample Kolmogorov-Smirnov test (`scipy.stats.ks_2samp`) and the population stability index (10 bins at the reference deciles). **Alert if p < 0.01 or PSI > 0.2** -> a line in `logs/alerts.jsonl`. Simulation: days 1-2 normal test images, days 3-5 the same kind of images with a brightness shift (x -> min(1, 0.7x + 0.25), e.g. a new camera or lighting).

| Day | Shift | Requests | Mean intensity | KS statistic | KS p-value | PSI | **Alert** | Accuracy | Mean confidence |
|---|:--:|---:|---:|---:|---:|---:|:--:|---:|---:|
| day 1 | no | 200 | 0.2873 | 0.0458 | 7.80e-01 | 0.029 | **ok** | 0.855 | 0.930 |
| day 2 | no | 200 | 0.3017 | 0.0713 | 2.52e-01 | 0.036 | **ok** | 0.900 | 0.931 |
| day 3 | yes | 200 | 0.4440 | 0.5898 | 1.79e-66 | 6.476 | **ALERT** | 0.785 | 0.743 |
| day 4 | yes | 200 | 0.4468 | 0.6274 | 2.81e-76 | 7.557 | **ALERT** | 0.755 | 0.709 |
| day 5 | yes | 200 | 0.4452 | 0.5878 | 5.67e-66 | 6.492 | **ALERT** | 0.735 | 0.725 |

![Drift](results/drift.png)

Alerts written by the service's monitoring (`logs/alerts.jsonl`):

```json
{"time": "2026-12-31T04:00:27", "type": "drift", "day": "day 3", "feature": "mean pixel intensity", "ks_statistic": 0.5898, "ks_p_value": 1.7902949161783472e-66, "psi": 6.476, "reason": "KS p < 0.01 PSI > 0.2", "window_requests": 200}
{"time": "2026-12-31T04:00:27", "type": "drift", "day": "day 4", "feature": "mean pixel intensity", "ks_statistic": 0.6274, "ks_p_value": 2.807131452104553e-76, "psi": 7.5569, "reason": "KS p < 0.01 PSI > 0.2", "window_requests": 200}
{"time": "2026-12-31T04:00:28", "type": "drift", "day": "day 5", "feature": "mean pixel intensity", "ks_statistic": 0.5878, "ks_p_value": 5.668430033171505e-66, "psi": 6.4925, "reason": "KS p < 0.01 PSI > 0.2", "window_requests": 200}
{"time": "2026-12-31T04:00:28", "type": "retrain", "day": "day 1", "reason": "accuracy 0.8550 more than 5% below 0.9063"}
```

**Retraining trigger policy** (`app/monitoring.py::should_retrain`, unit-tested):

1. Retrain when the drift alert fires on **3 consecutive days** (one noisy day is not enough; a persistent change in the inputs is), or
2. when the accuracy measured on labelled feedback drops **more than 5 percentage points** below the deployed model's accuracy (0.9063).
3. Retraining uses the new data (relabelled), must pass the same CI tests and regression threshold, and the drift reference is recomputed from the new training set.

In the simulation the policy fires on **day 1** (accuracy 0.8550 more than 5% below 0.9063); without labelled feedback the drift rule alone would fire on **day 5** (drift alert on 3 consecutive days). The drift alert itself appears on the first shifted day, before any label is available - which is the point of monitoring the inputs.

**Two sources of hidden technical debt in this system** (Sculley et al., Ch. 13):

1. **Training/serving skew through duplicated preprocessing (glue code).** Training normalised images with torchvision transforms, the service re-implements the same normalisation in NumPy (`app/preprocess.py`) with the constants 0.2860/0.3530 copied by hand. If one side changes (a new mean, a resize, a different input scale) the other silently disagrees and accuracy drops without any error. Mitigations here: the constants are stored in `model_meta.json`, a unit test checks the transform, and the regression test pushes real images through the HTTP path. A cleaner design exports the preprocessing inside the ONNX graph.
2. **Unstable data dependencies and configuration debt.** The service depends on artefacts produced by earlier pipelines - the ONNX file from Lab 8, the reference distribution from the training split, thresholds (0.01, 0.2, 3 days, 5 points) and the regression threshold - that are copied rather than versioned together. Retraining the model without regenerating `reference_means.npy` and the threshold would make the monitor compare against the wrong baseline. The single drift feature (mean intensity) also cannot see every change (e.g. rotated or mirrored inputs keep the same mean). Mitigations: hash and version in `model_meta.json`, one `prepare.py` that regenerates all artefacts together, and monitoring of prediction confidence as a second signal.

## 8. Step 7 - commit, Docker, project milestone

Everything above is committed; `lab10/Dockerfile` (optional) packages the service with only the CI dependencies (`docker build -t fashion-mnist-api lab10 && docker run -p 8000:8000 fashion-mnist-api`).

## 9. Reproducibility

From the repository root with the virtual environment active: `python lab10/src/run_all.py` (needs `lab08/models/student_kd.onnx`). Start the service yourself with `cd lab10 && uvicorn app.main:app --port 8000`; tests: `pytest lab10/tests -v`.
