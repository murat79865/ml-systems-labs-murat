"""Fashion-MNIST inference service (FastAPI + ONNX Runtime).

  GET  /health   -> service and model status
  POST /predict  -> {"image": 28 x 28 floats in [0, 1]}  ->  10 class probabilities, predicted class, confidence

The ONNX model (Lab 8 export of the distilled student, model/model.onnx) is loaded ONCE at start-up (lifespan
handler) and warmed up, so no request pays the cold-start cost measured in Lab 9. Every prediction is logged to
<LAB10_LOG_DIR>/requests.jsonl (time, input hash, prediction, confidence, latency, input mean/std for drift).
Invalid input -> HTTP 400 with a clear message.

Run:  uvicorn app.main:app --port 8000      (from the lab10 folder)
"""

from __future__ import annotations

import json
import os
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from app.monitoring import RequestLogger
from app.preprocess import CLASSES, InputError, input_hash, normalise, softmax, validate_image

LAB_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = Path(os.environ.get("LAB10_MODEL_DIR", LAB_DIR / "model"))
LOG_DIR = Path(os.environ.get("LAB10_LOG_DIR", LAB_DIR / "logs"))


class PredictRequest(BaseModel):
    image: Any = Field(..., description="28 x 28 grayscale image, float values in [0, 1] (raw pixel / 255)")


class PredictResponse(BaseModel):
    probabilities: list[float]
    predicted_class: int
    label: str
    confidence: float
    model_version: str
    latency_ms: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    meta = json.loads((MODEL_DIR / "model_meta.json").read_text(encoding="utf-8"))
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(MODEL_DIR / meta["file"]), so, providers=["CPUExecutionProvider"])
    dummy = np.zeros((1, 1, 28, 28), dtype=np.float32)
    for _ in range(10):                      # warm-up: pay the cold start here, not on the first request
        sess.run(None, {"input": dummy})
    app.state.session = sess
    app.state.meta = meta
    app.state.logger = RequestLogger(LOG_DIR)
    app.state.started = time.time()
    yield


app = FastAPI(title="Fashion-MNIST classifier", version="1.0", lifespan=lifespan)


@app.exception_handler(RequestValidationError)
async def validation_400(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=400, content={"error": "invalid request body",
                                                  "detail": "expected JSON {\"image\": 28x28 numbers in [0, 1]}"})


@app.exception_handler(InputError)
async def input_400(request: Request, exc: InputError):
    return JSONResponse(status_code=400, content={"error": "invalid input", "detail": str(exc)})


@app.get("/health")
def health() -> dict:
    loaded = getattr(app.state, "session", None) is not None
    meta = getattr(app.state, "meta", {})
    return {"status": "ok" if loaded else "starting", "model_loaded": loaded, "model": meta.get("name"),
            "model_version": meta.get("version"), "uptime_s": round(time.time() - getattr(app.state, "started", time.time()), 1)}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest) -> PredictResponse:
    t0 = time.perf_counter()
    arr = validate_image(req.image)                       # InputError -> 400
    logits = app.state.session.run(None, {"input": normalise(arr)})[0][0]
    probs = softmax(logits.astype(np.float64))
    k = int(np.argmax(probs))
    latency = (time.perf_counter() - t0) * 1000
    meta = app.state.meta
    app.state.logger.log({"time": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                          "input_hash": input_hash(arr), "prediction": k, "label": CLASSES[k],
                          "confidence": round(float(probs[k]), 5), "latency_ms": round(latency, 4),
                          "input_mean": round(float(arr.mean()), 5), "input_std": round(float(arr.std()), 5),
                          "model_version": meta["version"]})
    return PredictResponse(probabilities=[round(float(p), 6) for p in probs], predicted_class=k, label=CLASSES[k],
                           confidence=float(probs[k]), model_version=meta["version"], latency_ms=round(latency, 4))
