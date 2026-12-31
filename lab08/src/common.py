"""Shared helpers for Lab 8: paths, data, the Lab 7 models, quantization backend, evaluation, latency, size.

The models come from lab07/models (manifest.json): baseline (962,926 params), pruned_best (global magnitude
pruning), structured_p50, student_kd (distilled, 99,550 params).
Quick smoke test: set LAB08_QUICK=1 (uses lab07/models_quick, writes results_quick/ and models_quick/).
"""

from __future__ import annotations

import gzip
import io
import json
import os
import platform
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np

SEED = 42
QUICK = os.environ.get("LAB08_QUICK") == "1"

LAB_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = LAB_DIR.parent
DATA_DIR = REPO_DIR / "data"
LAB07_MODELS = REPO_DIR / "lab07" / ("models_quick" if QUICK else "models")
RESULTS_DIR = LAB_DIR / ("results_quick" if QUICK else "results")
MODELS_DIR = LAB_DIR / ("models_quick" if QUICK else "models")
for d in (RESULTS_DIR, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)

MEAN, STD = 0.2860, 0.3530
N_TRAIN = 55_000
CALIB_N = 500
LAT_WARMUP = 10
LAT_REPS = 20 if QUICK else 100
LAT_REPS_BATCH = 5 if QUICK else 20


def set_seeds(seed: int = SEED) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict]) -> None:
    import csv

    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    import csv

    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cpu_name() -> str:
    try:
        if platform.system() == "Windows":
            import winreg

            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        if Path("/proc/cpuinfo").exists():
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def hardware_info() -> dict:
    import psutil
    import torch

    return {"os": f"{platform.system()} {platform.release()}", "cpu": cpu_name(), "machine": platform.machine(),
            "physical_cores": psutil.cpu_count(logical=False), "logical_cpus": psutil.cpu_count(),
            "total_ram_gb": round(psutil.virtual_memory().total / 1024**3, 2), "python": platform.python_version(),
            "torch": torch.__version__, "torch_threads": torch.get_num_threads(),
            "quantized_engine": torch.backends.quantized.engine,
            "supported_engines": list(torch.backends.quantized.supported_engines)}


def set_backend() -> str:
    """fbgemm on Intel/AMD (x86-64), qnnpack on ARM (Apple Silicon)."""
    import torch

    arm = platform.machine().lower() in ("arm64", "aarch64")
    engine = "qnnpack" if arm else "fbgemm"
    torch.backends.quantized.engine = engine
    return engine


# ---------------------------------------------------------------------------------------------- data
def load_data():
    import torch
    from torchvision import datasets

    tr = datasets.FashionMNIST(root=str(DATA_DIR), train=True, download=True)
    te = datasets.FashionMNIST(root=str(DATA_DIR), train=False, download=True)

    def prep(ds):
        return ds.data.float().div(255.0).sub(MEAN).div(STD).unsqueeze(1).contiguous(), ds.targets.clone()

    x_all, y_all = prep(tr)
    x_te, y_te = prep(te)
    perm = torch.randperm(len(x_all), generator=torch.Generator().manual_seed(SEED))
    data = {"x_train": x_all[perm[:N_TRAIN]], "y_train": y_all[perm[:N_TRAIN]], "x_test": x_te, "y_test": y_te}
    if QUICK:
        data["x_test"], data["y_test"] = x_te[:1000], y_te[:1000]
    return data


# ---------------------------------------------------------------------------------------------- models
def make_cnn(c1: int, c2: int, hidden: int):
    from torch import nn

    return nn.Sequential(
        nn.Conv2d(1, c1, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(c1, c2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(c2 * 7 * 7, hidden), nn.ReLU(),
        nn.Linear(hidden, 10),
    )


def load_lab07(name: str):
    import torch

    meta = read_json(LAB07_MODELS / "manifest.json")[name]
    model = make_cnn(meta["c1"], meta["c2"], meta["hidden"])
    model.load_state_dict(torch.load(LAB07_MODELS / meta["file"], map_location="cpu", weights_only=True))
    return model.eval(), meta


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------------------------- measurement
def evaluate(fn, x, y, batch: int = 1000) -> float:
    """fn: callable taking a float tensor batch and returning logits (PyTorch model or ORT wrapper)."""
    import torch

    correct = 0
    with torch.inference_mode():
        for i in range(0, len(x), batch):
            out = fn(x[i:i + batch])
            out = torch.as_tensor(out)
            correct += int((out.argmax(1) == y[i:i + batch]).sum())
    return correct / len(x)


def time_ms(fn, warmup: int = LAT_WARMUP, reps: int = LAT_REPS) -> list[float]:
    import torch

    with torch.inference_mode():
        for _ in range(warmup):
            fn()
        out = []
        for _ in range(reps):
            t0 = time.perf_counter()
            fn()
            out.append((time.perf_counter() - t0) * 1000.0)
    return out


def latency(fn, x_test) -> dict:
    x1, x256 = x_test[:1], x_test[:256]
    b1 = time_ms(lambda: fn(x1))
    b256 = time_ms(lambda: fn(x256), reps=LAT_REPS_BATCH)
    return {"b1_median_ms": statistics.median(b1), "b1_p95_ms": float(np.percentile(b1, 95)),
            "b256_median_ms": statistics.median(b256), "throughput_img_s": 256 / (statistics.median(b256) / 1000)}


def model_bytes(model) -> bytes:
    import torch

    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return buf.getvalue()


def size_kb(model) -> dict:
    b = model_bytes(model)
    return {"size_kb": len(b) / 1024, "gzip_kb": len(gzip.compress(b, 9)) / 1024}


def file_size_kb(path: Path) -> dict:
    b = Path(path).read_bytes()
    return {"size_kb": len(b) / 1024, "gzip_kb": len(gzip.compress(b, 9)) / 1024}


# ---------------------------------------------------------------------------------------------- quantization
def dynamic_quantize(model):
    """Post-training dynamic quantization: Linear weights stored as int8, activations quantized on the fly
    per batch (scale computed at run time). Conv layers stay fp32 (not supported by dynamic quantization)."""
    import copy

    import torch
    from torch import nn

    return torch.ao.quantization.quantize_dynamic(copy.deepcopy(model).eval(), {nn.Linear}, dtype=torch.qint8)


def static_quantize(model, calib_x, engine: str):
    """Post-training static quantization (FX graph mode): conv+ReLU and linear+ReLU fused, observers inserted,
    calibrated on calib_x (activation ranges fixed from these images), converted to int8 kernels; weights
    per-channel symmetric int8, activations per-tensor affine uint8 (default qconfig of the backend)."""
    import copy

    import torch
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

    m = copy.deepcopy(model).eval()
    prepared = prepare_fx(m, get_default_qconfig_mapping(engine), example_inputs=(calib_x[:1],))
    with torch.inference_mode():
        for i in range(0, len(calib_x), 100):
            prepared(calib_x[i:i + 100])
    return convert_fx(prepared)


def calibration_set(x_train, n: int = CALIB_N, seed: int = SEED):
    import torch

    idx = torch.randperm(len(x_train), generator=torch.Generator().manual_seed(seed))[:n]
    return x_train[idx]
