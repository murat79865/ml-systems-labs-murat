"""Shared helpers for Lab 9 (benchmarking): paths, data, the Lab 7 baseline and its Lab 8 ONNX export, the
benchmark protocol constants (protocol.md), timing, statistics, hardware and peak specifications.
Quick smoke test: set LAB09_QUICK=1 (fewer repetitions, quick Lab 7/8 models, writes results_quick/)."""

from __future__ import annotations

import json
import os
import platform
import random
import re
import statistics
import time
from pathlib import Path

import numpy as np
import yaml

SEED = 42
QUICK = os.environ.get("LAB09_QUICK") == "1"
LAB_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = LAB_DIR.parent
DATA_DIR = REPO_DIR / "data"
RESULTS_DIR = LAB_DIR / ("results_quick" if QUICK else "results")
RESULTS_DIR.mkdir(parents=True, exist_ok=True)
LAB07_MODELS = REPO_DIR / "lab07" / ("models_quick" if QUICK else "models")
ONNX_PATH = REPO_DIR / "lab08" / ("models_quick" if QUICK else "models") / "baseline.onnx"
MEAN, STD = 0.2860, 0.3530

WARMUP = 10
REPS = 20 if QUICK else 100
PAUSE_S = 0.2 if QUICK else 2.0


def set_seeds(seed: int = SEED) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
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


def test_images(n: int = 128):
    """The first n Fashion-MNIST test images, normalised as in training: N x 1 x 28 x 28 float32."""
    from torchvision import datasets

    te = datasets.FashionMNIST(root=str(DATA_DIR), train=False, download=True)
    return te.data[:n].float().div(255.0).sub(MEAN).div(STD).unsqueeze(1).contiguous()


def train_data():
    import torch
    from torchvision import datasets

    tr = datasets.FashionMNIST(root=str(DATA_DIR), train=True, download=True)
    x = tr.data.float().div(255.0).sub(MEAN).div(STD).unsqueeze(1).contiguous()
    perm = torch.randperm(len(x), generator=torch.Generator().manual_seed(SEED))[:55_000]
    return x[perm], tr.targets[perm]


def make_cnn(c1: int, c2: int, hidden: int):
    from torch import nn

    return nn.Sequential(
        nn.Conv2d(1, c1, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(c1, c2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(c2 * 7 * 7, hidden), nn.ReLU(), nn.Linear(hidden, 10))


def load_baseline():
    import torch

    meta = read_json(LAB07_MODELS / "manifest.json")["baseline"]
    m = make_cnn(meta["c1"], meta["c2"], meta["hidden"])
    m.load_state_dict(torch.load(LAB07_MODELS / meta["file"], map_location="cpu", weights_only=True))
    return m.eval()


def ort_session(threads: int | None = None):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if threads:
        so.intra_op_num_threads = threads
    return ort.InferenceSession(str(ONNX_PATH), so, providers=["CPUExecutionProvider"])


def time_calls(fn, warmup: int = WARMUP, reps: int = REPS) -> list[float]:
    """Protocol: warmup calls discarded, then reps timed calls; returns milliseconds."""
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


def summary(ms: list[float]) -> dict:
    a = np.asarray(ms)
    return {"n": len(a), "p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
            "p99_ms": float(np.percentile(a, 99)), "mean_ms": float(a.mean()), "std_ms": float(a.std(ddof=1)),
            "min_ms": float(a.min()), "max_ms": float(a.max())}


def pause() -> None:
    time.sleep(PAUSE_S)


# ---------------------------------------------------------------------------------------------- hardware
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


def peak_specs() -> dict:
    """Published peak FP32 FLOP/s and memory bandwidth for this CPU (configs/cpu_peaks.yaml), else an estimate."""
    import psutil

    cfg = yaml.safe_load((LAB_DIR / "configs" / "cpu_peaks.yaml").read_text(encoding="utf-8"))
    name = cpu_name()
    fpc = cfg["flop_per_cycle_fp32"]
    for key, s in cfg["cpus"].items():
        if key.lower() in name.lower():
            return {"cpu": name, "matched": key, "cores": s["cores"], "base_ghz": s["base_ghz"], "turbo_ghz": s["turbo_ghz"],
                    "peak_gflops_base": s["cores"] * s["base_ghz"] * fpc,
                    "peak_gflops_turbo": s["cores"] * s["turbo_ghz"] * fpc,
                    "mem_bw_gbs": s["mem_bw_gbs"], "source": s["source"], "flop_per_cycle": fpc, "estimated": False}
    cores = psutil.cpu_count(logical=False) or os.cpu_count()
    m = re.search(r"@\s*([\d.]+)\s*GHz", name)
    freq = psutil.cpu_freq()
    base = float(m.group(1)) if m else ((freq.max or freq.current) / 1000 if freq else 2.5)
    return {"cpu": name, "matched": None, "cores": cores, "base_ghz": base, "turbo_ghz": None,
            "peak_gflops_base": cores * base * fpc, "peak_gflops_turbo": None, "mem_bw_gbs": 51.2,
            "source": "estimated: cores x clock x 32 FLOP/cycle; 51.2 GB/s (DDR4-3200 dual channel) assumed",
            "flop_per_cycle": fpc, "estimated": True}


def conditions() -> dict:
    """Recorded test conditions (protocol section 4)."""
    import psutil
    import torch

    bat = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
    load = psutil.cpu_percent(interval=5.0)
    freq = psutil.cpu_freq()
    return {"cpu": cpu_name(), "physical_cores": psutil.cpu_count(logical=False), "logical_cpus": psutil.cpu_count(),
            "ram_gb": round(psutil.virtual_memory().total / 1024**3, 2), "os": f"{platform.system()} {platform.release()}",
            "python": platform.python_version(), "torch": torch.__version__, "torch_threads_default": torch.get_num_threads(),
            "on_ac_power": (bat.power_plugged if bat else None), "battery_percent": (bat.percent if bat else None),
            "cpu_load_percent_5s_before": load, "running_processes": len(psutil.pids()),
            "cpu_freq_mhz_current": (freq.current if freq else None), "cpu_freq_mhz_max": (freq.max if freq else None),
            "time": time.strftime("%Y-%m-%d %H:%M:%S")}
