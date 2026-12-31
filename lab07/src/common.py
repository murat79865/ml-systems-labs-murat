"""Shared helpers for Lab 7: paths, seeds, Fashion-MNIST as in-memory tensors, models, training with
optional pruning masks and knowledge distillation, evaluation, latency, size, compute and energy.

Quick smoke test (tiny data, 1 epoch, writes to results_quick/ and models_quick/):  set LAB07_QUICK=1
"""

from __future__ import annotations

import gzip
import io
import json
import os
import platform
import random
import statistics
import time
from pathlib import Path

import numpy as np

SEED = 42
QUICK = os.environ.get("LAB07_QUICK") == "1"

LAB_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = LAB_DIR.parent
DATA_DIR = REPO_DIR / "data"
RESULTS_DIR = LAB_DIR / ("results_quick" if QUICK else "results")
MODELS_DIR = LAB_DIR / ("models_quick" if QUICK else "models")
for d in (RESULTS_DIR, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)

MEAN, STD = 0.2860, 0.3530
N_TRAIN, N_VAL = 55_000, 5_000
BATCH_SIZE = 128
LR = 1e-3
FINETUNE_LR = 3e-4

BASELINE_EPOCHS = 1 if QUICK else 8
FINETUNE_EPOCHS = 1 if QUICK else 3
STUDENT_EPOCHS = 1 if QUICK else 10

SPARSITIES = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95]
FILTER_FRACTIONS = [0.10, 0.25, 0.50]
KD_T, KD_ALPHA = 4.0, 0.5

LAT_WARMUP = 10
LAT_REPS = 20 if QUICK else 100
LAT_REPS_BATCH = 5 if QUICK else 20

# model shapes: (conv1 filters, conv2 filters, hidden units)
BASELINE_SHAPE = (32, 64, 300)   # 962,926 parameters (~1M, "oversized" for Fashion-MNIST)
STUDENT_SHAPE = (16, 32, 60)     # 99,550 parameters (~100k)


# ---------------------------------------------------------------------------------------------- basics
def set_seeds(seed: int = SEED) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict]) -> None:
    import csv

    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    import csv

    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def cpu_name() -> str:
    """Marketing name of the CPU (Windows registry, /proc/cpuinfo on Linux, sysctl on macOS)."""
    try:
        if platform.system() == "Windows":
            import winreg

            k = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            return winreg.QueryValueEx(k, "ProcessorNameString")[0].strip()
        if Path("/proc/cpuinfo").exists():
            for line in Path("/proc/cpuinfo").read_text().splitlines():
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
        if platform.system() == "Darwin":
            import subprocess

            return subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True,
                                  text=True).stdout.strip()
    except Exception:
        pass
    return platform.processor() or "unknown"


def hardware_info() -> dict:
    import psutil
    import torch

    return {"os": f"{platform.system()} {platform.release()}", "cpu": cpu_name(),
            "physical_cores": psutil.cpu_count(logical=False), "logical_cpus": psutil.cpu_count(),
            "total_ram_gb": round(psutil.virtual_memory().total / 1024**3, 2),
            "python": platform.python_version(), "torch": torch.__version__,
            "torch_threads": torch.get_num_threads()}


# ---------------------------------------------------------------------------------------------- data
def load_data():
    """Fashion-MNIST as normalised float tensors held in memory (no DataLoader, no per-batch transforms).
    Same 55k/5k split as Labs 3 and 6 (torch.randperm with seed 42 is what random_split uses)."""
    import torch
    from torchvision import datasets

    tr = datasets.FashionMNIST(root=str(DATA_DIR), train=True, download=True)
    te = datasets.FashionMNIST(root=str(DATA_DIR), train=False, download=True)

    def prep(ds):
        x = ds.data.float().div(255.0).sub(MEAN).div(STD).unsqueeze(1).contiguous()
        return x, ds.targets.clone()

    x_all, y_all = prep(tr)
    x_te, y_te = prep(te)
    perm = torch.randperm(len(x_all), generator=torch.Generator().manual_seed(SEED))
    tr_idx, va_idx = perm[:N_TRAIN], perm[N_TRAIN:]
    data = {"x_train": x_all[tr_idx], "y_train": y_all[tr_idx], "x_val": x_all[va_idx], "y_val": y_all[va_idx],
            "x_test": x_te, "y_test": y_te}
    if QUICK:
        data = {k: v[:2000] if "train" in k else v[:1000] for k, v in data.items()}
    return data


# ---------------------------------------------------------------------------------------------- models
def make_cnn(c1: int, c2: int, hidden: int):
    """conv(1->c1)-ReLU-pool, conv(c1->c2)-ReLU-pool, flatten, linear(c2*7*7->hidden)-ReLU, linear(->10).
    Indices: 0 conv1, 3 conv2, 7 fc1, 9 fc2."""
    from torch import nn

    return nn.Sequential(
        nn.Conv2d(1, c1, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(c1, c2, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(),
        nn.Linear(c2 * 7 * 7, hidden), nn.ReLU(),
        nn.Linear(hidden, 10),
    )


PRUNABLE = {"conv1": "0.weight", "conv2": "3.weight", "fc1": "7.weight", "fc2": "9.weight"}


def shape_of(model) -> tuple[int, int, int]:
    return model[0].out_channels, model[3].out_channels, model[7].out_features


def count_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


def count_nonzero(model) -> int:
    return int(sum((p != 0).sum().item() for p in model.parameters()))


def macs(model, masks: dict | None = None) -> dict:
    """Multiply-accumulates per image (28x28). 'effective' counts only weights that are non-zero, i.e.
    what an ideal sparse kernel would have to compute."""
    c1, c2, h = shape_of(model)
    layers = {"conv1": (28 * 28, model[0].weight), "conv2": (14 * 14, model[3].weight),
              "fc1": (1, model[7].weight), "fc2": (1, model[9].weight)}
    dense = eff = 0
    for name, (positions, w) in layers.items():
        dense += positions * w.numel()
        eff += positions * int((w != 0).sum().item())
    return {"dense": dense, "effective": eff}


def save_model(model, name: str, meta: dict) -> Path:
    import torch

    path = MODELS_DIR / f"{name}.pt"
    torch.save(model.state_dict(), path)
    manifest_path = MODELS_DIR / "manifest.json"
    manifest = read_json(manifest_path) if manifest_path.exists() else {}
    c1, c2, h = shape_of(model)
    manifest[name] = {"file": path.name, "c1": c1, "c2": c2, "hidden": h, **meta}
    write_json(manifest_path, manifest)
    return path


def load_model(name: str, models_dir: Path | None = None):
    import torch

    mdir = models_dir or MODELS_DIR
    m = read_json(mdir / "manifest.json")[name]
    model = make_cnn(m["c1"], m["c2"], m["hidden"])
    model.load_state_dict(torch.load(mdir / m["file"], map_location="cpu", weights_only=True))
    return model.eval(), m


# ---------------------------------------------------------------------------------------------- training
def evaluate(model, x, y, batch: int = 1000) -> dict:
    import torch
    import torch.nn.functional as F

    model.eval()
    correct, loss = 0, 0.0
    with torch.no_grad():
        for i in range(0, len(x), batch):
            out = model(x[i:i + batch])
            loss += F.cross_entropy(out, y[i:i + batch], reduction="sum").item()
            correct += (out.argmax(1) == y[i:i + batch]).sum().item()
    return {"acc": correct / len(x), "loss": loss / len(x)}


def apply_masks(model, masks: dict | None) -> None:
    import torch

    if not masks:
        return
    params = dict(model.named_parameters())
    with torch.no_grad():
        for key, m in masks.items():
            params[key].mul_(m)


def train(model, data, epochs: int, lr: float = LR, seed: int = SEED, masks: dict | None = None,
          teacher_logits=None, T: float = KD_T, alpha: float = KD_ALPHA, label: str = "") -> list[dict]:
    """Adam, batch 128, shuffled with a seeded generator. masks: {param name: 0/1 tensor} kept fixed - the
    masked weights are zeroed after every optimizer step, so they stay exactly zero. teacher_logits:
    pre-computed teacher outputs for x_train -> distillation loss
        alpha * CE(student, y) + (1 - alpha) * T^2 * KL(p_teacher^T || p_student^T)."""
    import torch
    import torch.nn.functional as F

    set_seeds(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed)
    x, y = data["x_train"], data["y_train"]
    apply_masks(model, masks)
    history = []
    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        perm = torch.randperm(len(x), generator=g)
        tot_loss, n = 0.0, 0
        for i in range(0, len(x), BATCH_SIZE):
            idx = perm[i:i + BATCH_SIZE]
            out = model(x[idx])
            ce = F.cross_entropy(out, y[idx])
            if teacher_logits is None:
                loss = ce
            else:
                kl = F.kl_div(F.log_softmax(out / T, dim=1), F.softmax(teacher_logits[idx] / T, dim=1),
                              reduction="batchmean")
                loss = alpha * ce + (1 - alpha) * T * T * kl
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            apply_masks(model, masks)
            tot_loss += loss.item() * len(idx)
            n += len(idx)
        secs = time.perf_counter() - t0
        val = evaluate(model, data["x_val"], data["y_val"])
        history.append({"epoch": ep, "train_loss": tot_loss / n, "val_acc": val["acc"], "val_loss": val["loss"],
                        "seconds": secs})
        print(f"  {label:<24} epoch {ep}/{epochs}  loss {tot_loss / n:.4f}  val_acc {val['acc']:.4f}  "
              f"{secs:.1f}s", flush=True)
    return history


def logits_of(model, x, batch: int = 1000):
    import torch

    model.eval()
    with torch.no_grad():
        return torch.cat([model(x[i:i + batch]) for i in range(0, len(x), batch)])


# ---------------------------------------------------------------------------------------------- latency / size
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


def latency(model, x_test) -> dict:
    model.eval()
    x1 = x_test[:1]
    x256 = x_test[:256]
    b1 = time_ms(lambda: model(x1))
    b256 = time_ms(lambda: model(x256), reps=LAT_REPS_BATCH)
    return {"b1_median_ms": statistics.median(b1), "b1_p95_ms": float(np.percentile(b1, 95)),
            "b256_median_ms": statistics.median(b256),
            "throughput_img_s": 256 / (statistics.median(b256) / 1000.0)}


def state_dict_bytes(sd: dict) -> bytes:
    import torch

    buf = io.BytesIO()
    torch.save(sd, buf)
    return buf.getvalue()


def sizes(model) -> dict:
    """On-disk size of the weights: dense fp32 state_dict, the same file gzip-compressed, and a sparse
    format (every weight matrix stored as torch CSR: values fp32 + int64 column indices + row pointers;
    conv kernels reshaped to (out, in*k*k))."""
    sd = {k: v.detach().clone() for k, v in model.state_dict().items()}
    dense = state_dict_bytes(sd)
    sparse_sd = {}
    for k, v in sd.items():
        if v.dim() >= 2:
            sparse_sd[k] = v.reshape(v.shape[0], -1).to_sparse_csr()
        else:
            sparse_sd[k] = v
    sparse = state_dict_bytes(sparse_sd)
    return {"dense_kb": len(dense) / 1024, "gzip_kb": len(gzip.compress(dense, 9)) / 1024,
            "sparse_csr_kb": len(sparse) / 1024}


# ---------------------------------------------------------------------------------------------- energy
def measure_energy(fn, label: str) -> dict:
    """Energy of running fn(), estimated with CodeCarbon (offline mode, country TUR). On a laptop without
    a hardware power interface CodeCarbon estimates CPU power from the CPU's TDP, so the result is an
    estimate. If CodeCarbon cannot start, the estimate falls back to time x 15 W (stated in the output)."""
    tracker = None
    try:
        from codecarbon import OfflineEmissionsTracker

        tracker = OfflineEmissionsTracker(country_iso_code="TUR", measure_power_secs=1, save_to_file=False,
                                          log_level="error", project_name=f"lab07-{label}")
        tracker.start()
    except Exception as e:  # CodeCarbon not usable here
        tracker, err = None, f"{type(e).__name__}: {e}"
    t0 = time.perf_counter()
    try:
        fn()
    finally:
        secs = time.perf_counter() - t0
        emissions = tracker.stop() if tracker is not None else None
    if tracker is not None and getattr(tracker, "final_emissions_data", None) is not None:
        d = tracker.final_emissions_data
        return {"label": label, "seconds": secs, "energy_kwh": float(d.energy_consumed),
                "cpu_energy_kwh": float(d.cpu_energy), "ram_energy_kwh": float(d.ram_energy),
                "emissions_kg": float(emissions or 0.0), "cpu_power_w": float(d.cpu_power),
                "ram_power_w": float(d.ram_power), "method": "CodeCarbon (offline, TUR grid)"}
    return {"label": label, "seconds": secs, "energy_kwh": secs * 15.0 / 3.6e6, "cpu_energy_kwh": None,
            "ram_energy_kwh": None, "emissions_kg": None, "cpu_power_w": 15.0, "ram_power_w": None,
            "method": f"fallback: time x 15 W ({err if tracker is None else 'no CodeCarbon data'})"}
