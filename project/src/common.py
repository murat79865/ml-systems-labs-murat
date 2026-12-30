"""Shared helpers for the individual project: paths, YAML config, seeds, GTSRB data, model, metrics, timing.

Data path: torchvision.datasets.GTSRB is downloaded once into data/ (git-ignored). Because the raw images
are PPM files of different sizes (15x15 to 250x250), every image is resized to 32 x 32 RGB once and cached
as a uint8 tensor file (data/gtsrb_32.pt). All steps then read the cache, so an epoch does not decode
images again and every step sees exactly the same pixels.
"""

from __future__ import annotations

import copy
import csv
import json
import os
import platform
import random
import statistics
import time
from pathlib import Path

import numpy as np
import yaml

PROJECT_DIR = Path(__file__).resolve().parents[1]
REPO_DIR = PROJECT_DIR.parent
RESULTS_DIR = PROJECT_DIR / "results"
MODELS_DIR = RESULTS_DIR / "models"
BASE_CONFIG = PROJECT_DIR / "configs" / "base.yaml"
for d in (RESULTS_DIR, MODELS_DIR):
    d.mkdir(parents=True, exist_ok=True)

# Official GTSRB class names (ClassId 0-42).
CLASS_NAMES = [
    "Speed limit 20", "Speed limit 30", "Speed limit 50", "Speed limit 60", "Speed limit 70",
    "Speed limit 80", "End of speed limit 80", "Speed limit 100", "Speed limit 120", "No passing",
    "No passing for trucks", "Right-of-way at next intersection", "Priority road", "Yield", "Stop",
    "No vehicles", "Trucks prohibited", "No entry", "General caution", "Dangerous curve left",
    "Dangerous curve right", "Double curve", "Bumpy road", "Slippery road", "Road narrows on the right",
    "Road work", "Traffic signals", "Pedestrians", "Children crossing", "Bicycles crossing",
    "Beware of ice/snow", "Wild animals crossing", "End of all limits", "Turn right ahead",
    "Turn left ahead", "Ahead only", "Go straight or right", "Go straight or left", "Keep right",
    "Keep left", "Roundabout mandatory", "End of no passing", "End of no passing for trucks",
]
NUM_CLASSES = len(CLASS_NAMES)


# ---------------------------------------------------------------------------------------------- config
def load_config(path: Path = BASE_CONFIG, overrides: list[str] | None = None) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    for item in overrides or []:
        key, value = item.split("=", 1)
        node = cfg
        parts = key.split(".")
        for p in parts[:-1]:
            node = node[p]
        if parts[-1] not in node:
            raise KeyError(f"unknown config key: {key}")
        node[parts[-1]] = yaml.safe_load(value)
    return cfg


def repo_path(p: str) -> Path:
    q = Path(p)
    return q if q.is_absolute() else REPO_DIR / q


def flatten(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict):
            out.update(flatten(v, key + "."))
        else:
            out[key] = v
    return out


# ---------------------------------------------------------------------------------------------- seeds
def set_seeds(seed: int = 42) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------------------------- data
def cache_path(cfg: dict) -> Path:
    return repo_path(cfg["data"]["root"]) / f"gtsrb_{cfg['data']['image_size']}.pt"


def build_cache(cfg: dict) -> Path:
    """Download GTSRB with torchvision (if needed), resize to image_size, store uint8 tensors."""
    import torch
    from torch.utils.data import DataLoader
    from torchvision import datasets, transforms

    out = cache_path(cfg)
    if out.exists():
        return out
    size = cfg["data"]["image_size"]
    root = repo_path(cfg["data"]["root"])
    root.mkdir(parents=True, exist_ok=True)
    tf = transforms.Compose([transforms.Resize((size, size), antialias=True), transforms.PILToTensor()])
    tensors = {}
    for split in ("train", "test"):
        ds = datasets.GTSRB(root=str(root), split=split, download=True, transform=tf)
        xs, ys = [], []
        t0 = time.perf_counter()
        for x, y in DataLoader(ds, batch_size=512, shuffle=False, num_workers=0):
            xs.append(x)
            ys.append(y)
        tensors[f"x_{split}"] = torch.cat(xs).to(torch.uint8)
        tensors[f"y_{split}"] = torch.cat(ys).to(torch.int64)
        print(f"cached {split}: {tuple(tensors[f'x_{split}'].shape)} in {time.perf_counter() - t0:.1f} s", flush=True)
    torch.save(tensors, out)
    return out


def load_cache(cfg: dict) -> dict:
    import torch

    path = build_cache(cfg)
    return torch.load(path, map_location="cpu")


def split_indices(y_train, cfg: dict):
    """Stratified train/validation split of the official training split (seed from the config)."""
    from sklearn.model_selection import train_test_split

    idx = np.arange(len(y_train))
    tr, va = train_test_split(idx, test_size=cfg["data"]["val_fraction"], stratify=np.asarray(y_train),
                              random_state=cfg["seed"])
    return np.sort(tr), np.sort(va)


def channel_stats(x_uint8) -> tuple[list[float], list[float]]:
    """Per-channel mean and std of uint8 images (N, 3, H, W), computed in chunks to keep memory low."""
    import torch

    n_pix = 0
    s = torch.zeros(3, dtype=torch.float64)
    s2 = torch.zeros(3, dtype=torch.float64)
    for i in range(0, len(x_uint8), 4096):
        x = x_uint8[i:i + 4096].to(torch.float64) / 255.0
        s += x.sum(dim=(0, 2, 3))
        s2 += (x * x).sum(dim=(0, 2, 3))
        n_pix += x.shape[0] * x.shape[2] * x.shape[3]
    mean = s / n_pix
    std = (s2 / n_pix - mean * mean).sqrt()
    return [round(float(v), 4) for v in mean], [round(float(v), 4) for v in std]


class ImageTensorDataset:
    """uint8 image tensor + labels -> normalised float tensors, with optional per-sample augmentation."""

    def __init__(self, x_uint8, y, mean, std, transform=None):
        import torch

        self.x = x_uint8
        self.y = y
        self.mean = torch.tensor(mean).view(3, 1, 1)
        self.std = torch.tensor(std).view(3, 1, 1)
        self.transform = transform

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, i):
        img = self.x[i].float() / 255.0
        if self.transform is not None:
            img = self.transform(img)
        return (img - self.mean) / self.std, self.y[i]


def train_augmentation():
    from torchvision import transforms

    # No horizontal flips: they change the meaning of signs such as "Turn left ahead" / "Keep right".
    return transforms.Compose([
        transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.ColorJitter(brightness=0.3, contrast=0.3),
    ])


def get_data(cfg: dict) -> dict:
    """Return the train / val / test datasets, the split indices and the normalisation statistics."""
    import torch

    c = load_cache(cfg)
    tr, va = split_indices(c["y_train"], cfg)
    x_tr, y_tr = c["x_train"][tr], c["y_train"][tr]
    x_va, y_va = c["x_train"][va], c["y_train"][va]
    mean, std = channel_stats(x_tr)
    aug = train_augmentation() if cfg["data"].get("augment", True) else None
    return {
        "train": ImageTensorDataset(x_tr, y_tr, mean, std, aug),
        "train_plain": ImageTensorDataset(x_tr, y_tr, mean, std, None),
        "val": ImageTensorDataset(x_va, y_va, mean, std, None),
        "test": ImageTensorDataset(c["x_test"], c["y_test"], mean, std, None),
        "train_idx": tr, "val_idx": va, "mean": mean, "std": std,
        "y_train_full": c["y_train"], "y_test": c["y_test"],
        "class_counts_train": torch.bincount(y_tr, minlength=NUM_CLASSES).tolist(),
    }


def loader(ds, batch_size: int, shuffle: bool = False, seed: int = 42, num_workers: int = 0):
    import torch
    from torch.utils.data import DataLoader

    g = torch.Generator().manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=g if shuffle else None,
                      num_workers=num_workers)


# ---------------------------------------------------------------------------------------------- model
def build_model(cfg: dict | None = None, channels=None, hidden: int | None = None, dropout: float | None = None):
    """TrafficCNN with QuantStub/DeQuantStub so the same class serves float32 and eager-mode INT8."""
    import torch
    from torch import nn
    from torch.ao.quantization import DeQuantStub, QuantStub

    m = (cfg or {}).get("model", {})
    ch = list(channels or m.get("channels", [32, 32, 64, 64, 128]))
    hid = hidden or m.get("hidden", 256)
    p = m.get("dropout", 0.3) if dropout is None else dropout
    size = (cfg or {}).get("data", {}).get("image_size", 32)

    class TrafficCNN(nn.Module):
        def __init__(self):
            super().__init__()
            self.channels, self.hidden = ch, hid
            self.quant = QuantStub()
            # block 1: 32 x 32
            self.conv1, self.bn1, self.relu1 = nn.Conv2d(3, ch[0], 3, padding=1, bias=False), nn.BatchNorm2d(ch[0]), nn.ReLU()
            self.conv2, self.bn2, self.relu2 = nn.Conv2d(ch[0], ch[1], 3, padding=1, bias=False), nn.BatchNorm2d(ch[1]), nn.ReLU()
            self.pool1 = nn.MaxPool2d(2)
            # block 2: 16 x 16
            self.conv3, self.bn3, self.relu3 = nn.Conv2d(ch[1], ch[2], 3, padding=1, bias=False), nn.BatchNorm2d(ch[2]), nn.ReLU()
            self.conv4, self.bn4, self.relu4 = nn.Conv2d(ch[2], ch[3], 3, padding=1, bias=False), nn.BatchNorm2d(ch[3]), nn.ReLU()
            self.pool2 = nn.MaxPool2d(2)
            # block 3: 8 x 8
            self.conv5, self.bn5, self.relu5 = nn.Conv2d(ch[3], ch[4], 3, padding=1, bias=False), nn.BatchNorm2d(ch[4]), nn.ReLU()
            self.pool3 = nn.MaxPool2d(2)
            # head: 4 x 4 x ch[4]
            self.flatten = nn.Flatten()
            self.fc1 = nn.Linear(ch[4] * (size // 8) ** 2, hid)
            self.relu_fc = nn.ReLU()
            self.drop = nn.Dropout(p)
            self.fc2 = nn.Linear(hid, NUM_CLASSES)
            self.dequant = DeQuantStub()

        def forward(self, x):
            x = self.quant(x)
            x = self.pool1(self.relu2(self.bn2(self.conv2(self.relu1(self.bn1(self.conv1(x)))))))
            x = self.pool2(self.relu4(self.bn4(self.conv4(self.relu3(self.bn3(self.conv3(x)))))))
            x = self.pool3(self.relu5(self.bn5(self.conv5(x))))
            x = self.drop(self.relu_fc(self.fc1(self.flatten(x))))
            return self.dequant(self.fc2(x))

        @staticmethod
        def fuse_groups():
            return [["conv1", "bn1", "relu1"], ["conv2", "bn2", "relu2"], ["conv3", "bn3", "relu3"],
                    ["conv4", "bn4", "relu4"], ["conv5", "bn5", "relu5"], ["fc1", "relu_fc"]]

    torch.manual_seed((cfg or {}).get("seed", 42))
    return TrafficCNN()


def n_params(model) -> int:
    return sum(p.numel() for p in model.parameters())


# ---------------------------------------------------------------------------------------------- evaluation
def predict(model, ds, batch_size: int = 512):
    """Return (y_true, y_pred) numpy arrays for a dataset (model in eval mode, no gradients)."""
    import torch

    model.eval()
    ys, ps = [], []
    with torch.no_grad():
        for x, y in loader(ds, batch_size):
            ps.append(model(x).argmax(1))
            ys.append(y)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def scores(y_true, y_pred) -> dict:
    from sklearn.metrics import accuracy_score, f1_score

    return {"accuracy": float(accuracy_score(y_true, y_pred)),
            "macro_f1": float(f1_score(y_true, y_pred, average="macro", labels=list(range(NUM_CLASSES)),
                                       zero_division=0))}


# ---------------------------------------------------------------------------------------------- cost
def file_size_mb(model, path: Path) -> float:
    """Size on disk of the model's state_dict (float32 or packed INT8 weights), in MB (10^6 bytes)."""
    import torch

    torch.save(model.state_dict(), path)
    return os.path.getsize(path) / 1e6


def latency_ms(model, x1, warmup: int = 10, runs: int = 100) -> dict:
    """Single-image latency: eval mode, no_grad, warm-up calls discarded, then `runs` timed calls."""
    import torch

    model.eval()
    times = []
    with torch.no_grad():
        for _ in range(warmup):
            model(x1)
        for _ in range(runs):
            t0 = time.perf_counter()
            model(x1)
            times.append((time.perf_counter() - t0) * 1000)
    s = sorted(times)
    return {"median_ms": statistics.median(times), "p95_ms": s[int(0.95 * (len(s) - 1))],
            "min_ms": s[0], "max_ms": s[-1], "runs": runs, "warmup": warmup, "raw_ms": times}


# ---------------------------------------------------------------------------------------------- misc
def hardware_info() -> dict:
    import torch

    cpu = platform.processor() or "unknown"
    info = {"os": f"{platform.system()} {platform.release()}", "cpu": cpu, "logical_cpus": os.cpu_count(),
            "python": platform.python_version(), "torch": torch.__version__,
            "torch_threads": torch.get_num_threads(),
            "quantized_engine": torch.backends.quantized.engine}
    try:
        import psutil

        info["total_ram_gb"] = round(psutil.virtual_memory().total / 1024**3, 2)
    except ImportError:
        pass
    return info


def write_json(path: Path, obj) -> None:
    path.write_text(json.dumps(obj, indent=2, default=str), encoding="utf-8")


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_csv(path: Path, rows: list[dict]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def deepcopy(obj):
    return copy.deepcopy(obj)
