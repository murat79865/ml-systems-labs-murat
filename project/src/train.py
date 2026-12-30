"""Step 2 - train the float32 baseline CNN with the config-driven pipeline from Lab 6.

Seeded, class-weighted cross-entropy (inverse class frequency, against the ~10x imbalance), Adam with a
cosine learning-rate schedule, light augmentation. After every epoch the validation accuracy and macro F1
are measured; the epoch with the best validation macro F1 is kept (the test set is not used here).
Every run is also logged to a local MLflow store when MLflow is installed.

Usage (from the repo root): python project/src/train.py [--set epochs=5 optimizer.lr=0.002]
Outputs: results/models/baseline_fp32.pt, results/training_log.csv, results/train_summary.json
"""

from __future__ import annotations

import argparse
import time

import torch
from torch import nn

from common import (MODELS_DIR, NUM_CLASSES, RESULTS_DIR, build_model, flatten, get_data, load_config, loader,
                    n_params, predict, repo_path, scores, set_seeds, write_csv, write_json)


def class_weights(counts: list[int]) -> torch.Tensor:
    c = torch.tensor(counts, dtype=torch.float32)
    w = c.sum() / (NUM_CLASSES * c.clamp(min=1))
    return w / w.mean()


def train_epochs(model, data: dict, cfg: dict, epochs: int, lr: float, log_prefix: str = "") -> list[dict]:
    """Train `model` in place; keep the weights of the epoch with the best validation macro F1."""
    weights = class_weights(data["class_counts_train"]) if cfg["loss"]["class_weighted"] else None
    criterion = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=cfg["optimizer"]["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs) if cfg["scheduler"]["name"] == "cosine" else None
    train_loader = loader(data["train"], cfg["data"]["batch_size"], shuffle=True, seed=cfg["seed"],
                          num_workers=cfg["data"]["num_workers"])
    history, best_f1, best_state = [], -1.0, None
    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        loss_sum, correct, seen = 0.0, 0, 0
        for x, y in train_loader:
            opt.zero_grad(set_to_none=True)
            out = model(x)
            loss = criterion(out, y)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(y)
            correct += (out.argmax(1) == y).sum().item()
            seen += len(y)
        epoch_s = time.perf_counter() - t0
        lr_now = opt.param_groups[0]["lr"]
        if sched is not None:
            sched.step()
        yv, pv = predict(model, data["val"])
        val = scores(yv, pv)
        row = {"epoch": epoch, "train_loss": round(loss_sum / seen, 5), "train_acc": round(correct / seen, 5),
               "val_acc": round(val["accuracy"], 5), "val_macro_f1": round(val["macro_f1"], 5),
               "lr": lr_now, "epoch_s": round(epoch_s, 2), "samples_per_s": round(seen / epoch_s, 1)}
        history.append(row)
        print(f"{log_prefix}epoch {epoch:>2}/{epochs}: loss {row['train_loss']:.4f}  train acc {row['train_acc']:.4f}  "
              f"val acc {row['val_acc']:.4f}  val macro F1 {row['val_macro_f1']:.4f}  ({epoch_s:.1f} s)", flush=True)
        if val["macro_f1"] > best_f1:
            best_f1 = val["macro_f1"]
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    return history


def log_mlflow(cfg: dict, history: list[dict], summary: dict, model_path) -> str | None:
    try:
        import mlflow
    except Exception:
        print("MLflow not installed - run not logged to MLflow (results are still in results/).")
        return None
    try:
        mlflow.set_tracking_uri(repo_path(cfg["mlflow"]["tracking_dir"]).resolve().as_uri())
        mlflow.set_experiment(cfg["mlflow"]["experiment"])
        with mlflow.start_run(run_name=cfg["run_name"]) as run:
            mlflow.log_params({k: str(v) for k, v in flatten(cfg).items()})
            for row in history:
                mlflow.log_metrics({k: float(v) for k, v in row.items() if k != "epoch"}, step=row["epoch"])
            mlflow.log_metrics({k: float(v) for k, v in summary.items() if isinstance(v, (int, float))})
            mlflow.log_artifact(str(model_path))
            return run.info.run_id
    except Exception as exc:  # MLflow problems must never break the training run
        print(f"MLflow logging skipped: {exc}")
        return None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. epochs=5")
    args = ap.parse_args()
    cfg = load_config(overrides=args.set)
    set_seeds(cfg["seed"])
    data = get_data(cfg)
    model = build_model(cfg)
    print(f"TrafficCNN: {n_params(model):,} parameters; train {len(data['train'])} / val {len(data['val'])} "
          f"/ test {len(data['test'])} images", flush=True)

    t0 = time.perf_counter()
    history = train_epochs(model, data, cfg, cfg["epochs"], cfg["optimizer"]["lr"])
    train_s = time.perf_counter() - t0

    path = MODELS_DIR / "baseline_fp32.pt"
    torch.save(model.state_dict(), path)
    best = max(history, key=lambda r: r["val_macro_f1"])
    summary = {"params": n_params(model), "epochs": cfg["epochs"], "best_epoch": best["epoch"],
               "best_val_acc": best["val_acc"], "best_val_macro_f1": best["val_macro_f1"],
               "train_time_s": round(train_s, 1), "mean": data["mean"], "std": data["std"]}
    summary["mlflow_run_id"] = log_mlflow(cfg, history, summary, path)
    write_csv(RESULTS_DIR / "training_log.csv", history)
    write_json(RESULTS_DIR / "train_summary.json", summary)
    print(f"best epoch {best['epoch']}: val macro F1 {best['val_macro_f1']:.4f}; saved {path.name}; "
          f"training time {train_s / 60:.1f} min")


if __name__ == "__main__":
    main()
