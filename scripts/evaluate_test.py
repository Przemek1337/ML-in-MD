import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dermamnist.config import dataset_settings
from dermamnist.data.loaders import make_loader
from dermamnist.data.split import load_splits, prepare_split
from dermamnist.evaluation.metrics import compute_metrics, metrics_by_source
from dermamnist.models import build_model
from dermamnist.paths import REPO_ROOT
from dermamnist.training.artifacts import load_run_config
from dermamnist.training.loop import predict
from dermamnist.utils.reproducibility import get_device
from dermamnist.utils.results import upsert_row


def evaluate_run(run_dir: Path) -> dict:
    cfg = load_run_config(run_dir)
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu")
    device = get_device()
    model = build_model(ckpt["model"], dataset_settings().num_classes, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)

    test = load_splits(prepare_split(cfg.data.root, cfg.data.variant, cfg.data.size), ("test",))["test"]
    y, logits = predict(model, make_loader(test, cfg, train=False), device, amp=cfg.train.amp and device.type == "cuda")
    probs = torch.softmax(logits, dim=1).numpy()

    metrics = compute_metrics(y, probs)
    (run_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(metrics_by_source(y, probs, test.sources)).T.to_csv(run_dir / "test_by_source.csv")
    np.savez(run_dir / "test_predictions.npz", y_true=y, probs=probs, sources=test.sources)
    row = {"experiment": cfg.name, "model": ckpt["model"], "run_dir": run_dir.as_posix(), "best_epoch": ckpt["epoch"],
           **{f"test_{k}": v for k, v in metrics.items()}}
    upsert_row(cfg.test_results_csv, row, key=["run_dir"])
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="+", type=Path)
    args = parser.parse_args()
    run_dirs = [p.resolve() for p in args.run_dirs]
    os.chdir(REPO_ROOT)
    for run_dir in run_dirs:
        m = evaluate_run(run_dir)
        print(f"{run_dir}: test macro-F1 {m['macro_f1']:.3f} | bal. acc {m['balanced_accuracy']:.3f} "
              f"| recall mel {m['recall_mel']:.3f}")


if __name__ == "__main__":
    main()
