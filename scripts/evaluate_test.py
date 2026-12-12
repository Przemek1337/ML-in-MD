"""Ocena na zbiorze testowym - raz, na końcu projektu, tylko dla wybranych przebiegów.

    python scripts/evaluate_test.py runs/e1_baseline/convnext_tiny_seed0 runs/e1_baseline/convnext_tiny_seed1 ...

Po wynikach testu nic już nie stroimy - inaczej test przestaje być niezależny.
Zapisuje w katalogu przebiegu test_metrics.json, test_by_source.csv i test_predictions.npz,
a wiersz do results/test_results.csv.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

from dermamnist import NUM_CLASSES
from dermamnist.config import config_from_dict
from dermamnist.data.dataset import load_splits, prepare_split
from dermamnist.evaluation.metrics import compute_metrics, metrics_by_source
from dermamnist.models import build_model
from dermamnist.training.trainer import make_loader, predict
from dermamnist.utils import get_device, upsert_row

TEST_CSV = Path("results/test_results.csv")


def evaluate_run(run_dir: Path) -> dict:
    cfg = config_from_dict(yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8")))
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu")
    device = get_device()
    model = build_model(ckpt["model"], NUM_CLASSES, pretrained=False)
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
    upsert_row(TEST_CSV, row, key=["run_dir"])
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dirs", nargs="+", type=Path)
    args = parser.parse_args()
    for run_dir in args.run_dirs:
        m = evaluate_run(run_dir)
        print(f"{run_dir}: test macro-F1 {m['macro_f1']:.3f} | bal. acc {m['balanced_accuracy']:.3f} "
              f"| recall mel {m['recall_mel']:.3f}")


if __name__ == "__main__":
    main()
