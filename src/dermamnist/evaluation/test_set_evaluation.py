import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from dermamnist.config.loading.experiment_loader import load_run_config
from dermamnist.config.loading.settings_loader import dataset_settings
from dermamnist.data.acquisition.lesion_split_builder import prepare_split
from dermamnist.data.loading.dataloader_factory import make_loader
from dermamnist.data.loading.split_data import load_splits
from dermamnist.evaluation.classification_metrics import compute_metrics
from dermamnist.evaluation.inference import predict
from dermamnist.evaluation.source_breakdown import metrics_by_source
from dermamnist.models.model_factory import build_model
from dermamnist.runtime.device import get_device, use_amp
from dermamnist.tracking.results_table import upsert_row


def evaluate_run_on_test(run_dir: Path) -> dict[str, float]:
    cfg = load_run_config(run_dir)
    checkpoint = torch.load(run_dir / "best.pt", map_location="cpu")
    device = get_device()
    model = build_model(checkpoint["model"], dataset_settings().num_classes, pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)

    test = load_splits(prepare_split(cfg.data.root, cfg.data.variant, cfg.data.size), ("test",))["test"]
    y, logits = predict(model, make_loader(test, cfg, train=False), device, use_amp(cfg.train.amp, device))
    probs = torch.softmax(logits, dim=1).numpy()

    metrics = compute_metrics(y, probs)
    (run_dir / "test_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    pd.DataFrame(metrics_by_source(y, probs, test.sources)).T.to_csv(run_dir / "test_by_source.csv")
    np.savez(run_dir / "test_predictions.npz", y_true=y, probs=probs, sources=test.sources)
    row = {"experiment": cfg.name, "model": checkpoint["model"], "run_dir": run_dir.as_posix(),
           "best_epoch": checkpoint["epoch"], **{f"test_{k}": v for k, v in metrics.items()}}
    upsert_row(cfg.test_results_csv, row, key=["run_dir"])
    return metrics
