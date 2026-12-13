from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from pydantic import BaseModel, ConfigDict

from dermamnist.config import ExperimentConfig


class BestEpoch(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    epoch: int
    metrics: dict[str, float]
    probs: np.ndarray
    state_dict: dict


class RunSummary(BaseModel):
    best_epoch: int
    epochs_run: int
    minutes: float
    val: dict[str, float]

    def flat(self) -> dict:
        return {"best_epoch": self.best_epoch, "epochs_run": self.epochs_run, "minutes": self.minutes,
                **{f"val_{k}": v for k, v in self.val.items()}}


def save_config(run_dir: Path, cfg: ExperimentConfig) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "config.yaml").write_text(
        yaml.safe_dump(cfg.model_dump(mode="json"), allow_unicode=True, sort_keys=False), encoding="utf-8")


def save_run(run_dir: Path, model_name: str, history: list[dict], best: BestEpoch, y_val: np.ndarray,
             val_sources: np.ndarray, summary: RunSummary) -> None:
    pd.DataFrame(history).to_csv(run_dir / "history.csv", index=False)
    torch.save({"state_dict": best.state_dict, "model": model_name, "epoch": best.epoch}, run_dir / "best.pt")
    np.savez(run_dir / "val_predictions.npz", y_true=y_val, probs=best.probs, sources=val_sources)
    (run_dir / "metrics.json").write_text(summary.model_dump_json(indent=2), encoding="utf-8")


def load_run_config(run_dir: Path) -> ExperimentConfig:
    return ExperimentConfig.model_validate(yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8")))
