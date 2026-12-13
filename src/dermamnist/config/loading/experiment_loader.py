from pathlib import Path
from typing import Iterable

from dermamnist.config.loading.yaml_reader import apply_override, read_yaml, read_yaml_with_base
from dermamnist.config.schemas.experiment_config import ExperimentConfig


def load_experiment(path: str | Path, overrides: Iterable[str] = ()) -> ExperimentConfig:
    raw = read_yaml_with_base(Path(path))
    for item in overrides:
        apply_override(raw, item)
    return ExperimentConfig.model_validate(raw)


def load_run_config(run_dir: Path) -> ExperimentConfig:
    return ExperimentConfig.model_validate(read_yaml(run_dir / "config.yaml"))
