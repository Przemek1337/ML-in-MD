from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator

from dermamnist.config.base import StrictModel
from dermamnist.config.dataset import dataset_settings
from dermamnist.config.models import models_settings


class DataConfig(StrictModel):
    root: Path
    size: int = Field(gt=0)
    variant: Literal["raw", "shades_of_gray"]
    norm: str
    num_workers: int = Field(ge=0)

    @field_validator("norm")
    @classmethod
    def known_norm(cls, norm: str) -> str:
        available = dataset_settings().normalization
        if norm not in available:
            raise ValueError(f"nieznana normalizacja {norm!r}; dostępne: {', '.join(available)}")
        return norm


class AugmentConfig(StrictModel):
    crop_scale: tuple[float, float]
    crop_ratio: tuple[float, float]
    brightness: float = Field(ge=0)
    contrast: float = Field(ge=0)
    saturation: float = Field(ge=0)


class TrainConfig(StrictModel):
    pretrained: bool
    epochs: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    lr_head: float = Field(gt=0)
    lr_backbone: float = Field(gt=0)
    weight_decay: float = Field(ge=0)
    warmup_epochs: int = Field(ge=0)
    patience: int = Field(gt=0)
    select_metric: Literal["macro_f1", "balanced_accuracy", "accuracy", "auc"]
    imbalance: Literal["weighted_loss", "sampler", "focal", "none"]
    amp: bool


class ExperimentConfig(StrictModel):
    name: str
    models: list[str] = Field(min_length=1)
    seeds: list[int] = Field(min_length=1)
    data: DataConfig
    augment: AugmentConfig
    train: TrainConfig
    output_dir: Path
    results_csv: Path
    test_results_csv: Path

    @field_validator("models")
    @classmethod
    def known_models(cls, models: list[str]) -> list[str]:
        available = models_settings().heads
        unknown = sorted(set(models) - set(available))
        if unknown:
            raise ValueError(f"nieznane modele {unknown}; dostępne: {', '.join(available)}")
        return models
