import copy
from pathlib import Path
from typing import Iterable, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator

from dermamnist.models import HEADS


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DataConfig(StrictModel):
    root: Path
    size: int = Field(gt=0)
    variant: Literal["raw", "shades_of_gray"]
    norm: Literal["imagenet", "dataset"]
    num_workers: int = Field(ge=0)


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


class Config(StrictModel):
    name: str
    models: list[str] = Field(min_length=1)
    seeds: list[int] = Field(min_length=1)
    data: DataConfig
    augment: AugmentConfig
    train: TrainConfig
    output_dir: Path
    results_csv: Path

    @field_validator("models")
    @classmethod
    def known_models(cls, models: list[str]) -> list[str]:
        unknown = sorted(set(models) - set(HEADS))
        if unknown:
            raise ValueError(f"nieznane modele {unknown}; dostępne: {', '.join(HEADS)}")
        return models


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> Config:
    raw = _read_with_base(Path(path))
    for item in overrides:
        _apply_override(raw, item)
    return Config.model_validate(raw)


def _read_with_base(path: Path) -> dict:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    base = raw.pop("base", None)
    if base is None:
        return raw
    return _merge(_read_with_base(path.parent / base), raw)


def _merge(base: dict, update: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = _merge(out[key], value)
        else:
            out[key] = value
    return out


def _apply_override(raw: dict, item: str) -> None:
    key, sep, value = item.partition("=")
    if not sep:
        raise ValueError(f"nadpisanie {item!r} musi mieć postać klucz=wartość")
    *parents, leaf = key.split(".")
    node = raw
    for part in parents:
        node = node.setdefault(part, {})
    node[leaf] = yaml.safe_load(value)
