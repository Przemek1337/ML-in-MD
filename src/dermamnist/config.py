"""Config eksperymentu: base.yaml <- plik eksperymentu <- nadpisania z linii poleceń.

Wartości domyślne są tylko w configs/base.yaml; dataclassy niżej pilnują, żeby
w YAML-u nie było literówek (nieznany klucz = błąd) i dają podpowiedzi w IDE.
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

import yaml


@dataclass
class DataConfig:
    root: str
    size: int
    variant: str
    norm: str
    num_workers: int


@dataclass
class AugmentConfig:
    crop_scale: list
    crop_ratio: list
    brightness: float
    contrast: float
    saturation: float


@dataclass
class TrainConfig:
    pretrained: bool
    epochs: int
    batch_size: int
    lr_head: float
    lr_backbone: float
    weight_decay: float
    warmup_epochs: int
    patience: int
    select_metric: str
    imbalance: str
    amp: bool


@dataclass
class Config:
    name: str
    models: list
    seeds: list
    data: DataConfig
    augment: AugmentConfig
    train: TrainConfig
    output_dir: str
    results_csv: str

    def to_dict(self) -> dict:
        return asdict(self)


SECTIONS = {"data": DataConfig, "augment": AugmentConfig, "train": TrainConfig}


def load_config(path: str | Path, overrides: Iterable[str] = ()) -> Config:
    """Wczytuje eksperyment (razem z jego `base`) i nakłada nadpisania 'klucz.podklucz=wartość'."""
    raw = _read_with_base(Path(path))
    for item in overrides:
        _apply_override(raw, item)
    return config_from_dict(raw)


def config_from_dict(raw: dict) -> Config:
    raw = copy.deepcopy(raw)
    try:
        for key, cls in SECTIONS.items():
            raw[key] = cls(**raw[key])
        return Config(**raw)
    except TypeError as e:
        raise ValueError(f"błędny config: {e}") from None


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
    """'train.epochs=2' albo 'models=[resnet18]' - wartość parsowana jak YAML."""
    key, sep, value = item.partition("=")
    if not sep:
        raise ValueError(f"nadpisanie {item!r} musi mieć postać klucz=wartość")
    *parents, leaf = key.split(".")
    node = raw
    for part in parents:
        if part not in node:
            raise ValueError(f"nieznany klucz {key!r}")
        node = node[part]
    if leaf not in node:
        raise ValueError(f"nieznany klucz {key!r}")
    node[leaf] = yaml.safe_load(value)
