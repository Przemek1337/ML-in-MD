import copy
from pathlib import Path
from typing import Iterable

import yaml

from dermamnist.config.base import read_yaml
from dermamnist.config.experiment import ExperimentConfig


def load_experiment(path: str | Path, overrides: Iterable[str] = ()) -> ExperimentConfig:
    raw = _read_with_base(Path(path))
    for item in overrides:
        _apply_override(raw, item)
    return ExperimentConfig.model_validate(raw)


def _read_with_base(path: Path) -> dict:
    raw = read_yaml(path)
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
