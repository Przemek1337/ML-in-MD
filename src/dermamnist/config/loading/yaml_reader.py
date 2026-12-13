import copy
from pathlib import Path

import yaml


def read_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def read_yaml_with_base(path: Path) -> dict:
    raw = read_yaml(path)
    base = raw.pop("base", None)
    if base is None:
        return raw
    return deep_merge(read_yaml_with_base(path.parent / base), raw)


def deep_merge(base: dict, update: dict) -> dict:
    out = copy.deepcopy(base)
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = value
    return out


def apply_override(raw: dict, item: str) -> None:
    key, sep, value = item.partition("=")
    if not sep:
        raise ValueError(f"nadpisanie {item!r} musi mieć postać klucz=wartość")
    *parents, leaf = key.split(".")
    node = raw
    for part in parents:
        node = node.setdefault(part, {})
    node[leaf] = yaml.safe_load(value)
