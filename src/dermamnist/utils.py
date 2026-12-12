from __future__ import annotations

import random
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def upsert_row(csv_path: str | Path, row: dict, key: list[str]) -> None:
    """Dopisuje wiersz do CSV; wiersz o tym samym kluczu (np. eksperyment, model, seed) zastępuje stary."""
    csv_path = Path(csv_path)
    new = pd.DataFrame([row])
    if csv_path.exists():
        old = pd.read_csv(csv_path)
        if set(key) <= set(old.columns):
            same = (old[key].astype(str) == new[key].astype(str).iloc[0]).all(axis=1)
        else:
            same = pd.Series(False, index=old.index)
        new = pd.concat([old[~same], new], ignore_index=True)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(csv_path, index=False)


def git_commit() -> str:
    """Skrót bieżącego commita (z '-dirty', gdy są niezacommitowane zmiany); '' poza repo."""
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return ""
