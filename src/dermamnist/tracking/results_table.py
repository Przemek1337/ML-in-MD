from pathlib import Path

import pandas as pd


def upsert_row(csv_path: str | Path, row: dict, key: list[str]) -> None:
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
