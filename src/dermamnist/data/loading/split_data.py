from pathlib import Path

import numpy as np
from pydantic import BaseModel, ConfigDict

SPLITS = ("train", "val", "test")


class SplitData(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    images: np.ndarray
    labels: np.ndarray
    sources: np.ndarray


def load_splits(path: str | Path, splits: tuple[str, ...] = SPLITS) -> dict[str, SplitData]:
    with np.load(path) as z:
        return {s: SplitData(images=z[f"{s}_images"], labels=z[f"{s}_labels"], sources=z[f"{s}_sources"])
                for s in splits}
