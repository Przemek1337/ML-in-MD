from pathlib import Path

import numpy as np
import pandas as pd
import torch
from pydantic import BaseModel, ConfigDict
from torch.utils.data import Dataset

from dermamnist import CLASSES
from dermamnist.data.download import RAW_NPZ, download
from dermamnist.data.preprocessing import VARIANTS, resize_images

SPLITS = ("train", "val", "test")
SPLIT_CSV = Path(__file__).with_name("dermamnist_c_lesion_split.csv")


class SplitData(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    images: np.ndarray
    labels: np.ndarray
    sources: np.ndarray


def prepared_path(root: str | Path, variant: str, size: int) -> Path:
    return Path(root) / "processed" / f"lesion_split_{variant}_{size}.npz"


def prepare_split(root: str | Path, variant: str = "raw", size: int = 224, force: bool = False) -> Path:
    out = prepared_path(root, variant, size)
    if out.exists() and not force:
        return out

    raw = download(RAW_NPZ, Path(root) / "dermamnist_c")
    meta = pd.read_csv(SPLIT_CSV)
    print(f"przygotowanie {out.name} z {raw.name}")
    with np.load(raw) as z:
        images = np.concatenate([z[f"{s}_images"] for s in SPLITS])
        labels = np.concatenate([z[f"{s}_labels"].ravel() for s in SPLITS]).astype(np.int64)
    expected = meta["dx"].map({c: i for i, c in enumerate(CLASSES)}).to_numpy()
    if len(labels) != len(meta) or not (labels == expected).all():
        raise RuntimeError(f"{raw} nie zgadza się z {SPLIT_CSV.name}")

    images = VARIANTS[variant](images)
    if size != images.shape[1]:
        images = resize_images(images, size)

    arrays = {}
    for s in SPLITS:
        rows = meta.index[meta["split_new"] == s].to_numpy()
        rows = rows[np.argsort(meta.loc[rows, "npz_index"].to_numpy())]
        arrays[f"{s}_images"] = images[rows]
        arrays[f"{s}_labels"] = labels[rows]
        arrays[f"{s}_sources"] = meta.loc[rows, "dataset"].to_numpy(dtype=str)
        arrays[f"{s}_image_ids"] = meta.loc[rows, "image_id"].to_numpy(dtype=str)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.npz")
    np.savez(tmp, **arrays)
    tmp.replace(out)
    return out


def load_splits(path: str | Path, splits: tuple[str, ...] = SPLITS) -> dict[str, SplitData]:
    with np.load(path) as z:
        return {s: SplitData(images=z[f"{s}_images"], labels=z[f"{s}_labels"], sources=z[f"{s}_sources"])
                for s in splits}


class DermaDataset(Dataset):
    def __init__(self, data: SplitData, transform):
        self.data, self.transform = data, transform

    def __len__(self) -> int:
        return len(self.data.labels)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, int]:
        return self.transform(self.data.images[i]), int(self.data.labels[i])
