from functools import cache
from pathlib import Path

from pydantic import model_validator

from dermamnist.config.base import StrictModel, read_yaml
from dermamnist.paths import CONFIGS_DIR, REPO_ROOT


class SourceSettings(StrictModel):
    url: str
    filename: str
    dir: str

    @property
    def download_url(self) -> str:
        return self.url.format(filename=self.filename)


class Normalization(StrictModel):
    mean: tuple[float, float, float]
    std: tuple[float, float, float]


class DatasetSettings(StrictModel):
    source: SourceSettings
    split_csv: Path
    classes: list[str]
    malignant: list[str]
    normalization: dict[str, Normalization]

    @model_validator(mode="after")
    def malignant_are_classes(self) -> "DatasetSettings":
        unknown = sorted(set(self.malignant) - set(self.classes))
        if unknown:
            raise ValueError(f"klasy złośliwe spoza listy klas: {unknown}")
        return self

    @property
    def num_classes(self) -> int:
        return len(self.classes)

    @property
    def malignant_ids(self) -> list[int]:
        return [self.classes.index(c) for c in self.malignant]

    @property
    def split_csv_path(self) -> Path:
        return REPO_ROOT / self.split_csv


@cache
def dataset_settings() -> DatasetSettings:
    return DatasetSettings.model_validate(read_yaml(CONFIGS_DIR / "dataset.yaml"))
