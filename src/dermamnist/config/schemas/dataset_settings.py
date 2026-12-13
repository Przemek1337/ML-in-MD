from pathlib import Path

from pydantic import model_validator

from dermamnist.config.schemas.strict_model import StrictModel
from dermamnist.project_paths import REPO_ROOT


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
