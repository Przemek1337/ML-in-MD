from functools import cache

from dermamnist.config.base import StrictModel, read_yaml
from dermamnist.paths import CONFIGS_DIR


class ModelsSettings(StrictModel):
    heads: dict[str, str]


@cache
def models_settings() -> ModelsSettings:
    return ModelsSettings.model_validate(read_yaml(CONFIGS_DIR / "models.yaml"))
