from functools import cache

from dermamnist.config.loading.yaml_reader import read_yaml
from dermamnist.config.schemas.dataset_settings import DatasetSettings
from dermamnist.config.schemas.model_registry import ModelRegistry
from dermamnist.project_paths import DATASET_SETTINGS_FILE, MODEL_REGISTRY_FILE


@cache
def dataset_settings() -> DatasetSettings:
    return DatasetSettings.model_validate(read_yaml(DATASET_SETTINGS_FILE))


@cache
def model_registry() -> ModelRegistry:
    return ModelRegistry.model_validate(read_yaml(MODEL_REGISTRY_FILE))
