from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_DIR = REPO_ROOT / "configs"
EXPERIMENTS_DIR = CONFIGS_DIR / "experiments"
DATASET_SETTINGS_FILE = CONFIGS_DIR / "dataset.yaml"
MODEL_REGISTRY_FILE = CONFIGS_DIR / "models.yaml"
