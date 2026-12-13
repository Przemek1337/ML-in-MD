import argparse
import os

from dermamnist.config.loading.experiment_loader import load_experiment
from dermamnist.data.acquisition.lesion_split_builder import prepare_split
from dermamnist.project_paths import EXPERIMENTS_DIR, REPO_ROOT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    os.chdir(REPO_ROOT)
    configs = [load_experiment(p) for p in sorted(EXPERIMENTS_DIR.glob("*.yaml"))]
    for root, variant, size in sorted({(c.data.root, c.data.variant, c.data.size) for c in configs}):
        print(prepare_split(root, variant, size, force=args.force))


if __name__ == "__main__":
    main()
