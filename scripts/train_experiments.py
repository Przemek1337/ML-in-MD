import argparse
import os
from pathlib import Path

from dermamnist.config.loading.experiment_loader import load_experiment
from dermamnist.project_paths import EXPERIMENTS_DIR, REPO_ROOT
from dermamnist.training.experiment_runner import run_experiment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("configs", nargs="*", type=Path)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--set", nargs="+", default=[], metavar="KLUCZ=WARTOŚĆ")
    args = parser.parse_args()

    paths = sorted(EXPERIMENTS_DIR.glob("*.yaml")) if args.all else [p.resolve() for p in args.configs]
    if not paths:
        parser.error("podaj plik eksperymentu albo --all")
    os.chdir(REPO_ROOT)
    configs = [load_experiment(p, args.set) for p in paths]
    for cfg in configs:
        run_experiment(cfg)


if __name__ == "__main__":
    main()
