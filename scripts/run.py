"""Runner eksperymentów: każda para (model, seed) z configu, wyniki w runs/ i results/results.csv.

    python scripts/run.py configs/experiments/e1_baseline.yaml
    python scripts/run.py configs/experiments/e1_baseline.yaml --set train.epochs=1 models=[resnet18] seeds=[0]
    python scripts/run.py --all

Przebieg z gotowym metrics.json jest pomijany, więc przerwany eksperyment wznawia się od miejsca przerwania.
Dane i wagi pobierają się same. Zbiór testowy: tylko scripts/evaluate_test.py.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from dermamnist.config import Config, load_config
from dermamnist.data.dataset import load_splits, prepare_split
from dermamnist.training.trainer import train_run
from dermamnist.utils import git_commit, upsert_row

EXPERIMENTS_DIR = Path("configs/experiments")


def run_experiment(cfg: Config) -> None:
    runs = [(m, s) for m in cfg.models for s in cfg.seeds]
    print(f"== {cfg.name}: {len(cfg.models)} modeli × {len(cfg.seeds)} seedy = {len(runs)} przebiegów")
    splits = None
    for model_name, seed in runs:
        run_dir = Path(cfg.output_dir) / cfg.name / f"{model_name}_seed{seed}"
        if (run_dir / "metrics.json").exists():
            print(f"pomijam {run_dir} (gotowy)")
            continue
        if splits is None:  # wczytywane dopiero, gdy jest co trenować
            splits = load_splits(prepare_split(cfg.data.root, cfg.data.variant, cfg.data.size), ("train", "val"))
        summary = train_run(cfg, model_name, seed, splits, run_dir)
        row = {"experiment": cfg.name, "model": model_name, "seed": seed, **summary,
               "size": cfg.data.size, "variant": cfg.data.variant, "imbalance": cfg.train.imbalance,
               "git_commit": git_commit(), "finished_at": time.strftime("%Y-%m-%d %H:%M")}
        upsert_row(cfg.results_csv, row, key=["experiment", "model", "seed"])
        print(f"gotowe: {run_dir} | " + json.dumps({k: round(v, 3) for k, v in summary.items()
                                                    if k in ("val_macro_f1", "val_balanced_accuracy", "minutes")}))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("configs", nargs="*", type=Path, help="pliki eksperymentów")
    parser.add_argument("--all", action="store_true", help=f"wszystkie eksperymenty z {EXPERIMENTS_DIR}")
    parser.add_argument("--set", nargs="+", default=[], metavar="KLUCZ=WARTOŚĆ", help="nadpisania configu")
    args = parser.parse_args()

    paths = sorted(EXPERIMENTS_DIR.glob("*.yaml")) if args.all else args.configs
    if not paths:
        parser.error("podaj plik eksperymentu albo --all")
    configs = [load_config(p, args.set) for p in paths]  # najpierw walidacja wszystkich, potem trening
    for cfg in configs:
        run_experiment(cfg)


if __name__ == "__main__":
    main()
