import argparse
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
        run_dir = cfg.output_dir / cfg.name / f"{model_name}_seed{seed}"
        if (run_dir / "metrics.json").exists():
            print(f"pomijam {run_dir} (gotowy)")
            continue
        if splits is None:
            splits = load_splits(prepare_split(cfg.data.root, cfg.data.variant, cfg.data.size), ("train", "val"))
        summary = train_run(cfg, model_name, seed, splits, run_dir)
        row = {"experiment": cfg.name, "model": model_name, "seed": seed, **summary.flat(),
               "size": cfg.data.size, "variant": cfg.data.variant, "imbalance": cfg.train.imbalance,
               "git_commit": git_commit(), "finished_at": time.strftime("%Y-%m-%d %H:%M")}
        upsert_row(cfg.results_csv, row, key=["experiment", "model", "seed"])
        print(f"gotowe: {run_dir} | val macro-F1 {summary.val['macro_f1']:.3f} | {summary.minutes} min")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("configs", nargs="*", type=Path)
    parser.add_argument("--all", action="store_true")
    parser.add_argument("--set", nargs="+", default=[], metavar="KLUCZ=WARTOŚĆ")
    args = parser.parse_args()

    paths = sorted(EXPERIMENTS_DIR.glob("*.yaml")) if args.all else args.configs
    if not paths:
        parser.error("podaj plik eksperymentu albo --all")
    configs = [load_config(p, args.set) for p in paths]
    for cfg in configs:
        run_experiment(cfg)


if __name__ == "__main__":
    main()
