import time

from dermamnist.config.schemas.experiment_config import ExperimentConfig
from dermamnist.data.acquisition.lesion_split_builder import prepare_split
from dermamnist.data.loading.split_data import load_splits
from dermamnist.tracking.code_version import current_commit
from dermamnist.tracking.results_table import upsert_row
from dermamnist.training.run_artifacts import is_run_finished
from dermamnist.training.single_run import train_single_run


def run_experiment(cfg: ExperimentConfig) -> None:
    runs = [(m, s) for m in cfg.models for s in cfg.seeds]
    print(f"== {cfg.name}: {len(cfg.models)} modeli × {len(cfg.seeds)} seedy = {len(runs)} przebiegów")
    splits = None
    for model_name, seed in runs:
        run_dir = cfg.output_dir / cfg.name / f"{model_name}_seed{seed}"
        if is_run_finished(run_dir):
            print(f"pomijam {run_dir} (gotowy)")
            continue
        if splits is None:
            splits = load_splits(prepare_split(cfg.data.root, cfg.data.variant, cfg.data.size), ("train", "val"))
        summary = train_single_run(cfg, model_name, seed, splits, run_dir)
        row = {"experiment": cfg.name, "model": model_name, "seed": seed, **summary.flat(),
               "size": cfg.data.size, "variant": cfg.data.variant, "imbalance": cfg.train.imbalance,
               "git_commit": current_commit(), "finished_at": time.strftime("%Y-%m-%d %H:%M")}
        upsert_row(cfg.results_csv, row, key=["experiment", "model", "seed"])
        print(f"gotowe: {run_dir} | val macro-F1 {summary.val['macro_f1']:.3f} | {summary.minutes} min")
