import argparse
import os
from pathlib import Path

from dermamnist.evaluation.test_set_evaluation import evaluate_run_on_test
from dermamnist.project_paths import REPO_ROOT


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run_dirs", nargs="+", type=Path)
    args = parser.parse_args()

    run_dirs = [p.resolve() for p in args.run_dirs]
    os.chdir(REPO_ROOT)
    for run_dir in run_dirs:
        m = evaluate_run_on_test(run_dir)
        print(f"{run_dir}: test macro-F1 {m['macro_f1']:.3f} | bal. acc {m['balanced_accuracy']:.3f} "
              f"| recall mel {m['recall_mel']:.3f}")


if __name__ == "__main__":
    main()
