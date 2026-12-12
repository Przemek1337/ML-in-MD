"""Pobiera dane i tworzy pliki podziału dla wszystkich wariantów użytych w eksperymentach.

Runner robi to sam przy pierwszym użyciu; ten skrypt przydaje się, żeby przygotować dane
na serwerze przed zajęciem GPU.

    python scripts/prepare_data.py            # warianty i rozmiary z configs/experiments
    python scripts/prepare_data.py --force    # utwórz od nowa
"""
from __future__ import annotations

import argparse
from pathlib import Path

from dermamnist.config import load_config
from dermamnist.data.dataset import prepare_split


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    configs = [load_config(p) for p in sorted(Path("configs/experiments").glob("*.yaml"))]
    for root, variant, size in sorted({(c.data.root, c.data.variant, c.data.size) for c in configs}):
        print(prepare_split(root, variant, size, force=args.force))


if __name__ == "__main__":
    main()
