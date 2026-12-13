import argparse
from pathlib import Path

from dermamnist.config import load_config
from dermamnist.data.dataset import prepare_split


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    configs = [load_config(p) for p in sorted(Path("configs/experiments").glob("*.yaml"))]
    for root, variant, size in sorted({(c.data.root, c.data.variant, c.data.size) for c in configs}):
        print(prepare_split(root, variant, size, force=args.force))


if __name__ == "__main__":
    main()
