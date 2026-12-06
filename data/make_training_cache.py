"""Generate the procedural training pairs used to train a correspondence model.

Pairs are a pure function of their index (see data.scene.make_training_pair),
so a cache of N pairs is a prefix of any larger cache.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from data import scene


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--pairs", type=int, required=True)
    p.add_argument("--cache-dir", type=Path, default=Path("data/downloads/train_cache"))
    p.add_argument("--workers", type=int, default=0)
    args = p.parse_args()
    paths = scene.ensure_training_shards(args.cache_dir, args.pairs, workers=args.workers or None)
    print(f"{len(paths)} shard(s) ready for {args.pairs} pairs in {args.cache_dir}")


if __name__ == "__main__":
    main()
