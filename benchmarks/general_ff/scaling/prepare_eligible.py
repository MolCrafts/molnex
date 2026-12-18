"""Convert audited MolPy partitions, including those with reviewed exclusions."""

from __future__ import annotations

import argparse
from pathlib import Path

from census_all import inventory
from prepare_all import prepare as convert


def prepare(root, i, source, workers):
    spec = inventory(root)[i]
    convert(root, i, source / "index.csv", source / spec["hdf5"], workers)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("shard", type=int, choices=range(1, 8))
    p.add_argument("source", type=Path)
    p.add_argument("--workers", type=int, default=16)
    args = p.parse_args()
    prepare(args.root, args.shard, args.source, args.workers)
