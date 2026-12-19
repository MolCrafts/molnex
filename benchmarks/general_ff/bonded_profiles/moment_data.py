"""Coordinate-only access for moment fitting. Never open a quantum target dataset."""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np

from bonded_profiles import census, targets
from field_response.common import digest, read, require

SPEC = "24e8b77feec746902056d97a69c388a9de16a6da516074bd87490db1be4bf3cd"


class Coordinates:
    def __init__(self, root, base, split):
        self.rows = targets.roster(root, split)
        self.record = read(root / "records" / (split + "-target.json"))
        require(
            self.record["census"] == targets.CENSUS
            and self.record["program"] == digest(targets.__file__),
            "Census changed",
        )
        self.path = base / split / "x.npy"
        self.offsets = np.cumsum([0] + [r["frames"] * len(r["z"]) for r in self.rows])
        require(self.offsets[-1] == self.record["atoms"], "Missing atoms")

    def prepare(self, source):
        if self.path.exists():
            self.load()
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".partial")
        x = np.lib.format.open_memmap(
            tmp, mode="w+", dtype=np.float64, shape=(int(self.offsets[-1]), 3)
        )
        with h5py.File(source, "r") as db:
            for i, r in enumerate(self.rows):
                x[self.offsets[i] : self.offsets[i + 1]] = census.coordinates(
                    db[r["uid"]], r
                ).reshape(-1, 3)
                if not i % 1000:
                    print(self.path.parent.name, i, flush=True)
        x.flush()
        require(digest(tmp) == self.record["arrays"]["x.npy"], "SPICE geometry digest mismatch")
        tmp.replace(self.path)
        self.load()

    def load(self):
        require(digest(self.path) == self.record["arrays"]["x.npy"], "Geometry changed")
        self.x = np.load(self.path, allow_pickle=False, mmap_mode="r")
        require(
            self.x.shape == (self.offsets[-1], 3) and self.x.dtype == np.float64, "Unexpected shape"
        )
        return self

    def __getitem__(self, i):
        return self.x[self.offsets[i] : self.offsets[i + 1]].reshape(self.rows[i]["frames"], -1, 3)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for n in ("root", "base", "source"):
        parser.add_argument(n, type=Path)
    args = parser.parse_args()
    for key in ("dev", "fit"):
        data = Coordinates(args.root, args.base, key)
        data.prepare(args.source)
        print(key, len(data.rows), data.record["frames"], data.record["arrays"]["x.npy"])
