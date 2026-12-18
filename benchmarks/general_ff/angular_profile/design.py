"""Predeclare wider angles and a hidden radial and angular derivative panel."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import molpy as mp
import numpy as np

from halogen_contacts import design as source
from nonbonded.identity import digest, read, save

ORIGINAL = "95c53fece9cb7aba9f17f54f4c25c0bc77ad77e85c44463f3d03773c9fdf3d32"
PLAN = "62d4b99a6602e5e3af023e45b80445e9e062f67314b21cfb73ef90b48e93f19a"
GRID = [(a, r) for a in (100, 115, 145, 160, 170) for r in (2.7, 3.1, 3.6, 4.4)]
SLOPES = [
    (150, 3.30),
    (150, 3.29),
    (150, 3.31),
    (150, 3.28),
    (150, 3.32),
    (149.5, 3.3),
    (150.5, 3.3),
    (149, 3.3),
    (151, 3.3),
]
PILOT = [GRID[0], GRID[-1], SLOPES[0]]


def make(book, record, grid):
    first, second = (book["monomers"][record[k]] for k in ("left", "right"))
    z = source.HALOGENS[record["element"]]
    poses = [source.pose(first, second, z, theta, r) for theta, r in grid]
    previous = {(q["angle"], q["distance"]) for q in record["poses"]}
    if set(grid) & previous or len(set(grid)) != len(grid):
        raise ValueError("Duplicate poses")
    for q in poses:
        x = np.array(q["x"])
        low, high = mp.Box(mp.core.Cell.undefined()).pair_distance_bounds(x)
        if (
            not q["matched"]
            or low <= 0.45
            or high >= 14.0
            or q["sites"] != record["poses"][0]["sites"]
        ):
            raise ValueError((record["key"], q["angle"], q["distance"]))
    return dict(record, poses=poses)


def build(root, base):
    if (
        digest(root / "evidence/spec.md") != PLAN
        or digest(Path(source.__file__))
        != "c3a69d3233a74545311cc39ed4b40d24e187e79d826087d1dccb8eb32afc320a"
    ):
        raise ValueError("Changed protocol")
    book = read(base / "records/design.json", ORIGINAL)
    main = []
    pilot = []
    for row in book["records"]:
        if source.ROLES[row["family"] - 1] != row["role"]:
            raise ValueError("Changed split")
        main.append(make(book, row, GRID + (SLOPES if row["role"] == "confirm" else [])))
        if row["pilot"]:
            if row["role"] != "fit":
                raise ValueError("Contaminated pilot")
            pilot.append(make(book, row, PILOT))
    counts = Counter(r["role"] for r in main for _ in r["poses"])
    if (
        counts != {"fit": 640, "dev": 320, "confirm": 464}
        or len(pilot) != 4
        or len({r["identity"] for r in main}) != 64
    ):
        raise ValueError("Wrong assignments")
    print(counts, len(pilot), flush=True)
    print(
        save(
            root / "records/design.json",
            dict(
                spec=PLAN,
                parent=ORIGINAL,
                source=digest(Path(__file__)),
                records=main,
                pilot=pilot,
                grid=GRID,
                slopes=SLOPES,
            ),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("base", type=Path)
    build(**vars(p.parse_args()))
