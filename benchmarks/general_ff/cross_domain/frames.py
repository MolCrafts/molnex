"""Verify the archive once and preserve original row order across evaluator processes."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from cross_domain.freeze import OUT, require
from nonbonded.identity import digest, read

RESERVE = "5cf24242d8aeaeb7e2b43a98c938dec693348c41e6cfb99444fa6a3cd839ad91"
EXTERNAL = "6fb36d5f041e448cfa29f83316d3781f9d35ff91ae9c8df43778835e15cc0cbf"
TABLES = "c57de69052899ec7e433ab42c674fab59c5b97f08ae7a6ef8a08f6e6d76142d6"


def roster(root):
    for mode in ("static", "mutual"):
        require(root, mode)
    src = root / "records"
    reserved = read(src / "reserve.json", RESERVE)
    atlas = read(src / "atlas.json", reserved["atlas"])
    if (
        digest(src / "atlas.npz") != atlas["arrays"]
        or digest(root / "release/manifest.json") != OUT
        or atlas["catalog"] != read(src / "catalog.json", reserved["catalog"])
    ):
        raise ValueError("Different coordinates or catalogue")
    with np.load(src / "atlas.npz", allow_pickle=False) as f:
        batch = dict(f)
    records = atlas["records"]
    if len(records) != len(batch["cc"]) or not np.isfinite(batch["cc"]).all():
        raise ValueError("Incomplete labels")
    return reserved, atlas["catalog"], records, batch


def blocks(catalog, records, batch):
    order = defaultdict(list)
    start = 0
    for i, r in enumerate(records):
        n, m = [len(catalog[r[k]]["z"]) for k in ("left", "right")]
        if r["start"] != start or r["n"] != n or n + m != r["atoms"]:
            raise ValueError("Atom boundaries")
        order[r["left"], r["right"]].append(i)
        start += n + m
    if start != len(batch["coords"]):
        raise ValueError("Coordinate count")
    for (a, b), indices in order.items():
        xyz = np.stack(
            [
                batch["coords"][r["start"] : r["start"] + r["atoms"]]
                for r in (records[i] for i in indices)
            ]
        )
        if not np.isfinite(xyz).all():
            raise ValueError("Nonfinite geometry")
        yield indices, dict(left=a, right=b, n=len(indices)), xyz
