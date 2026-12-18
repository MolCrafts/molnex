"""Identity-preserving join of 50 and 54 coordinates. No energetic labels."""

from __future__ import annotations

from pathlib import Path

import molpy as mp
import numpy as np

from angle_native import triplet
from angular_profile import design
from nonbonded.identity import digest, read

DESIGN = "4db686228ab368384adca0f329c0de1c88a6b6f9faf20c78f44e91a6480502c6"
NATIVE = "72ba2d81401b3f05e442fc76d259ac9e47b04465109b5ef0a99923da819c3309"
ENGINE = "000dc56629cf1656141bb13d4a901a5ea02b6dc208c228117ebf80fc8a100910"
OLD = "a94e42df206d33fcb9c59878980429e77e60dbb2d76c98aaba846ea50d4dc130"
PREVIOUS = "5126cb2e0d7790e00d9bf29d4edfbf10cb107f2ca187d53e78548675a7fa38f9"


def permission(root, key):
    """Separate authorization binds the predeclared comparison and final model decision."""
    if not key:
        return False
    check = read(root / "evidence/open.json", key)
    if (
        check["protocol"] != NATIVE
        or check["design"] != DESIGN
        or check["samples"] != digest(Path(__file__))
        or check["decision"] not in {"release", "baseline_only"}
        or not check["sealed"]
        or not check["programs"]
        or any(len(sig) != 64 for sig in (check["sealed"], *check["programs"].values()))
    ):
        raise ValueError("Missing or changed confirmation decision")
    return True


def verify(r, indices):
    xyz = triplet.check(r, indices)
    x = np.asarray([p["x"] for p in r["poses"]], float)
    n = r["n"]
    if not np.isfinite(x).all() or len(x) not in (30, 39):
        raise ValueError("Invalid scan")
    space = mp.Box(mp.core.Cell.undefined())
    for q in (x[:, :n], x[:, n:]):
        d = space.pairwise_distances(q, q)
        if np.ptp(d, axis=0).max() > 1e-10:
            raise ValueError("Changed monomer")
    cross = space.pairwise_distances(x[:, :n], x[:, n:])
    site = space.bond_lengths(xyz, [(1, 2)])[:, 0]
    if (
        cross.min() <= 0.45
        or cross.max() >= 14
        or np.max(abs(cross.min((1, 2)) - site)) > 1e-10
    ):
        raise ValueError("Wrong contact")
    return x


def join(root, base, key=None):
    hidden = permission(root, key)
    book = read(base / "records/design.json", design.ORIGINAL)
    add = read(root / "records/design.json", DESIGN)
    if (
        digest(root / "evidence/native.md") != NATIVE
        or add["parent"] != design.ORIGINAL
        or add["spec"] != design.PLAN
        or add["source"] != digest(Path(design.__file__))
        or digest(Path(triplet.__file__))
        != "e346f7d16020e0f72988859c615eb5781a8a5cf9b967b812cb9a6ff8aa3ec9bd"
    ):
        raise ValueError("Changed sources")
    rows = []
    for first, last in zip(book["records"], add["records"], strict=True):
        if dict(first, poses=last["poses"]) != last:
            raise ValueError("Changed pair or split")
        if (first["role"] == "confirm") != hidden:
            continue
        expected = design.GRID + (design.SLOPES if hidden else [])
        if [(p["angle"], p["distance"]) for p in last["poses"]] != expected:
            raise ValueError("Changed grid")
        ix = triplet.find(first, *(book["monomers"][first[k]] for k in ("left", "right")))
        row = dict(first, poses=first["poses"] + last["poses"], triplet=list(ix))
        verify(row, ix)
        rows.append(row)
    if len(rows) != (16 if hidden else 48) or len({v["key"] for v in rows}) != len(rows):
        raise ValueError("Unexpected pair set")
    return book, rows
