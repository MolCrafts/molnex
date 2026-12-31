"""Rebuild the complete three-geometry panel without reading any new training labels."""

from __future__ import annotations

import molpy as mp
import numpy as np

import chemistry
from chemistry import mapped_mol
from generalization.audit import POSES
from generalization.contacts import cartesian
from native_rank import selection
from nonbonded.identity import digest, read

SPEC = "d3850686ca9830a6e25daa768254635f2351361aa8decca9cd55030eee731531"
RECOVERY = "62a8da46521b4aa0eea129f6ffed850656cf4d0ae2f2a89991fab32573dd6100"
OLD = "82c8ba410d85a37f7b727c88a76eed7e7b640e1694c67f4e737ba86b836ccfb4"
ENGINE = "000dc56629cf1656141bb13d4a901a5ea02b6dc208c228117ebf80fc8a100910"
BRANCHES = tuple(f"{p}{v}r{r}" for v in (27, 30) for p in "sp" for r in range(3))


def setting(branch):
    # The historical transfer panel keeps its twelve original arms. Fresh
    # rank-specific releases may reuse this input adapter only at rank two.
    specific = (
        branch in ("s60r2", "p60r2", "s65r2", "p65r2")
        and branch[1:3] + "A" in selection.READOUTS
    )
    if branch not in BRANCHES and not specific:
        raise ValueError("Unsupported model")
    return dict(
        short_range=branch[1:3] + "A",
        permanent_rank=int(branch[-1]),
        polarization=branch[0] == "p",
        penetration=True,
    )


def request(row, branch, i=0):
    m = row["molecules"]
    a, b = np.split(row["x"][i], [row["n"]])
    return dict(
        **setting(branch),
        profile=row.get("profile", "gas14"),
        steps=0,
        molecules=[dict(smiles=m[0], xyz=a.tolist()), dict(smiles=m[1], xyz=b.tolist())],
    )


def inputs(root):
    old = read(root / "evaluation/organic.json", OLD)
    path = root / "evaluation/organic.npz"
    if digest(path) != old["arrays"] or any(
        old["versions"][v] != selection.READOUTS[v] for v in ("27A", "30A")
    ):
        raise ValueError("Different rank-zero archive")
    with np.load(path, allow_pickle=False) as y:
        values = dict(y)
    design = read(root / "data/poses.json", POSES)
    graphs = design["monomers"]
    diameters = {
        k: int(chemistry.distance_matrix(mapped_mol(x["smiles"])).max())
        for k, x in graphs.items()
    }
    rows = []
    for idx, r in enumerate(design["records"]):
        if r["split"] != "confirm":
            continue
        j = len(rows)
        entry = old["records"][j]
        if entry["index"] != idx or any(
            entry[k] != r[k]
            for k in ("left", "right", "key", "pair", "category", "scope", "split")
        ):
            raise ValueError("Reordered pairs")
        k0, k1 = r["left"], r["right"]
        a, b = graphs[k0], graphs[k1]
        x = cartesian(design["orientations"], r)
        n = len(a["z"])
        dist = mp.Box(mp.core.Cell.undefined()).pairwise_distances(x, x)
        nearest = dist[:, :n, n:].min(axis=(1, 2))
        g = slice(3 * j, 3 * j + 3)
        np.testing.assert_allclose(nearest, values["nearest"][g], atol=1e-10, rtol=0)
        if (
            x.shape != (3, n + len(b["z"]), 3)
            or not np.isfinite(x).all()
            or not np.all(values["pair"][g] == r["pair"])
            or not np.all(values["pid"][g] == j)
            or not np.array_equal(values["pose"][g], np.arange(3))
        ):
            raise ValueError("Invalid coordinates or missing identities")
        rows.append(
            dict(
                number=j,
                pair=r["pair"],
                category=r["category"],
                seen=entry["seen"],
                diameter=max(diameters[k0], diameters[k1]),
                n=n,
                x=x,
                farthest=float(dist.max()),
                diatomic=min(n, len(b["z"])) == 2,
                elements=entry["elements"],
                molecules=(a["smiles"], b["smiles"]),
            )
        )
    if len({r["pair"] for r in rows}) != len(rows) or len(rows) != 512:
        raise ValueError("Panel coverage")
    return rows, values


def pilot(rows):
    earliest = {}
    for r in rows:
        earliest.setdefault(r["diameter"], r["number"])
    return sorted(
        set(
            [
                0,
                len(rows) - 1,
                max(rows, key=lambda r: r["farthest"])["number"],
                *earliest.values(),
                60,
                201,
                386,
                405,
                *(r["number"] for r in rows if r["diatomic"]),
            ]
        )
    )
