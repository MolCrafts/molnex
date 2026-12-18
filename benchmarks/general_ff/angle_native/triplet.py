"""Identify typed one-bond C–Br or C–I on a mapped neutral scan."""

from __future__ import annotations

import molpy as mp
import numpy as np


def find(record, left, right):
    n = record["n"]
    if left["z"] + right["z"] != record["z"] or len(left["z"]) != n or len(record["poses"]) != 10:
        raise ValueError("Incompatible input")
    z = {"Br": 35, "I": 53}[record["element"]]
    (x,) = [j for j, k in enumerate(left["z"]) if k == z]
    (p,) = [j for j, k in enumerate(right["z"]) if k == 15]
    topology = mp.Topology(n)
    topology.add_bonds(left["bonds"])
    if topology.n_bonds != len(left["bonds"]):
        raise ValueError("Duplicate bond")
    (c,) = topology.neighbors(x)
    if left["z"][c] != 6 or any(a["sites"] != [x, p] for a in record["poses"]):
        raise ValueError("Nonterminal atom or remapped sites")
    idx = (c, x, n + p)
    check(record, idx)
    return idx


def check(record, indices):
    poses = record["poses"]
    xyz = np.asarray([p["x"] for p in poses], dtype=float)
    c, x, p = indices
    space = mp.Box(mp.core.Cell.undefined())
    u, v = space.bond_lengths(xyz, [(c, x), (p, x)]).T
    if u.min() < 1.5 or u.max() > 2.5 or np.ptp(u) > 1.0e-9:
        raise ValueError("Changed C-X length")
    np.testing.assert_allclose(v, [q["distance"] for q in poses], atol=1e-9, rtol=0)
    np.testing.assert_allclose(
        space.bond_angle_components(xyz, [indices])[1][:, 0],
        np.cos(np.deg2rad([q["angle"] for q in poses])),
        atol=1e-9,
        rtol=0,
    )
    return xyz[:, indices]
