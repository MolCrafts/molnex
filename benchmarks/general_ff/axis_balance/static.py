"""An optional, finite list of axial coefficient replacements on top of frozen R1."""

from __future__ import annotations

from copy import deepcopy

import numpy as np

from field_response.common import require
from three_axis import moments

BOUNDS = np.array([1.60, 1.0, 0.60, 1.0, 1.0])
ELEMENTS = {1: "H", 7: "N", 9: "F", 15: "P", 17: "Cl", 35: "Br"}


def identity(row):
    if len(row["z"]) != 4 or abs(sum(row["q"])) > 1e-9:
        return None
    ids = moments.members(row)
    if len(ids) != 1:
        return None
    center = ids[0]
    z = row["z"][center]
    rest = [i for i in range(4) if i != center]
    ligands = {row["z"][i] for i in rest}
    if z not in (7, 15) or len(ligands) != 1 or not ligands.issubset({1, 9, 17, 35}):
        return None
    if {tuple(sorted(b)) for b in row["bonds"]} != {tuple(sorted((center, i))) for i in rest}:
        return None
    return ELEMENTS[z] + ELEMENTS[ligands.pop()] + "3", center, rest


def extract(row):
    key = identity(row)
    require(key is not None, "Unsupported centre")
    _, j, outer = key
    m = np.asarray(row["coeff"])
    require(m.shape == (4, 5), "Quadrupole table required")
    np.testing.assert_allclose(m[outer], np.broadcast_to(m[outer[0]], (3, 5)), atol=1e-10, rtol=0)
    q = np.asarray(row["q"])
    np.testing.assert_allclose(q[outer], -q[j] / 3, atol=1e-10, rtol=0)
    return np.array([q[j], m[j, 1], m[outer[0], 1], m[j, 2], m[outer[0], 2]])


def write(row, params):
    q, mu, lig, qc, ql = map(float, params)
    _, center, rest = identity(row)
    updated = deepcopy(row)
    for i in rest:
        updated["q"][i] = -q / 3
        updated["coeff"][i][1:3] = [lig, ql]
    updated["q"][center] = q
    updated["coeff"][center][1:3] = [mu, qc]
    return updated


def correct(row, selected):
    k = identity(row)
    if k is None or k[0] not in selected:
        return row
    info = selected[k[0]]
    np.testing.assert_allclose(extract(row), info["prior"], rtol=0, atol=1e-10)
    v = np.asarray(info["parameters"], dtype=float)
    require(v.shape == (5,) and np.all(abs(v) <= BOUNDS), "Out-of-domain moment")
    return write(row, v)
