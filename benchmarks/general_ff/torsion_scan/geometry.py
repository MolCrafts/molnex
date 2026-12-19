"""Freeze four small graphs and five one-dimensional rotations without looking at energies."""

from __future__ import annotations

import argparse
from pathlib import Path

import molpy as mp
import numpy as np

import chemistry
from native_torsion import contract, fixtures
from nonbonded.identity import parse
from torsion_scan import common as c


def molecule(name, path):
    smiles, terms, x = fixtures.template(name)
    row = parse(smiles)
    n = len(row["z"])
    require = c.require
    a, b, d, e = np.array(path) - 1
    mol = mp.perceive.add_hydrogens(chemistry.read_graph(fixtures.ORGANIC[name][0]))
    require(
        [v["atomic_number"] for v in mol.atoms] == row["z"] and row["net"] == 0,
        "Template order",
    )
    order = chemistry.distance_matrix(mol)
    require(
        order.max() <= 4
        and order[a, b] == order[b, d] == order[d, e] == 1
        and order[a, e] == 3,
        "Invalid torsion",
    )
    moving = np.flatnonzero(order[d] < order[b])
    require(
        d in moving and e in moving and b not in moving and a not in moving, "Ambiguous axis"
    )
    start = c.angle(x, path)
    _, origin, _, _, unit = c.axis(x, path)
    xyz = np.empty((len(c.ANGLES), n, 3))
    for j, target in enumerate(c.ANGLES):
        mol.coords = x
        mp.conformer.set_dihedral(mol, [int(i) for i in (a, b, d, e)], float(target))
        xyz[j] = mol.coords
        # Check the moving subtree separately with the axis-angle operator.
        expected = (x[moving] - origin) @ mp.op.axis_angle(unit, target - start).T + origin
        require(
            np.max(np.abs(xyz[j, moving] - expected)) < 1e-11, "MolPy rotation disagreement"
        )
        fixed = np.setdiff1d(np.arange(n), moving)
        require(np.array_equal(xyz[j, fixed], x[fixed]), "Fixed fragment moved")
    angular = np.max(np.abs(c.wrap(c.angle(xyz, path) - c.ANGLES)))
    require(
        angular < 1e-12 and np.max(np.abs(xyz[:, [b, d]] - x[[b, d]])) < 1e-12, "Rotation error"
    )
    free = mp.Box(mp.core.Cell.undefined())
    i, j = np.triu_indices(n, 1)
    dist = np.stack([free.distances(y[i], y[j]) for y in xyz])
    fixed = (order[i, j] <= 2) | (np.isin(i, moving) == np.isin(j, moving))
    require(
        np.max(np.abs(dist[:, fixed] - free.distances(x[i], x[j])[fixed])) < 1e-12
        and dist.max() < 6,
        "Bond, angle or fragment geometry changed",
    )
    minimum = float(dist[:, order[i, j] >= 3].min())
    require(minimum > 0.7, "Severe contact")
    return dict(
        molecule=row,
        path=path,
        initial=x.tolist(),
        start_rad=float(start),
        moving=moving.tolist(),
        xyz=xyz.tolist(),
        harmonic=terms,
        min_nonbonded_A=minimum,
    )


def create(root, parent, host, driver):
    h = c.read(parent / "records/trajectories.json", c.BASE)
    c.require(
        h["program"] == contract.sources(driver)
        and not h["failed"]
        and h["gaff2"] == fixtures.host(host)
        and h["spec"] == contract.export.SPEC
        and c.digest(root / "evidence/spec.md") == c.SPEC,
        "Prior templates or host changed",
    )
    systems = {}
    for key, path in c.PATHS.items():
        r = molecule(key.split("-")[0], path)
        systems[key] = r
        print(key, r["moving"], r["min_nonbonded_A"])
    doc = dict(
        spec=c.SPEC,
        base=c.BASE,
        host=h["gaff2"],
        common=c.digest(c.__file__),
        source=c.digest(__file__),
        systems=systems,
        angles_rad=c.ANGLES.tolist(),
    )
    token = c.save(root / "records/geometry.json", doc)
    c.design(root, token)
    print(token)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("root", "parent", "host", "driver"):
        p.add_argument(n, type=Path)
    create(**vars(p.parse_args()))
