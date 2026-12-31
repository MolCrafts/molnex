"""A box-constrained dipole residual certificate for the two tiny-set monomers.

This relaxes the neural readout. Any combination of bounded shifts is allowed,
with equal shifts for atoms of the same symmetry class. A unit-vector dual
certificate gives a lower bound independent of the numerical optimizer.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import molpy as mp
import numpy as np

from chemistry import features, mapped_mol
from cloud_fit.joining import SITE_GEOM
from generalization.geometry import pull
from nonbonded.identity import digest, read, save


def certificate(matrix, b, width):
    best = float("inf")
    arg = None
    # Some optimal solution lies on a face with at most rank(A) free variables.
    # Enumerating the faces is inexpensive for the two small molecules here.
    for state in itertools.product((-1.0, 0.0, 1.0), repeat=matrix.shape[1]):
        x = np.asarray(state) * width
        free = x == 0.0
        if free.sum() > 3:
            continue
        if free.any():
            x[free] = np.linalg.lstsq(matrix[:, free], b - matrix @ x, rcond=None)[0]
        if np.any(abs(x) > width + 1.0e-12):
            continue
        x = np.clip(x, -width, width)
        val = float(np.linalg.norm(matrix @ x - b))
        if val < best:
            best = val
            arg = x.copy()
    if arg is None:
        raise ValueError("No feasible dipole correction")
    u = (matrix @ arg - b) / best if best > 1.0e-10 else np.zeros(3)
    lower = float(-u @ b - width * abs(matrix.T @ u).sum())
    if not (np.linalg.norm(u) <= 1.0 + 1.0e-10 and abs(best - lower) < 1.0e-9):
        raise ValueError(("No certificate", best, lower))
    return dict(
        width=width, solution=arg.tolist(), upper=best, unit=u.tolist(), lower=max(0.0, lower)
    )


def run(root, work):
    meta, a = pull(work / "cache", "geometry", SITE_GEOM)
    path = root / "records/r1.json"
    r1 = read(path)["tables"]
    offsets = np.cumsum(a["count"]) - a["count"]
    rows = []
    for i in (360, 363):
        name = meta["sites"][i]
        table = r1[name]
        mol = mapped_mol(table["smiles"])
        atom = features(mol)["equivalent"]
        _, ix = np.unique(atom, return_inverse=True)
        eq = np.eye(ix.max() + 1)[ix]
        s = slice(offsets[i], offsets[i] + a["count"][i])
        x = a["xyz"][s]
        if a["anchor"][i] != 1 or len(x) != len(atom) or len(atom) != len(table["q"]):
            raise ValueError("Not an isolated training example")
        q = a["fields"][s, 0]
        np.testing.assert_allclose(q, table["q"], atol=1.0e-10, rtol=0)
        dx = mp.op.center_points(x)[0]
        matrix = dx.T @ eq
        target = a["mu"][i] - x.T @ q
        results = [certificate(matrix, target, r) for r in (0.10, 0.15, 0.20)]
        print(i, [(z["width"], z["lower"], z["upper"]) for z in results])
        rows.append(
            dict(
                graph=i,
                id=name,
                matrix=matrix.tolist(),
                target=target.tolist(),
                results=results,
            )
        )
    print(
        save(
            work / "evidence/bounds.json",
            dict(geometry=SITE_GEOM, source=digest(Path(__file__)), r1=digest(path), rows=rows),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("work", type=Path)
    run(**vars(p.parse_args()))
