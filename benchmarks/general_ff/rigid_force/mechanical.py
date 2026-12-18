"""Validate rigid-body derivatives with independent energies on fit geometries."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from spherical import COULOMB, cross_distances, valence_delta

from generalization.contacts import cartesian, sources
from nonbonded.baseline import sites
from nonbonded.descriptors import graph_features, interaction
from nonbonded.identity import digest, save
from nonbonded.induction import masks, solve
from rigid_force import radial


def shift(x, n, offset):
    y = x.copy()
    y[:, :n] -= offset * 0.5
    y[:, n:] += offset * 0.5
    return y


def displacements(x, n, h):
    return np.concatenate([shift(x, n, b * h * unit) for unit in np.eye(3) for b in (-2, -1, 1, 2)])


def slope(e, h):
    # Input shapes [axis, displacement, frame, ...]. Return [frame, ..., axis].
    matrix = e.reshape(3, 4, -1, *e.shape[1:])
    result = (matrix[:, 3] - 8 * matrix[:, 2] + 8 * matrix[:, 1] - matrix[:, 0]) / (12 * h)
    return np.moveaxis(result, 0, -1)


def reference(a, b, x):
    r = cross_distances(x, len(a["z"]))
    qa, _, va = sites(a, True)
    qb, _, vb = sites(b, False)
    cloud = ((qa * qb + valence_delta(r, va, vb)) * COULOMB / r).sum((1, 2))
    induced = solve(a, b, x, "element", verify=True)
    rep, disp = interaction(graph_features(a)[1], graph_features(b)[1], r)
    return np.stack([cloud, induced[:, 0], (rep + disp).sum((1, 2))], axis=1)


def values(a, b, x):
    d, r = radial.displacement(x, len(a["z"]))
    base_a, base_b = [graph_features(t)[1] for t in (a, b)]
    mat = np.broadcast_arrays(base_a[:, None], base_b[None])
    p = radial.induction(a, b, x)
    results = [radial.charge(a, b, d, r), p[:2], radial.short_range(*mat, d, r)]
    return tuple(np.stack(q, axis=1) for q in zip(*results, strict=True))


def errors(a, b, x, h):
    n = len(a["z"])
    y = displacements(x, n, h)
    e, f = values(a, b, x)
    base = reference(a, b, x)
    fd = slope(reference(a, b, y), h)
    es, fs = values(b, a, np.concatenate([x[:, n:], x[:, :n]], axis=1))
    u, _ = np.linalg.qr(np.array([[7.0, 2.0, 0.0], [-3.0, 2.0, 1.0], [1.0, -8.0, 5.0]]))
    er, fr = values(a, b, (x + 10.1) @ u)
    return np.stack(
        [
            abs(e - base).max(0),
            abs(f - fd).max((0, 2)),
            abs(es - e).max(0),
            abs(fs + f).max((0, 2)),
            abs(er - e).max(0),
            abs(fr - f @ u).max((0, 2)),
        ]
    )


def check(root, out):
    book, catalog = sources(root)
    train = [t for t in book["records"] if t["split"] == "fit"]
    step = 3e-4
    results = []
    nontrivial = 0
    for p in train[::64]:
        a, b = catalog[p["left"]], catalog[p["right"]]
        x = cartesian(book["orientations"], p)
        results.append(errors(a, b, x, step))
        direct, mask = masks(a, b)
        nontrivial += int(np.any(mask != direct))
        if len(results) % 16 == 0:
            print(len(results), np.max(results, axis=0), flush=True)
    maxima = np.max(results, axis=0)
    if nontrivial == 0 or not (maxima < 2e-7).all():
        raise ValueError((nontrivial, maxima))
    info = dict(
        pairs=len(results),
        frames=3 * len(results),
        adjoint=nontrivial,
        step=step,
        phase="fit-only",
        components=["cloud", "mutual", "radial"],
        maxima=dict(
            zip(
                (
                    "energy",
                    "gradient",
                    "exchange_energy",
                    "exchange_force",
                    "rotation_energy",
                    "rotation_force",
                ),
                maxima.tolist(),
                strict=True,
            )
        ),
        code=digest(Path(__file__)),
        radial=digest(Path(radial.__file__)),
    )
    print(info, save(out, info))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    check(**vars(ap.parse_args()))
