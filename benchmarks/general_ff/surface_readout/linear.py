"""Compress the pointwise field training problem into local normal equations."""

from __future__ import annotations

import numpy as np

from field_response.common import require
from molecular_anchor import data
from molecular_anchor import operator as op
from surface_readout import grid

MODES = ("F", "JF")
LABELS = ("near_v", "near_e", "far_v", "far_e", "dipole", "quadrupole")


def components(item, samples, sm, targets):
    row, x, _, _ = item
    base = dict(row, coeff=sm.base.tolist())
    grid.convention(row, x, samples)
    systems = []
    for idx in grid.TRAIN:
        points = samples[idx]
        n = len(points)
        p = points[:, :3]
        jac = grid.design(row, x, p, sm.transform)
        residual = points[:, 3:] - grid.observed(base, x, p)
        systems.append((jac[:, 0, :], residual[:, 0], n))
        systems.append((jac[:, 1:, :].reshape(3 * n, -1), residual[:, 1:].ravel(), n))
    delta = data.target(targets) - sm.origin
    systems.extend(((sm.a[:3], delta[:3], 1), (sm.a[3:], delta[3:], 1)))
    return systems


def weights(scale, mode):
    require(
        mode in MODES and scale.shape == (6,) and np.isfinite(scale).all() and min(scale) > 0,
        "Unknown loss components",
    )
    shares = np.array([0.25] * 4 + [0.0, 0.0] if mode == "F" else [0.125] * 4 + [0.25, 0.25])
    return np.sqrt(shares) / scale


def compress(systems):
    require(len(systems) == 6, "Expected four probe parts and two total moments")
    values = []
    for a, b, n in systems:
        require(len(a) == len(b) and a.ndim == 2 and b.ndim == 1 and n > 0, "Unaligned equations")
        joined = np.column_stack((a, b))
        values.append(joined.T @ joined / n)
    return np.stack(values)


def matrix(features, component):
    result = np.zeros((len(features), 5, features.shape[1]))
    result[np.arange(len(features)), component] = features
    return result.reshape(len(features), -1)


def local(gram, scale, mode):
    g = np.einsum("i,ijk->jk", weights(scale, mode) ** 2, gram)
    return 0.5 * (g + g.T)


def joint(systems, scale, mode):
    blocks = []
    for (a, b, n), s in zip(systems, weights(scale, mode), strict=True):
        if s > 0:
            blocks.append(np.column_stack((a, b)) * (s / np.sqrt(n)))
    return np.vstack(blocks)


def factor(g, z):
    """A square root of the augmented normal matrix, retaining target cross terms."""
    ev, v = np.linalg.eigh(g)
    require(ev[-1] > 0 and ev[0] >= -1.0e-11 * ev[-1], "Non-PSD local equations")
    h = np.sqrt(np.maximum(ev, 0.0))[:, None] * v.T
    return np.column_stack((h[:, :-1] @ z, h[:, -1]))


def normal(records, scale, mode):
    size = 5 * op.WIDTH + 1
    work = []
    total = np.zeros((size, size))
    for j, (g, f, c) in enumerate(records):
        s = factor(local(g, scale, mode), matrix(f, c))
        work.append(s)
        if (j + 1) % 48 == 0 or j + 1 == len(records):
            a = np.concatenate(work)
            total += a.T @ a
            work.clear()
    return total / len(records)


def solve(g):
    require(
        abs(g[-1, -1] - 1.0) < 1.0e-8 and np.isfinite(g).all(), "Inconsistent fit normalization"
    )
    system = g[:-1, :-1].copy()
    system.flat[:: len(system) + 1] += op.L2
    b = g[:-1, -1]
    w = np.linalg.solve(system, b)
    full = np.r_[w, -1.0]
    loss = float(full @ g @ full)
    ridge = op.L2 * float(w @ w)
    err = float(abs(system @ w - b).max())
    require(err < 1.0e-8 and loss > 0 and loss + ridge <= 1.0 + 1.0e-10, "Bad solve")
    return w.reshape(5, op.WIDTH), dict(
        initial=float(g[-1, -1]),
        objective=loss + ridge,
        data=loss,
        penalty=ridge,
        gradient=err,
        parameters=len(w),
    )


def slices(record, solution):
    gram, feat, comp = record
    val = (feat * solution[comp]).sum(1)
    full = np.r_[val, -1.0]
    return np.einsum("i,kij,j->k", full, gram, full)
