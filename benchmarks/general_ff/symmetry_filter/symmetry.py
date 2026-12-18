"""Diagnostics on the atomic point set and the allowed action of graph permutations.

This module does not take part in producing parameters. Report approximate symmetries
separately from any numerical regularisation used by the readout.
"""

from __future__ import annotations

import molpy as mp
import numpy as np

import axes
from field_response import common as c
from field_response.common import require

COLUMN = np.zeros((12, 8))
COLUMN[:3, :3] = np.eye(3)
COLUMN[3:, 3:] = c.basis().reshape(5, 9).T
LOOSE = 1.0e-3
STRICT = 1.0e-4


def relation(row):
    """Preserve both the chemical graph and the live native references."""
    n = len(row["z"])
    tag = np.zeros((n, n), np.int64)
    for a, b in row["bonds"]:
        tag[a, b] = tag[b, a] = 1
    for i, (kind, a, b, _) in enumerate(row["recipe"]):
        if kind in (axes.ZX, axes.PAIR, axes.AXIAL):
            tag[i, a] += 2
        if kind == axes.ZX:
            tag[i, b] += 4
        if kind == axes.BISECT:
            tag[i, a] += 8
            tag[i, b] += 8
    return tag


def candidates(row, x, eq, tol=LOOSE):
    """Exhaustive backtracking after safe distance and per-vertex exclusions."""
    n = len(x)
    require(
        x.shape == (n, 3) and n == len(row["z"]) == len(eq) and 0 < tol <= LOOSE,
        "Invalid point set",
    )
    d = mp.Box(mp.core.Cell.undefined()).pairwise_distances(x, x)
    eq = np.asarray(eq)
    tags = relation(row)
    color = np.column_stack((eq, row["z"], np.asarray(row["recipe"])[:, 0]))
    same = np.all(color[:, None] == color[None], axis=-1)
    delta = 2 * tol + 1.0e-10
    # Every pair distance moves by at most 2 tol if all point errors are within tol.
    signature = np.sort(d, axis=1)
    mask = abs(signature[:, None] - signature[None]).max(2) <= delta
    can = [np.flatnonzero(r) for r in (same & mask)]
    order = sorted(range(n), key=lambda i: len(can[i]))
    p = np.full(n, -1)
    used = np.zeros(n, dtype=bool)

    def visit(depth):
        if depth == n:
            yield p.copy()
            return
        i = order[depth]
        known = order[:depth]
        for j in can[i]:
            if used[j]:
                continue
            if any(
                abs(d[i, k] - d[j, p[k]]) > delta
                or tags[i, k] != tags[j, p[k]]
                or tags[k, i] != tags[p[k], j]
                for k in known
            ):
                continue
            p[i] = j
            used[j] = True
            yield from visit(depth + 1)
            used[j] = False
            p[i] = -1

    yield from visit(0)


def operations(row, x, eq):
    r = mp.op.center_points(x)[0]
    ops = []
    for p in candidates(row, r, eq):
        u, _, vt = np.linalg.svd(r.T @ r[p])
        for h in (1.0, -1.0):
            transform = (u * [1, 1, h]) @ vt
            gap = float(np.linalg.norm(r @ transform - r[p], axis=1).max())
            if gap <= LOOSE:
                ops.append((transform, gap, p))
    require(
        ops and any(np.linalg.norm(t - np.eye(3)) < 1.0e-7 for t, _, _ in ops),
        "Missing identity",
    )
    return ops


def action(rot):
    """Linear action on a vector plus the five orthonormal traceless components."""
    q = c.basis()
    a = np.zeros((8, 8))
    a[:3, :3] = rot.T
    a[3:, 3:] = np.einsum("kij,lij->kl", q, rot.T @ q @ rot)
    return a


def allowed(operations, tol):
    good = [(a, gap, p) for a, gap, p in operations if gap <= tol]
    # Symmetry is approximate. Treat sub-0.005 discrepancies as fixed directions.
    fixed = np.vstack([action(a) - np.eye(8) for a, _, _ in good]) / np.sqrt(len(good))
    _, s, vt = np.linalg.svd(fixed, full_matrices=False)
    count = int((s > 5.0e-3).sum())
    forbid = vt[:count].T
    return forbid, dict(
        operations=len(good),
        improper=sum(int(np.linalg.det(a) < 0) for a, _, _ in good),
        exchanges=sum(int(np.any(p != np.arange(len(p)))) for _, _, p in good),
        gap=max(t[1] for t in good),
        fixed=8 - count,
    )


def diagnose(item, sm, deltas):
    parent, x, _, eq = item
    r = mp.op.center_points(x)[0]
    thickness = float(np.linalg.svd(r, compute_uv=False)[-1] / np.sqrt(len(r)))
    ops = operations(parent, x, eq)
    u, s, _ = np.linalg.svd(COLUMN.T @ sm.a, full_matrices=False)
    weak = u[:, s < s[0] / 1.0e6]
    target = deltas[0]
    fluct = deltas[1:]
    require(s.shape == (8,) and abs(s - sm.spectrum).max() < 1.0e-10, "Inconsistent spectrum")

    def check(tol):
        f, info = allowed(ops, tol)
        coverage = (
            float(np.linalg.norm(f.T @ weak) ** 2 / weak.shape[1]) if weak.shape[1] else None
        )
        return dict(
            **info,
            coverage=coverage,
            leakage=float(np.linalg.norm(f.T @ COLUMN.T @ sm.a) / np.linalg.norm(sm.a)),
            magnitude=float(np.linalg.norm(f.T @ COLUMN.T @ target)),
            jitter=float(np.linalg.norm(fluct @ COLUMN @ f, axis=1).max())
            if len(fluct) > 1
            else None,
        )

    return dict(
        thickness=thickness,
        weak=weak.shape[1],
        condition=float(s[0] / s[-1]),
        spectrum=s.tolist(),
        strict=check(STRICT),
        loose=check(LOOSE),
        weak_target=float(np.linalg.norm(weak.T @ COLUMN.T @ target)),
        weak_spread=float(np.linalg.norm(fluct @ COLUMN @ weak, axis=1).max())
        if len(fluct) > 1
        else None,
    )
