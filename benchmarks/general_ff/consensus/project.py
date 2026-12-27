"""Charge consensus on the zero-sum subspace of equivalent sites."""

from __future__ import annotations

import molpy as mp
import numpy as np

from reference import DEBYE

S = 0.011526529107344991
T = 0.1497455665794193


def validated(base, charges, xyz, eq):
    q, table, x = (np.asarray(v, dtype=float) for v in (base, charges, xyz))
    labels = np.asarray(eq)
    if (
        q.ndim != 1
        or not 1 <= len(q) <= 70
        or labels.shape != q.shape
        or labels.dtype.kind not in ("i", "u")
        or table.ndim != 2
        or table.shape[1] != len(q)
        or not 2 <= len(table) <= 8
        or x.shape != (*table.shape, 3)
        or not all(np.isfinite(r).all() for r in (q, table, x))
    ):
        raise ValueError("Expected two to eight aligned, finite charge sets and geometries")
    groups = mp.core.AtomPartition(labels)
    values = np.vstack([q, table])
    if np.max(abs(values.sum(1) - np.round(q.sum()))) > 1e-10:
        raise ValueError("Non-integer or inconsistent total charge")
    tie = groups.membership_matrix()
    if np.max(abs((values @ tie / groups.counts) @ tie.T - values)) > 1e-10:
        raise ValueError("Mismatched equivalent charges")
    return q, table, mp.op.center_points(x)[0], tie


def solve(base, charges, xyz, eq):
    q, table, x, tie = validated(base, charges, xyz, eq)
    if tie.shape[1] == 1:
        return q.copy()
    # Each column is constant within a group and orthogonal to the all-ones vector.
    sizes = tie.sum(0) ** 0.5
    zero = np.linalg.qr(sizes[:, None], mode="complete")[0][:, 1:]
    basis = (tie / sizes) @ zero
    y = x.transpose(0, 2, 1) @ basis
    alpha = len(q) * (DEBYE * S / T) ** 2
    h = 2 * np.eye(y.shape[-1]) + alpha * (y.transpose(0, 2, 1) @ y).mean(0)
    delta = table - q
    moments = np.einsum("kni,kn->ki", x, delta)
    rhs = basis.T @ delta.mean(0) + alpha * np.einsum("kij,ki->j", y, moments) / len(x)
    result = q + basis @ np.linalg.solve(h, rhs)
    if not np.isfinite(result).all() or abs(result.sum() - q.sum()) > 1e-10:
        raise ValueError("Invalid constrained charge")
    return result


def kkt(base, charges, xyz, eq):
    """Independent full Cartesian normal equations with explicit constraints."""
    q, table, x, _ = validated(base, charges, xyz, eq)
    n = len(q)
    constraints = [np.ones(n)]
    seen = {}
    for i, label in enumerate(eq):
        if label in seen:
            v = np.zeros(n)
            v[i] = 1
            v[seen[label]] = -1
            constraints.append(v)
        else:
            seen[label] = i
    c = np.asarray(constraints)
    single = np.eye(n) / (n * S * S)
    left = single.copy()
    right = np.zeros(n)
    for pos, v in zip(x, table, strict=True):
        terms = (single + DEBYE**2 * (pos @ pos.T) / (T * T)) / len(x)
        left += terms
        right += terms @ (v - q)
    aug = np.block([[left, c.T], [c, np.zeros((len(c), len(c)))]])
    delta = np.linalg.solve(aug, np.r_[right, np.zeros(len(c))])[:n]
    return q + delta


def objective(q, base, charges, xyz):
    diff = q - charges
    moment = DEBYE * np.einsum("kmj,km->kj", xyz, diff)
    return float(
        np.mean((q - base) ** 2) / S**2
        + np.mean(diff**2) / S**2
        + np.square(moment).sum(1).mean() / T**2
    )
