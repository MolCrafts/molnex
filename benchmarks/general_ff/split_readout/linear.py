"""Fixed-basis supervised residuals, their sum-only controls and identifiability."""

from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from split_readout import kernel as k
from split_readout.kernel import checked

HEADS = ("permanent", "other_s", "other_p", "total_s", "total_p")


def solve(x, y, reg=k.L2):
    """Solve each target with the same feature map and precision."""
    x, y = np.asarray(x), np.asarray(y)
    checked(
        x.ndim == y.ndim == 3
        and x.shape[:2] == y.shape[:2]
        and x.shape[1] == 4
        and x.shape[0] > 0
        and y.shape[2] == 5
        and x.dtype == y.dtype == np.float64
        and 0 < reg < 1
        and np.isfinite(x).all()
        and np.isfinite(y).all(),
        "Unpaired energy and force targets",
    )
    scale = np.array([1.0, k.SCALE, k.SCALE, k.SCALE])[None, :, None]
    n = len(x)
    a = (scale * x).reshape(4 * n, -1)
    b = (scale * y).reshape(4 * n, -1)
    system = (a.T @ a) / n
    system.flat[:: 1 + len(system)] += reg
    factor = cho_factor(system, lower=True)
    # Solve the controls independently, without building them from component weights.
    rhs = a.T @ b / n
    w = np.column_stack([cho_solve(factor, column) for column in rhs.T])
    diff = np.max(abs(system @ w - rhs))
    err = np.max(abs(w[:, :1] + w[:, 1:3] - w[:, 3:]))
    checked(diff <= 1e-9 and err < 1e-7, "Inconsistent ridge solution or target decomposition")
    lo, hi = np.linalg.eigvalsh(system)[[0, -1]]
    stats = dict(
        residual=float(diff),
        coefficients=float(err),
        condition=float(hi / lo),
        effective_dof=float(np.trace(cho_solve(factor, system - reg * np.eye(len(system))))),
        regularizer=float(reg),
        scale=k.SCALE,
        n=n,
        heads=list(HEADS),
    )
    return w, stats


def baseline(d):
    """Columns are permanent, short-only and short plus induction."""
    return np.stack([d["cloud"], d["s60"], d["m60"] + d["induced"]], axis=-1)


def targets(total, coulomb, initial):
    checked(
        total.shape == coulomb.shape
        and total.ndim == 2
        and total.shape[1] == 4
        and initial.shape == total.shape + (3,)
        and np.isfinite(initial).all()
        and np.isfinite(total).all()
        and np.isfinite(coulomb).all(),
        "Bad decomposition shapes or labels",
    )
    permanent = initial[:, :, 0]
    shared = coulomb - permanent
    remaining = total - coulomb
    parts = remaining[..., None] - initial[:, :, 1:]
    sums = total[..., None] - (permanent[..., None] + initial[:, :, 1:])
    return np.concatenate((shared[..., None], parts, sums), axis=2)


def predict(x, w, initial):
    checked(
        w.ndim == 2
        and w.shape == (x.shape[-1], 5)
        and x.shape[1] == 4
        and initial.shape == x.shape[:2] + (3,),
        "Unaligned prediction matrices",
    )
    delta = x @ w
    parts = initial + delta[:, :, :3]
    control = initial[:, :, :1] + initial[:, :, 1:] + delta[:, :, 3:]
    totals = parts[:, :, :1] + parts[:, :, 1:]
    err = float(np.max(abs(totals - control)))
    checked(np.isfinite(parts).all() and err < 1e-7, "Split and sum-only predictions differ")
    return parts, totals, err


def null_test(x, w, initial):
    before, energy, _ = predict(x, w, initial)
    rng = np.random.default_rng(8801)
    test = w.copy()
    perturbation = rng.standard_normal((w.shape[0], 1))
    test[:, :1] += perturbation
    test[:, 1:3] -= perturbation
    after, moved, _ = predict(x, test, initial)
    total = float(abs(energy - moved).max())
    visible = abs(before - after).max(axis=(0, 2))
    checked(
        total < 1e-8 and np.min(visible) > 1e-3,
        "Expected an observable shift in each component only",
    )
    return dict(change=total, observed=visible.tolist())
