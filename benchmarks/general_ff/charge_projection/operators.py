"""Reduce many poses to a graph-level quadratic form. Keep static graph coefficients explicit."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from charge_projection import transfer as tf
from deformation import basis
from field_response.common import require

RESPONSE = 0.5
PENALTY = 16.0
WEIGHT = {0: 0.7, -1: 0.15, 1: 0.15}
REGULARIZATION = (0.001, 0.01, 0.1)


@dataclass(frozen=True)
class Observation:
    design: np.ndarray
    sens: np.ndarray
    neutral: np.ndarray
    target: np.ndarray
    rot: np.ndarray

    def apply(self, params):
        v = self.design @ params
        return self.neutral[:, :, None] + self.sens @ tf.bounded(v), np.abs(v).max(0)


def make(g, w, x, y):
    table = tf.corrected(g, w, None)
    design = tf.design(g, w)
    sens = tf.field_jacobian(table, x)
    baseline = tf.absolute(g, table, x)
    rot = basis.align(x, g.z > 1)
    require(
        sens.shape == (len(x), 3, len(g.z)) and baseline.shape == y.shape == (len(x), 3),
        "Frame size",
    )
    return Observation(design, sens, baseline, y, rot)


def matrix(r):
    return np.concatenate((r.sens, (r.target - r.neutral)[:, :, None]), axis=2)


def direct(r):
    a = matrix(r)
    z = np.concatenate(
        (a / np.sqrt(len(a)), np.sqrt(RESPONSE / (len(a) - 1)) * basis.differences(a, r.rot))
    ).reshape(-1, a.shape[-1])
    q = np.vstack((z, np.sqrt(PENALTY) * np.eye(a.shape[-1])[:-1]))
    return np.column_stack((q[:, :-1] @ r.design, q[:, -1]))


def measure(r):
    def normal(v):
        a = v.reshape(-1, v.shape[-1])
        return a.T @ a / len(v)

    v = matrix(r)
    q = normal(v) + RESPONSE * normal(basis.differences(v, r.rot))
    q[:-1, :-1].flat[:: len(q)] += PENALTY
    n, p = r.design.shape
    m = np.zeros((n + 1, p + 1))
    m[:n, :p] = r.design
    m[-1, -1] = 1
    return m.T @ (q @ m)


def solve(gram, mode, reg):
    ids = tf.ids(mode)
    cov = gram[np.ix_(ids, ids)]
    y = gram[ids, -1]
    ridge = reg * cov.trace() / len(ids)
    require(ridge > 0, "Degenerate projection")
    system = cov + ridge * np.eye(len(ids))
    condition = float(np.linalg.cond(system))
    result = np.zeros(tf.SIZE)
    result[ids] = np.linalg.solve(system, y)
    err = float(np.max(abs(system @ result[ids] - y)))
    residual = np.r_[result, -1.0]
    loss = float(residual @ gram @ residual)
    require(
        np.isfinite(result).all()
        and condition < 1e10
        and err < 1e-8
        and 0.0 <= loss <= gram[-1, -1] + 1e-9,
        "Unstable calibration",
    )
    return result, dict(
        ridge=float(ridge),
        condition=condition,
        residual=err,
        coeff_l2=float(np.linalg.norm(result)),
        objective=loss,
        objective_base=float(gram[-1, -1]),
        slots=len(ids),
    )


def score(r, params):
    p, peak = r.apply(params)
    err = np.linalg.norm(r.target[:, :, None] - p, axis=1)
    d = basis.differences(p, r.rot)
    ref = basis.differences(r.target, r.rot)
    change = np.linalg.norm(d - ref[:, :, None], axis=1)
    opposite = np.einsum("fdi,fd->fi", d, ref) < 0
    stats = np.column_stack(
        (err.mean(0), change.mean(0), err[0], err[1:].mean(0), opposite.sum(0), peak, err.max(0))
    )
    require(np.isfinite(stats).all(), "Nonfinite score")
    return stats


def verify(r, g, w, x, seed=135):
    rng = np.random.default_rng(seed)
    pilot = rng.normal(size=tf.SIZE) * 0.0005
    coefficients = np.column_stack((pilot, pilot * 100, np.zeros_like(pilot)))
    predicted, peaks = r.apply(coefficients)
    gap = net = 0.0
    for j, k in enumerate(coefficients.T):
        t = tf.corrected(g, w, k)
        y = tf.absolute(g, t, x)
        net = max(net, abs(float((t.charges - g.q).sum())))
        gap = max(gap, float(abs(y - predicted[:, :, j]).max()))
    require(gap < 1e-9 and net < 1e-10, "Static table discrepancy")
    op = np.linalg.qr(rng.standard_normal((3, 3)))[0]
    shift = rng.standard_normal(3)
    j = tf.field_jacobian(tf.corrected(g, w, None), x @ op + shift)
    np.testing.assert_allclose(
        j @ (tq := tf.bounded(r.design @ pilot)), (r.sens @ tq) @ op, rtol=0, atol=1e-10
    )
    index = rng.permutation(len(g.z))
    order = np.argsort(index)
    translated = replace(
        g,
        z=g.z[index],
        state=g.state[index],
        nodes=g.nodes[index],
        axes=g.axes[index],
        eq=g.eq[index],
        bonds=order[g.bonds[:, ::-1]],
    )
    permutation = float(abs(tf.design(translated, w) - r.design[index]).max())
    require(permutation < 1e-9, "Non-covariant charge operator")
    return dict(gap=gap, net=net, permutation=permutation, extreme=float(peaks.max()))


def pilot(tests):
    a = np.vstack([direct(r) for r in tests]) / np.sqrt(len(tests))
    cov = np.mean([measure(r) for r in tests], axis=0)
    np.testing.assert_allclose(cov, a.T @ a, rtol=1e-10, atol=1e-10)
    rng = np.random.default_rng(135)
    x, y = a[:, :-1], a[:, -1]
    w = rng.normal(size=x.shape[1]) * 0.0005
    raw = x @ w - y
    v = np.r_[w, -1.0]
    loss = float(abs(raw @ raw - v @ cov @ v))
    grad = 2 * (x.T @ raw)
    vector = 2 * (cov @ v)[:-1]
    update_gap = float(np.max(abs((w - 1e-5 * grad) - (w - 1e-5 * vector))))
    grad_gap = float(abs(grad - vector).max())
    d = rng.normal(size=len(w))
    d /= np.linalg.norm(d)

    def objective(t):
        residual = x @ (w + t * d) - y
        return residual @ residual

    step = 1.0e-5
    fd = float(abs((objective(step) - objective(-step)) / (2 * step) - vector @ d))
    beta, info = solve(cov, "all", REGULARIZATION[1])
    aug = np.vstack((x, np.sqrt(info["ridge"]) * np.eye(len(w))))
    oracle = np.linalg.lstsq(aug, np.r_[y, np.zeros(len(w))], rcond=None)[0]
    check = float(abs(oracle - beta).max())
    synthetic = np.linalg.lstsq(x, x @ w, rcond=1.0e-11)[0]
    gap = float(np.linalg.norm(x @ (synthetic - w)) / np.linalg.norm(x @ w))
    require(max(loss, grad_gap, fd, update_gap, check, gap) < 1e-7, "Numerical pilot")
    return dict(
        loss=loss,
        gradient=grad_gap,
        finite_difference=fd,
        update=update_gap,
        dense_solution=check,
        synthetic=gap,
        gram_peak=float(abs(cov - a.T @ a).max()),
        objective=info,
    )
