"""Frozen-geometry induced response, analytic derivatives and per-graph reference fits.

Coordinates enter the reference and the classical response operator only. A fitted
site vector is fixed once per graph. This module has no dynamical state.
"""

from __future__ import annotations

import molpy as mp
import numpy as np
from scipy.optimize import brentq, least_squares
from scipy.special import expit, logit

from field_response import common as c

PENALTY = 1.0e-4
ARMS = ("element_iso", "r1_iso", "dipole", "gradient")
EPS = 1.0e-6
# Graph 22 needs 1662 evaluations with the same tolerances for the eight-field fit.
MAX_EVAL = 4096


class Operator:
    def __init__(self, x, fields=None):
        x = np.asarray(x, float)
        self.fields = c.fields(x) if fields is None else np.asarray(fields, float)
        n = len(x)
        self.n = n
        c.require(
            self.fields.ndim == 2
            and self.fields.shape[0] == 3 * n
            and np.isfinite(self.fields).all(),
            "Field shape",
        )
        delta = x[:, None, :] - x[None, :, :]
        d = np.linalg.norm(delta, axis=-1)
        np.fill_diagonal(d, 1.0)
        c.require(np.isfinite(d).all() and d.min() > 0.2, "Coincident or invalid sites")
        self.r3 = d**3
        unit = delta / d[..., None]
        self.axis = unit[:, :, :, None] * unit[:, :, None, :]
        self.off = (1.0 - np.eye(n)) / self.r3
        self.eye = np.eye(3)

    def matrix(self, a):
        v = c.THOLE * self.r3 / np.sqrt(a[:, None] * a[None, :])
        e = np.exp(-v)
        f = -np.expm1(-v)
        g = f - v * e
        block = (f * self.off)[..., None, None] * self.eye - 3 * (g * self.off)[
            ..., None, None
        ] * self.axis
        h = block.transpose(0, 2, 1, 3).reshape(3 * self.n, 3 * self.n)
        h += np.diag(np.repeat(1.0 / a, 3))
        return h, v, e

    def solve(self, alpha, derivative=True):
        a = np.asarray(alpha, float)
        c.require(a.shape == (self.n,) and np.isfinite(a).all() and (a > 0).all(), "Invalid alpha")
        h, v, decay = self.matrix(a)
        # Require stability even for the trial vectors in the nonlinear solve.
        try:
            np.linalg.cholesky(h)
        except np.linalg.LinAlgError as err:
            raise ValueError("Non-positive mutual response") from err
        p = np.linalg.solve(h, self.fields)
        value = self.fields.T @ p
        if not derivative:
            return value
        # d(F' H^-1 F) = -P' dH P. Each off-diagonal pair contributes
        # once as a row and once as a column of the symmetric matrix.
        p = p.reshape(self.n, 3, -1)
        direct = p.transpose(0, 2, 1) @ p / a[:, None, None] ** 2
        scale = 0.5 * v * decay * self.off / a[:, None]
        blocks = scale[..., None, None] * (self.eye - 3 * v[..., None, None] * self.axis)
        dp = blocks.transpose(0, 2, 1, 3).reshape(self.n * 3, self.n * 3) @ p.reshape(
            self.n * 3, -1
        )
        partial = p.transpose(0, 2, 1) @ dp.reshape(p.shape)
        grad = direct + partial + partial.transpose(0, 2, 1)
        c.require(np.isfinite(value).all() and np.isfinite(grad).all(), "Invalid derivative")
        return value, grad


def isotropic(tensor):
    return float(np.trace(tensor[:3, :3]) / 3.0)


def rescale(op, prior, target):
    prior = np.asarray(prior, float)
    l = logit((prior - c.LOW) / (c.HIGH - c.LOW))

    def sites(t):
        return c.LOW + (c.HIGH - c.LOW) * expit(l + t)

    goal = isotropic(target)

    def loss(t):
        return isotropic(op.solve(sites(t), False)) - goal

    sign = -1 if loss(0.0) > 0.0 else 1
    for t in np.arange(0.25, 6.01, 0.25) * sign:
        if loss(t) * sign >= 0:
            root = brentq(loss, min(t, 0.0), max(t, 0.0), xtol=1e-13)
            result = sites(root)
            c.require(abs(loss(root)) < 1.0e-9, "Trace fit failed")
            return result, float(root)
    raise ValueError("Molecular response not bracketed")


class Objective:
    def __init__(self, op, group, prior, target, size, penalty=PENALTY):
        self.op = op
        self.size = size
        self.group = group = np.asarray(group)
        self.penalty = penalty
        self.target = np.asarray(target)[:size, :size]
        self.norm = float(np.linalg.norm(self.target))
        self.prior = np.log(np.asarray(prior, float))
        c.require(
            group.shape == (op.n,)
            and np.issubdtype(group.dtype, np.integer)
            and np.isfinite(self.prior).all()
            and self.prior.shape == (op.n,)
            and self.target.shape == (size, size)
            and size in (3, 8)
            and np.isfinite(self.norm)
            and self.norm > 0.0
            and penalty >= 0,
            "Fit domain",
        )
        groups = mp.core.AtomPartition(group)
        c.require(np.array_equal(groups.labels, np.arange(groups.n_classes)), "Fit domain")
        self.first = groups.first_rows
        self.J = groups.membership_matrix()
        self.scale = np.sqrt(penalty / op.n)
        self.cache = None

    def at(self, x):
        if self.cache is not None and np.array_equal(x, self.cache[0]):
            return self.cache[1:]
        sites = np.exp(x[self.group])
        value, derivative = self.op.solve(sites)
        d = self.size
        res = (value[:d, :d] - self.target).ravel() / self.norm
        mat = derivative[:, :d, :d].reshape(self.op.n, -1)
        jac = (mat.T * sites) @ self.J / self.norm
        full = np.r_[res, self.scale * (x[self.group] - self.prior)]
        grad = np.vstack((jac, self.scale * self.J))
        self.cache = (np.array(x, copy=True), full, grad)
        return full, grad

    def fit(self, start):
        x0 = np.log(np.asarray(start)[self.first])
        lower, upper = np.log([c.LOW + EPS, c.HIGH - EPS])
        opt = least_squares(
            lambda x: self.at(x)[0],
            np.clip(x0, lower, upper),
            jac=lambda x: self.at(x)[1],
            bounds=(lower, upper),
            method="trf",
            ftol=1.0e-10,
            xtol=1.0e-10,
            gtol=1.0e-10,
            max_nfev=MAX_EVAL,
        )
        c.require(
            opt.success and np.isfinite(opt.x).all(),
            "Unconverged reference fit " + str(opt.message),
        )
        values = np.exp(opt.x[self.group])
        return values, dict(
            evaluations=int(opt.nfev),
            limit=MAX_EVAL,
            status=int(opt.status),
            cost=float(2 * opt.cost),
            gradient=float(opt.optimality),
            boundary=int((opt.active_mask != 0).sum()),
        )


def identifiability(op, group, prior, target, size):
    obj = Objective(op, group, prior, target, size, 0.0)
    x = np.log(np.asarray(prior)[obj.first])
    jac = obj.at(x)[1][: size * size]
    singular = np.linalg.svd(jac, compute_uv=False)
    cutoff = singular[0] * 1.0e-8
    positive = singular[singular > cutoff]
    rank = len(positive)
    return dict(
        variables=len(x),
        rank=rank,
        nullity=len(x) - rank,
        condition=float(positive[0] / positive[-1]),
        singular=singular.tolist(),
    )


def errors(value, target):
    d = value - target
    return dict(
        isotropic=isotropic(value),
        uniform=float(np.linalg.norm(d[:3, :3])),
        mixed=float(np.linalg.norm(d[:3, 3:])),
        gradient=float(np.linalg.norm(d[3:, 3:])),
        full=float(np.linalg.norm(d)),
        relative=float(np.linalg.norm(d) / np.linalg.norm(target)),
    )


def calibrate(row, target):
    op = Operator(row["xyz"])
    group = np.asarray(row["group"])
    sites = {m: np.asarray(row[m], float) for m in ("element", "r1")}
    optim = {}
    for m in ("element", "r1"):
        values, t = rescale(op, sites[m], target)
        k = m + "_iso"
        sites[k] = values
        optim[k] = dict(shift=t)
    info = {}
    for m, size in (("dipole", 3), ("gradient", 8)):
        func = Objective(op, group, sites["r1"], target, size)
        sites[m], optim[m] = func.fit(sites["r1_iso"])
        info[m] = identifiability(op, group, sites["r1_iso"], target, size)
    results = {}
    for k, a in sites.items():
        val = op.solve(a, False)
        c.require(
            all(np.ptp(a[group == i]) < 1.0e-10 for i in np.unique(group)), "Equivalent atoms"
        )
        results[k] = dict(alpha=a.tolist(), tensor=val.tolist(), **errors(val, target))
    return dict(values=results, optim=optim, info=info, target=target.tolist(), index=row["index"])
