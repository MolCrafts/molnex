"""Algebraic decomposition at a supplied geometry. No time integration or parameter search."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import permutations

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from field_response.common import THOLE, require
from field_response.induced import Operator
from nonbonded.induction import ELECTRIC

AXES = ("internal", "field", "coupling")
LABELS = ("element", "r1", "element_iso", "r1_iso", "dipole", "gradient")


@dataclass(frozen=True)
class Frame:
    x: np.ndarray
    fragments: np.ndarray
    q: np.ndarray
    dipole: np.ndarray
    tensor: np.ndarray
    work: np.ndarray

    def __post_init__(self):
        n = len(self.x)
        require(
            self.x.shape == self.dipole.shape == (n, 3)
            and self.q.shape == self.fragments.shape == (n,)
            and self.tensor.shape == (n, 3, 3)
            and self.work.shape == (n, n)
            and self.work.dtype == bool
            and not self.work.diagonal().any()
            and not (self.work & self.cross).any()
            and (self.work == self.work.T).all()
            and tuple(np.unique(self.fragments)) in ((0, 1), (0, 1, 2))
            and all(np.isfinite(a).all() for a in (self.x, self.q, self.dipole, self.tensor)),
            "Inconsistent fragment geometry",
        )

    @property
    def cross(self):
        return self.fragments[:, None] != self.fragments[None, :]


def source(frame, alpha=None):
    """Electric field on i from j in e/Å². Tensor is the AMOEBA internal quadrupole."""
    delta = frame.x[:, None, :] - frame.x[None, :, :]
    d2 = (delta * delta).sum(2)
    np.fill_diagonal(d2, 1.0)
    require(np.isfinite(d2).all() and d2.min() > 0.04, "Invalid field geometry")
    d3 = d2**1.5
    if alpha is None:
        f3 = 1.0 / d3
        f5 = 3.0 / (d3 * d2)
        f7 = 15.0 / (d3 * d2 * d2)
    else:
        require(
            alpha.shape == frame.q.shape and (alpha > 0).all() and np.isfinite(alpha).all(),
            "Invalid damping radii",
        )
        u = THOLE * d3 / np.sqrt(np.outer(alpha, alpha))
        e = np.exp(-u)
        f3 = -np.expm1(-u) / d3
        f5 = 3 * (1 - (1 + u) * e) / (d3 * d2)
        f7 = 15 * (1 - (1 + u + 0.6 * u * u) * e) / (d3 * d2 * d2)
    v = np.einsum("jkl,ijl->ijk", frame.tensor, delta)
    scale = (
        frame.q[None, :] * f3
        + (frame.dipole[None, :, :] * delta).sum(2) * f5
        + (v * delta).sum(2) * f7
    )
    value = (
        scale[:, :, None] * delta
        - frame.dipole[None, :, :] * f3[:, :, None]
        - 2 * v * f5[:, :, None]
    )
    value[np.diag_indices(len(value))] = 0
    return value


@dataclass(frozen=True)
class Response:
    local: np.ndarray
    work: np.ndarray
    external: np.ndarray
    coupling: np.ndarray
    separate: np.ndarray


def build(frame, alpha):
    fields = source(frame, alpha)
    g = np.einsum("ijk,ij->ik", fields, frame.work).ravel()
    f = (fields * frame.cross[:, :, None]).sum(1).ravel()
    separate = np.stack(
        [
            fields[:, frame.fragments == j].sum(1) * (frame.fragments != j)[:, None]
            for j in np.unique(frame.fragments)
        ],
        axis=-1,
    ).reshape(len(f), -1)
    np.testing.assert_allclose(separate.sum(1), f, atol=1e-13, rtol=0)
    h = Operator(frame.x).matrix(alpha)[0]
    mask = np.repeat(np.repeat(frame.cross, 3, 0), 3, 1)
    return Response(np.where(mask, 0.0, h), g, f, np.where(mask, h, 0.0), separate)


def solve(h, b):
    require(
        h.shape == (len(b), len(b))
        and np.isfinite(h).all()
        and np.isfinite(b).all()
        and np.max(abs(h - h.T)) < 1e-11,
        "Non-symmetric or invalid static response",
    )
    try:
        coeff = cho_factor(h, lower=True, check_finite=False)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Unstable combination") from exc
    result = cho_solve(coeff, b, check_finite=False)
    residual = float(np.max(abs(h @ result - b)))
    require(residual < 1e-10 and np.isfinite(result).all(), "Inaccurate response solve")
    return result, residual


def independent(r):
    """No interfragment mutual coupling. Each receiver contributes once to the cross term."""
    mu, res = solve(r.local, r.external)
    energy = -0.5 * ELECTRIC * ((r.external + r.work) @ mu)
    p, res2 = solve(r.local, r.separate)
    products = r.separate.T @ p
    np.testing.assert_allclose(products, products.T, atol=1e-11, rtol=0)
    return float(energy), float(-ELECTRIC * np.triu(products, 1).sum()), max(res, res2)


def contributions(values):
    v = np.asarray(values, dtype=float)
    require(v.shape == (8,) and np.isfinite(v).all(), "Need all eight fixed combinations")
    out = np.zeros(3)
    for order in permutations(range(3)):
        mask = 0
        for j in order:
            nxt = mask | (1 << j)
            out[j] += v[nxt] - v[mask]
            mask = nxt
    out /= 6
    require(abs(out.sum() - (v[7] - v[0])) < 1e-9, "Non-closing attribution")
    return dict(zip(AXES, out.tolist(), strict=True))


def switch(a, b):
    """Bit 0 changes the molecular block, 1 the applied field and 2 cross coupling."""
    choices = (a, b)
    values = np.zeros(8)
    residuals = []
    for i, ra in enumerate(choices):
        rhs = np.column_stack((a.external, b.external))
        for j, rb in enumerate(choices):
            mu, r = solve(ra.local + rb.coupling, rhs)
            residuals.append(r)
            values[[i + 4 * j, i + 4 * j + 2]] = (
                -0.5 * ELECTRIC * np.sum(mu * (rhs + ra.work[:, None]), axis=0)
            )
    return values, max(residuals)


def layout(frame, alphas):
    require(set(alphas) == set(LABELS), "Missing polarizability arm")
    parts = {k: build(frame, v) for k, v in alphas.items()}
    panels = {}
    residual = 0.0
    for key, p in parts.items():
        separate, cross, err = independent(p)
        switches, delta = switch(parts["element"], p)
        residual = max(residual, err, delta)
        panels[key] = dict(values=switches.tolist(), isolated=separate, cross=cross)
    return panels, residual


def nonadditive(results, reference):
    require(set(results) == {"abc", "ab", "bc", "ca"}, "Missing a subcluster")
    models = {}
    peak = 0.0
    for label in LABELS:
        abc = results["abc"][label]
        pairs = [results[s][label] for s in ("ab", "bc", "ca")]
        curve = np.array(abc["values"]) - np.sum([p["values"] for p in pairs], axis=0)
        leading = abc["isolated"] - sum(p["isolated"] for p in pairs)
        discrepancy = abs(leading - abc["cross"])
        require(
            discrepancy < 1e-8 and max(abs(p["cross"]) for p in pairs) < 1e-10,
            "External-field identity failed",
        )
        peak = max(peak, discrepancy)
        bias = curve - reference
        models[label] = dict(
            nonadditive=float(curve[-1]),
            leading=leading,
            coupled=float(curve[-1] - leading),
            error=float(bias[-1]),
            total_shift=contributions(curve),
            mae_shift=contributions(abs(bias)),
            combinations=curve.tolist(),
        )
    return models, peak
