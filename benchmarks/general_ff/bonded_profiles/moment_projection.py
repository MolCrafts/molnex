"""Approximate each Morse bond by a harmonic force over its length distribution."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from bonded_profiles import bond_moments as bm
from bonded_profiles import physics as h
from bonded_profiles import projection as p
from field_response.common import require


@dataclass(frozen=True)
class Method:
    mean_prior: float
    variance_prior: float
    mean_graph: float = 1.0
    variance_graph: float = 1.0
    strength: float = 0.0

    def __post_init__(self):
        weights = (self.mean_prior, self.variance_prior, self.mean_graph, self.variance_graph)
        require(
            all(0 <= w <= 1 for w in weights) and self.strength in (0, 0.05, 0.25, 1),
            "Invalid calibration weights",
        )


def gaussian(alpha, depth, shift, variance):
    """Expected half curvature and mean radial derivative, in kcal/mol and Å."""
    a = np.exp(-alpha * shift + 0.5 * alpha**2 * variance)
    b = np.exp(-2 * alpha * shift + 2 * alpha**2 * variance)
    return depth * alpha**2 * (2 * b - a), 2 * depth * alpha * (a - b)


@dataclass(frozen=True)
class BondProjection:
    distance: np.ndarray
    depth: np.ndarray
    alpha: np.ndarray
    variance: np.ndarray
    base_k: np.ndarray
    base_r: np.ndarray
    correction: np.ndarray
    seed: np.ndarray

    @classmethod
    def from_source(cls, g, c, profile, projected, options):
        require(profile in (h.GAFF2, h.OPLS), "Moment projection needs a harmonic target")
        r, depth = h.equilibrium(g.bond, h.split(g, c)[0], True)
        a = g.bond.seed[:, 2]
        var = options.thermal / (2 * depth * a**2)
        k0, gradient = gaussian(a, depth, 0, var)
        r0, k = h.equilibrium(g.bond, h.split(g, projected, profile)[0], False)
        require(np.allclose(k, k0, atol=1e-9, rtol=1e-12), "Unexpected projection stiffness")
        return cls(r, depth, a, var, k, r0, r0 - r + gradient / (2 * k), g.bond.seed[:, 0])

    def limits(self, r, k):
        r = np.clip(r, self.base_r - 0.025, self.base_r + 0.025)
        k = np.clip(k, 0.65 * self.base_k, 1.35 * self.base_k)
        return np.column_stack((k, 2 * k * (self.seed - r)))

    def coefficients(self, model, observed, method):
        m = (model[0] - self.distance) * (1 - method.mean_prior)
        v = model[1] * (1 - method.variance_prior) + self.variance * method.variance_prior
        if observed is not None:
            m = method.mean_graph * m + (1 - method.mean_graph) * (observed[0] - self.distance)
            v = method.variance_graph * v + (1 - method.variance_graph) * observed[1]
        # Outside the distribution support, avoid extrapolating the exponential.
        m = np.clip(m, -0.18, 0.18)
        v = np.clip(v, 0, 0.12**2)
        k0, gradient = gaussian(self.alpha, self.depth, m, v)
        k = np.clip(k0, 0.65 * self.base_k, 1.35 * self.base_k)
        r = self.distance + self.correction + m - gradient / (2 * k)
        return self.limits(r, k)

    def adapt(self, g, profile, start, model, observed, method, calibration=None, ref=None):
        y = start.copy()
        values = self.coefficients(model, observed, method)
        y[: values.size] = values.ravel()
        if method.strength:
            require(calibration is not None and ref is not None, "Missing calibration")
            y = p.refine(g, calibration, y, profile, ref, strength=method.strength)
            b = h.split(g, y, profile)[0]
            b[:] = self.limits(*h.equilibrium(g.bond, b, False))
        return y


def project(g, c, profile, geo, settings, network, rule, calibration=None):
    target, y, proof = p.project(g, c, profile, geo, settings)
    solver = BondProjection.from_source(g, c, profile, y, settings)
    method = Method(**rule["graph" if calibration is None else "calibrated"])
    observed = ref = None
    if calibration is not None:
        observed = bm.measure(g, calibration)
        d = h.SPACE.bond_lengths(calibration, g.bond.index) / g.bond.seed[g.bond.owner, 0]
        require(np.all((d >= 0.50) & (d <= 1.65)), "Calibration does not match bonds")
        ref = h.evaluate(g, calibration, c)
    coeff = solver.adapt(
        target, profile, y, network.estimate(g), observed, method, calibration, ref
    )
    raw, stiff = h.equilibrium(g.bond, h.split(g, coeff, profile)[0], False)
    proof.pop("morse_mean_displacement")
    proof.update(
        projection="moments",
        mean_displacement_A=float(abs(raw - solver.distance).mean()),
        stiffness_ratio=[
            float(v) for v in (np.min(stiff / solver.base_k), np.max(stiff / solver.base_k))
        ],
    )
    if calibration is not None:
        proof["calibration_frames"] = len(calibration)
        proof["calibration_in_sample_E_F_Fvec_joint"] = p.metrics(
            ref, h.evaluate(target, calibration, coeff, profile)
        ).tolist()
    return target, coeff, proof
