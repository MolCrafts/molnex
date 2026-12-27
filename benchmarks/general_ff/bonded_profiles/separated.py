"""Fit format changes against a harmonic surrogate, then add the radial moment correction."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from bonded_profiles import bond_moments
from bonded_profiles import moment_projection as mp
from bonded_profiles import physics as h
from bonded_profiles import projection as p
from field_response.common import require

SURROGATE = replace(h.INTERNAL, morse=False)
STRENGTH = (0.0001, 0.001, 0.01, 0.1)
GRAPH = (0.45, 0.60, 0.75, 0.90, 1.0)
VARIANCE = (0.90, 1.0, 1.10)
STIFFNESS = (0.98, 0.99, 1.0, 1.01, 1.02)


@dataclass(frozen=True)
class Rule:
    strength: float
    graph: float
    variance: float
    stiffness: float

    def __post_init__(self):
        require(
            self.strength in STRENGTH
            and self.graph in GRAPH
            and self.variance in VARIANCE
            and self.stiffness in STIFFNESS,
            "Unregistered conversion",
        )


def radial(rule, model, measured_mean, methods):
    """Vectorize the harmonic moments for several global rules on a single graph."""
    blend, variance, stiff = (
        np.asarray([getattr(m, k) for m in methods])[:, None]
        for k in ("graph", "variance", "stiffness")
    )
    shift = np.clip(blend * model[0] + (1 - blend) * measured_mean - rule.distance, -0.18, 0.18)
    var = np.clip(variance * model[1], 0, 0.12**2)
    k, gradient = mp.gaussian(rule.alpha, rule.depth, shift, var)
    k = np.clip(k * stiff, 0.65 * rule.base_k, 1.35 * rule.base_k)
    center = rule.distance + shift - gradient / (2 * k)
    return np.stack([k, 2 * k * (rule.seed - center)], axis=-1)


@dataclass(frozen=True)
class Conversion:
    target: object
    profile: h.Convention
    calibration: np.ndarray
    standard: np.ndarray
    reference: tuple
    bare: np.ndarray
    solver: mp.BondProjection
    measured: np.ndarray
    proof: dict

    @classmethod
    def prepare(cls, g, c, profile, alt, settings, calibration):
        require(
            profile in (h.GAFF2, h.OPLS) and calibration is not None,
            "Need harmonic target and calibration",
        )
        x = np.asarray(calibration, float)
        mean, _ = bond_moments.measure(g, x)
        ratio = h.SPACE.bond_lengths(x, g.bond.index) / g.bond.seed[g.bond.owner, 0]
        require(np.all((ratio >= 0.5) & (ratio <= 1.65)), "Calibration does not match the graph")
        target, y, proof = p.project(g, c, profile, alt, settings)
        solver = mp.BondProjection.from_source(g, c, profile, y, settings)
        _, start, _ = p.project(g, c, profile, alt, replace(settings, fold="none"))
        bare = h.split(g, start, profile)[0].copy()
        # Only the radial potential changes here. Preserve even the fifth and sixth harmonics.
        surrogate = c.copy()
        surrogate[: bare.size] = bare.ravel()
        ref = h.evaluate(g, x, surrogate, SURROGATE)
        return cls(target, profile, x, y, ref, bare, solver, mean, proof)

    def compensate(self, strength):
        require(strength in STRENGTH, "Invalid regularizer")
        return p.refine(
            self.target,
            self.calibration,
            self.standard,
            self.profile,
            self.reference,
            strength=strength * max(25 / len(self.calibration), 1.0),
        )

    def add_radial(self, compensated, values):
        rule = self.solver
        b = h.split(self.target, compensated, self.profile)[0]
        raw = values + (b - self.bare)
        k = np.clip(raw[:, :, 0], 0.65 * rule.base_k, 1.35 * rule.base_k)
        r = np.clip(rule.seed - raw[:, :, 1] / (2 * k), rule.base_r - 0.025, rule.base_r + 0.025)
        result = np.stack([k, 2 * k * (rule.seed - r)], axis=-1).reshape(len(values), -1)
        require(np.isfinite(result).all(), "Nonfinite projection")
        return result

    def apply(self, model, method):
        coeff = self.compensate(method.strength)
        moment = radial(self.solver, model, self.measured, [method])
        coeff[: self.bare.size] = self.add_radial(coeff, moment)[0]
        return coeff


def project(g, c, profile, alt, settings, network, method, calibration):
    panel = Conversion.prepare(g, c, profile, alt, settings, calibration)
    y = panel.apply(network.estimate(g), method)
    ref = h.evaluate(g, panel.calibration, c)
    target = h.evaluate(panel.target, panel.calibration, y, profile)
    d, harm = h.equilibrium(g.bond, h.split(g, y, profile)[0], False)
    ratio = harm / panel.solver.base_k
    proof = dict(panel.proof)
    proof.pop("morse_mean_displacement")
    proof.update(
        projection="separated",
        calibration_frames=len(panel.calibration),
        calibration_in_sample_E_F_Fvec_joint=p.metrics(ref, target).tolist(),
        mean_displacement_A=float(abs(d - panel.solver.distance).mean()),
        stiffness_ratio=[float(ratio.min()), float(ratio.max())],
    )
    return panel.target, y, proof
