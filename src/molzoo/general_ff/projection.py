"""Project a frozen internal energy to one target convention, without QM labels."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from . import physics as h
from . import vdw
from .calibration import Calibration, Ensemble, calibration_plan, floor, metrics, refine, system
from .validation import require

__all__ = [
    "Calibration",
    "Ensemble",
    "Settings",
    "average",
    "calibrated",
    "calibration_plan",
    "flat",
    "floor",
    "fourier",
    "harmonic",
    "metrics",
    "project",
    "refine",
    "system",
    "target_graph",
]

NPHI = 96
_PHASES = (np.arange(NPHI) + 0.5) * (2 * np.pi / NPHI)
_FACTORS = np.cos(np.arange(1, h.INTERNAL.orders + 1)[:, None] * _PHASES)
_FACTORS.flags.writeable = False


@dataclass(frozen=True)
class Settings:
    thermal: float = 0.0
    fold: str = "none"
    adjust_sigma: bool = False


def target_graph(g, profile, alternatives, adjust):
    if adjust and profile == h.OPLS:
        values = alternatives[g.types]
        require(np.array_equal(g.well, values[:, 1]), "Unexpected change of epsilon")
        return replace(g, sigma=values[:, 0])
    return g


def fourier(g, target, c, profile, geometries, mode):
    require(mode in ("fourier", "slopes"), "Unknown projection")
    b, a, t, _ = c
    if not len(t):
        return dict(paths=0)
    bond, angle = geometries
    edges = np.zeros((len(g.z), len(g.z)), int)
    i, j = g.bond.index.T
    edges[i, j] = edges[j, i] = g.bond.owner
    bends = {}
    for idx, k in zip(g.angle.index, g.angle.owner, strict=True):
        bends[tuple(idx)] = bends[tuple(idx[::-1])] = k
    # There may be two length-3 paths through a ring. A shorter path vetoes both.
    allowed = set(map(tuple, g.pairs[g.onefour]))
    paths = []
    for n, (i, j, k, l) in enumerate(g.proper.index):
        if (min(i, l), max(i, l)) in allowed:
            paths.append(
                (
                    i,
                    l,
                    g.proper.owner[n],
                    edges[i, j],
                    edges[j, k],
                    edges[k, l],
                    bends[i, j, k],
                    bends[j, k, l],
                )
            )
    if not paths:
        return dict(paths=0)
    i, l, owner, ab, bc, cd, theta, gamma = np.asarray(paths).T
    _, inverse, count = np.unique(
        np.minimum(i, l) * len(g.z) + np.maximum(i, l), return_inverse=True, return_counts=True
    )
    weight = 1 / count[inverse.reshape(-1)]
    factors = _FACTORS[: profile.orders]
    cp = factors[:1]
    left, mid, right = [bond[v, None] for v in (ab, bc, cd)]
    c1, c2 = [np.cos(angle[v, None]) for v in (theta, gamma)]
    s1, s2 = [np.sin(angle[v, None]) for v in (theta, gamma)]
    diff = mid - left * c1 - right * c2
    y = left * s1
    z = right * s2
    d = np.sqrt(np.maximum(1e-16, diff * diff + y * y + z * z - 2 * y * z * cp))
    old = vdw.mix(g.sigma[i], g.sigma[l], h.INTERNAL.mix)[:, None]
    new = vdw.mix(target.sigma[i], target.sigma[l], profile.mix)[:, None]
    floor = np.maximum(1.50, 0.98 * np.maximum(old, new))
    radius = np.maximum(d, floor)
    eps = np.sqrt(g.well[i] * g.well[l])[:, None]

    def values(s, scale):
        u = (s / radius) ** 6
        return 4 * eps * scale * (u * u - u), 24 * eps * scale * u * (1 - 2 * u) / radius

    coul = (
        (h.INTERNAL.coul14 - profile.coul14)
        * vdw.COULOMB
        * (g.charge[i] * g.charge[l])[:, None]
        / radius
    )
    # GAFF2 preserves both mixing and the LJ scale. Only Coulomb changes.
    if profile.lj14 == h.INTERNAL.lj14 and np.array_equal(old, new):
        error, radial = coul, -coul / radius
    else:
        e0, f0 = values(old, h.INTERNAL.lj14)
        e1, f1 = values(new, profile.lj14)
        error, radial = e0 - e1 + coul, f0 - f1 - coul / radius
    corr = (2 / NPHI) * (error @ factors.T)
    pieces = np.clip(corr, -3.0, 3.0) * weight[:, None]
    t += average(g.proper, owner, pieces)
    if mode == "slopes":
        deriv = np.where(d > floor, radial / radius, 0.0)

        def add(group, ids, slopes, coeff):
            for idx, grad in zip(ids, slopes, strict=True):
                increment = weight * (deriv * grad).mean(1)
                coeff[:, 1] += average(group, idx, increment)

        z1 = y - z * cp
        z2 = z - y * cp
        add(g.bond, (ab, bc, cd), (-diff * c1 + z1 * s1, diff, -diff * c2 + z2 * s2), b)
        add(
            g.angle,
            (theta, gamma),
            (left * (diff * s1 + z1 * c1), right * (diff * s2 + z2 * c2)),
            a,
        )
    centered = h.centered(error.T).T
    return dict(
        paths=len(i),
        pairs=len(count),
        excluded_paths=len(g.proper.index) - len(i),
        clipped_fraction=float(np.mean(d < floor)),
        rotation_rms=float(np.sqrt(np.mean(centered**2))),
        residual_rms=float(np.sqrt(np.mean((centered - corr @ factors) ** 2))),
    )


def average(group, ids, values):
    output = np.zeros((group.count, *values.shape[1:]))
    np.add.at(output, ids, values)
    counts = np.bincount(group.owner, minlength=group.count).astype(float)
    return output / counts.reshape(-1, *([1] * (values.ndim - 1)))


def flat(c):
    return np.concatenate([t.ravel() for t in c])


def project(g, source, profile, alternative, options):
    if profile == h.INTERNAL:
        return g, source.copy(), dict()
    target, coeff, proof, _ = harmonic(g, source, profile, alternative, options)
    return target, coeff, proof


def harmonic(g, source, profile, alternative, options):
    """Return the converted table and the bare radial rows before 1–4 compensation."""
    require(profile in (h.GAFF2, h.OPLS) and 0 <= options.thermal <= 8.0, "Unknown target settings")
    target = target_graph(g, profile, alternative, options.adjust_sigma)
    b, a, t, i = h.split(g, source)
    distance, depth = h.equilibrium(g.bond, b, True)
    bend, _ = h.equilibrium(g.angle, a, False)
    alpha = g.bond.seed[:, 2]
    # For x ~ N(0,T/(2K)) project the exact Morse force onto {1,x}.
    k = depth * alpha**2
    var = options.thermal / (2 * k)
    y = np.exp(0.5 * var * alpha**2)
    z = y**4
    new_k = k * (2 * z - y)
    delta = distance - g.bond.seed[:, 0] + (z - y) / (alpha * (2 * z - y))
    rows = [
        np.column_stack([new_k, -2 * new_k * delta]),
        a.copy(),
        t[:, : profile.orders].copy(),
        i.copy(),
    ]
    proof = dict(
        morse_mean_displacement=float(np.mean(abs(delta - distance + g.bond.seed[:, 0]))),
        discarded_orders=int(6 - profile.orders),
        target_mix=profile.mix,
    )
    bare = rows[0].copy()
    if options.fold != "none":
        proof["one_four"] = fourier(g, target, rows, profile, (distance, bend), options.fold)
        if options.fold == "slopes":
            # Convert derivative shifts to bounded changes in the equilibrium values.
            initial = (bare, a)
            for n, radius in enumerate((0.018, 0.045)):
                u = rows[n]
                limit = 2 * u[:, 0] * radius
                if n == 1:
                    limit = np.where(g.angle.seed[:, 2] == 0, 0.0, limit)
                u[:, 1] = initial[n][:, 1] + np.clip(u[:, 1] - initial[n][:, 1], -limit, limit)
    return target, flat(rows), proof, bare


def calibrated(g, c, profile, geo, settings, calibration=None):
    """Standard projection with optional matching to the internal pose energies and forces."""
    target, y, proof = project(g, c, profile, geo, settings)
    if calibration is not None:
        require(profile != h.INTERNAL, "Internal parameters never use input conformations")
        poses = Ensemble.for_graph(g, calibration)
        fit = Calibration(target, profile, poses, poses.evaluate(g, c, h.INTERNAL))
        y = fit.refine(y)
        proof["calibration_frames"] = fit.frames
        proof["calibration_in_sample_E_F_Fvec_joint"] = fit.metrics(y).tolist()
    return target, y, proof
