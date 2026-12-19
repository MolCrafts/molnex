"""Project a frozen internal energy to one target convention, without QM labels."""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.linalg import lstsq, solve

from bonded_profiles import physics as h
from bonded_profiles import vdw
from field_response.common import require

NPHI = 96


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
    phi = (np.arange(NPHI) + 0.5) * (2 * np.pi / NPHI)
    cp = np.cos(phi)[None]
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

    e0, f0 = values(old, h.INTERNAL.lj14)
    e1, f1 = values(new, profile.lj14)
    coul = (
        (h.INTERNAL.coul14 - profile.coul14)
        * vdw.COULOMB
        * (g.charge[i] * g.charge[l])[:, None]
        / radius
    )
    error = e0 - e1 + coul
    deriv = np.where(d > floor, (f0 - f1 - coul / radius) / radius, 0.0)
    factors = np.cos(np.arange(1, profile.orders + 1)[:, None] * phi)
    corr = (2 / NPHI) * (error @ factors.T)
    pieces = np.clip(corr, -3.0, 3.0) * weight[:, None]
    t += average(g.proper, owner, pieces)
    if mode == "slopes":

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
    if options.fold != "none":
        before = flat(rows)
        proof["one_four"] = fourier(g, target, rows, profile, (distance, bend), options.fold)
        if options.fold == "slopes":
            # Convert derivative shifts to bounded changes in the equilibrium values.
            old = h.split(g, before, profile)
            for n, radius in enumerate((0.018, 0.045)):
                u = rows[n]
                limit = 2 * u[:, 0] * radius
                if n == 1:
                    limit = np.where(g.angle.seed[:, 2] == 0, 0.0, limit)
                u[:, 1] = old[n][:, 1] + np.clip(u[:, 1] - old[n][:, 1], -limit, limit)
    return target, flat(rows), proof


def metrics(source, projected):
    e = h.centered(projected[0].sum(1) - source[0].sum(1))
    f = projected[1] - source[1]
    a, b = float(np.sqrt(np.mean(e**2))), float(np.sqrt(np.mean(f**2)))
    return np.array((a, b, np.sqrt(3) * b, np.hypot(a, b)))


def system(g, x, c, profile, ref):
    u, z = h.design(g, x, profile)
    pair, f = h.nonbonded(g, x, profile)
    force = z.reshape(-1, len(c))
    mat = np.concatenate([h.centered(u) / np.sqrt(len(x)), force / np.sqrt(force.shape[0])])
    rhs = np.r_[
        h.centered(ref[0].sum(1) - pair.sum(1)) / np.sqrt(len(x)),
        (ref[1] - f).ravel() / np.sqrt(force.shape[0]),
    ]
    return mat, rhs


def floor(g, x, c, profile, ref):
    """Relax positivity to get a lower bound with charge, LJ and symmetry fixed."""
    mat, rhs = system(g, x, c, profile, ref)
    answer, _, rank, _ = lstsq(mat, rhs, cond=1e-11, lapack_driver="gelsd")
    d = mat @ answer - rhs
    e, f = np.linalg.norm(d[: len(x)]), np.linalg.norm(d[len(x) :])
    return np.array((e, f, np.sqrt(3) * f, np.hypot(e, f))), rank


def refine(g, x, c, profile, ref, *, strength=0.012):
    """Optional regularized source matching using only user-supplied calibration poses."""
    require(
        len(x) >= 2 and strength > 0 and profile in (h.GAFF2, h.OPLS), "Insufficient calibration"
    )
    mat, rhs = system(g, x, c, profile, ref)
    b, a, t, i = h.split(g, c, profile)
    # Coupled curvature and slope corrections at the projected reference geometry.
    scale = flat(
        [
            np.tile([40.0, 10.0], (len(b), 1)),
            np.tile([12.0, 3.0], (len(a), 1)),
            np.ones_like(t) * 0.4,
            np.ones_like(i) * 0.9,
        ]
    )
    residual = rhs - mat @ c
    correction = mat * scale
    normal = correction.T @ correction
    normal.flat[:: len(normal) + 1] += strength
    update = solve(normal, correction.T @ residual, assume_a="pos")
    res = h.split(g, c + np.clip(update, -2.0, 2.0) * scale, profile)
    for old, new, rad, group in ((b, res[0], 0.025, g.bond), (a, res[1], 0.06, g.angle)):
        new[:, 0] = np.clip(new[:, 0], old[:, 0] * 0.65, old[:, 0] * 1.35)
        r0, _ = h.equilibrium(group, old, False)
        r1, _ = h.equilibrium(group, new, False)
        if group is g.angle:
            rad = np.where(group.seed[:, 2] == 0, 0.0, rad)
        new[:, 1] = 2 * new[:, 0] * (group.seed[:, 0] - np.clip(r1, r0 - rad, r0 + rad))
    res[3][:] = np.clip(res[3], 0.0, None)
    candidate = flat(res)
    change = mat @ (candidate - c)
    fraction = np.clip((change @ residual) / max(1e-14, change @ change), 0.0, 1.0)
    return c + fraction * (candidate - c)
