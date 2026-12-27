"""C2 continuation of the compressed Lennard-Jones wall, preserving its attractive tail."""

from __future__ import annotations

import numpy as np

from bonded_profiles import vdw
from field_response.common import require

HYDROGEN = np.array([int(t.startswith("H.")) for t in vdw.NAMES])
GRID = [
    (b / 100, k)
    for b in range(78, 107, 2)
    for k in (1.25, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0)
]


def constants(shape):
    b, k = shape
    a = b**-6
    value = 4 * a * (a - 1)
    g0 = 24 * a * (2 * a - 1)
    g1 = 144 * a * (4 * a - 1)
    residual = g1 - k * g0
    require(0.78 <= b <= 1.06 and k > 1 and min(g0, residual) > 0, "Unstable continuation")
    return b, k, value, g0, residual


def compressed(u, shape):
    """Potential divided by epsilon, and repulsive force times r divided by epsilon."""
    b, k, value, g0, residual = constants(shape)
    t = np.log(b / u)
    e = np.expm1(k * t)
    j = t * (1 + e) - e / k
    return value + (g0 * e + residual * j) / k, (g0 + residual * t) * (1 + e)


def lj(u):
    a = u**-6
    return 4 * a * (a - 1), 24 * a * (2 * a - 1)


def evaluate(r, sigma, epsilon, types, settings):
    u = np.asarray(r, dtype=float) / sigma
    require(np.all(u > 0) and len(settings) == 3, "Invalid radius or table")
    v, g = lj(u)
    v, g = np.array(v), np.array(g)
    for i, k in enumerate(settings):
        mask = (types == i) & (u < k[0])
        v[mask], g[mask] = compressed(u[mask], k)
    return epsilon * v, epsilon * g / r


def check():
    max_f = max_e = max_g = max_second = 0
    for shape in GRID:
        b, k, value, g0, r = constants(shape)
        e, g = compressed(b, shape)
        max_e = max(max_e, float(abs(lj(b)[0] - e)))
        max_g = max(max_g, float(abs(lj(b)[1] - g)))
        y = np.linspace(0.25, b, 51)
        force = compressed(y, shape)[1] / y
        de = (compressed(y - 1.0e-6, shape)[0] - compressed(y + 1.0e-6, shape)[0]) / (2.0e-6)
        max_f = max(max_f, float(np.max(abs(de - force) / (1 + abs(force)))))
        h = 1.0e-5

        def d2(fn):
            return (fn(b * np.exp(-h))[1] - fn(b * np.exp(h))[1]) / (2 * h)

        max_second = max(
            max_second, float(abs(d2(lambda u: compressed(u, shape)) - d2(lj)) / abs(d2(lj)))
        )
        require(np.all(np.diff(force) < 0) and np.all(force > 0) and k > 1, "Invalid core")
    require(max(max_e, max_g, max_f, max_second) < 1.0e-7, "Continuity or derivative")
    return dict(
        trials=len(GRID),
        join_energy=max_e,
        join_slope=max_g,
        force_relative=max_f,
        second_relative=max_second,
    )
