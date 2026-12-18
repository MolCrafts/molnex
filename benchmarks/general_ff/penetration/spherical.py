"""Cross energies from fixed, spherical Slater densities, including near-equal exponents.

No training, graph or simulation code is imported in this module.
"""

from __future__ import annotations

import math
from decimal import Decimal, localcontext

import molpy as mp
import numpy as np

from reference import COULOMB

METHODS = ("b5all", "b7s", "full", "valence", "native")
GRID = 0.025
SITES = "8607c3f614d36e07c21263b2a89606aa0d12ac53ae5cb6bcb443de74bf04b347"


def overlap_loss(ar, br):
    """Return 1-r U for two normalized exponential shells.

    Expand around u=(a+b)r/2, v=(a-b)r/2. Combining both residues before
    division leaves only the removable singularities sinh(v)/v and
    (cosh(v)-sinh(v)/v)/v². Evaluating them already multiplied by exp(-u)
    prevents overflow for very different exponents. The series is evaluated
    in the radius-independent v coordinate and includes terms through v¹².
    """
    u = 0.5 * (ar + br)
    v = 0.5 * (ar - br)
    h2 = (v / u) ** 2
    ea, eb = np.exp(-ar), np.exp(-br)
    c = 0.5 * (ea + eb)
    near = np.abs(v) < 0.25
    vv = np.where(near, 1.0, v)
    s = 0.5 * (eb - ea) / vv
    t = (c - s) / (vv * vv)
    if near.any():
        z = v[near] ** 2
        s0 = 1.0 / math.factorial(13)
        t0 = 14.0 / math.factorial(15)
        for j in range(5, -1, -1):
            s0 = s0 * z + 1.0 / math.factorial(2 * j + 1)
            t0 = t0 * z + (2 * j + 2) / math.factorial(2 * j + 3)
        scale = np.exp(-u[near])
        s = np.asarray(s)
        t = np.asarray(t)
        s[near] = s0 * scale
        t[near] = t0 * scale
    return (
        (16 + u * (2 - 3 * h2)) * c
        + u * ((9 + 3 * u + h2 * (9 - 2 * u - (1 + u) * h2)) * s + u * u * t)
    ) / 16


def one_cloud(x):
    return (1 + 0.5 * x) * np.exp(-x)


def valence_delta(d, a, b):
    """Correction numerator to the point-point interaction for a single valence cloud."""
    ca, va, ka = a
    cb, vb, kb = b
    x = ka * d
    y = kb * d
    return va * cb * one_cloud(x) + ca * vb * one_cloud(y) - va * vb * overlap_loss(x, y)


def site_arrays(site, left):
    q = np.asarray(site["q"])
    dim = len(q)
    z = np.asarray(site["z"])
    p = np.asarray(site["pop"])
    k = np.asarray(site["k"])
    core = np.asarray(site["core"])
    grid = np.asarray(site["grid"])
    control = np.asarray(site["b7s"])
    if (
        not dim
        or p.ndim != 2
        or p.shape != k.shape
        or p.shape[0] != dim
        or p.shape[1] == 0
        or any(v.shape != (dim,) for v in (z, core, grid, control))
        or not all(np.isfinite(v).all() for v in (z, q, p, k, control))
        or (k <= 0).any()
        or (p < 0).any()
        or (p[:, 0] <= 0).any()
        or (core <= 0).any()
    ):
        raise ValueError("Bad electrostatic table")
    if (
        np.max(np.abs(z - p.sum(1) - q)) > 1e-10
        or np.max(np.abs(q + p[:, 0] - core)) > 1e-10
        or not np.array_equal(grid, np.rint(k[:, 0] / GRID) * GRID)
        or (grid <= 0).any()
    ):
        raise ValueError("Inconsistent effective core, charge or grid")

    def shape(v):
        return v[:, None] if left else v[None, :]

    shells = tuple((shape(v), shape(w)) for v, w in zip(p.T, k.T, strict=True))
    return shape(q), shape(control), shape(z), shape(core), shape(grid), shells


def cross_distances(x, n):
    x = np.asarray(x, dtype=float)
    if x.ndim != 3 or not 0 < n < x.shape[1] or x.shape[2] != 3:
        raise ValueError("Invalid geometry batch")
    d = mp.Box(mp.core.Cell.undefined()).pairwise_distances(x[:, :n], x[:, n:])
    if not np.isfinite(d).all() or (d <= 0).any():
        raise ValueError("Nonpositive or invalid cross distances")
    return d


def evaluate(d, a, b):
    qa, sa, za, ca, ga, pa = site_arrays(a, True)
    qb, sb, zb, cb, gb, pb = site_arrays(b, False)
    if (
        d.ndim != 3
        or d.shape[1:] != (len(qa), qb.shape[1])
        or not np.isfinite(d).all()
        or not (d > 0).all()
    ):
        raise ValueError("Invalid dimer shape or distances")
    point = qa * qb
    inv = COULOMB / d
    full = np.zeros_like(d, dtype=float)
    valence = None
    for i, (v, k) in enumerate(pa):
        full += zb * v * one_cloud(k * d)
        for j, (w, l) in enumerate(pb):
            if i == 0:
                full += za * w * one_cloud(l * d)
            both = v * w * overlap_loss(k * d, l * d)
            full -= both
            if i == 0 and j == 0:
                valence = cb * v * one_cloud(k * d) + ca * w * one_cloud(l * d) - both
    grid = valence_delta(d, (ca, pa[0][0], ga), (cb, pb[0][0], gb))
    terms = (point, sa * sb, point + full, point + valence, point + grid)
    result = np.stack([np.sum(t * inv, axis=(1, 2)) for t in terms], axis=1)
    if not np.isfinite(result).all():
        raise ValueError("Nonfinite cross energy")
    return result


def precise_loss(r, a, b):
    """Independent high-precision reference using the original partial fractions."""
    with localcontext() as ctx:
        ctx.prec = 85
        r, a, b = map(Decimal.from_float, map(float, (r, a, b)))
        if a == b:
            x = a * r
            return float((-x).exp() * (1 + 11 * x / 16 + 3 * x * x / 16 + x**3 / 48))

        def part(k, l):
            gap = k * k - l * l
            return (-k * r).exp() * l**4 * ((3 * k * k - l * l) / gap**3 + k * r / (2 * gap**2))

        return float(part(a, b) + part(b, a))


def slow(d, a, b):
    """Compute in original core-core / core-cloud / cloud-cloud variables."""

    def shells(t, i, mode):
        pop = t["pop"][i]
        if mode == "full":
            return t["z"][i], [(p, k) for p, k in zip(pop, t["k"][i], strict=True) if p > 0]
        w = t["grid"][i] if mode == "native" else t["k"][i][0]
        return t["core"][i], [(pop[0], w)]

    def value(t, u, r):
        c, p = t
        e, q = u

        def phi(x):
            return 1 - (1 + x / 2) * math.exp(-x)

        total = (
            c * e - e * sum(v * phi(r * k) for v, k in p) - c * sum(v * phi(r * k) for v, k in q)
        )
        for v, k in p:
            for w, l in q:
                total += v * w * (1 - precise_loss(r, k, l))
        return total / r

    result = []
    for mode in METHODS:
        terms = []
        for (i, j), r in np.ndenumerate(d):
            if mode in ("b5all", "b7s"):
                col = "q" if mode == "b5all" else mode
                terms.append(a[col][i] * b[col][j] / r)
            else:
                terms.append(value(shells(a, i, mode), shells(b, j, mode), float(r)))
        result.append(COULOMB * math.fsum(terms))
    return np.asarray(result)
