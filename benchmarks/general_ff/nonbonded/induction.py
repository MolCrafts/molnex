"""Optional static polarizabilities, evaluated by the native mutual Thole convention.

There is one polarization group per molecule. Direct polarization within a
group is off, all mutual fields are on. The p-field for the energy also
includes same-group charges separated by more than four bonds. The latter
are tracked separately to distinguish the pure external-field diagnostic.
"""

from __future__ import annotations

import molpy as mp
import numpy as np

import chemistry
from nonbonded.identity import explicit

ELECTRIC = 332.063713
THOLE = 0.39
# Same small organic prior as experiment 14. Values for F/P/Br/I are
# exploratory extensions, never derived from external force-field predictions.
PRIOR = {1: 0.35, 6: 1.2, 7: 1.0, 8: 0.8, 9: 0.55, 15: 3.2, 16: 2.7, 17: 2.3, 35: 3.3, 53: 5.1}
ELEMENT = {
    **PRIOR,
    **dict(
        zip(
            (1, 6, 7, 8, 16, 17),
            (
                0.22100051186521635,
                2.1184140191839327,
                1.752231051232563,
                0.9042651457145748,
                3.8166499714318816,
                2.695002494393473,
            ),
            strict=True,
        )
    ),
}
ORIGIN = "691c2c8246a3009579f06836eb238afd1606bc3b6381453d42d05cdac5aa2d92"
PROFILES = {"prior": PRIOR, "element": ELEMENT}


def alpha(s, profile):
    if profile not in PROFILES:
        raise ValueError("Unknown alpha profile")
    return np.asarray([PROFILES[profile][z] for z in s["z"]], dtype=float)


def exclusions(site):
    m = explicit(site["smiles"])
    ordered = mp.core.AtomMap.from_molecule(m).reorder(m)
    if chemistry.numbers(ordered) != list(site["z"]):
        raise ValueError("Unexpected mapped elements")
    paths = chemistry.distance_matrix(ordered)
    return (paths >= 0) & (paths <= 4)


def masks(a, b):
    n, m = len(a["z"]), len(b["z"])
    fragment = np.arange(n + m) >= n
    direct = fragment[:, None] != fragment[None, :]
    polar = np.ones_like(direct)
    polar[:n, :n] = ~exclusions(a)
    polar[n:, n:] = ~exclusions(b)
    return direct, polar


def mutual_reference(x, q, pol, direct, energy):
    """Independent dense solve in physical dipole coordinates, without scaling the unknown."""
    n = len(pol)
    delta = x[:, None, :] - x[None, :, :]
    d = np.linalg.norm(delta, axis=-1)
    np.fill_diagonal(d, 1.0)
    s = THOLE * d**3 / np.sqrt(np.outer(pol, pol))
    f3 = -np.expm1(-s) / d**3
    np.fill_diagonal(f3, 0.0)
    f5 = 3.0 * (1 - (1 + s) * np.exp(-s)) / d**5
    kernel = f3[:, :, None, None] * np.eye(3) - f5[:, :, None, None] * (
        delta[:, :, :, None] * delta[:, :, None, :]
    )
    h = kernel.transpose(0, 2, 1, 3).reshape(3 * n, 3 * n) + np.diag(np.repeat(1.0 / pol, 3))
    fields = delta * (f3 * q[None, :])[:, :, None]
    fd = (fields * direct[:, :, None]).sum(1).ravel()
    fp = (fields * energy[:, :, None]).sum(1).ravel()
    mu = np.linalg.solve(h, fd)
    return (
        -0.5
        * ELECTRIC
        * np.array([np.dot(mu, fp), np.dot(mu, fd), np.dot(fd * np.repeat(pol, 3), fd)])
    )


def dense(x, q, pol, direct, energy):
    """Batched symmetric system for offline reference data in scaled dipole coordinates."""
    n = x.shape[1]
    delta = x[:, :, None, :] - x[:, None, :, :]
    eye = np.eye(n, dtype=bool)
    distance2 = (delta * delta).sum(-1)
    distance2[:, eye] = 1.0
    if np.min(distance2) <= 0:
        raise ValueError("Coincident sites")
    r3 = distance2 * np.sqrt(distance2)
    weight = np.sqrt(pol)
    product = weight[:, None] * weight[None, :]
    s = THOLE * r3 / product
    decay = np.exp(-s)
    f3 = (1.0 - decay) / r3
    f5 = 3.0 * (1.0 - (1.0 + s) * decay) / (r3 * distance2)
    kernels = (f3 * product)[..., None, None] * np.eye(3) - (f5 * product)[
        ..., None, None
    ] * delta[..., None, :] * delta[..., :, None]
    kernels[:, eye] = np.eye(3)
    h = kernels.transpose(0, 1, 3, 2, 4).reshape(len(x), 3 * n, 3 * n)
    fields = delta * (f3 * q[None, :])[..., None]
    fd = ((fields * direct[..., None]).sum(2) * weight[None, :, None]).reshape(len(x), 3 * n, 1)
    fp = ((fields * energy[..., None]).sum(2) * weight[None, :, None]).reshape(len(x), 3 * n, 1)
    # Full positive definiteness is mandatory on every actual geometry.
    lower = np.linalg.cholesky(h)
    pivot = np.diagonal(lower, axis1=1, axis2=2).min(axis=1)
    mu = np.linalg.solve(h, fd)
    residual = np.max(np.abs(h @ mu - fd), axis=(1, 2))
    terms = np.stack([(u * v).sum((1, 2)) for u, v in ((mu, fp), (mu, fd), (fd, fd))], 1)
    if np.max(residual) > 1e-10 or not np.isfinite(terms).all():
        raise ValueError("Polarization solve failed")
    return np.column_stack((-0.5 * ELECTRIC * terms, pivot, residual))


def solve(a, b, x, profile, verify=False):
    pol = np.concatenate([alpha(v, profile) for v in (a, b)])
    q = np.asarray(a["q"] + b["q"], float)
    d, e = masks(a, b)
    batch = max(1, 2**16 // len(q) ** 2)
    result = np.concatenate(
        [dense(x[i : i + batch], q, pol, d, e) for i in range(0, len(x), batch)]
    )
    if verify:
        for i in {0, len(x) // 2, len(x) - 1}:
            ref = mutual_reference(x[i], q, pol, d, e)
            np.testing.assert_allclose(result[i, :3], ref, atol=1e-9, rtol=1e-10)
    return result
