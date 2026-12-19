"""Offline gas-phase energies and net forces on the second molecule.

All cross distances use D = x_B - x_A. Energies include the full tails.
The two Thole fields for the native energy convention differ for large
monomers. An adjoint solve differentiates both without differentiating the
linear solver implementation. These routines are evaluation or label
preparation only. They do not integrate trajectories.
"""

from __future__ import annotations

import numpy as np
from spherical import COULOMB, valence_delta

from nonbonded.induction import ELECTRIC, THOLE, alpha, masks


def displacement(x, n):
    if x.ndim != 3 or not 0 < n < x.shape[1] or x.shape[2] != 3:
        raise ValueError("Expected two molecules")
    d = x[:, None, n:] - x[:, :n, None]
    r = np.linalg.norm(d, axis=-1)
    if not np.isfinite(r).all() or np.min(r) <= 0:
        raise ValueError("Invalid distance")
    return d, r


def net(radial, d, r):
    return np.einsum("bij,bijk->bk", radial / r, d)


def charge(a, b, d, r):
    def site(row, idx):
        q = np.asarray(row["q"])[idx]
        core = np.asarray(row["core"])[idx]
        return q, (core, core - q, np.asarray(row["grid"])[idx])

    qa, va = site(a, (slice(None), None))
    qb, vb = site(b, (None, slice(None)))
    step = 1.0e-20
    z = r + 1j * step
    cloud = COULOMB * (qa * qb + valence_delta(z, va, vb)) / z
    return cloud.real.sum((1, 2)), net(-cloud.imag / step, d, r)


def short_range(a, b, d, r):
    if a.shape != b.shape or a.shape != (*r.shape[1:], 4):
        raise ValueError("Wrong mixed table")
    ai, bi, ci, di = np.moveaxis(a, -1, 0)
    aj, bj, cj, dj = np.moveaxis(b, -1, 0)
    t = np.sqrt(bi * bj) * r
    amp = ai * aj * np.exp(-t)
    rep = amp * (1.0 + t + t * t / 3.0)
    denom = r**6 + (di + dj) ** 6
    disp = -ci * cj / denom
    rep_force = amp * (t * t / 3.0) * (1.0 + t) / r
    disp_force = 6.0 * disp * r**5 / denom
    return (rep + disp).sum((1, 2)), net(rep_force + disp_force, d, r)


def dot(a, b):
    return np.einsum("...i,...i->...", a, b)


def polar_batch(x, n, q, pol, direct, mask):
    m = len(q)
    delta = x[:, :, None] - x[:, None, :]
    eye = np.eye(m, dtype=bool)
    norm = dot(delta, delta)
    norm[:, eye] = 1.0
    if norm.min() <= 0:
        raise ValueError("Coincident polarizable sites")
    weight = np.sqrt(pol)
    product = weight[:, None] * weight[None, :]
    r3 = norm * np.sqrt(norm)
    s = THOLE * r3 / product
    decay = np.exp(-s)
    h = 1.0 - (1.0 + s) * decay
    f3 = (1.0 - decay) / r3
    f5 = 3.0 * h / (r3 * norm)
    block = (f3 * product)[..., None, None] * np.eye(3) - (f5 * product)[..., None, None] * delta[
        ..., None, :
    ] * delta[..., :, None]
    block[:, eye] = np.eye(3)
    mat = block.transpose(0, 1, 3, 2, 4).reshape(len(x), 3 * m, 3 * m)
    fields = (f3 * q[None, :])[..., None] * delta

    def rhs(use):
        return (fields * use[..., None]).sum(2) * weight[None, :, None]

    z = np.stack((rhs(direct), rhs(mask)), axis=-1).reshape(len(x), 3 * m, 2)
    cholesky = np.linalg.cholesky(mat)
    pivot = np.diagonal(cholesky, axis1=1, axis2=2).min(1)
    solution = np.linalg.solve(mat, z)
    error = np.max(abs(mat @ solution - z), axis=(1, 2))
    u = -0.5 * ELECTRIC * (solution[:, :, 0] * z[:, :, 1]).sum(1)
    real = solution.reshape(len(x), m, 3, 2) * weight[None, :, None, None]
    mu, adj = real[..., 0], real[..., 1]
    # The derivative of the permanent field is K = f3 I - f5 D D'.
    # The derivative of the damped dipole block needs -(d f5/dr)/r.
    f7 = (15.0 * h - 9.0 * s * s * decay) / (r3 * norm * norm)
    f3, f5, f7 = (v[:, :n, n:, None] for v in (f3, f5, f7))
    d = -delta[:, :n, n:]
    ma, mb = mu[:, :n, None, :], mu[:, None, n:, :]
    aa, ab = adj[:, :n, None, :], adj[:, None, n:, :]
    v = q[:n, None, None] * (mb + ab) - q[None, n:, None] * (ma + aa)
    charge = f3 * v - f5 * d * dot(v, d)[..., None]

    def coupling(a, b):
        da, db = dot(d, a)[..., None], dot(d, b)[..., None]
        return f5 * (dot(a, b)[..., None] * d + da * b + db * a) - f7 * da * db * d

    force = 0.5 * ELECTRIC * (charge + coupling(aa, mb) + coupling(ma, ab)).sum((1, 2))
    if (
        error.max() > 1.0e-10
        or not np.isfinite(u).all()
        or not np.isfinite(force).all()
        or pivot.min() <= 0
    ):
        raise ValueError("Invalid polar solve")
    return u, force, pivot, error


def induction(a, b, x):
    q = np.asarray(a["q"] + b["q"])
    pol = np.concatenate([alpha(v, "element") for v in (a, b)])
    direct, mask = masks(a, b)
    n = len(a["z"])
    batch = max(1, 2**16 // (len(q) ** 2))
    chunks = [
        polar_batch(x[i : i + batch], n, q, pol, direct, mask) for i in range(0, len(x), batch)
    ]
    return tuple(np.concatenate(v) for v in zip(*chunks, strict=True))


def lj_point(a, b, d, r):
    # LB and the upstream electrostatic conversion used by the ByteFF-26 five-member readout.
    aa, bb = a["params"], b["params"]

    def column(k):
        return np.asarray(aa[k])[:, None], np.asarray(bb[k])[None, :]

    qa, qb = column("q")
    sa, sb = column("sigma")
    va, vb = column("epsilon")
    t = ((sa + sb) * 0.5 / r) ** 6
    eps = 4.0 * np.sqrt(va * vb)
    point = 332.0637141491396 * qa * qb / r
    energy = (point + eps * t * (t - 1.0)).sum((1, 2))
    force = net((point + 6.0 * eps * t * (2.0 * t - 1.0)) / r, d, r)
    return energy, force
