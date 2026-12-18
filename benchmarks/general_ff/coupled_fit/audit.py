"""Check the two-field induced energy and rank-two permanent derivatives off-line.

The audit constructs Cartesian Coulomb derivative tensors explicitly. It solves
a symmetric system for dipoles scaled by the square roots of polarizabilities.
No trajectory is integrated here.
"""

from __future__ import annotations

import numpy as np
import torch

from fixed_fit.contract import require
from native_rank import reference
from nonbonded.induction import ELECTRIC, THOLE, masks
from rigid_force import radial


def permanent(d, q, mu, theta, cross):
    """Contract rank i and rank j against (-1)^j D^(i+j)(1/r)."""
    i, j = np.nonzero(np.triu(cross, 1))
    x = d[i, j]
    r = np.linalg.norm(x, axis=1)
    eye = np.eye(3)
    # Every derivative tensor has the same number of leading pairs.
    out = np.zeros(len(i))
    for m in range(1, 5):
        shape = (len(i),) + (1,) * m
        indices = np.indices((3,) * m).reshape(m, -1)
        coords = [x[:, k] for k in indices]
        lead = np.prod(coords, axis=0)
        trace = np.zeros_like(lead)
        for a in range(m):
            for b in range(a + 1, m):
                v = eye[indices[a], indices[b]][None, :]
                for k in range(m):
                    if k not in (a, b):
                        v = v * coords[k]
                trace += v
        der = (-1) ** m * (
            (1, 3, 15, 105)[m - 1] * lead / r[:, None] ** (2 * m + 1)
            - (0, 1, 3, 15)[m - 1] * trace / r[:, None] ** (2 * m - 1)
        )
        if m == 4:
            a, b, c, e = indices
            der += (
                3
                * (eye[a, b] * eye[c, e] + eye[a, c] * eye[b, e] + eye[a, e] * eye[b, c])[None, :]
                / r[:, None] ** 5
            )
        values = (q, mu, theta)
        for ii in range(3):
            jj = m - ii
            if 0 <= jj <= 2:
                one = values[ii][i].reshape(len(i), 3**ii, 1)
                two = values[jj][j].reshape(len(i), 1, 3**jj)
                out += (-1) ** jj * (der * (one * two).reshape(shape[0], -1)).sum(1)
    return float(out.sum()) * ELECTRIC


def scaled(d, q, mu, t, polar, source, work):
    n = len(q)
    r = np.linalg.norm(d, axis=2) + np.eye(n)
    wt = np.sqrt(polar)
    x = THOLE * r**3 / np.outer(wt, wt)
    f3 = -np.expm1(-x) / r**3
    f5 = 3 * (1 - (1 + x) * np.exp(-x)) / r**5
    f7 = 15 * (1 - (1 + x + 0.6 * x * x) * np.exp(-x)) / r**7
    p = np.einsum("jab,ijb->ija", t, d)
    block = np.einsum("ija,ijb,ij->ijab", d, d, f5) - np.einsum("ij,ab->ijab", f3, np.eye(3))
    block[np.arange(n), np.arange(n)] = 0
    fields = np.einsum("ij,j,ija->ija", f3, q, d) + np.einsum("ijab,jb->ija", block, mu)
    fields += np.einsum("ij,ija,ijb,ijb->ija", f7, d, p, d) - 2 * f5[..., None] * p
    coupling = np.einsum("i,j,ijab->iajb", wt, wt, block).reshape(3 * n, 3 * n)
    matrix = np.eye(3 * n) - coupling
    rhs = np.einsum("ijk,lij,i->lik", fields, np.stack([source, work]), wt).reshape(2, -1)
    l = np.linalg.cholesky(matrix)
    y = np.linalg.solve(l, rhs.T)
    v = np.linalg.solve(l.T, y)
    err = float(abs(matrix @ v - rhs.T).max())
    require(err < 1e-10, "Unstable independent induction solve")
    return -0.5 * ELECTRIC * float(y[:, 0] @ y[:, 1]), err


def energy(a, b, xyz):
    x = torch.as_tensor(xyz[None], dtype=torch.float64)
    mu, t = [r[0].numpy() for r in reference.moments({"a": a, "b": b}, x, True)]
    q = np.array(a["q"] + b["q"])
    alpha = np.array(a["alpha"] + b["alpha"])
    cross, work = masks(a, b)
    d = xyz[:, None] - xyz[None, :]
    shift = permanent(d, q, mu, t, cross)
    cloud = radial.charge(a, b, *radial.displacement(xyz[None], len(a["z"])))[0]
    polar, res = scaled(d, q, mu, t, alpha, cross, work)
    return np.array([cloud[0] + shift, polar]), res


def check(a, b, x, values):
    h = 2e-5
    dx = (
        h
        * np.eye(3)[:, None, :]
        * np.where(np.arange(len(x)) < len(a["z"]), -0.5, 0.5)[None, :, None]
    )
    e, res = energy(a, b, x)
    f = np.stack([(energy(a, b, x - u)[0] - energy(a, b, x + u)[0]) / (2 * h) for u in dx], 1)
    out = dict(residual=res)
    for j, k in enumerate(("cp", "pol")):
        out[k] = float(abs(e[j] - values[k][0]))
        out[k + "_force"] = float(abs(f[j] - values[k + "_force"][0]).max())
        require(out[k] < 1.0e-7 and out[k + "_force"] < 2e-6, ("Energy or force check", k, out))
    return out
