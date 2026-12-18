"""Finite Fourier sum for checking native PME snapshots, with no integration."""

from __future__ import annotations

import math

import torch

from nonbonded.induction import ELECTRIC, THOLE
from nonbonded.pair_export import CUT


def dot(u, v):
    return (u * v).sum(-1)


def radial(r, split):
    """(-1/r d/dr)^n erfc(a*r)/r up to n=4, and the unscreened analog."""
    r2 = r * r
    expo = 2.0 * split / math.sqrt(math.pi) * torch.exp(-split * split * r2)
    inv = 1.0 / r
    screen = torch.erfc(split * r) * inv
    full = [inv]
    terms = [screen]
    for c in (1.0, 3.0, 5.0, 7.0):
        full.append(c * full[-1] / r2)
        terms.append((c * terms[-1] + expo) / r2)
        expo = expo * (2.0 * split * split)
    return terms, full


def direct(r, q, m, t, g):
    """Pair tensors in the convention t = Buckingham quadrupole / 3."""
    mi, mj = m[:, None, :], m[None, :, :]
    ti, tj = t[:, None, :, :], t[None, :, :, :]
    a, b = dot(mi, r), dot(mj, r)
    u = (ti @ r.unsqueeze(-1)).squeeze(-1)
    v = (tj @ r.unsqueeze(-1)).squeeze(-1)
    c, e = dot(u, r), dot(v, r)
    qi, qj = q[:, None], q[None, :]
    v0 = qi * qj
    v1 = qi * b - qj * a + dot(mi, mj)
    v2 = qi * e + qj * c - a * b + 2 * (dot(mi, v) - dot(mj, u) + (ti * tj).sum((-1, -2)))
    v3 = b * c - a * e - 4 * dot(u, v)
    v4 = c * e
    return 0.5 * (v0 * g[0] + v1 * g[1] + v2 * g[2] + v3 * g[3] + v4 * g[4]).sum()


def fourier(x, q, m, t, k, c, response):
    phase = x @ k.T
    co, si = torch.cos(phase), torch.sin(phase)
    real = q[:, None] - torch.einsum("ka,nab,kb->nk", k, t, k)
    imag = m @ k.T
    a = (real * co - imag * si).sum(0)
    b = (real * si + imag * co).sum(0)
    value = 0.5 * ((a * a + b * b) * c).sum()
    if not response:
        return value, None, None
    field = ((a * si - b * co) * c) @ k
    # The induced-dipole quadratic form is independent of permanent moments.
    scale = (k * c.sqrt()[:, None]).T
    u = (co[:, None, :] * scale).reshape(x.numel(), -1)
    v = (si[:, None, :] * scale).reshape(x.numel(), -1)
    return value, field, u @ u.T + v @ v.T


def real_response(r, d, q, m, t, alpha, active, inside, g, b):
    """Damped permanent source field and real-space induced interaction matrix."""
    s = THOLE * d**3 / torch.sqrt(alpha[:, None] * alpha[None, :])
    ex = torch.exp(-s)
    decays = (ex, (1.0 + s) * ex, (1.0 + s + 0.6 * s * s) * ex)
    # Direct permanent fields exclude the molecule itself. Induced dipoles
    # within a molecule remain mutually coupled with the same Thole damping.
    f3, f5, f7 = [
        active * (g[i] - b[i] * (inside + (1.0 - inside) * v)) for i, v in enumerate(decays, 1)
    ]
    mu = m[None, :, :]
    tr = (t[None, :, :, :] @ r.unsqueeze(-1)).squeeze(-1)
    coeff = q[None, :] * f3 + dot(mu, r) * f5 + dot(tr, r) * f7
    rhs = (coeff[..., None] * r - f3[..., None] * mu - 2.0 * f5[..., None] * tr).sum(1)
    a = active * (g[1] - b[1] * decays[0])
    z = active * (g[2] - b[2] * decays[1])
    identity = torch.eye(3, dtype=d.dtype, device=d.device)
    tensor = a[..., None, None] * identity - z[..., None, None] * r[..., None] * r[..., None, :]
    return rhs, tensor.transpose(1, 2).reshape(-1, 3 * len(q))


def energy(x, q, m, t, box, alpha, inside, split, k, c):
    """Conducting boundary. Primary-image intramolecular permanent terms vanish."""
    eye = torch.eye(len(x), dtype=x.dtype, device=x.device)
    r = x[:, None] - x[None, :]
    r = r - box * torch.round(r / box)
    d = (dot(r, r) + eye).sqrt()
    active = (d < CUT).to(x.dtype) - eye
    g, b = radial(d, split)
    isolated = [active * (a - inside * bare) for a, bare in zip(g, b, strict=True)]
    real = direct(r, q, m, t, isolated)
    reciprocal, field, h = fourier(x, q, m, t, k, c, alpha is not None)
    root = 2.0 * split / math.sqrt(math.pi)
    scale = 2.0 * split**2
    self_term = (
        0.5
        * root
        * (
            q.square().sum()
            + (scale / 3.0) * m.square().sum()
            + (2.0 * scale**2 / 5.0) * t.square().sum()
        )
    )
    fixed = ELECTRIC * (real + reciprocal - self_term)
    if alpha is None:
        return fixed, torch.zeros_like(fixed), None
    e, w = real_response(r, d, q, m, t, alpha, active, inside, g, b)
    gradient = root * scale / 3.0
    rhs = (field + e + gradient * m).flatten()
    matrix = w + h + torch.diag((1.0 / alpha - gradient).repeat_interleave(3))
    mu = torch.linalg.solve(matrix, rhs)
    return fixed, -0.5 * ELECTRIC * (mu @ rhs), (matrix, rhs, mu)
