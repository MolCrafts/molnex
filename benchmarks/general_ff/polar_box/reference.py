"""Offline 3D Ewald check of periodic monopoles and mutually induced dipoles.

Use explicit reciprocal vectors, never a mesh. Within each rigid molecule all
direct charges are excluded in the primary cell. Its induced dipoles remain
coupled, including the full periodic self-image tensor. There is one polarization
group per molecule, with equal direct and energy fields in this domain.
"""

from __future__ import annotations

import math

import numpy as np
import torch

from native_tables import oracle
from nonbonded.induction import ELECTRIC, THOLE
from nonbonded.pair_export import CUT

PI = math.pi


def modes(length, split):
    """Use one vector per +/- pair, with the doubled Coulomb coefficient."""
    scale = 2 * PI / length
    radius = 2 * split * math.sqrt(36.0) / scale
    m = math.ceil(radius)
    ia = np.arange(-m, m + 1)
    k = np.stack(np.meshgrid(np.arange(m + 1), ia, ia, indexing="ij"), axis=-1).reshape(-1, 3)
    i, j, l = k.T
    first = (i > 0) | ((i == 0) & ((j > 0) | ((j == 0) & (l > 0))))
    k = k[first & ((k * k).sum(1) <= radius**2)] * scale
    r2 = np.square(k).sum(1)
    c = (8 * PI / length**3) * np.exp(-r2 / (4 * split**2)) / r2
    return torch.from_numpy(k), torch.from_numpy(c)


def fourier(x, q, k, c):
    phase = x @ k.T
    cos = torch.cos(phase)
    sin = torch.sin(phase)
    a = q @ cos
    b = q @ sin
    energy = 0.5 * ((a.square() + b.square()) * c).sum()
    field = ((a * sin - b * cos) * c) @ k
    packed = (k * c.sqrt()[:, None]).T
    n = x.shape[0] * 3
    r = (cos[:, None, :] * packed).reshape(n, -1)
    s = (sin[:, None, :] * packed).reshape(n, -1)
    return energy, field, r @ r.T + s @ s.T


def electrostatic(x, box, q, pol, inside, split, k, c):
    n = x.shape[0]
    eye = torch.eye(n, dtype=x.dtype, device=x.device)
    d = x[:, None] - x[None, :]
    d = d - box * torch.round(d / box)
    r2 = d.square().sum(-1) + eye
    r = r2.sqrt()
    active = (r < CUT).to(x.dtype) - eye
    ar = r * split
    comp = torch.erfc(ar)
    prefactor = 2 * split / math.sqrt(PI)
    expo = prefactor * torch.exp(-ar.square())
    g3 = (comp + r * expo) / r**3
    g5 = (3 * g3 + 2 * split**2 * expo) / r2
    s = THOLE * r**3 / torch.sqrt(pol[:, None] * pol[None, :])
    dd = torch.exp(-s)
    scalar = active * (comp - inside) / r
    # Exact subtraction of the primary-cell Coulomb field within each group.
    charge = active * (g3 - (inside + (1 - inside) * dd) / r**3)
    tensor3 = active * (g3 - dd / r**3)
    tensor5 = active * (g5 - 3 * (1 + s) * dd / r**5)
    direct = (d * (charge * q[None, :])[:, :, None]).sum(1)
    basis = torch.eye(3, dtype=x.dtype, device=x.device)
    block = tensor3[:, :, None, None] * basis - tensor5[:, :, None, None] * (
        d[:, :, :, None] * d[:, :, None, :]
    )
    self_term = prefactor * 2 * split**2 / 3
    u, t, h = fourier(x, q, k, c)
    stat = u + 0.5 * ((scalar @ q - prefactor * q) * q).sum()
    matrix = (
        block.transpose(1, 2).reshape(3 * n, 3 * n)
        + h
        + torch.diag((1 / pol - self_term).repeat_interleave(3))
    )
    rhs = (t + direct).reshape(3 * n)
    # Evaluate a stationary polarization energy with the ordinary solve.
    mu = torch.linalg.solve(matrix, rhs)
    induction = -0.5 * torch.dot(mu, rhs)
    return ELECTRIC * stat, ELECTRIC * induction, matrix, rhs, mu


def components(x, box, ii, jj, a, b, q, alpha, inside, split, k, c):
    permanent, induction, matrix, rhs, mu = electrostatic(x[0], box, q, alpha, inside, split, k, c)
    short = oracle.short(x, box, ii, jj, a, b, electric=ELECTRIC)[0]
    return torch.stack([permanent, induction, short]), matrix, rhs, mu


def constants(params, x, split):
    tables = params["templates"]
    instances = params["instances"]
    box = params["box_A"]
    args, contact = oracle.inputs(tables, instances, box, x)
    q = []
    alpha = []
    m = []
    for r in instances:
        t = tables[r["name"]]
        q.extend(t["q"])
        alpha.extend(t["alpha"])
        m.extend([r["molecule"]] * len(t["q"]))
    inside = np.equal.outer(m, m).astype(float)
    if (
        abs(sum(q)) > 1e-9
        or len(q) != x.shape[1]
        or min(alpha) <= 0
        or params["permanent_rank"] != 0
        or not params["polarization"]
        or params["thole"] != THOLE
    ):
        raise ValueError("Not a neutral monopole and mutual induction model")
    return (
        *args[1:],
        torch.tensor(q, dtype=torch.float64),
        torch.tensor(alpha, dtype=torch.float64),
        torch.from_numpy(inside),
        split,
        *modes(box, split),
    ), contact


def energies(xyz, args, compile_check=False):
    x = torch.from_numpy(xyz[None]).requires_grad_(True)
    energy, h, b, u = components(x, *args)
    force = -torch.autograd.grad(energy.sum(), x)[0]
    if compile_check:
        y = x.detach().requires_grad_(True)
        info = torch._dynamo.explain(components)(y, *args)
        if info.graph_count != 1 or info.graph_break_count != 0:
            raise ValueError(info.break_reasons)
        run = torch.compile(components, backend="eager", fullgraph=True)
        out = run(y, *args)[0]
        torch.testing.assert_close(out, energy, atol=1e-10, rtol=0.0)
        torch.testing.assert_close(
            -torch.autograd.grad(out.sum(), y)[0], force, atol=1e-9, rtol=0.0
        )
    h, b, u = [v.detach().numpy() for v in (h, b, u)]
    residual = float(np.max(abs(h @ u - b)))
    pivot = float(np.linalg.cholesky(h).diagonal().min())
    if residual >= 1e-10 or pivot <= 0 or not np.isfinite([pivot, residual]).all():
        raise ValueError("Invalid mutual dipole solution")
    return energy.detach().numpy(), force.numpy()[0], residual, pivot


def finite_difference(x, args, f):
    rng = np.random.default_rng(137)
    v = rng.standard_normal(x.shape)
    v /= np.linalg.norm(v)
    delta = 0.0002
    values = []
    for n in (-2, -1, 1, 2):
        r = torch.from_numpy((x + v * (n * delta))[None])
        values.append(float(components(r, *args)[0].sum()))
    a, b, c, d = values
    return float(abs(np.sum(v * f) + (a - 8 * b + 8 * c - d) / (12 * delta)))


def audit(params, x, split=0.36, verify=True):
    args, contacts = constants(params, x, split)
    outputs = [energies(v, args, verify and i == 0) for i, v in enumerate(x)]
    y, f, residuals, pivots = [np.asarray(v) for v in zip(*outputs, strict=True)]
    other, _ = constants(params, x[:1], split + 0.05)
    alt, grad, _, _ = energies(x[0], other)
    checks = dict(
        pivot=float(pivots.min()),
        residual=float(residuals.max()),
        compiled=verify,
        split_energy=float(abs(y[0] - alt).max()),
        split_force=float(abs(f[0] - grad).max()),
        difference=finite_difference(x[0], args, f[0]),
        modes=len(args[-1]),
        contacts=contacts,
    )
    if (
        not np.isfinite(y).all()
        or not np.isfinite(f).all()
        or max(checks["split_energy"], checks["split_force"]) > 5e-6
        or checks["difference"] > 1e-6
    ):
        raise ValueError(checks)
    return y, f, checks
