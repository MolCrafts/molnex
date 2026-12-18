"""Moment-conserving template projection and a differentiable static field operator.

Used in training and numerical checks. Only LAMMPS evaluates the deployed table.
"""

from __future__ import annotations

from copy import deepcopy

import molpy as mp
import numpy as np
import torch

from field_response.common import require
from native_rank import frames
from nonbonded.induction import ELECTRIC


def moments(t, x):
    """Traceless molecular Buckingham tensor about the oxygen in e Å²."""
    v, theta = frames.original(t, torch.tensor(x, dtype=torch.float64))
    return mp.ff.charge.molecular_moments(
        np.asarray(x, dtype=float),
        np.asarray(t["q"], dtype=float),
        v.numpy(),
        theta.numpy(),
        origin=x[0],
    )


def project(t, x, target):
    mu, q = [np.asarray(target[k]) for k in ("mu", "theta")]
    before, old = moments(t, x)
    direction = x[1] + x[2] - 2 * x[0]
    require(
        direction @ direction > 1e-8
        and t["net"] == 0
        and t["z"] == [8, 1, 1]
        and t["q"][1] == t["q"][2]
        and t["coeff"][1] == t["coeff"][2]
        and abs(sum(t["q"])) < 1e-12,
        "Not the fixed neutral template",
    )
    dq = (mu - before) @ direction / (direction @ direction)
    u = deepcopy(t)
    u["q"] = (np.array(t["q"]) + dq * np.array([-2, 1, 1])).tolist()
    _, mid = moments(u, x)
    directions = []
    for j in (2, 3):
        one = deepcopy(u)
        one["coeff"][0][j] += 1.0
        directions.append((moments(one, x)[1] - mid).ravel())
    basis = np.array(directions).T
    delta, _, rank, _ = np.linalg.lstsq(basis, (q - mid).ravel(), rcond=None)
    require(rank == 2, "Degenerate oxygen moment space")
    for j, val in zip((2, 3), delta, strict=True):
        u["coeff"][0][j] += float(val)
    moment, tensor = moments(u, x)
    require(
        abs(sum(u["q"])) < 1e-12
        and u["q"][1] == u["q"][2]
        and np.linalg.norm(moment - mu) < 1e-7
        and np.linalg.norm(tensor - q) < 1e-7,
        "Incompatible molecular moments",
    )
    rng = np.random.default_rng(137)
    rotation, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    moved = x[[0, 2, 1]] @ rotation + [2.4, -0.3, 7.1]
    for row in (t, u):
        a, b = moments(row, x)
        ar, br = moments(row, moved)
        np.testing.assert_allclose(a @ rotation, ar, rtol=0, atol=1e-12)
        np.testing.assert_allclose(rotation.T @ b @ rotation, br, rtol=0, atol=1e-12)
    return u, dict(
        dq=float(dq),
        delta=delta.tolist(),
        original=dict(mu=before.tolist(), theta=old.tolist()),
        adjusted=dict(mu=moment.tolist(), theta=tensor.tolist()),
        target=target,
    )


def sites(t):
    return np.array([t["alpha"][0], t["alpha"][1], t["thole"]], float)


def with_sites(t, p):
    require(np.isfinite(p).all() and min(p) > 0 and len(p) == 3, "Invalid response parameters")
    a, b, gamma = map(float, p)
    return dict(deepcopy(t), alpha=[a, b, b], thole=gamma)


def interaction(x, q, dip, quad, alpha, gamma):
    """Field F_ij and H in Å, e and physical dipole units. Batches share a template."""
    n = x.shape[1]
    off = 1 - torch.eye(n, dtype=x.dtype, device=x.device)
    r = x[:, :, None] - x[:, None, :]
    d2 = (r * r).sum(-1) + (1 - off)
    d3 = d2**1.5
    s = gamma * d3 / torch.sqrt(alpha[:, None] * alpha[None, :])
    decay = torch.exp(-s)
    f3 = -torch.expm1(-s) / d3
    f5 = 3 * (1 - (1 + s) * decay) / (d3 * d2)
    f7 = 15 * (1 - (1 + s + 0.6 * s**2) * decay) / (d3 * d2**2)
    t = (quad[:, None] @ r.unsqueeze(-1)).squeeze(-1)
    factor = q * f3 + (dip[:, None] * r).sum(-1) * f5 + (t * r).sum(-1) * f7
    field = factor[..., None] * r - dip[:, None] * f3[..., None] - 2 * t * f5[..., None]
    blocks = (
        f3[..., None, None] * torch.eye(3, dtype=x.dtype, device=x.device)
        - f5[..., None, None] * r[..., None] * r[..., None, :]
    )
    matrix = (blocks * off[..., None, None]).transpose(2, 3).reshape(-1, 3 * n, 3 * n)
    return field * off[..., None], matrix + torch.diag((1.0 / alpha).repeat_interleave(3))


def training(x, q, dip, quad, params):
    alpha = params[:2].index_select(0, params.new_tensor([0, 1, 1, 0, 1, 1], dtype=torch.long))
    field, h = interaction(x, q, dip, quad, alpha, params[2])
    # A is the 9 by 9 on-molecule block of a water. The acceptor never moves.
    local = h[0, :9, :9]
    uniform = torch.eye(3, dtype=x.dtype, device=x.device).repeat(3, 1)
    forces = field[:, :3, 3:].sum(2).reshape(-1, 9).T
    rhs = torch.cat([uniform, forces], dim=1)
    induced = torch.linalg.solve(local, rhs)
    stack = forces.T.reshape(-1, 8, 9)
    solved = induced[:, 3:].T.reshape(-1, 8, 9)
    matrices = ELECTRIC * stack @ solved.transpose(1, 2)
    return uniform.T @ induced[:, :3], matrices, local, local @ induced - rhs


def inputs(template, x, sets):
    def state(xyz):
        a = torch.as_tensor(xyz, dtype=torch.float64)
        dip, theta = frames.original(template, a)
        return a, dip, theta / 3

    origin = state(x)
    rows = [state(v) for group in sets for v in group]
    packed = [
        torch.stack([torch.cat((left, item[j])) for item in rows]) for j, left in enumerate(origin)
    ]
    q = torch.as_tensor(template["q"] * 2, dtype=torch.float64)
    return packed[0], q, packed[1], packed[2]
