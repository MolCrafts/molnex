"""Derivative reference. Only use this in tests of the optional native interaction."""

from __future__ import annotations

import numpy as np
import torch

from field_response.common import require
from native_rank import reference
from nonbonded.induction import ELECTRIC
from three_axis import moments


def unit(v):
    return torch.nn.functional.normalize(v, dim=-1)


def delta(t, x):
    """Lab moments from a static table. Independent autograd path with no compiled op."""
    require(x.shape == (len(t.charges), 3), "Expected one geometry")
    q = x.new_tensor(t.charges)
    stretch, bend, tilt, plane, third, remote, offset = x.new_tensor(t.sites).T
    i, j = torch.as_tensor(t.bonds).T
    v = x[j] - x[i]
    a = v.norm(dim=1) - x.new_tensor(t.lengths)
    f = a / torch.hypot(torch.ones_like(a), 5 * a)
    b = offset[j] - offset[i] + (stretch[j] - stretch[i]) * f
    y = unit(v) * (b / 2).unsqueeze(1)
    result = torch.zeros_like(x).index_add(0, i, y).index_add(0, j, y)
    i, j, k = torch.as_tensor(t.angles).T
    a, b = unit(x[j] - x[i]), unit(x[k] - x[i])
    diff = (a * b).sum(1) - x.new_tensor(t.cosines)
    d = 0.35 * diff / torch.sqrt(0.35**2 + diff.square())
    s = d * bend[i]
    o = d * (tilt[j] - tilt[k])
    result = result.index_add(0, i, (s + o)[:, None] * a + (s - o)[:, None] * b)
    i, j, k, l = torch.as_tensor(t.planes).T
    u, v, w = [unit(x[ids] - x[i]) for ids in (j, k, l)]
    c = torch.linalg.cross(v - u, w - u)
    z = (u * c).sum(1)
    result = result.index_add(0, i, c * (plane[i] * z / 6.75)[:, None])
    for indices, alpha in ((t.third, third), (t.remote, remote)):
        i, j = torch.as_tensor(indices).T
        r = x[i] - x[j]
        e = r / (r.square().sum(1, keepdims=True) + 0.75**2).pow(1.5)
        result = result.index_add(0, i, e * (alpha[i] * q[j])[:, None])
        result = result.index_add(0, j, -e * (alpha[j] * q[i])[:, None])
    return result


def derivatives(rows, tables, coords):
    x = torch.tensor(coords, dtype=torch.float64, requires_grad=True)
    sizes = [len(t["z"]) for t in rows]
    labels = np.repeat(np.arange(len(sizes)), sizes)
    require(
        np.max(np.linalg.norm(coords[None] - coords[:, None], axis=2)) < 22,
        "Outside interaction window",
    )
    ids = np.nonzero(np.triu(labels[:, None] != labels[None], 1))
    i, j = map(torch.as_tensor, ids)
    q = x.new_tensor([v for t in rows for v in t["q"]])
    values = []
    for t, r, xyz in zip(rows, tables, x.split(sizes), strict=True):
        mu, theta = moments.lab(t, xyz)
        if r is not None:
            mu = mu + delta(r, xyz)
        values.append((mu, theta))
    mu, theta = (torch.cat(u).unsqueeze(0) for u in zip(*values, strict=True))
    energy = ELECTRIC * reference.permanent(x.unsqueeze(0), q, mu, theta / 3, i, j)
    force = -torch.autograd.grad(energy.sum(), x)[0]
    require(torch.isfinite(energy).all() and torch.isfinite(force).all(), "Invalid reference")
    return energy.item(), force.detach().numpy()
