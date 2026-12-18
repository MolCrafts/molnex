"""Static permanent energy coefficients for new atomic charges, in the R1 axes."""

from __future__ import annotations

import numpy as np
import torch

from axes import recipes
from cloud_fit import sites
from native_rank import reference
from native_tables import inference
from nonbonded.induction import ELECTRIC
from rank_fit import terms
from reference import DEBYE


@torch.inference_mode()
def encode(smiles, net, transform):
    info, g, ties, r, h = inference.evaluate_graph(smiles, net)
    table = inference.describe(smiles, info, ties, r, h)[0]
    axis = recipes(*(g[k].numpy() for k in ("z", "pairs", "equivalent", "node")))
    coeff = r["physical"]["coefficients"].numpy()
    if coeff.shape != (len(table["z"]), 5) or not np.isfinite(coeff).all():
        raise ValueError("Require complete permanent moments")
    table.update(coeff=coeff.tolist(), recipe=axis.tolist())
    descriptors = sites.table_input(table, h, transform)
    return table, descriptors


def dipole(table, xyz):
    x = torch.as_tensor(xyz, dtype=torch.float64).reshape(1, -1, 3)
    mu = terms.moments(table, x)[0]
    return mu[0].sum(0).numpy() * DEBYE


def tensors(a, b, x):
    n, m = len(a["z"]), len(b["z"])
    y = torch.as_tensor(x, dtype=torch.float64)
    if y.ndim != 3 or y.shape[1:] != (n + m, 3) or not torch.isfinite(y).all():
        raise ValueError("Unknown shape")
    i = torch.arange(n).repeat_interleave(m)
    j = torch.arange(n, n + m).repeat(n)
    d = y[:, i] - y[:, j]
    r = d.norm(dim=-1)
    if r.min() <= 0:
        raise ValueError("Coincident sites")
    p1, t1 = terms.moments(a, y[:, :n])
    p2, t2 = terms.moments(b, y[:, n:])
    mu = torch.cat([p1, p2], 1)
    quad = torch.cat([t1, t2], 1)
    q = y.new_tensor(a["q"] + b["q"])
    zero = (q[i] * q[j] / r).sum(1)

    def extra(t):
        return (reference.permanent(y, q, mu, t, i, j) - zero) * ELECTRIC

    delta = torch.stack([extra(torch.zeros_like(quad)), extra(quad)], 1)
    dot = reference.dot
    l = dot(mu[:, j], d) / r**3
    u = -dot(mu[:, i], d) / r**3

    def quadrupole(k):
        tensor = quad[:, k]
        p = (tensor @ d.unsqueeze(-1)).squeeze(-1)
        return 3.0 * dot(p, d) / r**5

    field = torch.stack([l, u, l + quadrupole(j), u + quadrupole(i)], -1) * ELECTRIC
    if not torch.isfinite(field).all() or not torch.isfinite(delta).all():
        raise ValueError("Invalid multipole coefficients")
    return r.numpy(), field.numpy(), delta.numpy()


def verify(a, b, x, field, delta):
    n, m = len(a["z"]), len(b["z"])
    xyz = torch.as_tensor(x[:1], dtype=torch.float64)
    mu, t = reference.moments({"a": a, "b": b}, xyz, True)
    i = torch.arange(n).repeat_interleave(m)
    j = torch.arange(n, n + m).repeat(n)
    q = xyz.new_tensor(a["q"] + b["q"])
    dq = torch.cat(
        (torch.linspace(-0.1, 0.1, n, dtype=q.dtype), torch.linspace(0.15, -0.15, m, dtype=q.dtype))
    )
    for k in (slice(0, n), slice(n, n + m)):
        dq[k] -= dq[k].mean()
    q += dq
    point = (q[i] * q[j] / (xyz[:, i] - xyz[:, j]).norm(dim=-1)).sum(1)
    worst = 0.0
    for r, theta in enumerate((torch.zeros_like(t), t)):
        direct = (reference.permanent(xyz, q, mu, theta, i, j) - point).item() * ELECTRIC
        estimate = (
            delta[0, r]
            + field[0, :, 2 * r] @ dq[i].numpy()
            + field[0, :, 2 * r + 1] @ dq[j].numpy()
        )
        err = float(abs(direct - estimate))
        if not err < 1.0e-8:
            raise ValueError(("Incorrect charge--multipole coupling", r, err))
        worst = max(worst, err)
    return worst
