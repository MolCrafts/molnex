"""Verify site and molecular forces after the native trajectory has been recorded."""

from __future__ import annotations

import numpy as np
import torch

from native_rank import reference as cluster
from native_rank.validation import bodies, peak
from native_tables import oracle
from nonbonded.induction import ELECTRIC
from polar_box import reference as monopole
from rank_box import ewald


def expand(params):
    table = params["templates"]
    return {item["molecule"]: table[item["name"]] for item in params["instances"]}


def check_matrix(solution):
    if solution is None:
        return {}
    a, b, u = [x.detach().numpy() for x in solution]
    residual = peak(a @ u - b)
    floor = float(np.linalg.cholesky(a).diagonal().min())
    if residual >= 1e-10 or not floor > 0 or peak(a - a.T) > 1e-12:
        raise ValueError("Invalid symmetric polarization solve")
    return dict(residual=residual, min_cholesky=floor)


def values(params, xyz, split=0.36, *, original=False, grad=True, fullgraph=False):
    tables = expand(params)
    if len(tables) != len(params["instances"]):
        raise ValueError("Duplicate molecule ID")
    box = params["box_A"]
    args, contact = oracle.inputs(params["templates"], params["instances"], box, xyz[None])
    _, box_t, ii, jj, a, b = args
    x = torch.tensor(xyz, dtype=torch.double, requires_grad=grad)
    alpha = None
    if params["polarization"]:
        alpha = x.new_tensor([a for row in tables.values() for a in row["alpha"]])
    q = x.new_tensor([a for row in tables.values() for a in row["q"]])
    if abs(float(q.sum())) > 1e-9:
        raise ValueError("Nonneutral")
    mol = x.new_tensor([g for g, row in tables.items() for _ in row["q"]])
    inside = (mol[:, None] == mol[None, :]).double()
    mu, t = cluster.moments(tables, x[None], original)
    inputs = (x, q, mu[0], t[0], box_t, alpha, inside, split, *monopole.modes(box, split))
    u, p, solution = ewald.energy(*inputs)
    details = check_matrix(solution) | dict(contact=contact)
    short = oracle.short(x[None], box_t, ii, jj, a, b, electric=ELECTRIC)[0]
    energy = torch.stack([u, p, short])
    if fullgraph:
        info = torch._dynamo.explain(ewald.energy)(*inputs)
        if info.graph_count != 1 or info.graph_break_count != 0:
            raise ValueError(info.break_reasons)
        new = torch.compile(ewald.energy, backend="eager", fullgraph=True)(*inputs)
        torch.testing.assert_close(torch.stack(new[:2]), energy[:2], atol=1e-10, rtol=0)
        v = torch.autograd.grad(new[0] + new[1], x, retain_graph=True)[0]
        old = torch.autograd.grad(u + p, x, retain_graph=True)[0]
        torch.testing.assert_close(v, old, atol=1e-9, rtol=0)
        details["compiled"] = [info.graph_count, info.graph_break_count]
    f = -torch.autograd.grad(energy.sum(), x)[0].numpy() if grad else None
    if not torch.isfinite(energy).all() or (grad and not np.isfinite(f).all()):
        raise ValueError("Nonfinite reference")
    return energy.detach().numpy(), f, details


def probe(params, x, energy, f):
    other, g, _ = values(params, x, 0.415)
    v = np.sin(1.0 + np.arange(x.size, dtype=float)).reshape(x.shape)
    v /= np.linalg.norm(v)
    step = 0.0002
    a, b, c, d = [values(params, x + k * v * step, grad=False)[0].sum() for k in (-2, -1, 1, 2)]
    out = dict(
        split_energy=peak(other - energy),
        split_force=peak(g - f),
        projection=peak(np.sum(v * f) + (a - 8 * b + 8 * c - d) / (12 * step)),
    )
    if not params["permanent_rank"]:
        args, _ = monopole.constants(params, x[None], 0.36)
        q, g, _, _ = monopole.energies(x, args)
        out.update(parent_energy=peak(q - energy), parent_force=peak(g - f))
    if max(out.values()) >= 1.0e-5:
        raise ValueError(("Inconsistent explicit reference", out))
    return out


def molecular(params, x, delta):
    return bodies({"molecules": expand(params)}, x, delta)


def check_vacuum(params, x):
    """In the zero splitting limit the real-space kernel is the finite cluster."""
    tables = expand(params)
    coord = torch.tensor(x, dtype=torch.double, requires_grad=True)
    q = coord.new_tensor([v for row in tables.values() for v in row["q"]])
    mol = coord.new_tensor([g for g, row in tables.items() for _ in row["q"]])
    inside = (mol[:, None] == mol[None, :]).double()
    alpha = (
        coord.new_tensor([v for row in tables.values() for v in row["alpha"]])
        if params["polarization"]
        else None
    )
    mu, t = cluster.moments(tables, coord[None], False)
    u, p, _ = ewald.energy(
        coord,
        q,
        mu[0],
        t[0],
        100.0,
        alpha,
        inside,
        0.0,
        coord.new_zeros((1, 3)),
        coord.new_zeros(1),
    )
    i, j = torch.triu_indices(len(q), len(q), 1)
    mask = inside[i, j] == 0
    if (coord[i] - coord[j]).norm(dim=-1).max() >= 12:
        raise ValueError("Use an isolated cluster")
    fixed = cluster.permanent(coord[None], q, mu, t, i[mask], j[mask])[0] * ELECTRIC
    pol = (
        cluster.mutual(coord[None], q, mu, t, alpha, 1 - inside)[0][0] * ELECTRIC
        if alpha is not None
        else fixed * 0
    )
    diff = torch.stack([u - fixed, p - pol])
    residual = torch.autograd.grad(diff.sum(), coord)[0]
    result = dict(energy=peak(diff.detach().numpy()), force=peak(residual.detach().numpy()))
    if max(result.values()) > 1e-9:
        raise ValueError(result)
    return result
