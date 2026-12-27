"""Static independent energies and Cartesian derivatives for saved LAMMPS coordinates."""

from __future__ import annotations

import numpy as np
import torch

from extended_box import reference as intra
from native_flexible import reference as flex
from native_rank import reference as multipoles
from native_rank.validation import peak
from native_tables import oracle
from nonbonded.induction import ELECTRIC
from rank_box import ewald, reference


def angles(params, x):
    """Chebyshev recurrence keeps the harmonic proper derivative finite at 0 and pi."""
    values = []
    energies = []
    for inst in params["instances"]:
        y = x[inst["start_id"] - 1 :]
        for i, j, k, l, force, sign, n in params["harmonic"][inst["name"]]["dihedrals"]:
            a, b, c, z = [y[q - 1] for q in (i, j, k, l)]
            axis = c - b
            norm1 = torch.linalg.cross(b - a, axis)
            norm2 = torch.linalg.cross(axis, z - c)
            denom = torch.linalg.vector_norm(norm1) * torch.linalg.vector_norm(norm2)
            if not float(denom.detach()) > 1e-6:
                raise ValueError("Undefined dihedral")
            cosine = (norm1 @ norm2) / denom
            sine = (torch.linalg.cross(norm1, norm2) @ axis) / (
                denom * torch.linalg.vector_norm(axis)
            )
            values.append(torch.atan2(sine, cosine))
            previous, u = x.new_ones(()), cosine
            for _ in range(1, n):
                previous, u = u, 2 * cosine * u - previous
            energies.append(force * (1 + sign * u))
    return torch.stack(energies).sum(), torch.stack(values)


def primary(params, x):
    """Evaluate every 1–4 and 1–5 primary pair directly, outside periodic sums."""
    table = reference.expand(params)
    depth = intra.topology(table)
    if depth.max() > 4:
        raise ValueError("Unexpected distant atoms within a template")
    r = x[:, None] - x[None, :]
    d = (ewald.dot(r, r) + torch.eye(len(x), dtype=x.dtype)).sqrt()
    if d[depth > 0].max().detach() >= params["box_A"] / 2:
        raise ValueError("Broken periodic images")
    q = x.new_tensor([k for row in table.values() for k in row["q"]])
    mu, theta = multipoles.moments(table, x[None], original=True)
    # Unscreened charge through quadrupole tensors, with no reciprocal self term.
    _, bare = ewald.radial(d, 0.36)
    result = []
    for n in (3, 4):
        mask = depth == n
        perm = ELECTRIC * ewald.direct(r, q, mu[0], theta[0], [v * mask for v in bare])
        # Select exactly this graph distance. Do not read native spline data.
        args = intra.radial(table, 4.0 * mask)
        combined = oracle.short(x[None], params["box_A"], *args, electric=ELECTRIC)[0]
        short = oracle.short(x[None], params["box_A"], *args, electric=0.0)[0]
        if len(args[0]) * 2 != mask.sum().item():
            raise ValueError("Wrong number of primary pairs")
        result.append(torch.stack([perm, combined - short, short]))
    return torch.stack(result)


def internal(params, xyz, grad):
    x = torch.tensor(xyz, dtype=torch.double, requires_grad=grad)
    bonded, r, a = flex.energy(params, x)
    proper, phi = angles(params, x)
    direct = primary(params, x)
    w = params["scale14"]
    es = w["permanent_and_penetration"]
    sr = w["repulsion_and_dispersion"]
    u = direct[0] * x.new_tensor([es, es, sr]) + direct[1]
    e = torch.cat((torch.stack((u[0], u[1] + u[2])), bonded, proper.view(1)))
    f = -torch.autograd.grad(e.sum(), x)[0].numpy() if grad else None
    geom = [p.detach().numpy() for p in (r, a, phi)]
    return e.detach().numpy(), f, direct.detach().numpy(), geom


def values(params, x, split=0.36, *, grad=True):
    nonbond, g, checks = reference.values(params, x, split, original=True, grad=grad)
    local, h, primary_terms, geom = internal(params, x, grad)
    e = np.r_[nonbond[0] + local[0], nonbond[1], nonbond[2] + local[1], local[2:]]
    f = g + h if grad else None
    if not np.isfinite(e).all() or (grad and not np.isfinite(f).all()):
        raise ValueError("Nonfinite reference state")
    return e, f, checks, primary_terms, geom


def derivative(params, x, e, g):
    alt, f, *_ = values(params, x, 0.415)
    v = np.cos(np.arange(x.size).reshape(x.shape) * 1.973 + 0.47)
    v /= np.linalg.norm(v)
    h = 1e-4
    a, b, c, d = [values(params, x + i * h * v, grad=False)[0].sum() for i in (-2, -1, 1, 2)]
    return dict(
        split_energy=peak(e - alt),
        split_force=peak(g - f),
        projection=peak((v * g).sum() + (a - 8 * b + 8 * c - d) / (12 * h)),
    )
