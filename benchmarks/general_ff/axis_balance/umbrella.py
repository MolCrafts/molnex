"""Permutation-equivariant dipole response of a four-atom star. All lengths are Å."""

from __future__ import annotations

import numpy as np
import torch

from axis_balance import static
from field_response.common import require
from three_axis import moments

TOTAL = 82
SITES = 18
WIDTH = TOTAL + SITES


def soften(t):
    return t / torch.sqrt(1 + 0.25 * t.square())


def cap(v, limit):
    return v * (1 + (v.square().sum(-1, keepdim=True) / limit**2) ** 4) ** (-0.125)


def basis(edges, radius):
    """Shapes [batch, 3, 82] and [batch, 3 ligands, 3 components, 18]."""
    require(
        edges.ndim == 3 and edges.shape[1:] == (3, 3) and 1.2 < radius < 2.5, "Invalid star input"
    )
    dist = torch.linalg.vector_norm(edges, dim=-1)
    require(torch.isfinite(dist).all() and dist.min() > 1e-6, "Coincident atoms")
    u = edges / dist[..., None]
    a, b, c = u.unbind(1)
    w = torch.linalg.cross(a - b, c - b)
    area = torch.linalg.vector_norm(w, dim=-1, keepdim=True)
    require(area.min() > 1e-6, "Collapsed ligand triangle")
    n = w / area
    h = (u.mean(1) * n).sum(-1)
    normal = n * h[:, None]
    p = u - normal[:, None]
    x = soften(4 * h.square())
    r = soften((dist / radius - 1) / 0.06)
    m = r.mean(1)
    local = r - m[:, None]
    opposite = (u.roll(1, 1) * u.roll(-1, 1)).sum(-1)
    angle = soften((opposite + 0.5 - 1.5 * h[:, None].square()) / 0.25)
    bend = angle - angle.mean(1, keepdim=True)
    one = torch.ones_like(x)
    quad = (local.square(), local * bend, bend.square())
    cubic = (local**3, local.square() * bend, local * bend.square(), bend**3)
    # Sign changes of n and h cancel, even through h=0.
    axial = [x**i * m**j for j in range(4) for i in range(7 - j)]
    axial.extend(v.mean(1) * g for v in quad for g in (one, m, x))
    axial.extend(v.mean(1) for v in cubic)
    amplitudes = [h * v for v in axial] + [moments.factor(3 * h)]
    amplitudes.extend(
        h * g / (1 + (h / d) ** 2) for d in (0.08, 0.20) for g in (one, m, m.square())
    )
    z = n[..., None] * torch.stack(amplitudes, -1)[:, None, :]

    local_terms = (torch.ones_like(r), local, bend, *quad)
    factors = (one, x, x.square(), m, m * x, m.square())
    lateral = [v * g[:, None] for v in local_terms for g in factors] + list(cubic)
    y = p.transpose(1, 2) @ torch.stack(lateral, -1)
    total = torch.cat([z, y], -1)

    center_terms = (one, m, x, x.square())
    radial = [v[:, None].expand_as(r) for v in center_terms]
    radial.extend(
        (
            local,
            bend,
            m[:, None] * local,
            m[:, None] * bend,
            x[:, None] * local,
            x[:, None] * bend,
            *quad,
        )
    )
    site = u[..., None] * torch.stack(radial, -1)[:, :, None, :]
    parallel = normal[..., None] * torch.stack(center_terms, -1)[:, None, :]
    ligand = torch.cat(
        [
            site,
            parallel[:, None].expand(-1, 3, -1, -1),
            p.mean(1)[:, None, :, None].expand(-1, 3, -1, -1),
        ],
        -1,
    )
    require(
        z.shape[-1] == 42 and y.shape[-1] == 40 and ligand.shape[-1] == SITES,
        "Incorrect feature count",
    )
    return total, ligand


def coefficients(spec):
    require(
        isinstance(spec, dict)
        and set(spec) == {"radius", "coefficients"}
        and type(spec["radius"]) in (float, int)
        and 1.2 < spec["radius"] < 2.5,
        "Invalid response header",
    )
    coeff = np.asarray(spec["coefficients"])
    require(
        coeff.shape == (WIDTH,)
        and coeff.dtype.kind in "fiu"
        and np.isfinite(coeff).all()
        and abs(coeff).max() <= 50,
        "Invalid response coefficients",
    )
    return coeff


def changes(design, weights):
    total, sites = design
    z = cap(total @ weights[:TOTAL], 0.45)
    outer = cap(sites @ weights[TOTAL:], 0.18)
    return torch.cat(((z - outer.sum(1))[:, None], outer), 1)


def delta(row, xyz, settings):
    ident = static.identity(row)
    if ident is None or ident[0] not in settings:
        return torch.zeros_like(xyz)
    name, center, outer = ident
    spec = settings[name]
    weights = xyz.new_tensor(coefficients(spec))
    design = basis((xyz[outer] - xyz[center])[None], spec["radius"])
    update = changes(design, weights)[0]
    require(torch.isfinite(update).all(), "Nonfinite dipoles")
    ids = torch.tensor([center, *outer], device=xyz.device)
    return torch.zeros_like(xyz).index_copy(0, ids, update)
