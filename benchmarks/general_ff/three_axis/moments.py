"""A permutation invariant, C2 continuation of the R1 axial THREE moment."""

from __future__ import annotations

import molpy as mp
import torch

import axes
from field_response.common import require
from pyramidal import geometry, rigid

SPEC = "a16d15656db6c8c171e3ecdc8e45887c83b2909f1df2fb950abe5cb198a95da0"


def factor(s):
    a = s.clamp(-1.0, 1.0)
    return a * (15.0 + a.square() * (3.0 * a.square() - 10.0)) / 8.0


def members(row):
    return [i for i, rec in enumerate(row.get("recipe", ())) if rec[0] == axes.THREE]


def stable_recipe(recipe):
    return [[axes.NORMAL, *rule[1:]] if rule[0] == axes.THREE else rule for rule in recipe]


def normals(x, indices):
    center = indices[:, 0]
    edges = x[indices[:, 1:]] - x[center, None]
    if not axes.differentiating(x):
        vectors = edges.detach().cpu().double().numpy()
        try:
            normal, height = mp.op.pyramidal_projection(vectors)
        except ValueError as exc:
            if torch.isfinite(edges).all() and (mp.op.vector_lengths(vectors) <= 1.0e-6).any():
                raise ValueError("Coincident THREE reference") from exc
            raise ValueError("Degenerate THREE triangle") from exc
        return x.new_tensor(normal), x.new_tensor(3 * height)
    lengths = edges.norm(dim=-1, keepdim=True)
    require(
        torch.isfinite(lengths).all() and (lengths > 1.0e-6).all(), "Coincident THREE reference"
    )
    u, v, w = (edges / lengths).unbind(1)
    normal = torch.linalg.cross(u - v, w - v)
    area = normal.norm(dim=1, keepdim=True)
    require((area > 1.0e-6).all(), "Degenerate THREE triangle")
    n = normal / area
    return n, ((u + v + w) * n).sum(1)


def lab(row, x):
    # Use NORMAL for the axial quadrupole from the start. This avoids even a
    # masked inverse of the disappearing axis on the autocast/autograd path.
    ids = members(row)
    if not ids:
        return rigid.lab(row, x)
    recipe = row["recipe"]
    idx = torch.tensor([[i, *recipe[i][1:]] for i in ids], device=x.device, dtype=torch.long)
    n, s = normals(x, idx)
    a = torch.tensor(stable_recipe(recipe), device=x.device, dtype=torch.long)
    raw = x.new_tensor(row["coeff"])
    require(raw.shape in ((len(x), 2), (len(x), 5)), "Invalid permanent rank")
    coeff = torch.nn.functional.pad(raw, (0, 5 - raw.shape[1]))
    mu, q = axes.moments(coeff, *axes.basis(x, a))
    m = coeff[idx[:, 0], 1] * factor(s)
    mu = mu.index_copy(0, idx[:, 0], m[:, None] * n)
    if "gamma" in row:
        mu = geometry.directions(x, row["sites"]).apply(mu, x.new_tensor(row["gamma"]))
    return mu, q
