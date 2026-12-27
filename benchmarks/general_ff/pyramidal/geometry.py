"""Continuous, permutation-invariant out-of-plane polar vector for an NH2 pair."""

from __future__ import annotations

from typing import NamedTuple

import molpy as mp
import torch

import axes


class Components(NamedTuple):
    atom: torch.Tensor
    normal: torch.Tensor
    projection: torch.Tensor

    @property
    def vector(self):
        return self.projection[:, None] * self.normal

    def apply(self, dipoles, coefficients):
        if (
            dipoles.ndim != 2
            or dipoles.shape[1] != 3
            or coefficients.shape != self.projection.shape
            or not torch.isfinite(coefficients).all()
            or not torch.isfinite(dipoles).all()
        ):
            raise ValueError("Nonfinite or missing site parameter")
        return dipoles.index_add(0, self.atom, coefficients[:, None] * self.vector)


def directions(x, sites):
    """No signed-angle branch. At the plane the vector is zero, its derivative is finite."""
    if (
        x.ndim != 2
        or x.shape[1] != 3
        or not x.dtype.is_floating_point
        or not torch.isfinite(x).all()
        or not sites
    ):
        raise ValueError("A finite geometry and at least one site are required")
    ids = torch.tensor([s[1:] for s in sites], dtype=torch.long, device=x.device)
    if (
        ids.shape != (len(sites), 4)
        or ids.min() < 0
        or ids.max() >= len(x)
        or torch.unique(ids[:, 0]).numel() != len(sites)
        or (ids.sort(1).values.diff(dim=1) == 0).any()
    ):
        raise ValueError("Bad site mapping")
    i, j, k, l = ids.unbind(1)
    if not axes.differentiating(x):
        edges = x[ids[:, 1:]] - x[i, None]
        try:
            normal, projection = mp.op.pyramidal_projection(
                edges.detach().cpu().double().numpy(), paired=True
            )
        except ValueError as exc:
            raise ValueError("Degenerate NH2 frame") from exc
        return Components(i, x.new_tensor(normal), x.new_tensor(projection))

    def unit(v):
        d = torch.linalg.vector_norm(v, dim=-1, keepdim=True)
        if (d < 1.0e-6).any() or not torch.isfinite(d).all():
            raise ValueError("Degenerate NH2 frame")
        return v / d

    z = unit(x[j] - x[i])
    u = unit(x[k] - x[i])
    v = unit(x[l] - x[i])
    normal = unit(torch.linalg.cross(z, u - v))
    proj = (normal * ((u + v) * 0.5)).sum(1)
    return Components(i, normal, proj)
