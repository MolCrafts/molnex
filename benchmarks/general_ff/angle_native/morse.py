"""Parameter-only C–X–P overlay for finite, bounded gas-phase snapshots."""

from __future__ import annotations

import math

import molpy as mp
import numpy as np

SPEC = "a43855fb26900a512722245c24239f38c23d9080202c434b63a94f282e57c279"
STYLE = "hbond/dreiding/morse"
DEFAULT = (8.0, 1.6, 4.2, 8)
REGION = (14.0, 17.0)


def pieces(x, values=DEFAULT, region=REGION):
    """Return the unswitched value, angular multiplier, switch and negative slope."""
    depth, alpha, center, power = values
    c, b, p = x.unbind(dim=-2)
    r = (c - p).norm(dim=-1)
    u, v = c - b, p - b
    cos = (u * v).sum(-1) / (u.norm(dim=-1) * v.norm(dim=-1))
    inner, outer = region
    t = (r.square() - inner**2) / (outer**2 - inner**2)
    t = t.clamp(0.0, 1.0)
    h = (-alpha * (r - center)).exp()
    return (
        depth * h * (h - 2.0),
        (-cos).clamp_min(0.0).pow(power),
        (1.0 + 2.0 * t) * (1.0 - t).square(),
        12.0 * r * t * (1.0 - t) / (outer**2 - inner**2),
    )


def evaluate(x, values=DEFAULT, region=REGION):
    import torch

    pos = torch.tensor(np.asarray(x), dtype=torch.float64, requires_grad=True)
    v, a, s, ds = pieces(pos, values, region)
    energy = v * a * s
    force = -torch.autograd.grad(energy.sum(), pos)[0]
    delta = pos[..., 0, :] - pos[..., 2, :]
    # The native branch never evaluates a radial derivative below the angle threshold.
    c, b, p = pos.unbind(dim=-2)
    u, z = c - b, p - b
    cosine = (u * z).sum(-1) / (u.norm(dim=-1) * z.norm(dim=-1))
    enabled = torch.acos(cosine.clamp(-1.0, 1.0)) > math.pi / 2
    projection = (v * (1.0 - a) * ds * enabled / delta.norm(dim=-1))[..., None] * delta
    missing = torch.stack((projection, projection * 0, -projection), dim=-2)
    if not all(torch.isfinite(t).all() for t in (energy, force, missing)):
        raise ValueError("Invalid triplet")
    return energy.detach().numpy(), force.numpy(), missing.detach().numpy()


def commands(indices, values=DEFAULT, region=REGION):
    if len(set(indices)) != 3 or any(type(i) is not int or i <= 0 for i in indices):
        raise ValueError("Expected three separate positive type IDs")
    i, k, j = indices
    depth, alpha, center, n = values
    inner, outer = region
    if not all(map(math.isfinite, (*values, *region))) or not (
        0 < inner < outer
        and center > 0
        and alpha > 0
        and depth > 0
        and type(n) is int
        and n >= 2
        and n % 2 == 0
    ):
        raise ValueError("Unsupported Morse settings")
    return (
        f"{STYLE} {n} {inner:g} {outer:g} 90",
        f"pair_coeff {min(i, j)} {max(i, j)} {STYLE} {k} {'i' if i < j else 'j'} "
        f"{depth:.17g} {alpha:.17g} {center:.17g}",
    )


def attach(text, indices, poses, values=DEFAULT):
    """Only one predefined interfragment triplet on a checked nonintegrating gas14 scan."""
    style, line = commands(indices, values)
    coords = np.asarray(poses, dtype=float)
    if (
        coords.ndim != 3
        or coords.shape[-1] != 3
        or max(indices) > coords.shape[1]
        or not len(coords)
        or not np.isfinite(coords).all()
    ):
        raise ValueError("Invalid coordinates")
    bounds = mp.Box(mp.core.Cell.undefined()).pair_distance_bounds(coords)
    if bounds[:, 0].min() <= 0.45 or bounds[:, 1].max() >= REGION[0]:
        raise ValueError("Outside gas14")
    rows = text.splitlines()
    (j,) = [i for i, r in enumerate(rows) if r.startswith("pair_style hybrid/overlay ")]
    if (
        STYLE in text
        or "boundary f f f" not in rows
        or not rows[j].endswith("table spline 32769")
        or "rerun poses.dump dump x y z box no" not in rows
        or any(v.strip().startswith("run ") for v in rows)
        or "fix evaluate all nve" not in rows
    ):
        raise ValueError("Unapproved nonbonded or integration settings")
    rows[j] += " " + style
    last = max(i for i, v in enumerate(rows) if v.startswith("pair_coeff "))
    rows.insert(last + 1, line)
    return "\n".join(rows) + "\n"
