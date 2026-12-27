"""Contact-scaled, compact, symmetric radial readout for a fixed molecular graph."""

from __future__ import annotations

import numpy as np
import torch

from generalization.organic import RADII
from split_readout import kernel as k
from split_readout.kernel import checked

RADII_Z = tuple(RADII[z] for z in k.ELEMENTS)
SCALES = (0.90, 1.0, 1.16, 1.36)
NORMAL = 0.67
SUPPORT = 2 * max(RADII_Z) * max(SCALES)


def radial(r, size):
    """phi and -dphi/dr. size is the unscaled sum of the two atomic vdW radii."""
    s = r.new_tensor(SCALES)
    radius = size[..., None] * s
    x = r[..., None] / radius
    inv = (1.0 - (NORMAL / s).square()).reciprocal()
    t = (1.0 - x.square()).clamp_min(0.0) * inv
    return t.pow(4), (8 * x / radius) * inv * t.pow(3)


def design(left, right, distance, direction, valid, c, u, v, norm):
    """Pack all cross pairs into one energy row and three translation-force rows."""
    radii = c.new_tensor(RADII_Z)
    a = left[..., : len(RADII_Z)] @ radii
    b = right[..., : len(RADII_Z)] @ radii
    size = (a[..., None] + b[:, None, :]).clamp_min(1.0)
    basis, force = radial(distance, size)
    d = torch.cat((basis[..., None, :], direction[..., None] * force[..., None, :]), dim=-2)
    weights = (d * valid[..., None, None]).permute(0, 3, 4, 1, 2).flatten(1, 2)
    pair = left.transpose(1, 2)[:, None] @ (weights @ right[:, None])
    sym = (pair[:, :, u, v] + pair[:, :, v, u]) * (0.5 * norm)
    return sym.reshape(left.shape[0], 4, k.FEATURES)


def expand(w):
    """Independent fitted columns (j,t) become J and two identical remainder rows."""
    checked(w.shape == (k.FEATURES, 2) and np.isfinite(w).all(), "Bad common total readout")
    j, t = w.T
    return np.column_stack((j, t - j, t - j))


def basis(r, size):
    """Standalone NumPy implementation for an individual static table."""
    s = np.asarray(SCALES)
    r = np.asarray(r, dtype=float)[..., None]
    size = np.asarray(size, dtype=float)[..., None]
    checked(
        np.isfinite(size).all() and np.all(size > 0) and np.all(r >= 0) and np.isfinite(r).all(),
        "Bad pair radius",
    )
    den = size**2 * (s**2 - NORMAL**2)
    shape = np.maximum(0.0, ((size * s) ** 2 - r**2) / den)
    return shape**4, 8 * r * shape**3 / den


def sizes(a, b):
    r = np.asarray(RADII_Z)
    return (a[:, : len(r)] @ r)[:, None] + (b[:, : len(r)] @ r)[None, :]


def evaluate(r, unit, size, co):
    """Direct sum over static pair tables, with Cartesian force on the second molecule."""
    val, grad = basis(r, size)
    return np.vstack(
        [np.einsum("ijk,ijkt->t", val, co), np.einsum("ijx,ijk,ijkt->xt", unit, grad, co)]
    )
