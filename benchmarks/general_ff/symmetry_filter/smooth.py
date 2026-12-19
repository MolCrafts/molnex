"""Fixed-size bounded molecular readout. No geometry SVD or target at inference."""

from __future__ import annotations

import numpy as np
import torch

from field_response.common import require
from molecular_anchor import graph
from molecular_anchor import operator as op

TAU = 0.02
GAIN = 0.5 / TAU


def inverse(a):
    """12x12 positive-definite solve, including the zero rank case."""
    reg = torch.eye(12, dtype=a.dtype, device=a.device) * TAU**2
    return torch.linalg.solve(a @ a.T + reg, a).T


def forward(features, component, w, t, a):
    """Only the graph increment is passed to the bounded backprojection."""
    raw = (features * w.index_select(0, component)).sum(1)
    inc = inverse(a) @ (a @ raw)
    return inc, t @ inc


def build(item, stats):
    row, x, h, eq = item
    base = graph.admissible(row)
    t, keys, axes, masks = op.coordinates(base, x, eq)
    states = op.features(base, h, stats)
    a = op.response(x, t, axes, masks)
    f = np.zeros((len(keys), states.shape[1]))
    component = np.zeros(len(keys), int)
    for i, (idx, k) in enumerate(keys):
        component[i] = k
        f[i] = states[idx].sum(0) / np.sqrt(len(idx))
    return f, component, t, a, np.asarray(base["coeff"]) * masks.numpy()


def arguments(built, w, sliced=True):
    f, component, t, a, _ = built
    require(w.shape == (5, op.WIDTH) and np.isfinite(w).all(), "Invalid readout weights")
    if sliced:
        cols = np.flatnonzero(np.any(f != 0.0, axis=0))
        heads, component = np.unique(component, return_inverse=True)
        f = f[:, cols]
        w = w[np.ix_(heads, cols)]
    return tuple(torch.from_numpy(np.ascontiguousarray(d)) for d in (f, component, w, t, a))


def predict(item, stats, w):
    built = build(item, stats)
    args = arguments(built, w)
    latent, correction = forward(*args)
    coeff = built[-1] + correction.numpy()
    require(np.isfinite(coeff).all() and latent.isfinite().all(), "Bad table")
    return dict(item[0], coeff=coeff.tolist()), args[2].numel()
