"""Graph-only estimates of bond-length distributions in the SPICE fitting population."""

from __future__ import annotations

import molpy as mp
import numpy as np
import torch
from torch import nn

from field_response.common import digest, require

DIM = 2 * (25 + 512) + 13
MEAN_SCALE = 0.03
LOG_SCALE = 0.4


def features(g):
    i, j = g.bond.inputs.T
    a, b = g.vertex[i], g.vertex[j]
    return np.column_stack((a + b, np.abs(a - b), g.bond.attr))


def measure(g, x):
    """Return pooled population moments. Repeated symmetric sites count equally."""
    positions = np.asarray(x, dtype=float)
    require(
        positions.ndim == 3
        and positions.shape[1:] == (len(g.z), 3)
        and len(positions) >= 2
        and np.isfinite(positions).all(),
        "Invalid calibration coordinates",
    )
    index = g.bond.owner
    count = np.bincount(index, minlength=g.bond.count)
    lengths = mp.Box(mp.core.Cell.undefined()).bond_lengths(positions, g.bond.index)
    require(np.all(lengths > 1e-8), "Singular calibration bond")
    mean = np.bincount(index, weights=lengths.mean(0)) / count
    variance = np.bincount(index, weights=np.square(lengths - mean[index]).mean(0)) / count
    return mean, variance


def targets(g, mean, var):
    # Unitless displacement and log standard deviation relative to the harmonic prior.
    length, k, _ = g.bond.seed.T
    return np.column_stack(
        (
            (mean - length) / MEAN_SCALE,
            0.5 * np.log(np.maximum(var, 1e-8) * (2 * k) / 0.6) / LOG_SCALE,
        )
    )


class Moments(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("center", torch.zeros(DIM))
        self.register_buffer("scale", torch.ones(DIM))
        self.layers = nn.Sequential(
            nn.Linear(DIM, 96),
            nn.SiLU(),
            nn.Linear(96, 64),
            nn.SiLU(),
            nn.Linear(64, 32),
            nn.SiLU(),
            nn.Linear(32, 2),
        )
        self.register_buffer("bounds", torch.tensor([0.18 / MEAN_SCALE, 1.2 / LOG_SCALE]))

    def forward(self, x):
        z = ((x - self.center) / self.scale).clamp(-8, 8)
        return self.bounds * (self.layers(z) / self.bounds).tanh()

    @torch.inference_mode()
    def estimate(self, g):
        """One result per graph equivalence class, before any target conversion."""
        raw = self(torch.as_tensor(features(g), dtype=self.center.dtype)).double().numpy()
        length, k, _ = g.bond.seed.T
        mean = length + MEAN_SCALE * raw[:, 0]
        var = 0.6 / (2 * k) * np.exp(2 * LOG_SCALE * raw[:, 1])
        require(
            np.isfinite(raw).all() and np.min(mean) > 0 and np.min(var) > 0,
            "Invalid bond moments",
        )
        return mean, var


def restore(path, stamp):
    require(digest(path) == stamp, "Changed moment readout")
    net = Moments()
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True), strict=True)
    require(
        all(torch.isfinite(v).all() for v in net.state_dict().values())
        and torch.all(net.scale > 0),
        "Invalid moments",
    )
    return net.eval().requires_grad_(False)
