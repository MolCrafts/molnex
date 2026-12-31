"""Graph-only estimates of bond-length distributions in the SPICE fitting population."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import molpy as mp
import numpy as np
import torch
from torch import nn

from .precision import full_precision
from .validation import require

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
    lengths = mp.Box(mp.core.Cell.undefined()).bond_lengths(positions, g.bond.index)
    return pooled(g.bond, lengths)


def pooled(group, lengths):
    """Population moments of an existing MolPy bond-length array, grouped by symmetry."""
    require(len(lengths) >= 1 and np.all(lengths > 1e-8), "Singular calibration bond")
    index = group.owner
    count = np.bincount(index, minlength=group.count)
    mean = np.bincount(index, weights=lengths.mean(0)) / count
    variance = np.bincount(index, weights=np.square(lengths - mean[index]).mean(0)) / count
    return mean, variance


def observed(poses):
    """Pool all frames, including the between-block contribution to variance."""
    require(len(poses.x) >= 2, "Invalid calibration coordinates")
    if not getattr(poses, "blocked", False):
        return _block_observation(poses)
    mean = np.zeros(poses.graph.bond.count)
    scatter = np.zeros_like(mean)
    for rows, block in poses.chunks():
        local, variance = _block_observation(block)
        n = len(block.x)
        diff = local - mean
        ratio = n / rows.stop
        scatter += n * variance + rows.start * ratio * diff**2
        mean += ratio * diff
    return mean, scatter / len(poses.x)


def _block_observation(poses):
    group = poses.graph.bond
    lengths, _ = poses.bonds
    ratio = lengths / group.seed[group.owner, 0]
    require(np.all((ratio >= 0.50) & (ratio <= 1.65)), "Calibration does not match bonds")
    return pooled(group, lengths)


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
    center: torch.Tensor
    scale: torch.Tensor
    bounds: torch.Tensor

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
        with full_precision(self.center.dtype):
            state = torch.as_tensor(features(g), dtype=self.center.dtype, device="cpu")
            raw = self(state).double().numpy()
        length, k, _ = g.bond.seed.T
        mean = length + MEAN_SCALE * raw[:, 0]
        var = 0.6 / (2 * k) * np.exp(2 * LOG_SCALE * raw[:, 1])
        require(
            np.isfinite(raw).all() and np.min(mean) > 0 and np.min(var) > 0,
            "Invalid bond moments",
        )
        return mean, var


def restore(path, stamp):
    """Read once, verify those exact bytes and bind the frozen state without consuming RNG."""
    raw = Path(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == stamp, "Changed moment readout")
    state = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    with torch.device("meta"):
        net = Moments()
    net.load_state_dict(state, strict=True, assign=True)
    require(
        all(v.dtype == torch.float32 and torch.isfinite(v).all() for v in net.state_dict().values())
        and torch.all(net.scale > 0),
        "Invalid moments",
    )
    return net.eval().requires_grad_(False)
