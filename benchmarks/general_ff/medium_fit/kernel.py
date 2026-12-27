"""Matched continuations with increasing shares of larger molecular contacts.

The frozen R1 descriptors and the radial function are identical to the 60A
heads. Static and polarizable paths have separate readouts and optimizer states.
"""

from __future__ import annotations

import numpy as np
import torch

from rigid_force import kernel as base

NAME = "65A"
MODES = base.MODES
LEVELS = ("control", "low", "half", "high")
TAU = (0.0, 0.2, 0.5, 0.8)
ARMS = tuple(t + "_" + m for t in LEVELS for m in MODES)
SHAPE = base.SHAPE
HEADS = base.HEADS
TASKS = base.TASKS
TOTAL = base.TOTAL
TINY_STEPS = 2048
REPORT = WARMUP = base.REPORT
RATE = 1.0 / 8192
LAST = 1.0 / 524288
CAPS = base.CAPS
TOL = base.TOL
CLIP = base.CLIP
L2 = base.L2
PROBE = base.PROBE
DIFF = base.DIFF
LIMITS = {
    "des": base.LIMITS["des"],
    "gradient": ((0.6,) * 8, (0.0,) * 8, (0.6,) * 8),
    "medium": ((0.6,) * 8, (0.0,) * 8, (0.6,) * 8),
}
forward = base.forward
predict = base.predict
table = base.table


def masses(meta, tau):
    # 0 is DES, 1 is the original rigid supplement and 2 is the larger set.
    part = meta[:, 4, None]
    share = torch.where(part == 2, tau, torch.where(part == 1, 1 - tau, 1.0))
    return 0.5 * meta[:, 5, None] * share, meta[:, 8, None] * share


def objective(w, fixed, packed):
    raw = forward(w, fixed, packed)
    meta = packed[2]
    emass, fmass = masses(meta, fixed[7])
    energy = (base.huber(raw[:, :, 0]) * emass).sum(0)
    dispersion = (base.huber(raw[:, :, 1]) * emass * meta[:, 3, None]).sum(0)
    squared = raw[:, :, 2:].square().sum(2)
    force = ((torch.sqrt(1 + squared / 16) - 1) * fmass).sum(0)
    loss = energy + 0.025 * dispersion + 4.0 * force + L2 * (w * fixed[4]).square().sum((0, 2))
    return loss.sum(), torch.stack((loss, energy, dispersion, force))


def check_smoke(record):
    before = np.asarray([record["initial"][k]["score"] for k in ARMS])
    after = np.asarray([record["smoke"][-1]["validation"][k]["score"] for k in ARMS])
    if not np.isfinite([before, after]).all() or not np.allclose(before, 1.0, rtol=0, atol=1e-8):
        raise ValueError("Wrong 60A initialization")
    if not (after[2:] < before[2:]).any():
        raise ValueError("No improving transfer arm")
