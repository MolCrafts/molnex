"""Two element rows with four optional charge-dependent coefficients, trained in FP64."""

from __future__ import annotations

import numpy as np
import torch

NAME = "55A"
ARMS = tuple(f"{kind}_{n}" for kind in ("element", "graph") for n in (4, 8, 16, 32))
SHAPE = (2, len(ARMS), 8)
HEADS = 48
TASKS = ("energy", "direction")
TOTAL = 4096
REPORT = WARMUP = 128
RATE = 1 / 64
LAST = 1 / 4096
CAPS = (256, 512, 1024)
TOL = 2e-7
CLIP = 16.0
PROBE = 0.125
DIFF = 0.00005
LIMITS = {
    "energy": ((0.6,) * 8, (0.0,) * 8),
    "direction": ((0.0,) * 8, (0.6,) * 8),
    "both": ((0.6,) * 8, (0.6,) * 8),
}


def coefficients(w, fixed, packed):
    active, _ = fixed
    element, feature = packed[:2]
    a, u, c, b, ax, ap, ux, up = (w * active)[element].unbind(-1)
    x, p, _ = feature.unbind(-1)

    def gate(z, zx, zp):
        v = z + 0.5 * (x[:, None] * zx.tanh() + p[:, None] * zp.tanh())
        return 96.0 * (v - 2.5).sigmoid()

    A = gate(a, ax, ap)
    U = gate(u, ux, up)
    alpha = 1.0 + 2.6 * (c - 0.5).sigmoid()
    beta = alpha + 0.05 + 1.75 * (b - 1.25).sigmoid()
    s = (-alpha).exp()
    return A, beta, U / (s * (2.0 - s)), alpha


def forward(w, fixed, packed):
    _, feature, distance, angle, baseline, live, _, _ = packed
    _, power = fixed
    A, beta, D, alpha = coefficients(w, fixed, packed)
    dr, dc = distance.unbind(-1)
    h = (-alpha[:, :, None] * (dc[:, None, :] - feature[:, 2, None, None])).exp()
    radial = A[:, :, None] * (-beta[:, :, None] * (dr[:, None, :] - 2.5)).exp()
    directional = D[:, :, None] * h * (h - 2.0) * angle[:, None, :].pow(power)
    return (radial + directional + baseline[:, None, :]) * live[:, None, None]


def robust(x):
    return (1.0 + x.square()).sqrt() - 1.0


def objective(w, fixed, packed):
    mass, enabled = packed[-2:]
    y = forward(w, fixed, packed)
    penalty = robust(y)
    first = y[:, :, :5] - y[:, :, 5:10]
    last = y[:, :, 26:30].repeat(1, 1, 4) - y[:, :, 10:26]
    es = 0.5 * (penalty[:, :, :10].mean(2) + penalty[:, :, 10:].mean(2))
    ds = 0.5 * (robust(first).mean(2) + robust(last).mean(2))
    e = (es * mass[:, None]).sum(0) * enabled[0]
    d = (ds * mass[:, None]).sum(0) * enabled[1]
    squared = (w * fixed[0]).square()
    total = (
        e + 0.25 * d + 0.005 * squared[:, :, :4].sum((0, 2)) + 0.05 * squared[:, :, 4:].sum((0, 2))
    )
    return total.sum(), torch.stack((total, e, d))


def predict(w, fixed, packed):
    return forward(w, fixed, packed)


def check_smoke(record):
    start = np.array([record["initial"][name]["score"] for name in ARMS])
    final = np.array([record["smoke"][-1]["validation"][name]["score"] for name in ARMS])
    if not np.isfinite([start, final]).all() or not (final < start).any():
        raise ValueError("No improvement in 55A smoke")
