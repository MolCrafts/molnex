"""Analytic relative-force and interaction-energy gradients through one static readout.

Only active force contacts have displacement slots. No dimer coordinate, pair
identifier or force enters the table generator. The energy-only controls have
the same starting point, iteration sequence and inputs as the force arms.
"""

from __future__ import annotations

import numpy as np
import torch

NAME = "30A"
MODES = ("static", "mutual")
LAMBDAS = (0.0, 0.25, 1.0, 4.0)
ARMS = tuple(a + "_" + m for a in ("energy", "quarter", "unit", "four") for m in MODES)
SHAPE = (1024, 8, 4)
HEADS = 32
TASKS = ("energy", "dispersion", "force")
TOTAL = 8192
REPORT = WARMUP = 256
RATE = 1.0 / 4096
LAST = 1.0 / 262144
CAPS = (65536, 262144, 1048576)
TOL = 2.0e-7
CLIP = 32.0
L2 = 0.016
PROBE = 0.001
DIFF = 0.0005
LIMITS = {
    "des": ((0.6,) * 8, (0.6,) * 8, (0.0,) * 8),
    "gradient": ((0.6,) * 8, (0.0,) * 8, (0.0, 0.0) + (0.6,) * 6),
}


def table(w, fixed):
    h, prior, limits, base, mask = fixed[:5]
    theta = (w + base) * mask
    logits = (h @ theta.flatten(1)).view(h.size(0), 8, 4)
    return prior[:, None, :] * torch.exp(limits * torch.tanh(logits))


def forward(w, fixed, packed):
    index, distance, meta, force_idx, unit, force = packed
    sites = table(w, fixed)
    i, j, owner = index.unbind(0)
    a, b = sites.index_select(0, i), sites.index_select(0, j)
    r = distance[:, None]
    t = torch.sqrt(a[:, :, 1] * b[:, :, 1]) * r
    amp = a[:, :, 0] * b[:, :, 0] * torch.exp(-t)
    rep = amp * (1.0 + t + t.square() / 3.0)
    denom = r.pow(6) + (a[:, :, 3] + b[:, :, 3]).pow(6)
    disp = -(a[:, :, 2] * b[:, :, 2]) / denom
    energies = r.new_zeros((meta.size(0), 8, 2)).index_add(0, owner, torch.stack((rep, disp), 2))
    # Gradients for translation, gathered at the contacts with a force target.
    take, group = force_idx.unbind(0)
    z = t[take]
    d = r[take]
    frep = amp[take] * z.square() * (1.0 + z) / (3.0 * d)
    fdisp = 6.0 * disp[take] * d.pow(5) / denom[take]
    contribution = (frep + fdisp)[:, :, None] * unit[:, None, :]
    radial = r.new_zeros((meta.size(0), 8, 3)).index_add(0, group, contribution)
    polar = fixed[5]
    err = energies.sum(2) + meta[:, 0, None] + meta[:, 1, None] * polar
    dev = energies[:, :, 1] - meta[:, 2, None]
    delta = radial + force[:, 0, None, :] + force[:, 1, None, :] * polar[None, :, None]
    return (
        torch.cat((err[:, :, None], dev[:, :, None], delta * meta[:, 7, None, None]), 2)
        * meta[:, 6, None, None]
    )


def huber(x):
    return torch.sqrt(1.0 + x.square()) - 1.0


def objective(w, fixed, packed):
    meta = packed[2]
    raw = forward(w, fixed, packed)
    frac, coef = fixed[6:8]
    fraction = torch.where(meta[:, 4, None] > 0, frac, 1.0 - frac)
    mass = meta[:, 5, None] * fraction
    e = (huber(raw[:, :, 0]) * mass).sum(0)
    d = (huber(raw[:, :, 1]) * mass * meta[:, 3, None]).sum(0)
    squared = raw[:, :, 2:].square().sum(2)
    f = ((torch.sqrt(1.0 + squared / 16.0) - 1.0) * meta[:, 8, None]).sum(0) * (coef > 0)
    value = e + 0.025 * d + coef * f + L2 * (w * fixed[4]).square().sum((0, 2))
    return value.sum(), torch.stack((value, e, d, f))


def predict(w, fixed, packed):
    return forward(w, fixed, packed)


def check_smoke(record):
    v0 = np.array([record["initial"][k]["score"] for k in ARMS])
    last = np.array([record["smoke"][-1]["validation"][k]["score"] for k in ARMS])
    if not np.isfinite([v0, last]).all() or not (last[2:] < v0[2:]).any():
        raise ValueError("No improvement on the force branches")
