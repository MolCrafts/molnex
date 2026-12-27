"""Pure, full-graph FP64 functions for two independent 256-coefficient site tables."""

from __future__ import annotations

import math

import torch

TOTAL = 4096
REPORT = 128
SEED = 137
CAPS = (65536, 262144, 1048576)
L2 = 0.002
AUX = 0.025
CLIP = 16.0
TOL = 2.0e-8
DT = torch.float64
ARMS = ("static", "mutual")


def schedule(steps, device):
    if not 1 <= steps <= TOTAL:
        raise ValueError(steps)
    a = []
    for k in range(1, steps + 1):
        phase = max(0.0, (k - REPORT) / (TOTAL - REPORT))
        lr = min(k / REPORT, 1.0) * (
            (1 + math.cos(math.pi * phase)) * 0.5 * (1.0 / 256 - 1.0 / 16384) + 1.0 / 16384
        )
        a.append((lr, 1 - 0.9**k, 1 - 0.999**k))
    return torch.tensor(a, dtype=DT, device=device)


def start(device):
    return tuple(torch.zeros((64, 2, 4), device=device, dtype=DT) for _ in range(3))


def coefficients(w, immutable):
    features, prior, limit = immutable
    logits = (features @ w.flatten(1)).view(-1, 2, 4)
    return prior[:, None, :] * torch.exp(limit * torch.tanh(logits))


def energies(w, immutable, packed):
    index, distance, frame = packed
    sites = coefficients(w, immutable)
    a = sites.index_select(0, index[0])
    b = sites.index_select(0, index[1])
    d = distance[:, None]
    t = torch.sqrt(a[:, :, 1] * b[:, :, 1]) * d
    rep = a[:, :, 0] * b[:, :, 0] * (1.0 + t + t.square() * (1.0 / 3.0)) * torch.exp(-t)
    disp = -(a[:, :, 2] * b[:, :, 2]) / (d.pow(6) + (a[:, :, 3] + b[:, :, 3]).pow(6))
    # Only masked frames own dead contacts. No gradients escape its mask.
    summed = d.new_zeros((frame.shape[0], 2, 2)).index_add(0, index[2], torch.stack((rep, disp), 2))
    return summed * frame[:, 5, None, None]


def phuber(x):
    return torch.sqrt(1.0 + x.square()) - 1.0


def objective(w, immutable, packed):
    frame = packed[2]
    energy = energies(w, immutable, packed)
    errors = energy.sum(2) - torch.stack((frame[:, 0], frame[:, 0] - frame[:, 1]), dim=1)
    err_disp = energy[:, :, 1] - frame[:, 2, None]
    mass = frame[:, 4, None]
    fit = (phuber(errors) * mass).sum(0)
    aux = (phuber(err_disp) * mass * frame[:, 3, None]).sum(0)
    penalty = w.square().sum((0, 2))
    value = fit + AUX * aux + L2 * penalty
    stats = torch.stack(
        (value, fit, aux, penalty, (mass * errors.abs()).sum(0), (mass * errors.square()).sum(0))
    )
    return value.sum(), stats


def derivative(w, immutable, packed):
    g, (_, summary) = torch.func.grad_and_value(objective, has_aux=True)(w, immutable, packed)
    return g, summary


def advance(state, grad, lr):
    w, m, v = state
    raw = grad.square().sum((0, 2)).sqrt()
    scale = (CLIP / (raw + 1.0e-6)).clamp_max(1.0)
    g = grad * scale[None, :, None]
    u = 0.9 * m + 0.1 * g
    s = 0.999 * v + 0.001 * g.square()
    point = w - lr[0] * (u / lr[1]) / ((s / lr[2]).sqrt() + 1.0e-8)
    return (point, u, s), torch.stack((raw, scale))


def step(state, immutable, packed, lr):
    grad, summary = derivative(state[0], immutable, packed)
    result, clip = advance(state, grad, lr)
    return result, torch.cat((summary, clip))


def predict(w, immutable, packed):
    frame = packed[2]
    e = energies(w, immutable, packed)
    diff = e.sum(2) - torch.stack((frame[:, 0], frame[:, 0] - frame[:, 1]), 1)
    return torch.cat((e, diff[:, :, None]), 2) * frame[:, 5, None, None]
