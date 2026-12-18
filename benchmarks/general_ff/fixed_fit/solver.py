"""Full-graph differentiable steps for independent readouts, with one Adam state per arm."""

from __future__ import annotations

import math

import torch


def schedule(model, steps, device):
    if not 1 <= steps <= model.TOTAL:
        raise ValueError(steps)
    seq = []
    for k in range(1, steps + 1):
        phase = max(0.0, (k - model.WARMUP) / (model.TOTAL - model.WARMUP))
        lr = min(k / model.WARMUP, 1.0) * (
            (1.0 + math.cos(math.pi * phase)) * 0.5 * (model.RATE - model.LAST) + model.LAST
        )
        seq.append((lr, 1.0 - 0.9**k, 1.0 - 0.999**k))
    return torch.tensor(seq, dtype=torch.float64, device=device)


def advance(state, grad, lr, clip):
    w, m, v = state
    raw = grad.square().sum((0, 2)).sqrt()
    scale = (clip / (raw + 1.0e-6)).clamp_max(1.0)
    g = grad * scale[None, :, None]
    u = 0.9 * m + 0.1 * g
    s = 0.999 * v + 0.001 * g.square()
    point = w - lr[0] * (u / lr[1]) / ((s / lr[2]).sqrt() + 1.0e-8)
    return (point, u, s), torch.stack((raw, scale))


def functions(model):
    derivative = torch.func.grad(model.objective, has_aux=True)

    def step(state, fixed, packed, lr):
        grad, summary = derivative(state[0], fixed, packed)
        result, clip = advance(state, grad, lr, model.CLIP)
        return result, torch.cat((summary, clip))

    return step, model.predict


def compiled(model, backend="inductor"):
    return tuple(
        torch.compile(fn, backend=backend, fullgraph=True, dynamic=False) for fn in functions(model)
    )


def initial(model, device):
    return tuple(torch.zeros(model.SHAPE, dtype=torch.float64, device=device) for _ in range(3))
