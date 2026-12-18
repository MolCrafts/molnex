"""Shared verification of ragged references against a fixed-capacity step."""

from __future__ import annotations

import numpy as np
import torch

from fixed_fit.contract import SEED, require
from fixed_fit.solver import advance, functions, initial, schedule

CHECKS = (
    "forward",
    "loss",
    "grad",
    "dead",
    "update",
    "prediction",
    "compiled_loss",
    "compiled_grad",
    "compiled_update",
    "directional",
    "independent",
)


def error(a, b):
    require(a.shape == b.shape, "Mismatched arrays")
    if a.numel() == 0:
        return 0.0
    return float(torch.max(torch.abs(a.detach() - b.detach())).item())


def explain(data, batch):
    model = data.model
    state = initial(model, data.device)
    lr = schedule(model, 1, data.device)[0]
    results = {}
    for name, fn, args in zip(
        ("step", "predict"),
        functions(model),
        ((state, data.fixed, batch, lr), (state[0], data.fixed, batch)),
        strict=True,
    ):
        info = torch._dynamo.explain(fn)(*args)
        require(
            (info.graph_count, info.graph_break_count) == (1, 0), f"{name} {info.break_reasons}"
        )
        results[name] = dict(
            graphs=info.graph_count, breaks=info.graph_break_count, ops=info.op_count
        )
    return results


def parity(data, capacity, ops):
    model = data.model
    fn, evaluate = ops
    ids = data.accuracy_cases()
    require(
        len(ids) >= 4 and np.isin(ids, data.fit).all() and len(np.unique(ids)) == len(ids),
        "Bad calibration inputs",
    )
    packed = data.pack(ids, capacity)
    fixed = data.fixed
    state = initial(model, data.device)
    w = state[0]
    lr = schedule(model, 1, data.device)[0]
    rng = np.random.default_rng(SEED)
    w.copy_(
        torch.as_tensor(rng.normal(size=model.SHAPE) * model.PROBE, dtype=w.dtype, device=w.device)
    )
    w.mul_(data.active)
    ref = torch.nn.Parameter(w.detach().clone())
    output, stats, deploy = data.reference(ids, ref)
    stats[0].sum().backward()
    gr = ref.grad.detach().clone()
    by_head = torch.linalg.vector_norm(gr, dim=0)
    require(
        (by_head[data.channels] > 0).all() and (by_head[~data.channels] == 0.0).all(),
        "Inactive or missing gradient",
    )
    optim = torch.optim.Adam([ref], lr=float(lr[0]), foreach=False, fused=False)
    for i in range(model.SHAPE[1]):
        sl = ref.grad[:, i]
        sl.mul_(min(1.0, model.CLIP / (float(sl.norm()) + 1.0e-6)))
    optim.step()
    expected = ref.detach(), optim.state[ref]["exp_avg"], optim.state[ref]["exp_avg_sq"]
    calculated = model.forward(w, fixed, packed)
    grad, summary = torch.func.grad(model.objective, has_aux=True)(w, fixed, packed)
    new, clip = advance(state, grad, lr, model.CLIP)
    result, log = fn(state, fixed, packed, lr)
    discrete = evaluate(w, fixed, packed)
    n = len(ids)
    ei = max(error(arr[n:], torch.zeros_like(arr[n:])) for arr in (calculated, discrete))
    v = torch.as_tensor(rng.normal(size=model.SHAPE), device=data.device) * data.active
    v = v / v.norm()
    eps = model.DIFF

    def sample(scale):
        return model.objective(w + (scale * eps) * v, fixed, packed)[0]

    fd = (8 * (sample(1) - sample(-1)) + sample(-2) - sample(2)) / (12 * eps)
    details = dict(
        frames=n,
        forward=error(calculated[:n], output),
        dead=ei,
        loss=error(summary, stats),
        grad=error(grad, gr),
        update=max(error(a, b) for a, b in zip(new, expected, strict=True)),
        prediction=error(discrete[:n], deploy),
        compiled_update=max(error(a, b) for a, b in zip(result, expected, strict=True)),
        compiled_loss=error(log, torch.cat((stats.detach(), clip))),
        compiled_grad=error(result[1] * 10.0, ref.grad),
        directional=error(fd, (v * gr).sum()),
        independent=data.independent(ids, w, deploy.detach()),
        per_head=by_head[data.channels].detach().cpu().tolist(),
    )
    require(all(0 <= details[k] < model.TOL for k in CHECKS), f"Parity failure {details}")
    return details
