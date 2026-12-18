"""Independent per-frame validation, not used in production updates."""

from __future__ import annotations

import numpy as np
import torch

from nonbonded.kernel import (
    AUX,
    CLIP,
    DT,
    L2,
    TOL,
    advance,
    derivative,
    energies,
    objective,
    predict,
    schedule,
    start,
    step,
)


def unpacked(data, ids, w):
    # Write each molecular sum explicitly and use separate weight matrices.
    raw = data.arr
    device = w.device
    h, bound, scale = data.fixed
    site = [bound * torch.exp(scale * torch.tanh(torch.mm(h, w[:, k, :]))) for k in range(2)]
    values = []
    for j in ids:
        first = int(data.starts[j])
        sl = slice(first, first + int(raw["n"][j]))
        a, b, d = [torch.as_tensor(raw[name][sl], device=device) for name in ("l", "u", "r")]
        predictions = []
        for table in site:
            ai, bi, ci, di = table[a.long()].T
            aj, bj, cj, dj = table[b.long()].T
            x = d * bi.sqrt() * bj.sqrt()
            rep = torch.sum(ai * aj * (3.0 + (3.0 + x) * x) * torch.exp(-x)) / 3.0
            disp = -torch.sum(ci * cj / ((d * d * d) ** 2 + ((di + dj) ** 3) ** 2))
            predictions.append(torch.stack((rep, disp)))
        values.append(torch.stack(predictions))
    value = torch.stack(values)
    t = torch.as_tensor(raw["y"][ids] - raw["cp"][ids], device=device)
    pol = torch.as_tensor(raw["pol"][ids], device=device)
    err = value.sum(2) - torch.stack((t, t - pol), dim=1)
    valid = torch.as_tensor(raw["sapt"][ids], device=device)
    dref = torch.as_tensor(raw["dispersion"][ids], device=device)
    # pseudo-Huber has the hypot form, not torch's piecewise Huber.
    fit = (torch.hypot(torch.ones_like(err), err) - 1).mean(0)
    disp_err = value[:, :, 1] - dref[:, None]
    aux = ((torch.hypot(torch.ones_like(disp_err), disp_err) - 1) * valid[:, None]).mean(0)
    pen = w.square().sum(dim=(0, 2))
    summary = torch.stack(
        (fit + AUX * aux + L2 * pen, fit, aux, pen, err.abs().mean(0), err.square().mean(0))
    )
    return value, summary


def error(a, b):
    torch.testing.assert_close(a, b, atol=TOL, rtol=1e-10)
    return float((a - b).abs().max())


def parity(data, ids, capacity, compiled):
    device = data.device
    fixed = data.fixed
    batch = data.pack(ids, capacity)
    lr = schedule(1, device)[0]
    w = (torch.arange(512, dtype=DT, device=device) * 0.83).sin().reshape(64, 2, 4) * 0.017
    state = (w, *start(device)[1:])
    ref = w.clone().requires_grad_(True)
    opt = torch.optim.Adam([ref], lr=float(lr[0]), betas=(0.9, 0.999), eps=1.0e-8, foreach=False)
    output, stats = unpacked(data, ids, ref)
    stats[0].sum().backward()
    gr = ref.grad.clone()
    with torch.no_grad():
        for j in range(2):
            g = ref.grad[:, j]
            g.mul_(min(1.0, CLIP / (float(g.norm()) + 1.0e-6)))
    opt.step()
    expected = (ref.detach(), opt.state[ref]["exp_avg"], opt.state[ref]["exp_avg_sq"])
    with torch.no_grad():
        calculated = energies(w, fixed, batch)
    grad, obs = derivative(w, fixed, batch)
    details = dict(
        frames=len(ids),
        forward=error(calculated[: len(ids)], output.detach()),
        dead=error(calculated[len(ids) :], torch.zeros_like(calculated[len(ids) :])),
        loss=error(obs, stats.detach()),
        grad=error(grad, gr),
        per_head=grad.norm(dim=0).norm(dim=1).tolist(),
    )
    new, s = advance(state, grad, lr)
    details["update"] = max(error(a, b) for a, b in zip(new, expected, strict=True))
    z, summary = compiled(state, fixed, batch, lr)
    details["compiled_update"] = max(error(a, b) for a, b in zip(z, expected, strict=True))
    details["compiled_loss"] = error(summary, torch.cat((stats.detach(), s)))
    # Recover the actual clipped gradient of the compiled path from its Adam first moment.
    details["compiled_grad"] = error(z[1] * 10.0, ref.grad)
    if min(details["per_head"]) <= 0:
        raise ValueError("No gradients")
    v = torch.sin(torch.arange(512, dtype=DT, device=device) * 0.749).reshape_as(w)
    v = v / v.norm()
    eps = 1.0e-6
    fd = (objective(w + eps * v, fixed, batch)[0] - objective(w - eps * v, fixed, batch)[0]) / (
        2 * eps
    )
    details["directional"] = error(fd, (v * gr).sum())
    return details


def explain(data, batch):
    state = start(data.device)
    lr = schedule(1, data.device)[0]
    results = {}
    for fn, inputs in (
        (step, (state, data.fixed, batch, lr)),
        (predict, (state[0], data.fixed, batch)),
    ):
        e = torch._dynamo.explain(fn)(*inputs)
        if (e.graph_count, e.graph_break_count) != (1, 0):
            raise ValueError((fn.__name__, e.break_reasons))
        results[fn.__name__] = dict(
            graphs=e.graph_count, breaks=e.graph_break_count, ops=e.op_count
        )
    return results


def test_ids(data):
    r = data.arr
    s = r["sapt"] & (r["dispersion"] < -0.75) & (abs(r["y"]) < 8.0) & (r["rep0"] < 15.0)
    ids = []
    for i in data.rng_order:
        if s[i] and all(r["pair"][i] != r["pair"][j] for j in ids):
            ids.append(int(i))
        if len(ids) == 4:
            break
    return np.asarray(ids)


def accuracy_cases(data):
    r = data.arr
    ids = data.fit
    picks = [
        ids[np.argmin(r["y"][ids])],
        ids[np.argmax(r["y"][ids])],
        ids[np.argmax(r["atoms"][ids])],
        ids[np.argmin(r["atoms"][ids])],
        ids[~r["sapt"][ids]][0],
    ]
    return np.unique(np.r_[data.rng_order[:10], picks, test_ids(data)])
