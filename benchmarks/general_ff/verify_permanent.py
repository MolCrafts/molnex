"""Cross-check independent scalar electrostatics against the packed permanent model."""

from __future__ import annotations

import copy

import numpy as np
import torch

from axes import basis, moments, recipes
from packed import caps, packed_graph
from permanent import lab_parameters, objective
from reference import COULOMB, DEBYE
from verification import close, flat, grads


def single_esp(x, points, z, population, width, mu, theta):
    """Unfactored Coulomb potential in Cartesian coordinates, no packing."""
    r = points[:, None] - x[None]
    d = r.norm(dim=-1)
    kd = width[None] * d[:, :, None]
    shells = (population[None] * (1 - (1 + kd / 2) * torch.exp(-kd))).sum(-1)
    scalar = (z[None] - shells) / d
    dipole = torch.einsum("pna,na->pn", r, mu) / d.pow(3)
    quad = torch.einsum("pna,nab,pnb->pn", r, theta, r) / d.pow(5)
    return (COULOMB * (scalar + dipole + quad)).sum(1)


def single_objective(net, g, points, weights):
    pred = net(g)
    q = pred["charge"]
    mu, theta = moments(pred["coefficients"], g["axes"], g["frame_mask"])
    x, z = g["x"], g["z"]
    ref = single_esp(x, points, z, g["pop"], g["width"], g["mu"], g["theta"])
    got = single_esp(x, points, z, pred["shell_population"], pred["shell_inverse_width"], mu, theta)
    dip = (q @ x + mu.sum(0)) - (g["q"] @ x + g["mu"].sum(0))
    count = g["shell_count"]
    width = pred["shell_inverse_width"].log() - g["width"].log()
    val = width[torch.arange(len(x)), count - 1]
    core = torch.arange(5)[None] < count[:, None] - 1
    pop = (pred["shell_population"] - g["pop"]) / g["pop"].clamp_min(0.1)

    def rms(a):
        return (a.square().sum() / len(q) + 1e-12).sqrt()

    v = torch.stack(
        [
            (got - ref).square().mean().clamp_min(1e-12).sqrt(),
            dip.norm() * DEBYE,
            rms(q - g["q"]),
            rms(mu - g["mu"]),
            rms(theta - g["theta"]),
            rms(val),
            rms(torch.cat((width[core], pop[core]))),
        ]
    )
    loss = (v * weights).sum() + 10 * torch.relu(0.05 - pred["valence"]).square().sum()
    return loss, v, pred


def rotate_check(model, g):
    """Rebuild axes from the permuted topology, including reflected coordinates."""
    n = len(g["z"])
    inv = torch.arange(n - 1, -1, -1)
    shuffled = packed_graph(
        g["node"][inv],
        g["edge"].flip(0),
        inv[g["pairs"].flip((0, 1))],
        g["formal"][inv],
        g["equivalent"][inv],
    )
    shuffled["z"] = g["z"][inv]
    rule = recipes(*(shuffled[k].numpy() for k in ("z", "pairs", "equivalent", "node")))
    pred, alt = model(g), model(shuffled)
    errors = {k: close(v[inv], alt[k], 1e-10) for k, v in pred.items()}
    lab = lab_parameters(pred, g["z"], g["axes"], g["frame_mask"])
    errors["trace"] = close(
        lab["quadrupole"].diagonal(dim1=-1, dim2=-2).sum(1), torch.zeros_like(pred["charge"]), 1e-10
    )
    errors["direct"] = close(model.direct(g), pred["charge"], 1e-10)
    errors["net"] = close(pred["charge"].sum(), g["formal"].sum(), 1e-10)
    errors["count"] = close(g["z"] - pred["shell_population"].sum(1), pred["charge"], 1e-10)
    for sign in [-1, 1]:
        rot = g["x"].new_tensor([[0.0, 1.0, 0.0], [0.0, 0.0, sign], [1.0, 0.0, 0.0]])
        x = g["x"][inv] @ rot + g["x"].new_tensor([4.0, -2.3, 1.7])
        alt_lab = lab_parameters(alt, shuffled["z"], *basis(x, torch.from_numpy(rule)))
        errors[f"mu_{sign}"] = close(lab["dipole"][inv] @ rot, alt_lab["dipole"], 1e-10)
        errors[f"theta_{sign}"] = close(
            rot.T @ lab["quadrupole"][inv] @ rot, alt_lab["quadrupole"], 1e-10
        )
    return errors


def parity(net, d, w, clip):
    model = copy.deepcopy(net)
    with torch.no_grad():
        model.flow[-1].weight.copy_(torch.linspace(-0.02, 0.02, 256)[None])
    ref = copy.deepcopy(model).cpu()
    order = d.train[np.argsort(d.sizes[d.train, 0])]
    results = []
    active = {k: 0.0 for k, _ in model.named_parameters()}
    for start in (0, len(order) // 2, len(order) - 5):
        ids = order[start : start + 5]
        sample = [{k: v.cpu() for k, v in d.sample(i).items()} for i in ids]
        b = d.batch(d.indices(ids, 8), caps(d.sizes[ids].sum(0)))
        for m in (ref, model):
            m.zero_grad(set_to_none=True)
        loss, v, pred = objective(model, b, w)
        indiv = [
            single_objective(ref, g, d.data["probes"][i].cpu(), w.cpu())
            for g, i in zip(sample, ids, strict=True)
        ]
        l_ref = torch.stack([r[0] for r in indiv]).mean()
        v_ref = torch.stack([r[1] for r in indiv])
        err = {
            k: close(torch.cat([r[2][k] for r in indiv]), value[b["mask"]])
            for k, value in pred.items()
        }
        err["scores"] = close(v_ref, v[: len(ids)])
        err["loss"] = close(l_ref, loss)
        loss.backward()
        l_ref.backward()
        err["grad"] = close(grads(ref), grads(model))
        for name, p in model.named_parameters():
            active[name] = max(active[name], float(p.grad.norm()))
        for m in (ref, model):
            torch.nn.utils.clip_grad_norm_(m.parameters(), clip, error_if_nonfinite=True)
            torch.optim.AdamW(m.parameters(), lr=1e-3).step()
        err["update"] = close(flat(ref), flat(model))
        if err["update"] > 1e-7:
            raise ValueError(err)
        with torch.no_grad():
            sym = [rotate_check(ref, g) for g in sample]
            isolated = d.batch(d.indices([ids[-1]], 1), caps(d.sizes[ids[-1]]))
            one, mix = model(isolated), model(b)
            err["isolation"] = max(
                close(one[k][isolated["mask"]], mix[k][b["mask"]][-len(sample[-1]["z"]) :], 1e-10)
                for k in one
            )
        results.append(dict(sizes=d.sizes[ids, 0].tolist(), errors=err, symmetry=sym))
    if not all(np.isfinite(v) and v > 0 for v in active.values()):
        raise ValueError(active)
    explanation = torch._dynamo.explain(objective)(model, b, w)
    if (explanation.graph_count, explanation.graph_break_count) != (1, 0):
        raise ValueError(explanation.break_reasons)
    return dict(groups=results, breaks=explanation.graph_break_count, grad_norms=active)
