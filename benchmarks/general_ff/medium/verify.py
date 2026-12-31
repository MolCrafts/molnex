"""Explicit per-molecule comparisons for the tiled Medium network."""

from __future__ import annotations

import copy

import numpy as np
import torch

from medium.objective import objective
from packed import caps
from reference import COULOMB, DEBYE, ELEMENTS
from routed.check_message import examples
from verify_permanent import rotate_check, single_esp, single_objective


def error(a, b, tol=1e-10):
    diff = float((a.detach().cpu() - b.detach().cpu()).abs().max())
    if not np.isfinite(diff) or diff > tol:
        raise ValueError(("Absolute parity error", diff, tol))
    return diff


class Physical:
    def __init__(self, net):
        self.net = net

    def __call__(self, g):
        return self.net(g, reference=True)["physical"]

    def direct(self, g):
        return self(g)["charge"]


def individual(net, g, probes, w):
    out = net(g, reference=True)
    q = out["effective"]
    _, density, _ = single_objective(lambda _: out["physical"], g, probes, w[3:])
    x = g["x"]
    esp = COULOMB / torch.cdist(probes, x, compute_mode="donot_use_mm_for_euclid_dist") @ q
    target = single_esp(x, probes, g["z"], g["pop"], g["width"], g["mu"], g["theta"])
    moment = q @ x - (g["q"] @ x + g["mu"].sum(0))
    point = torch.stack(
        (
            (esp - target).square().mean().clamp_min(1e-12).sqrt(),
            moment.norm() * DEBYE,
            (q - g["q"]).square().mean().clamp_min(1e-12).sqrt(),
        )
    )
    metrics = torch.cat((point, density))
    penalty = 10 * torch.relu(0.05 - out["physical"]["valence"]).square().sum()
    z = abs(int(g["formal"].sum()))
    scale = 1.0 if z == 0 else 1.5 if z == 1 else 3.0
    return metrics, out, scale, penalty


def outputs(out):
    return {"effective": out["effective"], **out["physical"]}


def compare_samples(ref, net, batch, samples, w):
    calculations = [individual(ref, g, p, w.cpu()) for g, p in samples]
    values = torch.stack([a[0] for a in calculations])
    weights = values.new_tensor([a[2] for a in calculations])
    penalty = torch.stack([a[3] for a in calculations])
    wanted = ((values @ w.cpu()) @ weights) / weights.sum() + penalty.mean()
    loss, v, pred = objective(net, batch, w)
    errors = dict(loss=error(loss, wanted, 1e-8), terms=error(v[: len(samples)], values, 1e-8))
    for k, got in outputs(pred).items():
        expected = torch.cat([outputs(a[1])[k] for a in calculations])
        errors[k] = error(got[batch["mask"]], expected)
    loss.backward()
    wanted.backward()
    errors["gradient"] = max(
        error(a.grad, b.grad, 1e-8) for a, b in zip(ref.trainable(), net.trainable(), strict=True)
    )
    return errors


def parameter_step(net, lr, clip):
    group = net.trainable()
    torch.nn.utils.clip_grad_norm_(group, clip, error_if_nonfinite=True)
    opt = torch.optim.AdamW(group, lr=lr, weight_decay=0.01, fused=group[0].is_cuda)
    opt.step()


@torch.no_grad()
def isolate(model, batch):
    first = model(batch)
    changed = dict(batch)
    for name in ("net", "q", "mu", "theta", "pop", "width", "axes", "probes", "x", "frame_mask"):
        changed[name] = torch.zeros_like(batch[name])
    outputs0, outputs1 = outputs(first), outputs(model(changed))
    return max(error(outputs0[k], outputs1[k]) for k in outputs0)


def parity(model, d, w, lr, clip):
    net = copy.deepcopy(model)
    ref = copy.deepcopy(net).cpu()
    checks = []
    groups = {
        k: torch.zeros(len(ELEMENTS), dtype=torch.double)
        for k, p in ref.named_parameters()
        if ".element." in k
    }
    grads = {k: 0.0 for k, p in ref.named_parameters() if p.requires_grad}
    for ids in examples(d):
        for m in (net, ref):
            m.zero_grad(set_to_none=True)
        samples = [
            ({k: v.cpu() for k, v in d.sample(i).items()}, d.data["probes"][i].cpu()) for i in ids
        ]
        b = d.batch(d.indices(ids, max(16, len(ids))), caps(d.sizes[ids].sum(0)))
        errs = compare_samples(ref, net, b, samples, w)
        for k, p in ref.named_parameters():
            if not p.requires_grad:
                if p.grad is not None:
                    raise ValueError("Updating frozen parameters")
                continue
            grads[k] = max(grads[k], float(p.grad.norm()))
            if k in groups:
                groups[k] = torch.maximum(groups[k], p.grad.flatten(1).norm(dim=1))
        for m in (ref, net):
            parameter_step(m, lr, clip)
        errs["update"] = max(
            error(a, bp, 1e-7) for a, bp in zip(ref.trainable(), net.trainable(), strict=True)
        )
        with torch.no_grad():
            updated = net(b)
            for key, value in outputs(updated).items():
                if not torch.isfinite(value).all():
                    raise ValueError(key)
            errs["geometry_labels"] = isolate(net, b)
            errs["orthogonal"] = max(
                max(rotate_check(Physical(ref), g).values()) for g, _ in samples
            )
            for k in ("charge", "effective"):
                pred = outputs(updated)[k]
                total = pred.new_zeros(len(b["n"])).index_add(0, b["owner"], pred * b["mask"])
                errs[k + "_net"] = error(total, b["net"])
                order = torch.argsort(b["equivalent"])
                tied = b["equivalent"][order].diff() == 0
                diff = pred[order].diff() * tied
                errs[k + "_tie"] = error(diff, torch.zeros_like(diff))
        checks.append(dict(sizes=d.sizes[ids, 0].tolist(), errors=errs))
        print("numerics", checks[-1], flush=True)
    if any(not np.isfinite(v) or v <= 0 for v in grads.values()) or any(
        not torch.isfinite(v).all() or v.min() <= 0 for v in groups.values()
    ):
        raise ValueError("Missing gradients for a parameter or element")
    traced = torch._dynamo.explain(objective)(net, b, w)
    if (traced.graph_count, traced.graph_break_count) != (1, 0):
        raise ValueError(traced.break_reasons)
    check = torch.compile(objective, backend="eager", fullgraph=True)
    a, va, pa = check(net, b, w)
    z, vz, pz = objective(net, b, w)
    graph_error = max(
        error(a, z), error(va, vz), *(error(v, outputs(pz)[k]) for k, v in outputs(pa).items())
    )
    return dict(
        comparisons=checks,
        active_elements={k: v.tolist() for k, v in groups.items()},
        gradients=grads,
        graphs=traced.graph_count,
        breaks=traced.graph_break_count,
        fullgraph_error=graph_error,
    )
