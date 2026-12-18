"""Dense single-molecule checks against the packed reference-conformer path."""

from __future__ import annotations

import copy

import numpy as np
import torch

from conditioned.adapter import FLOW, SHIFT
from conditioned.loss import objective
from medium.verify import error, parameter_step
from packed import caps, packed_graph
from reference import COULOMB, DEBYE
from routed.check_message import examples
from verify_permanent import single_esp


def dense(net, g):
    """Compute all features with explicit pair matrices and charge incidence."""
    n = len(g["z"])
    h, q0 = net.features(g, True)
    error(q0, net.parent(g, reference=True)["effective"])
    layer = net.adapter
    h = layer.node(torch.column_stack((h, q0)))
    inputs = torch.column_stack((q0, torch.tanh(layer.source(h)) / 8))
    x = g["x"]
    relative = x.unsqueeze(0) - x.unsqueeze(1)
    r = torch.cdist(x, x, compute_mode="donot_use_mm_for_euclid_dist")
    inv = 1 / torch.sqrt(r * r + 1)
    live = 1 - torch.eye(n, dtype=x.dtype)
    kernels = [inv, inv**2]
    kernels += [
        torch.exp(-(((r - a) * b) ** 2)) for a, b in zip(layer.centres, layer.scales, strict=True)
    ]
    channels = [(k * live) @ inputs for k in kernels]
    raw = relative * (inv**3)[..., None]
    vec = torch.cat(
        [
            torch.stack([t @ inputs for t in value.unbind(2)], 1)
            for value in (raw, raw * (1 - torch.exp(-((r / np.sqrt(8.0)) ** 4)))[..., None])
        ],
        2,
    )
    rep = h + layer.mix(torch.cat((h, *channels, vec.square().sum(1)), 1))
    i, j = g["pairs"].T
    src, dst = torch.cat((i, j)), torch.cat((j, i))
    axis = (x[dst] - x[src]) / r[src, dst, None]
    along = (axis[:, None, :] @ vec[src]).squeeze(1)
    other = (-axis[:, None, :] @ vec[dst]).squeeze(1)
    args = torch.cat(
        (rep[src], rep[dst], along, other, g["edge"].repeat(2, 1), r[src, dst, None] - 1.3), 1
    )
    first, second = layer.bond(args).reshape(2, len(i))
    incidence = x.new_zeros((n, len(i)))
    incidence[i, torch.arange(len(i))] = -1
    incidence[j, torch.arange(len(j))] = 1
    shift = SHIFT * layer.atom(rep).tanh().flatten()
    unsym = q0 + shift - shift.mean() + incidence @ (FLOW * torch.tanh(first - second))
    tie = (g["equivalent"][:, None] == g["equivalent"][None, :]).double()
    return (tie @ unsym) / tie.sum(1), q0


def single(net, g, probes):
    q, base = dense(net, g)
    x = g["x"]
    ref = single_esp(x, probes, g["z"], g["pop"], g["width"], g["mu"], g["theta"])
    calc = (COULOMB / torch.cdist(probes, x, compute_mode="donot_use_mm_for_euclid_dist")) @ q
    dip = (q - g["q"]) @ x - g["mu"].sum(0)

    def rms(a):
        return a.square().mean().clamp_min(1e-12).sqrt()

    terms = torch.stack((rms(calc - ref), dip.norm() * DEBYE, rms(q - g["q"]), rms(q - base)))
    charge = abs(int(g["formal"].sum()))
    return terms, (1 if charge == 0 else 1.5 if charge == 1 else 3), q, base


@torch.no_grad()
def transforms(net, g):
    q = net(g, reference=True)[0]
    x = g["x"]
    r = torch.linalg.qr(
        torch.randn((3, 3), dtype=x.dtype, generator=torch.Generator().manual_seed(187))
    )[0]
    move = error(q, net(dict(g, x=x @ r + 4.7), reference=True)[0])
    reflect = error(q, net(dict(g, x=-x), reference=True)[0])
    idx = torch.arange(len(q)).flip(0)
    graph = packed_graph(
        g["node"][idx],
        g["edge"].flip(0),
        idx[g["pairs"].flip((0, 1))],
        g["formal"][idx],
        idx[g["equivalent"][idx]],
    )
    graph.update(z=g["z"][idx], x=x[idx])
    reorder = error(q[idx], net(graph, reference=True)[0])
    return move, reflect, reorder


def parity(parent, d, w, lr, clip):
    net = copy.deepcopy(parent)
    ref = copy.deepcopy(parent).cpu()
    report = []
    peaks = {k: 0.0 for k, p in net.named_parameters() if p.requires_grad}
    for ids in examples(d):
        net.zero_grad(set_to_none=True)
        ref.zero_grad(set_to_none=True)
        samples = [
            ({k: v.cpu() for k, v in d.sample(i).items()}, d.data["probes"][i].cpu()) for i in ids
        ]
        batch = d.batch(d.indices(ids, max(16, len(ids))), caps(d.sizes[ids].sum(0)))
        rows = [single(ref, g, p) for g, p in samples]
        terms = torch.stack([r[0] for r in rows])
        weights = terms.new_tensor([r[1] for r in rows])
        wanted = ((terms @ w.cpu()) @ weights) / weights.sum()
        loss, v, (q, base) = objective(net, batch, w)
        check = dict(
            loss=error(loss, wanted, 1e-8),
            terms=error(v[: len(ids)], terms, 1e-8),
            prediction=error(q[batch["mask"]], torch.cat([r[2] for r in rows])),
            parent=error(base[batch["mask"]], torch.cat([r[3] for r in rows])),
        )
        wanted.backward()
        loss.backward()
        check["gradient"] = max(
            error(a.grad, b.grad, 1e-8)
            for a, b in zip(ref.trainable(), net.trainable(), strict=True)
        )
        for key, p in net.named_parameters():
            if key in peaks:
                peaks[key] = max(peaks[key], float(p.grad.norm()))
            elif p.grad is not None:
                raise ValueError("Frozen tensor has a gradient")
        for m in (net, ref):
            parameter_step(m, lr, clip)
        check["update"] = max(
            error(a, b, 1e-7) for a, b in zip(ref.trainable(), net.trainable(), strict=True)
        )
        with torch.no_grad():
            a, b = net(batch)
            altered = dict(batch)
            for key in ("net", "q", "mu", "theta", "pop", "width", "axes", "frame_mask", "probes"):
                altered[key] = torch.zeros_like(altered[key])
            check["labels"] = error(a, net(altered)[0])
            check["frozen_parent"] = error(b, net.parent(batch)["effective"])
            net_sum = a.new_zeros(len(batch["n"])).index_add(0, batch["owner"], a * batch["mask"])
            check["conservation"] = error(net_sum, batch["net"])
            order = torch.argsort(batch["equivalent"])
            tie = a[order].diff() * (batch["equivalent"][order].diff() == 0)
            check["symmetry"] = error(tie, torch.zeros_like(tie))
            rigid = np.max([transforms(ref, g) for g, _ in samples], axis=0)
            check.update(
                zip(("rotation", "reflection", "permutation"), rigid.tolist(), strict=True)
            )
        report.append(dict(sizes=d.sizes[ids, 0].tolist(), errors=check))
        print("numerics", report[-1], flush=True)
    if any(not np.isfinite(v) or v <= 0.0 for v in peaks.values()):
        raise ValueError("Inactive gradient")
    traced = torch._dynamo.explain(objective)(net, batch, w)
    if (traced.graph_count, traced.graph_break_count) != (1, 0):
        raise ValueError(traced.break_reasons)
    run = torch.compile(objective, backend="eager", fullgraph=True)
    a, t, (p, q) = run(net, batch, w)
    b, u, (r, s) = objective(net, batch, w)
    delta = max(error(a, b), error(t, u), error(p, r), error(q, s))
    return dict(
        comparisons=report,
        gradients=peaks,
        graphs=traced.graph_count,
        breaks=traced.graph_break_count,
        fullgraph_error=delta,
    )
