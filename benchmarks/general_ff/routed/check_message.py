"""Validate masked execution against single-graph, per-element CPU equations."""

from __future__ import annotations

import copy

import numpy as np
import torch
from torch.nn.functional import layer_norm, linear, silu

from packed import caps, packed_graph
from reference import COULOMB, DEBYE, ELEMENTS
from routed.effective_loss import objective
from routed.message import LATENT, LIMIT, SCALE, WIDTH
from verification import close, describe, flat, grads
from verify_permanent import single_esp


def independent(net, g, probes, weights):
    """No padding or routing masks. Use a dense adjacency, incidence and tie matrix."""
    n = len(g["z"])
    i, j = g["pairs"].T
    x = g["x"]
    adj = x.new_zeros((n, n))
    adj[i, j] = adj[j, i] = 1
    adj = adj / adj.sum(1, keepdim=True).clamp_min(1)
    z = g["formal"].sum().item()
    context = x.new_tensor([z, abs(z), z / n, n / 32]).expand(n, 4)
    h = net.encoder(g)
    halves = torch.cat((i, j)), torch.cat((j, i))

    def transfer(v):
        features = torch.cat((v[halves[0]], v[halves[1]], g["edge"].repeat(2, 1)), 1)
        forward, reverse = net.flow(features).flatten().chunk(2)
        return (forward - reverse) / 4

    base = transfer(h)
    which = [ELEMENTS.index(t) if net.arm == "b7e" else 0 for t in g["z"].tolist()]
    for message in net.layers:
        inputs = torch.cat((layer_norm(h, (WIDTH,)), context), 1)
        # Compute only each atom's own branch. Keep one contiguous parameter
        # slice per present element so repeated atoms share a gradient.
        u, v, order = [], [], []
        for k in sorted(set(which)):
            ids = [a for a, b in enumerate(which) if b == k]
            order.extend(ids)
            w = message.send.weight.view(net.count, LATENT, -1)[k]
            bias = message.send.bias.view(net.count, LATENT)[k]
            u.append(silu(linear(inputs[ids], w, bias)))
        inverse = torch.argsort(torch.tensor(order))
        u = torch.cat(u)[inverse]
        features = torch.cat((u, adj @ u), dim=1)
        for k in sorted(set(which)):
            ids = [a for a, b in enumerate(which) if b == k]
            w = message.receive.weight.view(WIDTH, net.count, 2 * LATENT)[:, k]
            v.append(linear(features[ids], w))
        h = h + SCALE * torch.cat(v)[inverse]
    delta = LIMIT * ((transfer(h) - base) / LIMIT).tanh()
    incidence = x.new_zeros((n, len(i)))
    incidence[i, torch.arange(len(i))] = -1
    incidence[j, torch.arange(len(j))] = 1
    tied = (g["equivalent"][:, None] == g["equivalent"][None]).double()
    q = (tied @ (g["formal"] + incidence @ (base + delta))) / tied.sum(1)
    target = single_esp(x, probes, g["z"], g["pop"], g["width"], g["mu"], g["theta"])
    esp = COULOMB / torch.cdist(probes, x, compute_mode="donot_use_mm_for_euclid_dist") @ q
    dipole = g["q"] @ x + g["mu"].sum(0)
    values = torch.stack(
        (
            (esp - target).square().mean().clamp_min(1e-12).sqrt(),
            (q @ x - dipole).norm() * DEBYE,
            (q - g["q"]).square().mean().clamp_min(1e-12).sqrt(),
        )
    )
    return values @ weights, values, q


def examples(d):
    """Include extreme sizes, all signs, and a training graph for every element."""
    ranked = d.train[np.argsort(d.sizes[d.train, 0], kind="stable")]
    for k in (0, len(ranked) // 2, len(ranked) - 4):
        yield ranked[k : k + 4]
    ids = d.train[:4096]
    upto = int(np.sum(d.sizes[: int(ids.max()) + 1, 0]))
    numbers = d.data["z"][:upto].cpu().numpy()
    starts = np.cumsum(d.sizes[: int(ids.max()) + 1, 0]) - d.sizes[: int(ids.max()) + 1, 0]
    net = d.data["net"][: int(ids.max()) + 1].cpu().numpy()
    chosen, seen, charges = [], set(), set()
    for i in ids:
        z = set(numbers[starts[i] : starts[i] + d.sizes[i, 0]].tolist())
        sign = int(np.sign(net[i]))
        if not z <= seen or sign not in charges:
            chosen.append(i)
            seen.update(z)
            charges.add(sign)
        if seen == set(ELEMENTS) and charges == {-1, 0, 1}:
            yield np.array(chosen)
            return
    raise ValueError((seen, charges))


@torch.no_grad()
def permutation(model, g):
    p = torch.arange(len(g["node"]) - 1, -1, -1)
    alt = packed_graph(
        g["node"][p],
        g["edge"].flip(0),
        p[g["pairs"].flip((0, 1))],
        g["formal"][p],
        g["equivalent"][p],
    )
    alt["z"] = g["z"][p]
    return close(model(g)[p], model(alt), 1e-10)


def parity(net, d, w, clip, parent, lr):
    model = copy.deepcopy(net)
    with torch.no_grad():
        gen = torch.Generator().manual_seed(1523)
        for layer in model.layers:
            p = layer.receive.weight
            p.copy_(torch.randn(p.shape, dtype=p.dtype, generator=gen) * 0.015)
    ref = copy.deepcopy(model).cpu()
    checks = []
    active = {
        k: torch.zeros(model.count, dtype=torch.float64) for k, _ in model.layers.named_parameters()
    }
    for ids in examples(d):
        samples = [{k: v.cpu() for k, v in d.sample(i).items()} for i in ids]
        batch = d.batch(d.indices(ids, max(16, len(ids))), caps(d.sizes[ids].sum(0)))
        for m in (ref, model):
            m.zero_grad(set_to_none=True)
        dense = [
            independent(ref, g, d.data["probes"][i].cpu(), w.cpu())
            for i, g in zip(ids, samples, strict=True)
        ]
        loss, scores, q = objective(model, batch, w)
        target = torch.stack([x[0] for x in dense]).mean()
        errors = dict(
            loss=close(loss, target),
            metrics=close(scores[: len(ids)], torch.stack([x[1] for x in dense])),
            q=close(q[batch["mask"]], torch.cat([x[2] for x in dense]), 1e-10),
        )
        target.backward()
        loss.backward()
        errors["gradient"] = close(grads(ref.layers), grads(model.layers))
        for name, p in model.layers.named_parameters():
            a = p.grad.detach()
            if "receive" in name:
                a = a.T
            v = a.reshape(model.count, -1).norm(dim=1).cpu()
            active[name] = torch.maximum(active[name], v)
        for m in (ref, model):
            torch.nn.utils.clip_grad_norm_(m.layers.parameters(), clip, error_if_nonfinite=True)
            torch.optim.AdamW(m.layers.parameters(), lr=lr).step()
            m.assert_parent(parent)
        errors["update"] = close(flat(model.layers), flat(ref.layers))
        with torch.no_grad():
            cpu = copy.deepcopy(model).cpu()
            each = torch.cat([cpu(g, grouped=True) for g in samples])
            errors["grouped"] = close(model(batch)[batch["mask"]], each, 1e-10)
            errors["permutation"] = max(permutation(cpu, g) for g in samples)
            errors["label_isolation"] = close(
                model(dict(batch, net=batch["net"] + 10)), model(batch), 1e-10
            )
        checks.append(dict(sizes=d.sizes[ids, 0].tolist(), errors=errors))
    if not all(torch.isfinite(v).all() and v.min() > 0 for v in active.values()):
        raise ValueError(f"Missing or nonfinite block gradients {active}")
    report = torch._dynamo.explain(objective)(model, batch, w)
    if (report.graph_count, report.graph_break_count) != (1, 0):
        raise ValueError(report.break_reasons)
    compiled = torch.compile(objective, backend="eager", fullgraph=True)
    err = max(
        close(a, b, 1e-10)
        for a, b in zip(compiled(model, batch, w), objective(model, batch, w), strict=True)
    )
    return dict(
        groups=checks,
        gradients={k: v.tolist() for k, v in active.items()},
        graphs=report.graph_count,
        breaks=report.graph_break_count,
        fullgraph_error=err,
    )


def tiny(net, d, w, lr, clip, steps=1536):
    model = copy.deepcopy(net)
    ids = d.train[:64]
    batch = d.batch(d.indices(ids, len(ids)), caps(d.sizes[ids].sum(0)))
    opt = torch.optim.AdamW(model.layers.parameters(), lr=lr)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    trace = []
    norms = []
    for step in range(steps + 1):
        opt.zero_grad(set_to_none=True)
        loss, v, q = objective(model, batch, w)
        if step in (0, 1, 16, 64, 128, 256, 512, 1024, steps):
            net_q = q.new_zeros(len(ids)).index_add(0, batch["owner"], q * batch["mask"])
            record = dict(
                step=step,
                loss=loss.item(),
                metrics=v.detach().mean(0).tolist(),
                p90=v.detach().quantile(0.9, dim=0).tolist(),
                drift=(net_q - batch["net"]).abs().max().item(),
                max_charge=q.detach().abs().max().item(),
            )
            if record["drift"] > 1e-10 or not torch.isfinite(q).all():
                raise ValueError(record)
            trace.append(record)
            print("tiny", record, flush=True)
        if step == steps:
            break
        loss.backward()
        norms.append(
            torch.nn.utils.clip_grad_norm_(model.layers.parameters(), clip, error_if_nonfinite=True)
        )
        opt.step()
        schedule.step()
    grad = torch.stack(norms)
    return dict(
        trace=trace, grad=describe(grad), clip_fraction=float((grad > clip).double().mean())
    )
