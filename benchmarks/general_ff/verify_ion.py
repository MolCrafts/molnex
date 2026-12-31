"""Independent dense CPU check and bounded ion training probes."""

from __future__ import annotations

import copy

import numpy as np
import torch

from ion_model import IonCorrection
from packed import caps
from permanent import objective
from verification import close, describe, flat, grads
from verify_permanent import rotate_check, single_objective


class SingleCorrection(IonCorrection):
    """Direct adjacency and class matrices for one graph, without segment reductions."""

    def forward(self, g, h, q):
        formal = g["formal"]
        n = len(q)
        matrix = q.new_zeros(n, n)
        i, j = g["pairs"].T
        matrix[i, j], matrix[j, i] = 1.0, 1.0
        prop = 0.5 * (
            torch.eye(n, dtype=q.dtype) + matrix / matrix.sum(1, keepdim=True).clamp_min(1)
        )
        a = torch.stack([formal, formal.abs()], dim=1)
        steps = [torch.linalg.matrix_power(prop, i) @ a for i in range(1, 9)]
        net = formal.sum()
        features = torch.stack(
            [q, net.expand(n), net.expand(n) / n, q.new_full((n,), n / 32)], dim=1
        )
        ctx = self.context(h).mean(0).expand(n, -1)
        shift = 0.15 * torch.tanh(
            0.15 * self.head(torch.cat([h, g["node"], *steps, features, ctx], dim=1))
        )
        tie = (g["equivalent"][:, None] == g["equivalent"][None]).to(q.dtype)
        delta = (tie @ shift / tie.sum(1, keepdim=True)).flatten()
        return q + (delta - delta.mean()) if net.item() else q


def parity(net, d, w, clip, parent):
    model = copy.deepcopy(net)
    with torch.no_grad():
        model.correction.head[-1].weight.copy_(torch.linspace(-0.05, 0.05, 128)[None])
    ref = copy.deepcopy(model).cpu()
    dense = SingleCorrection().double()
    dense.load_state_dict(ref.correction.state_dict())
    ref.correction = dense
    ranked = d.train[np.argsort(d.sizes[d.train, 0])]
    errors = []
    active = {name: 0.0 for name, _ in model.correction.named_parameters()}
    for start in (0, len(ranked) // 2, len(ranked) - 4):
        ids = np.append(ranked[start : start + 4], d.neutral[0])
        sample = [{k: v.cpu() for k, v in d.sample(i).items()} for i in ids]
        b = d.batch(d.indices(ids, 8), caps(d.sizes[ids].sum(0)))
        for m in (ref, model):
            m.zero_grad(set_to_none=True)
        individual = [
            single_objective(ref, g, d.data["probes"][idx].cpu(), w.cpu())
            for g, idx in zip(sample, ids, strict=True)
        ]
        loss, scores, pred = objective(model, b, w)
        loss_ref = torch.stack([v[0] for v in individual]).mean()
        err = {
            k: close(torch.cat([r[2][k] for r in individual]), v[b["mask"]])
            for k, v in pred.items()
        }
        err["scores"] = close(torch.stack([v[1] for v in individual]), scores[: len(ids)])
        err["loss"] = close(loss_ref, loss)
        loss.backward()
        loss_ref.backward()
        err["grad"] = close(grads(model.correction), grads(ref.correction))
        for k, p in model.correction.named_parameters():
            active[k] = max(active[k], float(p.grad.norm()))
        for m in (ref, model):
            torch.nn.utils.clip_grad_norm_(m.correction.parameters(), clip, error_if_nonfinite=True)
            torch.optim.AdamW(m.correction.parameters(), lr=1e-3).step()
            m.assert_parent(parent)
        err["update"] = close(flat(ref.correction), flat(model.correction))
        if err["update"] > 1e-7:
            raise ValueError("Incorrect update")
        with torch.no_grad():
            unpadded = copy.deepcopy(model).cpu()
            symmetry = [rotate_check(unpadded, g) for g in sample]
            test = d.batch(d.indices([ids[0]], 1), caps(d.sizes[ids[0]]))
            one, mixed = model(test), model(b)
            err["isolation"] = max(
                close(v[test["mask"]], mixed[k][: len(sample[0]["z"])], 1e-10)
                for k, v in one.items()
            )
        errors.append(dict(sizes=d.sizes[ids, 0].tolist(), errors=err, symmetry=symmetry))
    if not all(np.isfinite(v) and v > 0 for v in active.values()):
        raise ValueError(active)
    report = torch._dynamo.explain(objective)(model, b, w)
    if (report.graph_count, report.graph_break_count) != (1, 0):
        raise ValueError(report.break_reasons)
    return dict(groups=errors, breaks=report.graph_break_count, grad_norms=active)


def tiny(net, d, w, clip, steps=1536):
    model = copy.deepcopy(net)
    ids = d.train[:64]
    b = d.batch(d.indices(ids, len(ids)), caps(d.sizes[ids].sum(0)))
    opt = torch.optim.AdamW(model.correction.parameters(), lr=0.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    trace = []
    norms = []
    for i in range(steps + 1):
        opt.zero_grad(set_to_none=True)
        loss, v, p = objective(model, b, w)
        if i in (0, 1, 30, 100, 200, 400, 800, 1200, steps):
            netq = p["charge"].new_zeros(len(ids)).index_add(0, b["owner"], p["charge"] * b["mask"])
            row = dict(
                step=i,
                loss=loss.item(),
                scores=v.detach().mean(0).tolist(),
                p90=v.detach().quantile(0.9, dim=0).tolist(),
                drift=(netq - b["net"]).abs().max().item(),
                valence_min=p["valence"][b["mask"]].min().item(),
            )
            if row["drift"] > 1e-10 or row["valence_min"] <= 0:
                raise ValueError(row)
            trace.append(row)
            print("overfit", row, flush=True)
        if i == steps:
            break
        loss.backward()
        norms.append(
            torch.nn.utils.clip_grad_norm_(
                model.correction.parameters(), clip, error_if_nonfinite=True
            )
        )
        opt.step()
        sched.step()
    grad = torch.stack(norms)
    return dict(
        trace=trace, grad=describe(grad), clip_fraction=float((grad > clip).double().mean())
    )
