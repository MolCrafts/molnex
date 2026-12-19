"""Independent, unpadded forward, backward and AdamW probes for graph regressions."""

from __future__ import annotations

import copy
import time

import numpy as np
import torch
from torch.nn.functional import silu

from network import objective
from packed import caps, packed_graph
from reference import DEBYE


def baseline_forward(net, g):
    """Archived equations on a single graph, with no precomputed offsets or counts."""
    h = silu(net.encoder.node(g["node"]))
    i, j = g["pairs"].T
    send, receive = torch.cat((i, j)), torch.cat((j, i))
    degree = torch.bincount(receive, minlength=len(h)).clamp_min(1)[:, None]
    for lin, mix in zip(net.encoder.message, net.encoder.mix, strict=True):
        sent = silu(lin(torch.cat((h[send], g["edge"].repeat(2, 1)), 1)))
        h = h + silu(
            mix(torch.cat((h, torch.zeros_like(h).index_add(0, receive, sent) / degree), 1))
        )

    def flow(a, b):
        return net.transfer(silu(net.bond(torch.cat((h[a], h[b], g["edge"]), 1)))).flatten()

    delta = flow(i, j) - flow(j, i)
    charge = g["formal"].index_add(0, j, delta).index_add(0, i, -delta)
    group = g["equivalent"]
    hist = torch.bincount(group)
    return (charge.new_zeros(len(hist)).index_add(0, group, charge) / hist)[group]


def close(x, y, tol=1e-7):
    x, y = x.detach().cpu(), y.detach().cpu()
    torch.testing.assert_close(x, y, rtol=tol, atol=tol)
    return float((x - y).abs().max())


def grads(model):
    return torch.cat([p.grad.detach().flatten() for p in model.parameters()])


def flat(model):
    return torch.nn.utils.parameters_to_vector(model.parameters()).detach()


def single_scores(g, gram, c, p, q):
    sq = q @ gram @ q - 2 * q @ g["rhs"] + c
    return torch.stack(
        (
            sq.clamp_min(1e-12).sqrt(),
            (q @ g["x"] - p).norm() * DEBYE,
            (q - g["q"]).square().mean().clamp_min(1e-12).sqrt(),
        )
    )


def reference_checks(net, dataset, weights):
    """New forward against unbatched CPU equations at nonzero transfer weights."""
    d = dataset
    candidate = copy.deepcopy(net)
    with torch.no_grad():
        candidate.transfer.weight.copy_(
            torch.linspace(-0.03, 0.03, candidate.transfer.in_features)[None]
        )
    ref = copy.deepcopy(candidate).cpu()
    result = []
    order = d.train[np.argsort(d.sizes[d.train, 0])]
    for start in (0, len(order) // 2, len(order) - 5):
        ids = order[start : start + 5]
        sample = [{k: v.cpu() for k, v in d.sample(i).items()} for i in ids]
        b = d.batch(d.indices(ids, 8), caps(d.sizes[ids].sum(0)))
        ref.zero_grad(set_to_none=True)
        candidate.zero_grad(set_to_none=True)
        loss, score, q = objective(candidate, b, weights)
        qr = [baseline_forward(ref, g) for g in sample]
        sr = []
        for idx, g, charge in zip(ids, sample, qr, strict=True):
            mat = d.gram[idx, : len(charge), : len(charge)].cpu()
            sr.append(
                single_scores(
                    g, mat, d.data["const"][idx].cpu(), d.data["dipole"][idx].cpu(), charge
                )
            )
        sr = torch.stack(sr)
        loss_ref = (sr[:, :2] @ weights.cpu()).mean()
        errors = dict(
            q=close(torch.cat(qr), q[b["mask"]]),
            scores=close(sr, score[: len(ids)]),
            loss=close(loss_ref, loss),
        )
        loss.backward()
        loss_ref.backward()
        errors["grad"] = close(grads(ref), grads(candidate))
        norms = {k: float(p.grad.norm()) for k, p in candidate.named_parameters()}
        # The transfer bias cancels in the directed difference.
        for k, p in candidate.named_parameters():
            if not torch.isfinite(p.grad).all() or (k != "transfer.bias" and norms[k] == 0):
                raise ValueError(f"inactive {k} in parity probe")
        for model in (ref, candidate):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            torch.optim.AdamW(model.parameters(), lr=0.001).step()
        errors["update"] = close(flat(ref), flat(candidate))
        errors["net"] = max(
            close(v.sum(), g["formal"].sum(), 1e-10) for v, g in zip(qr, sample, strict=True)
        )
        result.append(dict(sizes=d.sizes[ids, 0].tolist(), errors=errors, norms=norms))
    g = sample[-1]
    q = baseline_forward(ref, g)
    perm = torch.arange(len(q) - 1, -1, -1)
    shuffled = packed_graph(
        g["node"][perm],
        g["edge"].flip(0),
        perm[g["pairs"].flip((0, 1))],
        g["formal"][perm],
        g["equivalent"][perm],
    )
    sym = close(ref(shuffled), q[perm], 1e-10)
    rot = torch.tensor([[0.0, 1.0, 0.0], [0.0, 0.0, -1.0], [-1.0, 0.0, 0.0]], dtype=q.dtype)
    changed = dict(g, x=g["x"] @ rot + torch.tensor([2.0, 3.0, -4.0]))
    motion = close(ref(changed), q, 1e-10)
    isolated = d.batch(d.indices([ids[-1]], 1), caps(d.sizes[ids[-1]]))
    mix = close(candidate(b)[b["mask"]][-len(q) :], candidate(isolated)[isolated["mask"]], 1e-10)
    explanation = torch._dynamo.explain(objective)(candidate, b, weights)
    if (explanation.graph_count, explanation.graph_break_count) != (1, 0):
        raise RuntimeError(str(explanation.break_reasons))
    return dict(
        groups=result,
        permutation=sym,
        batch_isolation=mix,
        rigid_motion=motion,
        breaks=explanation.graph_break_count,
    )


def describe(v):
    a = v.detach().cpu().numpy()
    if not np.isfinite(a).all():
        raise ValueError("Non-finite values")
    return dict(
        mean=float(a.mean()),
        p50=float(np.median(a)),
        p95=float(np.quantile(a, 0.95)),
        max=float(a.max()),
    )


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


def run_overfit(net, d, weights, steps):
    model = copy.deepcopy(net)
    ids = d.train[:64]
    b = d.batch(d.indices(ids, 64), caps(d.sizes[ids].sum(0)))
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    trace = []
    norms = []
    sync(d.device)
    t = time.perf_counter()
    for step in range(steps + 1):
        opt.zero_grad(set_to_none=True)
        loss, scores, q = objective(model, b, weights)
        if step in (0, 1, 10, 50, 100, 300, 600, 1000, 1500, 3000, steps // 2, steps):
            trace.append(
                dict(
                    step=step,
                    loss=loss.item(),
                    metrics=scores.detach().mean(0).tolist(),
                    abs_charge=describe(q[b["mask"]].abs()),
                    esp=describe(scores[:, 0]),
                )
            )
            print("overfit", step, trace[-1]["loss"], trace[-1]["metrics"], flush=True)
        if step == steps:
            break
        loss.backward()
        norms.append(torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True))
        opt.step()
        sched.step()
    norms = torch.stack(norms)
    floor = (d.e0[ids] @ weights.cpu()).mean().item()
    end = trace[-1]
    if end["loss"] >= trace[0]["loss"] * 0.5 or end["metrics"][0] > 1.6 or end["metrics"][1] > 0.60:
        raise ValueError(f"Failed to learn 64 examples: {end}")
    return dict(
        trace=trace,
        e0_reference=floor,
        seconds=time.perf_counter() - t,
        grad_norm=describe(norms),
        clip_fraction=float((norms > 5).double().mean()),
    )


def benchmark(net, d, weights):
    """Include real batch assembly and AdamW in end-to-end timings."""
    order = d.train[np.argsort(d.sizes[d.train, 0])]
    result = []
    for label, start, size in [
        ("small", 0, 64),
        ("medium", len(order) // 2, 64),
        ("large", len(order) - 128, 64),
        ("mixed32", None, 32),
        ("mixed64", None, 64),
        ("mixed128", None, 128),
    ]:
        model = copy.deepcopy(net)
        opt = torch.optim.AdamW(model.parameters(), lr=0.001)
        chosen = d.train[: size * 120] if start is None else order[start : start + size * 2]
        ids, sizes = d.plan(chosen, size)
        cap = caps(sizes)
        if d.device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        vals = []
        for i in range(120):
            if i == 20:
                sync(d.device)
                before = time.perf_counter()
            b = d.batch(ids[i % len(ids)], cap)
            opt.zero_grad(set_to_none=True)
            loss, _, _ = objective(model, b, weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
            opt.step()
            vals.append(loss.detach())
        sync(d.device)
        elapsed = (time.perf_counter() - before) / 100
        start_batch = time.perf_counter()
        for i in range(100):
            d.batch(ids[i % len(ids)], cap)
        sync(d.device)
        input_ms = 10 * (time.perf_counter() - start_batch)
        peak = torch.cuda.max_memory_allocated() if d.device.type == "cuda" else 0
        if peak and peak > 0.8 * torch.cuda.get_device_properties(0).total_memory:
            raise ValueError("Insufficient HBM margin")
        r = dict(
            group=label,
            molecules=size,
            cap=cap,
            atoms=sizes[:, 0].mean(),
            step_ms=elapsed * 1e3,
            assembly_ms=input_ms,
            per_second=size / elapsed,
            peak_bytes=peak,
            loss=describe(torch.stack(vals)),
        )
        result.append(r)
        print("benchmark", r, flush=True)
    return result
