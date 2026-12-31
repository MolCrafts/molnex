"""Parity, permutation, tiny-set fit, CPU calibration, recovery and signed run settings."""

from __future__ import annotations

import copy
import resource
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn.utils import parameters_to_vector

import chemistry
from bonded_profiles import batches, fit, graph, readout, reference, statistics
from bonded_profiles import physics as h
from chemistry import mapped_mol
from field_response.common import digest, require, save


def relative(a, b):
    return float((a - b).norm().detach() / b.norm().clamp_min(1e-10).detach())


def vector(net, *, grads=False):
    return (
        parameters_to_vector([p.grad if grads else p for p in net.parameters()]).detach().double()
    )


def cases(a, ids):
    t, state, offsets, lj = statistics.params(a.root, a.base, a.lj, "fit")
    result = []
    for i in ids:
        x, e, f = t[i]
        mol = mapped_mol(t.rows[i]["smiles"])
        v = state[offsets[i] : offsets[i + 1]]
        g = graph.build(mol, v, lj)
        keep = h.label_quality(x, f)
        result.append((g, x[keep], e[keep], f[keep], mol, v, lj))
    return result


def explicit(net, samples, cfg):
    force = []
    energy = []
    columns = []
    output = []
    for g, x, e, f, *_ in samples:
        terms, raw = net(*readout.tensors(g.inputs(), torch.float64))
        val, grad = reference.derivatives(g, x, terms, create_graph=True)
        dq = val.sum(1) - torch.tensor(e)
        force.append((grad - torch.tensor(f)).square().mean())
        energy.append((dq - dq.mean()).square().mean())
        columns.append(raw)
        output.append(readout.vector(terms))
    f, e = map(torch.stack, (force, energy))
    reg = sum(
        v.square().sum() / max(1, v.numel())
        for v in (torch.cat(rows) for rows in zip(*columns, strict=True))
    )
    score = ((f + cfg.energy * e + cfg.scale**2).sqrt() - cfg.scale).mean() + cfg.penalty * reg
    return (score, f, e, reg), torch.cat(output)


def compare(db, samples, ids, cfg):
    model, task, opt = fit.setup(cfg)
    double = copy.deepcopy(model).double()
    optimizer = fit.adam(cfg, double)
    b = batches.Batch(db, ids)
    obj = task(b.inputs, *b.stats)
    val, actual = explicit(double, samples, cfg)
    mask = (
        torch.arange(b.stats[0].shape[1])[None]
        < torch.tensor([s[0].width for s in samples])[:, None]
    )
    out, _ = batches.predictions(model, b.inputs, b.stats[0])
    metrics = dict(
        coefficients=relative(out[mask].double(), actual),
        losses=[relative(x.double(), y) for x, y in zip(obj, val, strict=True)],
    )
    require(metrics["coefficients"] < 1e-5 and max(metrics["losses"]) < 5e-5, "Loss mismatch")
    before = vector(model)
    obj[0].backward()
    val[0].backward()
    metrics["gradient"] = relative(vector(model, grads=True), vector(double, grads=True))
    require(metrics["gradient"] < 1e-4, "Gradient mismatch")
    for net, optimizer_i in ((model, opt), (double, optimizer)):
        torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.clip, error_if_nonfinite=True)
        optimizer_i.step()
    metrics["update"] = relative(vector(model) - before, vector(double) - before)
    require(metrics["update"] < 0.004, "Update mismatch")
    return metrics


def symmetry(samples, cfg):
    rng = np.random.default_rng(cfg.seed)
    net = fit.setup(cfg)[0].double()
    err = {
        k: 0.0
        for k in (
            "autograd",
            "forces",
            "fd",
            "net",
            "torque",
            "mirrored",
            "remapped",
            "energy_basis",
            "force_basis",
        )
    }

    def record(k, v):
        err[k] = max(err[k], float(np.max(np.abs(v), initial=0)))

    for g, x, _, _, mol, s, lj in samples:
        x = x[:3]
        p = rng.permutation(len(g.z))
        swapped = graph.build(chemistry.reorder(mol, p.tolist()), s[p], lj)
        shift = rng.normal(size=3)
        q = np.linalg.qr(rng.normal(size=(3, 3)))[0]
        q[:, 0] *= -1
        for profile in h.PROFILES.values():

            def tests(t):
                v = h.split(t, readout.infer(net, t))
                v[2] = v[2][:, : profile.orders]
                return v

            coeffs = tests(g)
            v = np.concatenate([c.ravel() for c in coeffs])
            ep, f = h.evaluate(g, x, v, profile)
            a, b = reference.derivatives(g, x, [torch.tensor(c) for c in coeffs], profile)
            record("autograd", ep - a.detach().numpy())
            record("forces", f - b.detach().numpy())
            record("net", f.sum(1))
            record("torque", np.cross(x, f).sum(1))
            m, r = h.evaluate(g, x @ q + shift, v, profile)
            record("mirrored", r - f @ q)
            record("mirrored", m - ep)
            u, d = h.evaluate(
                swapped, x[:, p], np.concatenate([c.ravel() for c in tests(swapped)]), profile
            )
            record("remapped", u - ep)
            record("remapped", d - f[:, p])
            direct, df = h.nonbonded(g, x, profile)
            e0, f0 = h.design(g, x, profile)
            record("energy_basis", h.centered(ep.sum(1)) - h.centered(e0 @ v + direct.sum(1)))
            record("force_basis", f0 @ v + df - f)
            dx = rng.normal(size=x.shape)
            lo, hi = (h.evaluate(g, x + k * 1e-6 * dx, v, profile)[0] for k in (-1, 1))
            record("fd", (hi - lo).sum(1) / (2e-6) + (f * dx).sum((1, 2)))
    require(
        max(err.values()) < 1e-4 and max(v for k, v in err.items() if k != "fd") < 1e-7, str(err)
    )
    return err


def tiny(b, cfg):
    m, loss, opt = fit.setup(cfg)
    torch.set_num_threads(2)
    torch.manual_seed(cfg.seed + 1)
    teacher = readout.Readout(cfg.width)
    with torch.no_grad():
        for head in (teacher.bond, teacher.angle, teacher.proper, teacher.improper):
            head[-1].weight.mul_(8.0)
        y = teacher(*b.inputs)[1]
        require(all(len(v) > 0 for v in y), "Missing active head")

    def scores():
        raw = m(*b.inputs)[1]
        return torch.stack([((u - v) ** 2).mean() for u, v in zip(raw, y, strict=True)])

    initial = scores().detach()
    for _ in range(192):
        opt.zero_grad(set_to_none=True)
        error = (scores() / initial).mean()
        error.backward()
        torch.nn.utils.clip_grad_norm_(m.parameters(), cfg.clip, error_if_nonfinite=True)
        opt.step()
    ratios = (scores() / initial).detach()
    print("head fractions", ratios, flush=True)
    require(float(ratios.max()) < 0.15, "Unlearnable head")
    _, loss, opt = fit.setup(cfg)
    torch.set_num_threads(2)
    first = fit.validate(loss, [b])
    trajectory = np.stack([fit.step(cfg, loss, opt, b, cfg.peak) for _ in range(220)])
    final = fit.validate(loss, [b])
    print("tiny", first["mean"], final["mean"], flush=True)
    require(
        all(x < y * 0.85 for x, y in zip(final["mean"], first["mean"], strict=True)),
        "No tiny-set signal",
    )
    return dict(
        head_fractions=ratios.tolist(),
        real_first=first,
        real_last=final,
        max_norm=float(trajectory[:, 1].max()),
        clips=int((trajectory[:, 1] > cfg.clip).sum()),
    )


def compilation(b, cfg):
    m, loss, _ = fit.setup(cfg)
    seen = []

    def backend(gm, _):
        seen.append(len(list(gm.graph.nodes)))
        return gm.forward

    calc = torch.compile(loss, backend=backend, fullgraph=True, dynamic=False)
    y = calc(b.inputs, *b.stats)
    y[0].backward()
    grad = vector(m, grads=True)
    loss.zero_grad(set_to_none=True)
    original = loss(b.inputs, *b.stats)
    for u, v in zip(original, y, strict=True):
        torch.testing.assert_close(u, v)
    original[0].backward()
    torch.testing.assert_close(grad, vector(m, grads=True))
    require(len(seen) == 1, "Multiple graphs")
    return dict(graphs=1, breaks=0, nodes=seen[0], backend="FX fullgraph", execution="CPU eager")


def performance(db, cfg):
    order = sorted(range(len(db.rows)), key=lambda i: db.rows[i][7])
    records = []
    for size in (32, 64, 128):
        for fraction in (0.1, 0.5, 0.9):
            start = int((len(order) - size) * fraction)
            b = batches.Batch(db, order[start : start + size])
            _, task, optimizer = fit.setup(cfg)
            fit.step(cfg, task, optimizer, b, cfg.peak)
            t0 = perf_counter()
            steps = [fit.step(cfg, task, optimizer, b, cfg.peak) for _ in range(4)]
            avg = (perf_counter() - t0) / 4
            require(np.isfinite(steps).all(), "Performance probe failed")
            records.append(
                dict(
                    graphs=size,
                    fraction=fraction,
                    atoms=b.atoms,
                    bytes=b.size,
                    width=b.stats[1].shape[1],
                    ms=1000 * avg,
                    graphs_per_s=size / avg,
                    peak_rss_kb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                )
            )
            del b
    return records


def recovery(db, dev, cfg, setup):
    n = cfg.batch
    records = np.random.default_rng(cfg.seed).permutation(len(db.rows))[: n * 3]
    batches_in = [batches.Batch(db, records[n * j : n * (j + 1)]) for j in range(3)]
    test = batches.Batch(dev, range(n))
    net, loss, opt = fit.setup(cfg)
    original = fit.validate(loss, [test])
    first = fit.validate(loss, batches_in)
    for j in range(12):
        fit.step(cfg, loss, opt, batches_in[j % 3], cfg.peak)
    with tempfile.TemporaryDirectory(prefix="verify-") as tmp:
        file = Path(tmp) / "state.pt"
        stamp = fit.checkpoint(
            file, net, opt, setup, iteration=12, chosen=11, selected_digest="tested", best=0.8
        )
        for j in range(12, 21):
            fit.step(cfg, loss, opt, batches_in[j % 3], cfg.peak)
        expected = vector(net)
        net2, loss2, opt2 = fit.setup(cfg)
        try:
            fit.restore(file, net2, opt2, "wrong")
        except ValueError:
            pass
        else:
            raise ValueError("Stale checkpoint accepted")
        require(
            fit.restore(file, net2, opt2, setup)
            == dict(iteration=12, chosen=11, selected_digest="tested", best=0.8),
            "Restart state",
        )
        for j in range(12, 21):
            fit.step(cfg, loss2, opt2, batches_in[j % 3], cfg.peak)
        actual = vector(net2)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        last = fit.validate(loss2, batches_in)
        require(last["score"] < first["score"] and digest(file) == stamp, "No movement")
        return dict(
            exact=True,
            reject_stale=True,
            steps=21,
            resume=12,
            initial=first,
            trained=last,
            validation=[original, fit.validate(loss2, [test])],
        )


def run(a):
    cfg = fit.settings(a)
    signature = fit.signature(a.root, cfg)
    a.run.mkdir(parents=True, exist_ok=True)
    require(not (a.run / "verified.json").exists(), "Existing signed run")
    fit.setup(cfg)
    db = statistics.Records(a.root, a.base, "fit")
    dev = statistics.Records(a.root, a.base, "dev")
    ids = (0, 1, 2, 4, 5, 7, 10, 13)
    samples = cases(a, ids)
    results = dict(setup=signature)
    small = batches.Batch(db, ids)
    for name, fn, args in (
        ("symmetry", symmetry, (samples, cfg)),
        ("parity", compare, (db, samples, ids, cfg)),
        ("compile", compilation, (small, cfg)),
        ("overfit", tiny, (small, cfg)),
        ("sizes", performance, (db, cfg)),
        ("resume", recovery, (db, dev, cfg, signature)),
    ):
        value = fn(*args)
        print(name, value, flush=True)
        results[name] = value
    print("PASS", save(a.run / "verified.json", dict(**results, passed=True)), flush=True)


if __name__ == "__main__":
    p = fit.arguments(__doc__)
    p.add_argument("--lj", required=True, type=Path)
    run(p.parse_args())
