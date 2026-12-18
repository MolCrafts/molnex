"""Paired SPICE and torsion gradients with graph-weighted, dimensionless losses."""

from __future__ import annotations

import copy
import math
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from bonded_profiles import (
    batches,
    fit,
    joint,
    models,
    preflight,
    scan_design,
    select_joint,
    statistics,
)
from field_response.common import digest, read, require, save

PLAN = "4e74b030acf8f5a8a0b08d25bf085c2853582572f819d81b640a2ef42d0c923f"
CHOICE = "10f4cb9f9e031bb47bb0cf108c676448566665a70925efe85bf7117705b5ce88"
PARENT = "50ca26fc277e5332c687ae9200480c50b80dc4eca1d03240e6af0e256c770cd9"
DOMAINS = joint.DOMAINS
RECIPES = {
    str(index): (
        source,
        weight,
        fit.Recipe(
            seed=index, iterations=epochs, peak=peak, clip=2, scale=0.12, penalty=0.004, energy=1
        ),
    )
    for index, (source, weight, epochs, peak) in enumerate(
        [
            (name, w, n, peak)
            for name, n, peak in (("primary", 96, 0.00055), ("late", 48, 0.00025))
            for w in (0.66, 0.82)
        ],
        1521,
    )
}


def args(doc):
    p = scan_design.arguments(doc)
    p.add_argument("experiment", type=Path)
    p.add_argument("scratch", type=Path)
    return p


def identity(a):
    d = a.experiment / "evidence"
    old = read(a.root / "records/lock.json", PARENT)
    require(
        digest(d / "spec.md") == PLAN
        and digest(d / "selection.md") == CHOICE
        and old["parent"] == digest(a.spice / "records/lock.json") == select_joint.PARENT
        and old["program"] == digest(select_joint.__file__)
        and old["fractions"] == {"primary.pt": 0.25, "late.pt": 0.75}
        and old["lj"] == digest(a.lj)
        and all(digest(a.root / "models" / k) == token for k, token in old["models"].items()),
        "Changed selection or sources",
    )
    return dict(
        program=digest(__file__),
        plan=PLAN,
        selection=CHOICE,
        parent=PARENT,
        setup=joint.signature(a, joint.SETTINGS),
        reference=old["models"],
        runs={
            key: dict(parent=source, spice=w, setup=asdict(cfg))
            for key, (source, w, cfg) in RECIPES.items()
        },
    )


def parents(a):
    row = read(a.root / "records/lock.json", PARENT)
    return {
        k: models.network(a.root / "models" / (k + ".pt"), row["models"][k + ".pt"])
        for k in ("primary", "late")
    }


def statistics_of(values):
    require(np.isfinite(values).all() and values.min() >= 0, "Invalid residual")
    return dict(
        mean=values.mean(0).tolist(),
        p95=np.quantile(values, 0.95, axis=0).tolist(),
        worst=values.max(0).tolist(),
    )


def measure(cov, w):
    w = np.asarray(w)
    out = {}
    for key, v in cov.items():
        mse = np.einsum("ndij,i,j->nd", v, w, w)
        require(mse.min() > -1e-3, "Negative reference MSE")
        out[key] = statistics_of(np.sqrt(mse.clip(0)))
    return out


def survey(data, nets):
    return {
        k: np.concatenate([select_joint.survey(b, nets) for b in items])
        for k, items in data.items()
    }


def normalized(f, e, reg, scale, cfg):
    force = (f.clamp_min(0) / scale[0] ** 2 + cfg.scale**2).sqrt()
    energy = (e.clamp_min(0) / scale[1] ** 2 + cfg.scale**2).sqrt()
    return (force.mean() + energy.mean()) * 0.5 + cfg.penalty * reg


def paired_loss(net, pair, norms, cfg):
    total = 0
    for domain, b, weight in pair:
        sel, gram, design = b.stats
        c, reg = batches.predictions(net, b.inputs, sel)
        v = c.unsqueeze(-1)
        f = (torch.bmm(gram, v).squeeze(-1) * c).sum(1)
        e = torch.bmm(design, v).square().sum((1, 2))
        require(f.min().item() > -1e-3, "Negative force loss")
        total = total + weight * normalized(f, e, reg, norms[domain]["mean"], cfg)
    return total


def schedule(data, seed, weight):
    """Each graph is visited exactly once, even when the domains have different lengths."""
    rng = np.random.default_rng(seed)
    n = max(map(len, data.values()))
    pair = [[] for _ in range(n)]
    for key, w in zip(DOMAINS, (weight, 1 - weight), strict=True):
        group = data[key]
        count = sum(b.molecules for b in group)
        for j, i in enumerate(rng.permutation(len(group))):
            b = group[i]
            pair[(2 * j + 1) * n // (2 * len(group))].append((key, b, w * n * b.molecules / count))
        factors = [factor for row in pair for k, b, factor in row if k == key]
        require(
            len(factors) == len(group) and abs(sum(factors) / n - w) < 1e-12,
            "Incorrect domain weights",
        )
    return pair


def setup(cfg, start):
    net, _, opt = fit.setup(cfg)
    net.load_state_dict(start.state_dict(), strict=True)
    avg = copy.deepcopy(net).eval().requires_grad_(False)
    return net, avg, opt


def step(net, avg, opt, cfg, pair, norms, rate):
    for group in opt.param_groups:
        group["lr"] = rate
    opt.zero_grad(set_to_none=True)
    loss = paired_loss(net, pair, norms, cfg)
    loss.backward()
    size = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.clip, error_if_nonfinite=True)
    opt.step()
    with torch.no_grad():
        for v, x in zip(avg.parameters(), net.parameters(), strict=True):
            v.lerp_(x, 0.002)
    return float(loss.detach()), float(size)


def smoke(a, refs, norms, stamp):
    _, weight, cfg = RECIPES["1521"]
    net, avg, opt = setup(cfg, refs["primary"])
    double = copy.deepcopy(net).double()
    indices = range(6)
    data = {
        "spice": statistics.Records(a.spice, a.spice_cache, "fit"),
        "scan": scan_design.Records(a, "fit"),
    }
    test = SimpleNamespace(root=a.spice, base=a.spice_cache, lj=a.lj)
    cases = {"spice": preflight.cases(test, indices), "scan": joint.samples(a, indices)}
    pair = [
        (k, batches.Batch(data[k], indices), w)
        for k, w in zip(DOMAINS, (weight, 1 - weight), strict=True)
    ]
    scalar = paired_loss(net, pair, norms, cfg)
    direct = 0
    for k, _, w in pair:
        (_, f, e, reg), _ = preflight.explicit(double, cases[k], cfg)
        direct = direct + w * normalized(f, e, reg, norms[k]["mean"], cfg)
    direct.backward()
    scalar.backward()
    grad = preflight.relative(
        preflight.vector(net, grads=True), preflight.vector(double, grads=True)
    )
    err = abs(float(scalar.detach()) - float(direct.detach()))
    require(grad < 0.0005 and err < 5e-5, "Independent force gradient mismatch")
    start = float(scalar.detach())
    previous = preflight.vector(avg)
    rate = cfg.peak * 0.3
    step(net, avg, opt, cfg, pair, norms, rate)
    mixed = previous.lerp(preflight.vector(net), 0.002)
    ema = float((mixed - preflight.vector(avg)).abs().max())
    require(ema < 2e-7, "Incorrect exponential average")
    for _ in range(7):
        step(net, avg, opt, cfg, pair, norms, rate)
    path = a.scratch / "smoke.pt"
    fit.checkpoint(path, net, opt, stamp, epoch=8, averaged=avg.state_dict())
    twin, shadow, adam = setup(cfg, refs["late"])
    row = fit.restore(path, twin, adam, stamp)
    require(row["epoch"] == 8, "Checkpoint")
    shadow.load_state_dict(row["averaged"], strict=True)
    for _ in range(8):
        step(net, avg, opt, cfg, pair, norms, rate)
        step(twin, shadow, adam, cfg, pair, norms, rate)
    for one, two in ((net, twin), (avg, shadow)):
        torch.testing.assert_close(preflight.vector(one), preflight.vector(two), atol=0, rtol=0)
    end = float(paired_loss(net, pair, norms, cfg).detach())
    require(end < start, "No tiny-sample improvement")
    path.unlink()
    return dict(
        loss_error=err,
        gradient_relative=grad,
        ema_error=ema,
        exact_resume=True,
        initial=start,
        after_16=end,
    )


def verify(a):
    sign = identity(a)
    fit.setup(RECIPES["1521"][2])
    refs = parents(a)
    dev = joint.prepare(a, "dev", 64)
    cov = survey(dev, refs)
    norms = measure(cov, [0.25, 0.75])
    old = read(a.root / "records/lock.json", PARENT)
    baseline = read(a.root / "records/selection.json", old["selection"])
    np.testing.assert_allclose(
        joint.scores(norms), joint.scores(baseline["direct"]), rtol=0, atol=5e-5
    )
    np.testing.assert_allclose(
        joint.scores(measure(cov, [1, 0])),
        joint.scores(baseline["grid"][0]["means"]),
        rtol=0,
        atol=2e-5,
    )
    print("reference", norms, flush=True)
    proof = smoke(a, refs, norms, sign)
    print("gradient and restart", proof, flush=True)
    print(
        save(
            a.experiment / "records/preflight.json",
            dict(identity=sign, reference=norms, checks=proof),
        )
    )


def run(a, tag, data, refs, norms, signature):
    source, w, cfg = RECIPES[tag]
    net, avg, opt = setup(cfg, refs[source])
    latest = a.scratch / (tag + ".pt")
    info = a.experiment / "records" / (tag + ".json")
    stamp = dict(preflight=signature, run=tag)
    if info.exists():
        saved = read(info)
        require(
            saved["stamp"] == stamp
            and all(digest(a.scratch / name) == h for name, h in saved["models"].items()),
            "Incomplete endpoint",
        )
        print("complete", tag)
        return
    epoch = 0
    stats = []
    if latest.exists():
        prior = fit.restore(latest, net, opt, stamp)
        avg.load_state_dict(prior["ema"], strict=True)
        epoch, stats = prior["epoch"], prior["stats"]
        require(epoch == len(stats) and epoch <= cfg.iterations, "Wrong resume state")
    for epoch in range(epoch + 1, cfg.iterations + 1):
        start = time.monotonic()
        steps = schedule(data, cfg.seed + epoch, w)
        history = []
        for i, pair in enumerate(steps):
            pos = epoch - 1 + (i + 1) / len(steps)
            lr = (
                cfg.peak
                * min(1.0, 0.15 + 0.85 * pos / 2)
                * (0.035 + 0.965 * (1 + math.cos(math.pi * pos / cfg.iterations)) / 2)
            )
            history.append(step(net, avg, opt, cfg, pair, norms, lr))
        values = np.array(history)
        require(np.isfinite(values).all(), "Nonfinite optimization")
        stats.append(
            [
                float(values[:, 0].mean()),
                float(values[:, 1].max()),
                int((values[:, 1] > cfg.clip).sum()),
            ]
        )
        fit.checkpoint(latest, net, opt, stamp, epoch=epoch, ema=avg.state_dict(), stats=stats)
        print(tag, epoch, np.round(stats[-1], 6), round(time.monotonic() - start, 2), flush=True)
    tokens = {}
    for suffix, model in (("f", net), ("e", avg)):
        name = "b" + tag + suffix + ".pt"
        path = a.scratch / name
        tokens[name] = fit.atomic(
            path,
            dict(
                stamp=stamp,
                config=asdict(cfg),
                iteration=cfg.iterations,
                network=model.state_dict(),
            ),
        )
        reload = models.network(path, tokens[name])
        torch.testing.assert_close(
            preflight.vector(reload), preflight.vector(model), atol=0, rtol=0
        )
    result = dict(
        stamp=stamp,
        epochs=cfg.iterations,
        first=stats[0][0],
        last=stats[-1][0],
        worst_norm=max(s[1] for s in stats),
        clipped=sum(s[2] for s in stats),
        models=tokens,
    )
    print(save(info, result), flush=True)
    latest.unlink()


def train(a):
    require(
        a.permit and not (a.experiment / "records/lock.json").exists(),
        "Missing permit or already selected",
    )
    record = read(a.experiment / "records/preflight.json", a.permit)
    require(
        record["identity"] == identity(a) and record["checks"]["exact_resume"],
        "Changed calibration protocol",
    )
    fit.setup(RECIPES["1521"][2])
    data = joint.prepare(a, "fit", 64)
    refs = parents(a)
    for tag in RECIPES:
        run(a, tag, data, refs, record["reference"], a.permit)


if __name__ == "__main__":
    parser = args(__doc__)
    parser.add_argument("--permit")
    a = parser.parse_args()
    (train if a.permit else verify)(a)
