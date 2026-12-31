"""Constrained two-domain training with an explicit weight on each force component loss."""

from __future__ import annotations

import copy
import math
from dataclasses import asdict
from time import monotonic
from types import SimpleNamespace

import numpy as np
import torch

from bonded_profiles import (
    balanced,
    balanced_select,
    batches,
    fit,
    joint,
    models,
    preflight,
    scan_design,
    statistics,
)
from field_response.common import digest, read, require, save

PLAN = "1543d33fe1911be9d6c891bda10ff770874bb2ea91cc69bcfee41295afe8bfa3"
PILOT = "caadbc3b4902f613e8cce9bba91eca54b7882d925b43a0d4a3eca6cd078d556a"
TRIALS = {
    str(i): (
        source,
        w,
        force,
        fit.Recipe(seed=i, iterations=n, peak=lr, clip=2, scale=0.12, penalty=0.004, energy=1),
    )
    for i, (source, n, lr, w, force) in enumerate(
        [
            (k, n, lr, w, u)
            for k, n, lr, weights in (
                ("late", 48, 0.00025, (0.60, 0.69, 0.78)),
                ("primary", 96, 0.00055, (0.69,)),
            )
            for w in weights
            for u in (0.74, 0.88)
        ],
        1561,
    )
}


def identity(a):
    pilot = read(a.pilot / "records/preflight.json", PILOT)
    parent = read(a.root / "records/lock.json", balanced.PARENT)
    origins = pilot["identity"]
    require(
        digest(a.experiment / "evidence/spec.md") == PLAN
        and origins["program"] == digest(balanced.__file__)
        and origins["parent"] == balanced.PARENT
        and origins["setup"] == joint.signature(a, joint.SETTINGS)
        and origins["reference"] == parent["models"]
        and parent["lj"] == digest(a.lj)
        and parent["fractions"] == {"primary.pt": 0.25, "late.pt": 0.75}
        and all(digest(a.root / "models" / k) == v for k, v in parent["models"].items())
        and len(TRIALS) == 8,
        "Inconsistent inputs",
    )
    return dict(
        program=digest(__file__),
        plan=PLAN,
        pilot=PILOT,
        parent=balanced.PARENT,
        survey=digest(balanced_select.__file__),
        reference=parent["models"],
        runs={
            key: dict(parent=k, spice=w, force=f, config=asdict(cfg))
            for key, (k, w, f, cfg) in TRIALS.items()
        },
    )


def loss(net, pair, norms, cfg, force):
    total = 0
    for domain, b, weight in pair:
        sel, gram, design = b.stats
        c, reg = batches.predictions(net, b.inputs, sel)
        v = c.unsqueeze(-1)
        f = (torch.bmm(gram, v).squeeze(-1) * c).sum(1)
        e = torch.bmm(design, v).square().sum((1, 2))
        require(f.min().item() > -1e-3, "Negative MSE")
        f0, e0 = norms[domain]["mean"]
        lf = (f.clamp_min(0) / f0**2 + cfg.scale**2).sqrt().mean()
        le = (e / e0**2 + cfg.scale**2).sqrt().mean()
        total = total + weight * (force * lf + (1 - force) * le + cfg.penalty * reg)
    return total


def step(net, avg, opt, cfg, pair, norms, force, rate):
    for group in opt.param_groups:
        group["lr"] = rate
    opt.zero_grad(set_to_none=True)
    y = loss(net, pair, norms, cfg, force)
    y.backward()
    size = torch.nn.utils.clip_grad_norm_(net.parameters(), cfg.clip, error_if_nonfinite=True)
    opt.step()
    with torch.no_grad():
        for target, param in zip(avg.parameters(), net.parameters(), strict=True):
            target.lerp_(param, 0.002)
    return float(y.detach()), float(size)


def smoke(a, refs, norms, stamp, tag):
    source, w, force, cfg = TRIALS[tag]
    net, avg, opt = balanced.setup(cfg, refs[source])
    twin = copy.deepcopy(net).double()
    ids = range(6)
    records = (statistics.Records(a.spice, a.spice_cache, "fit"), scan_design.Records(a, "fit"))
    test = SimpleNamespace(root=a.spice, base=a.spice_cache, lj=a.lj)
    cases = [preflight.cases(test, ids), joint.samples(a, ids)]
    pair = [
        (k, batches.Batch(r, ids), p)
        for k, r, p in zip(joint.DOMAINS, records, (w, 1 - w), strict=True)
    ]
    y = loss(net, pair, norms, cfg, force)
    manual = 0
    for (k, _, weight), data in zip(pair, cases, strict=True):
        (_, f, e, reg), _ = preflight.explicit(twin, data, cfg)
        z = torch.stack((f, e), 1)
        scale = torch.tensor(norms[k]["mean"], dtype=torch.float64)
        g = (z / scale.square() + cfg.scale**2).sqrt().mean(0)
        manual = manual + weight * (g[1] + force * (g[0] - g[1]) + cfg.penalty * reg)
    manual.backward()
    y.backward()
    grad = preflight.relative(preflight.vector(net, grads=True), preflight.vector(twin, grads=True))
    err = float(abs(y.detach() - manual.detach()))
    parity = float(
        abs(
            loss(net, pair, norms, cfg, 0.5).detach()
            - balanced.paired_loss(net, pair, norms, cfg).detach()
        )
    )
    require(err < 5e-5 and grad < 5e-4 and parity < 2e-7, "Independent derivative check")

    def advance(state):
        for _ in range(8):
            step(*state, cfg, pair, norms, force, cfg.peak * 0.3)

    base = (net, avg, opt)
    advance(base)
    path = a.scratch / ("smoke" + tag + ".pt")
    fit.checkpoint(path, net, opt, stamp, epoch=8, ema=avg.state_dict())
    other = balanced.setup(cfg, refs["primary"])
    checkpoint = fit.restore(path, other[0], other[2], stamp)
    require(checkpoint["epoch"] == 8, "Resume counter")
    other[1].load_state_dict(checkpoint["ema"], strict=True)
    advance(base)
    advance(other)
    for m in (0, 1):
        torch.testing.assert_close(
            preflight.vector(base[m]), preflight.vector(other[m]), rtol=0, atol=0
        )
    end = float(loss(net, pair, norms, cfg, force).detach())
    require(end < float(y.detach()), "Tiny optimization did not improve")
    path.unlink()
    return dict(
        loss_error=err,
        gradient_relative=grad,
        parity=parity,
        exact_resume=True,
        initial=float(y.detach()),
        after=end,
    )


def verify(a):
    torch.set_num_threads(1)
    source = identity(a)
    refs = balanced.parents(a)
    dev = joint.prepare(a, "dev", 64)
    norms = balanced.measure(balanced.survey(dev, refs), [0.25, 0.75])
    pilot = read(a.pilot / "records/preflight.json", PILOT)["reference"]
    for k in joint.DOMAINS:
        for field in ("mean", "p95", "worst"):
            np.testing.assert_allclose(norms[k][field], pilot[k][field], rtol=0, atol=1e-7)
    del dev
    checks = {tag: smoke(a, refs, norms, source, tag) for tag in ("1561", "1568")}
    print("checks", checks, flush=True)
    print(
        save(
            a.experiment / "records/preflight.json",
            dict(identity=source, checks=checks, reference=norms),
        )
    )


def run(a, tag, data, refs, norms):
    source, w, force, cfg = TRIALS[tag]
    latest = a.scratch / (tag + ".pt")
    endpoint = a.scratch / ("b" + tag + "e.pt")
    info = a.experiment / "records" / (tag + ".json")
    stamp = dict(preflight=a.permit, run=tag)
    if info.exists():
        old = read(info)
        require(
            old["stamp"] == stamp and old["models"] == {endpoint.name: digest(endpoint)},
            "Changed endpoint",
        )
        return
    net, avg, opt = balanced.setup(cfg, refs[source])
    epoch = 0
    stats = []
    if latest.exists():
        prior = fit.restore(latest, net, opt, stamp)
        avg.load_state_dict(prior["ema"], strict=True)
        epoch, stats = prior["epoch"], prior["stats"]
        require(epoch == len(stats) and epoch <= cfg.iterations, "Restart mismatch")
    for epoch in range(epoch + 1, cfg.iterations + 1):
        start = monotonic()
        pairs = balanced.schedule(data, cfg.seed + epoch, w)
        history = []
        for i, pair in enumerate(pairs):
            t = epoch - 1 + (i + 1) / len(pairs)
            lr = (
                cfg.peak
                * min(1.0, 0.15 + 0.85 * t / 2)
                * (0.035 + 0.965 * (1 + math.cos(math.pi * t / cfg.iterations)) / 2)
            )
            history.append(step(net, avg, opt, cfg, pair, norms, force, lr))
        values = np.asarray(history)
        require(np.isfinite(values).all(), "Diverged")
        stats.append(
            [
                float(values[:, 0].mean()),
                float(values[:, 1].max()),
                int((values[:, 1] > cfg.clip).sum()),
            ]
        )
        fit.checkpoint(latest, net, opt, stamp, epoch=epoch, ema=avg.state_dict(), stats=stats)
        print(tag, epoch, np.round(stats[-1], 6), round(monotonic() - start, 2), flush=True)
    token = fit.atomic(
        endpoint,
        dict(stamp=stamp, config=asdict(cfg), iteration=cfg.iterations, network=avg.state_dict()),
    )
    after = models.network(endpoint, token)
    torch.testing.assert_close(preflight.vector(after), preflight.vector(avg), rtol=0, atol=0)
    print(
        save(
            info,
            dict(
                stamp=stamp,
                epochs=cfg.iterations,
                first=stats[0][0],
                last=stats[-1][0],
                worst_norm=max(s[1] for s in stats),
                clipped=sum(s[2] for s in stats),
                models={endpoint.name: token},
            ),
        ),
        flush=True,
    )
    latest.unlink()


def train(a):
    proof = read(a.experiment / "records/preflight.json", a.permit)
    require(
        a.permit
        and proof["identity"] == identity(a)
        and all(x["exact_resume"] for x in proof["checks"].values())
        and not (a.experiment / "records/lock.json").exists(),
        "Bad permit or selected",
    )
    fit.setup(TRIALS["1561"][-1])
    data = joint.prepare(a, "fit", 64)
    refs = balanced.parents(a)
    for tag in TRIALS:
        run(a, tag, data, refs, proof["reference"])


def arguments(doc):
    from pathlib import Path

    parser = balanced.args(doc)
    parser.add_argument("pilot", type=Path)
    return parser


if __name__ == "__main__":
    p = arguments(__doc__)
    p.add_argument("--permit")
    a = p.parse_args()
    (train if a.permit else verify)(a)
