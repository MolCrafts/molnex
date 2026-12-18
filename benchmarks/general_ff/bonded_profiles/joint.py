"""Warm-start a common internal graph readout, keeping both evaluations independent."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from bonded_profiles import (
    batches,
    fit,
    graph,
    models,
    preflight,
    scan_design,
    statistics,
)
from bonded_profiles import (
    physics as h,
)
from chemistry import mapped_mol
from field_response.common import digest, read, require, save

SETTINGS = fit.Recipe(seed=144, iterations=112, peak=0.00055, energy=1.75)
DOMAINS = ("spice", "scan")


def signature(a, cfg):
    baseline = a.spice / "primary"
    selected = read(baseline / "result.json")
    require(
        digest(baseline / "selected.pt") == selected["model"]
        and digest(baseline / "verified.json") == selected["preflight"],
        "Unsealed source network",
    )
    return dict(
        setup=fit.signature(a.spice, cfg),
        source=selected["model"],
        prior=digest(baseline / "result.json"),
        plan=scan_design.PLAN,
        program=digest(__file__),
        data={k: digest(a.root / f"records/{k}-design.json") for k in ("fit", "dev")},
        sources=scan_design.signature("fit"),
        warm_start=digest(models.__file__),
    )


def load_source(a, cfg, source):
    net, loss, opt = fit.setup(cfg)
    src = models.network(a.spice / "primary/selected.pt", source)
    net.load_state_dict(src.state_dict(), strict=True)
    return net, loss, opt


def samples(a, ids):
    data, features, idx, lj = scan_design.params(a, "fit")
    selected = []
    for i in ids:
        mol = mapped_mol(data.rows[i]["smiles"])
        state = features[idx[i] : idx[i + 1]]
        g = graph.build(mol, state, lj)
        x, e, f = data[i]
        keep = h.label_quality(x, f)
        selected.append((g, x[keep], e[keep], f[keep], mol, state, lj))
    return selected


def union_test(a, cfg, setup, db):
    net, loss, opt = load_source(a, cfg, setup["source"])
    old = statistics.Records(a.spice, a.spice_cache, "fit")
    packed = [batches.Batch(source, range(i, i + 32)) for i in (0, 32, 64) for source in (old, db)]
    first = fit.validate(loss, packed)
    for j in range(12):
        fit.step(cfg, loss, opt, packed[j % len(packed)], cfg.peak * 0.25)
    path = a.run / "smoke.pt"
    stamp = fit.checkpoint(
        path,
        net,
        opt,
        setup,
        iteration=1,
        chosen=0,
        score=0.9,
        accepted=False,
        selected_digest="check",
    )
    for j in range(4):
        fit.step(cfg, loss, opt, packed[j], cfg.peak * 0.25)
    expected = preflight.vector(net)
    new, task, adam = load_source(a, cfg, setup["source"])
    record = fit.restore(path, new, adam, setup)
    require(
        record == dict(iteration=1, chosen=0, score=0.9, accepted=False, selected_digest="check")
        and stamp == digest(path),
        "Resume error",
    )
    for j in range(4):
        fit.step(cfg, task, adam, packed[j], cfg.peak * 0.25)
    torch.testing.assert_close(preflight.vector(new), expected, rtol=0, atol=0)
    last = fit.validate(task, packed)
    require(last["score"] < first["score"], "No mixed warm start improvement")
    path.unlink()
    return dict(exact=True, steps=16, initial=first, last=last)


def verify(a, cfg):
    setup = signature(a, cfg)
    require(not (a.run / "verified.json").exists(), "Existing check")
    a.run.mkdir(exist_ok=True)
    fit.setup(cfg)
    db = scan_design.Records(a, "fit")
    dev = scan_design.Records(a, "dev")
    ids = (0, 1, 2, 3, 4, 5, 6, 7)
    cases = samples(a, ids)
    proof = dict(signature=setup)
    b = batches.Batch(db, ids)
    for key, fn, args in (
        ("parity", preflight.compare, (db, cases, ids, cfg)),
        ("symmetry", preflight.symmetry, (cases, cfg)),
        ("compile", preflight.compilation, (b, cfg)),
        ("overfit", preflight.tiny, (b, cfg)),
        ("sizes", preflight.performance, (db, cfg)),
        ("resume", preflight.recovery, (db, dev, cfg, setup)),
        ("warm_start", union_test, (a, cfg, setup, db)),
    ):
        proof[key] = fn(*args)
        print(key, proof[key], flush=True)
    print("PASS", save(a.run / "verified.json", dict(**proof, passed=True)), flush=True)


def scores(metrics):
    return np.array([metrics[k]["mean"] for k in DOMAINS])


def decision(values, source):
    ratio = scores(values) / scores(source)
    return float(ratio.mean()), bool((ratio[0] <= 1.03).all() and (ratio[1] < 1.0).all())


def prepare(a, split, batch):
    return dict(
        spice=batches.prepare(statistics.Records(a.spice, a.spice_cache, split), batch),
        scan=batches.prepare(scan_design.Records(a, split), batch),
    )


def train(a, cfg):
    verified = read(a.run / "verified.json", a.permit)
    require(
        a.permit
        and verified["signature"] == signature(a, cfg)
        and verified["passed"]
        and verified["warm_start"]["exact"],
        "Stale preflight",
    )
    require(not (a.run / "result.json").exists(), "Already complete")
    net, loss, opt = load_source(a, cfg, verified["signature"]["source"])
    valid = prepare(a, "dev", cfg.batch)

    def measure():
        return {k: fit.validate(loss, items) for k, items in valid.items()}

    first = measure()
    np.testing.assert_allclose(
        first["spice"]["mean"],
        read(a.spice / "primary/result.json")["best"]["mean"],
        atol=1e-5,
        rtol=0,
    )
    print("start", scores(first).tolist(), flush=True)
    data = prepare(a, "fit", cfg.batch)
    groups = data["spice"] + data["scan"]
    start = time.monotonic()
    target = a.run / "selected.pt"
    restart = a.run / "restart.pt"
    begin = 1
    chosen = 0
    best = math.inf
    accepted = False
    if a.resume:
        state = fit.restore(restart, net, opt, a.permit)
        require(state["selected_digest"] == digest(target), "Changed selection")
        begin = state["iteration"] + 1
        chosen, best, accepted = state["chosen"], state["score"], state["accepted"]
    else:
        require(not any(path.exists() for path in (target, restart)), "Existing state")
    for epoch in range(begin, cfg.iterations + 1):
        t0 = time.monotonic()
        order = np.random.default_rng(cfg.seed + epoch).permutation(len(groups))
        history = []
        for j, i in enumerate(order):
            position = epoch - 1 + (j + 1) / len(groups)
            lr = (
                cfg.peak
                * min(1, 0.15 + 0.85 * position / 3)
                * (0.035 + 0.965 * (1 + math.cos(math.pi * position / cfg.iterations)) / 2)
            )
            history.append(fit.step(cfg, loss, opt, groups[i], lr))
        values = measure()
        mean, ok = decision(values, first)
        # Prefer a feasible solution and then the lowest four-way normalized loss.
        if (not ok, mean) < (not accepted, best):
            chosen, best, accepted = epoch, mean, ok
            fit.atomic(
                target,
                dict(stamp=a.permit, config=asdict(cfg), iteration=epoch, network=net.state_dict()),
            )
        fit.checkpoint(
            restart,
            net,
            opt,
            a.permit,
            iteration=epoch,
            chosen=chosen,
            score=best,
            accepted=accepted,
            selected_digest=digest(target),
        )
        stats = np.stack(history)
        record = dict(
            iteration=epoch,
            dev=values,
            lr=lr,
            loss=float(stats[:, 0].mean()),
            maximum_norm=float(stats[:, 1].max()),
            clipped=int((stats[:, 1] > cfg.clip).sum()),
            elapsed=time.monotonic() - t0,
            score=mean,
            accepted=ok,
            selected=chosen,
        )
        with (a.run / "metrics.jsonl").open("a") as file:
            file.write(json.dumps(record, sort_keys=True, allow_nan=False) + "\n")
        print(
            epoch,
            *np.round(scores(values).ravel(), 5),
            round(mean, 5),
            ok,
            chosen,
            round(record["elapsed"], 1),
            flush=True,
        )
    net.load_state_dict(models.network(target, digest(target)).state_dict(), strict=True)
    end = measure()
    score, ok = decision(end, first)
    require(abs(score - best) < 1e-6 and ok == accepted, "Changed development metrics")
    print(
        save(
            a.run / "result.json",
            dict(
                model=digest(target),
                preflight=a.permit,
                initial=first,
                best=end,
                selected=chosen,
                score=score,
                accepted=accepted,
                seconds=time.monotonic() - start,
                logs=digest(a.run / "metrics.jsonl"),
            ),
        )
    )
    restart.unlink()


if __name__ == "__main__":
    parser = scan_design.arguments(__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--recipe", type=Path)
    parser.add_argument("--permit")
    parser.add_argument("--resume", action="store_true")
    a = parser.parse_args()
    cfg = fit.settings(a) if a.recipe else SETTINGS
    (train if a.permit else verify)(a, cfg)
