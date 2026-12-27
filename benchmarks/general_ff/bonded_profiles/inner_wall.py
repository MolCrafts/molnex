"""Limit both the support of the repulsion change and its effect on normal contacts."""

import argparse
from pathlib import Path

import numpy as np

from bonded_profiles import graph, pair_fit, wall_fit
from bonded_profiles import repulsion as wall
from field_response.common import digest, read, require, save
from recorded_sources import sources_for

PLAN = "b487771a19c350807626e47ae68df64e9ea55035be470958eb73e9c59564c0b7"
ORIGINAL = "bd442ce6695168e72f5769325fe479a6eef7181d2fab28378088279ae925751c"
GRID = [v for v in wall.GRID if v[0] <= 0.92]


def evaluate(dataset, value):
    metrics = dataset.metrics(value)
    ratio = metrics / dataset.baseline
    m, ids, n = dataset.scalars[-1]
    diff = np.add.reduceat(abs(value - dataset.y) * m, dataset.ptr[:-1])[ids] / n
    return dict(
        valid=bool(max(ratio[-2:]) <= 1.01 and diff.mean() <= 0.025),
        score=float(ratio[:4].mean()),
        disturbance=float(diff.mean()),
        values=metrics.tolist(),
    )


def preference(row):
    return (not row["valid"], row["score"])


def tune(d, seed):
    now = list(seed)
    for _ in range(2):
        for k in range(3):
            base = d.y + sum(d.energy(i, v) for i, v in enumerate(now) if k != i)
            options = [evaluate(d, base + d.energy(k, v)) for v in GRID]
            now[k] = GRID[min(range(len(GRID)), key=lambda i: preference(options[i]))]
    return tuple(now)


def sources(a):
    receipt = a.soft / "records/lock.json"
    old = read(receipt, ORIGINAL)
    require(
        digest(a.root / "evidence/spec.md") == PLAN
        and digest(wall.__file__) == old["curve"]
        and sources_for(receipt)(wall_fit.__file__) == old["program"]
        and old["contact"] == graph.LJ_DIGEST
        and old["sources"] == pair_fit.DOMAIN,
        "Changed source",
    )
    return dict(
        protocol=PLAN,
        original=ORIGINAL,
        contact=graph.LJ_DIGEST,
        program=digest(__file__),
        panel=pair_fit.DOMAIN,
    )


def train(a):
    info = sources(a)
    fit = wall_fit.Set(a.lj, a.data, "fit")
    dev = wall_fit.Set(a.lj, a.data, "dev")
    scored = [(v, evaluate(fit, fit.result((v,) * 3))) for v in GRID]
    successful = sorted(
        [v for v, s in scored if s["valid"]], key=lambda v: dict(scored)[v]["score"]
    )
    require(successful, "No qualifying global candidate")
    candidates = [(v,) * 3 for v in successful[:12]]
    options = tune(fit, candidates[0])
    if options not in candidates:
        candidates.append(options)
    tested = [
        dict(rules=v, fit=evaluate(fit, fit.result(v)), dev=evaluate(dev, dev.result(v)))
        for v in candidates
    ]
    valid = [s for s in tested if s["fit"]["valid"] and s["dev"]["valid"]]
    require(valid, "No joint candidate")
    best = min(valid, key=lambda r: r["dev"]["score"])
    require(best["dev"]["score"] < 1, "No benefit")
    print(best, flush=True)
    print(
        save(
            a.root / "records/lock.json",
            dict(
                **info,
                **best,
                global_count=len(scored),
                qualified=len(successful),
                development_count=len(tested),
                eligible=len(valid),
            ),
        )
    )


def arguments(doc):
    p = argparse.ArgumentParser(description=doc)
    for k in ("root", "lj", "data", "soft"):
        p.add_argument(k, type=Path)
    return p


if __name__ == "__main__":
    train(arguments(__doc__).parse_args())
