"""Reuse the verified 60A fixed terms for sealed short-range extensions only."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from spherical import cross_distances

from cross_domain import context
from medium_fit import freeze, predictions
from nonbonded.identity import digest, read, save
from rank_public import replay as public
from rank_transfer import coverage, panel, replay, score

TARGETS = {"s65r2": "static", "p65r2": "mutual"}


def radial(a, d, live, desc, sign):
    elements = panel.ELEMENTS[:-1] if a.name == "splinter" else panel.ELEMENTS
    net = public.Reader(a.weights, elements, False)
    if net.sign != sign or net.cache:
        raise ValueError("Different baseline")
    if a.control:
        extra = {"scheck": net.tables["s60r2"], "pcheck": net.tables["p60r2"]}
    else:
        extra = {k: freeze.recover(a.run, mode, a.release) for k, mode in TARGETS.items()}
    net.tables.update(extra)
    values = {k: np.full(len(live), np.nan) for k in extra}
    seen = np.zeros_like(live, dtype=int)
    checks = {}
    a.index = 0
    for j, pos, pair, x in panel.chunks(a, d, desc, live):
        (u, one), (_, two) = [net.get(site) for site in pair]
        radius = cross_distances(x, len(u["z"]))
        replay.verify(checks, "distance", radius.min((1, 2)), d["nearest"][pos], 1.0e-10)
        fixed = {"s": d["quad"][pos], "p": d["quad"][pos] + d["induced2"][pos]}
        for k in (*replay.RADIAL, *extra):
            rep, disp = context.interaction(one[k], two[k], radius)
            pred = fixed[k[0]] + rep + disp
            if k in extra:
                values[k][pos] = pred
                if a.control:
                    replay.verify(checks, "control", pred, d[k[0] + "60r2"][pos])
            else:
                replay.verify(checks, "old", pred, d[k][pos])
        seen[pos] += 1
        if (j + 1) % 512 == 0:
            print(a.name, j + 1, len(net.cache), checks, flush=True)
    if (
        not np.array_equal(seen, live)
        or len(net.cache) != panel.GRAPHS[a.name]
        or not all(np.array_equal(np.isfinite(x), live) for x in values.values())
    ):
        raise ValueError("Wrong extension domain")
    checks.update(parity=net.maxerr, graphs=len(net.cache), rows=int(seen.sum()))
    return values, checks


def run(a):
    torch.set_num_threads(1)
    prior = read(a.dest / "records" / (a.name + "-60A.json"), a.stamp)
    if a.control:
        if a.run or a.release:
            raise ValueError("Control uses no new models")
    else:
        if not a.run or not a.release:
            raise ValueError("Sealed weights required")
        predictions.training(a.run, a.release)
    a.shards = len(prior["evidence"]["shards"])
    d, masks, desc, old, live = panel.inputs(a)
    evidence = score.combine(a, d, live, prior["evidence"]["shards"])
    if prior["evidence"] != evidence or prior["source"] != digest(score.__file__):
        raise ValueError("Changed 60A history")
    a.shards = 1
    values, checks = radial(a, d, live, desc, evidence["sign"])
    print(checks, flush=True)
    record = dict(
        parent=a.stamp, program=digest(__file__), audit=checks, control=a.control, release=a.release
    )
    if a.control:
        print(save(a.dest / "records" / (a.name + "-control.json"), record))
        return
    if set(values) & set(d) or set(values) != set(TARGETS):
        raise ValueError("Invalid extra columns")
    d.update(values)
    out = score.report(a, d, masks, desc, old, tuple(values))
    for key, item in prior["total"].items():
        score.verify(item, out["total"][key], item["metrics"])
    if out["electrostatic"] != prior["electrostatic"]:
        raise ValueError("Unexpected change of fixed electrostatics")
    if a.name == "atlas":
        out["coverage"] = coverage.review(a, d, masks, out, tuple(values))
    path = a.dest / "records" / (a.name + "-65A.npz")
    np.savez(path, **values)
    print(save(path.with_suffix(".json"), dict(out, extension=record, arrays=digest(path))))


if __name__ == "__main__":
    p = panel.parser()
    p.add_argument("stamp")
    p.add_argument("--control", action="store_true")
    p.add_argument("--run", type=Path)
    p.add_argument("--release")
    run(p.parse_args())
