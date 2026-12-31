"""Separate fidelity to the frozen potential from accuracy against quantum labels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from bonded_profiles import assessment, comparison, models, moment_trial, scans, targets
from bonded_profiles import moment_projection as mp
from bonded_profiles import physics as h
from bonded_profiles import projection as p
from bonded_profiles import representability as rep
from field_response.common import digest, read, require, save

BASE = ("graph", "calibrated")
TRIAL = ("moments", "moments_calibrated")


def comparisons(scores):
    return {
        new + " minus " + old: assessment.paired(scores[new], scores[old])
        for new, old in zip(TRIAL, BASE, strict=True)
    }


def fidelity(a):
    net, nets, table, alt, config, lock = moment_trial.load(a)
    key = a.profile
    profile = h.PROFILES[key]
    tag = a.readout
    settings = p.Settings(**nets[tag][1][key])
    scores = {k: [] for k in (*BASE, *TRIAL, "bound")}
    frames = 0
    for j, (g, x, _, coeff) in enumerate(
        moment_trial.samples(a, "confirmation", {tag: nets[tag]}, table, net)
    ):
        c = coeff[tag]
        e, f = h.evaluate(g, x, c)
        cal, test = x[::2], x[1::2]
        source = e[1::2], f[1::2]
        training = e[::2], f[::2]
        v, y, _ = p.project(g, c, profile, alt, settings)
        baseline = p.refine(v, cal, y, profile, training)
        _, graph, _ = mp.project(g, c, profile, alt, settings, net, config)
        _, calibrated, _ = mp.project(g, c, profile, alt, settings, net, config, cal)
        values = (y, baseline, graph, calibrated)
        for name, z in zip((*BASE, *TRIAL), values, strict=True):
            scores[name].append(p.metrics(source, h.evaluate(v, test, z, profile)))
        floor, _ = p.floor(v, test, y, profile, source)
        require(
            all(floor[-1] <= scores[k][-1][-1] + 1e-6 for k in (*BASE, *TRIAL)), "Invalid floor"
        )
        scores["bound"].append(floor)
        frames += len(test)
        if not j % 64:
            print(j, flush=True)
    n = len(scores["bound"])
    require(n == 256, "Missing geometries")
    summary = {k: rep.stats(v) for k, v in scores.items()}
    ratios = {
        k: u["mean"][-1] / summary["bound"]["mean"][-1] for k, u in summary.items() if k != "bound"
    }
    print({k: np.round(v["mean"], 4).tolist() for k, v in summary.items()}, ratios)
    return dict(
        graphs=n,
        frames=frames,
        lock=lock,
        profile=key,
        readout=tag,
        errors=summary,
        ratio=ratios,
        near={k: r <= 1.25 for k, r in ratios.items()},
        deltas=comparisons(scores),
        fields=rep.FIELDS,
    )


def physical(a):
    """Graph predictions on all frames, without fitting on any of the geometries."""
    net, nets, table, alt, config, lock = moment_trial.load(a)
    spec = a.mode == "spice"
    if spec:
        data = targets.Targets(a.spice, a.base, "confirmation")
        stamp = digest(a.spice / "records/confirmation-target.json")
    else:
        data = scans.Scans(a.scan, a.scan_base, "confirmation")
        stamp = digest(a.scan / "records/confirmation-targets.json")
    prior = read(a.scan / "records" / (a.mode + "-comparison.json"))
    require(
        prior["targets"] == stamp and prior["program"] == digest(comparison.__file__),
        "Control score",
    )
    rows = []
    graphs = models.graphs([r["smiles"] for r in data.rows], a.weights, table)
    tag = a.readout
    branches, rules = nets[tag]
    keys = ["internal", *rep.PROFILES, *(k + "-moments" for k in rep.PROFILES)]
    for i, (r, (_, g)) in enumerate(zip(data.rows, graphs, strict=True)):
        x, e, f = data[i]
        require(np.array_equal(r["z"], g.z), "Graph map")
        c = models.predict(branches, g)
        vals = {"internal": comparison.errors(e, f, h.evaluate(g, x, c))}
        for key in rep.PROFILES:
            profile = h.PROFILES[key]
            settings = p.Settings(**rules[key])
            v, y, _ = p.project(g, c, profile, alt, settings)
            vals[key] = comparison.errors(e, f, h.evaluate(v, x, y, profile))
            b, z, _ = mp.project(g, c, profile, alt, settings, net, config)
            vals[key + "-moments"] = comparison.errors(e, f, h.evaluate(b, x, z, profile))
        rows.append((r["uid"], len(e), vals))
        if not i % 512:
            print(a.mode, i, flush=True)
    result = comparison.summary(rows, keys, [(k + "-moments", k) for k in rep.PROFILES])
    require(
        result["graphs"] == prior["full"]["graphs"] and result["frames"] == prior["full"]["frames"],
        "Missing baselines",
    )
    for orig, name in zip(
        ("internal", *rep.PROFILES), (tag, tag + "-gaff2", tag + "-opls-aa"), strict=True
    ):
        for k in ("mean", "median", "p95", "worst"):
            np.testing.assert_allclose(
                result["metrics"][orig][k], prior["full"]["metrics"][name][k], atol=3e-8, rtol=0
            )
    return dict(lock=lock, readout=tag, targets=stamp, fields=comparison.FIELDS, **result)


if __name__ == "__main__":
    torch.set_num_threads(1)
    parser = moment_trial.parser(__doc__)
    parser.add_argument("mode", choices=("loss", "spice", "scan"))
    parser.add_argument("readout", choices=comparison.VERSIONS)
    parser.add_argument("--profile", choices=rep.PROFILES)
    parser.add_argument("--scan-base", type=Path)
    args = parser.parse_args()
    require(
        (args.mode == "loss") == bool(args.profile) and (args.mode != "scan" or args.scan_base),
        "Arguments",
    )
    results = (fidelity if args.mode == "loss" else physical)(args)
    name = "-".join(k for k in (args.mode, args.readout, args.profile) if k)
    print(save(args.root / "records" / (name + ".json"), dict(program=digest(__file__), **results)))
